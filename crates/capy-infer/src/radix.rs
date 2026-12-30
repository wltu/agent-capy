use crate::config::{LayerType, MuseGlimmerConfig};
use crate::kv_cache::{FullKvCache, LayerCache, ModelCache, SlidingKvCache};
use anyhow::Result;
use mlx_rs::{
    Array,
    ops::{self, indexing::IndexOp},
};
use std::collections::HashMap;

struct RadixNode {
    tokens: Vec<u32>,
    /// Per-layer KV slices for this edge's token span.
    /// Full layers always hold `[1, H, tokens.len(), D]`.
    /// Sliding layers hold `[1, H, slice_len, D]` (may be `None` or shorter if the stored
    /// sequence exceeded `sliding_window` and earlier tokens rotated out of the window).
    kv: Vec<Option<(Array, Array)>>,
    parent: Option<u64>,
    children: HashMap<u32, u64>,
    last_used: u64,
    bytes: usize,
}

impl RadixNode {
    fn compute_bytes(kv: &[Option<(Array, Array)>]) -> usize {
        kv.iter()
            .filter_map(|opt| opt.as_ref())
            .map(|(k, v)| k.nbytes() + v.nbytes())
            .sum()
    }
}

/// SGLang-style RadixAttention prefix KV-cache tree tailored to Muse Glimmer 1.5's
/// hybrid `[Sliding-2048 × 3, Global]` layers, with strict unified-memory LRU leaf eviction.
///
/// Multiple sessions and forked parallel attempts share the exact same root KV tensors
/// (1× memory instead of N×) and split edges on divergence without recomputing shared prefixes.
pub struct RadixCache {
    layer_types: Vec<LayerType>,
    sliding_window: usize,
    nodes: HashMap<u64, RadixNode>,
    root_id: u64,
    next_id: u64,
    budget_bytes: usize,
    total_bytes: usize,
    clock: u64,
}

impl RadixCache {
    pub fn new(config: &MuseGlimmerConfig, budget_bytes: usize) -> Self {
        let mut nodes = HashMap::new();
        nodes.insert(
            0,
            RadixNode {
                tokens: Vec::new(),
                kv: Vec::new(),
                parent: None,
                children: HashMap::new(),
                last_used: 0,
                bytes: 0,
            },
        );
        Self {
            layer_types: config.layer_types.clone(),
            sliding_window: config.sliding_window,
            nodes,
            root_id: 0,
            next_id: 1,
            budget_bytes,
            total_bytes: 0,
            clock: 0,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn node_count(&self) -> usize {
        // Excluding empty root
        self.nodes.len().saturating_sub(1)
    }

    /// Match the longest reusable prefix of `prompt_tokens` (leaving ≥ 1 token uncached for
    /// the final logit pass) and materialize a `ModelCache` from the shared tree path.
    pub fn match_prefix(&mut self, prompt_tokens: &[u32]) -> Result<Option<(ModelCache, usize)>> {
        if self.budget_bytes == 0 || prompt_tokens.len() <= 1 {
            return Ok(None);
        }
        let max_match = prompt_tokens.len() - 1;

        // Walk down the radix tree collecting matched `(node_id, take_len)` segments.
        let mut path: Vec<(u64, usize)> = Vec::new();
        let mut cur = self.root_id;
        let mut matched = 0usize;

        while matched < max_match {
            let next_tok = prompt_tokens[matched];
            let Some(&child_id) = self.nodes[&cur].children.get(&next_tok) else {
                break;
            };
            let child = &self.nodes[&child_id];
            let lcp = common_prefix_len(&child.tokens, &prompt_tokens[matched..max_match]);
            if lcp == 0 {
                break;
            }
            path.push((child_id, lcp));
            matched += lcp;
            if lcp < child.tokens.len() {
                break;
            }
            cur = child_id;
        }

        if matched == 0 {
            return Ok(None);
        }

        // Verify that every sliding layer has full coverage for the trailing `min(matched, sliding_window)` tokens.
        // If a partial match at the tail of an edge longer than `sliding_window` lacks full sliding coverage,
        // back off to the longest ancestor prefix in `path` that DOES have full coverage instead of discarding
        // the entire matched prefix and triggering a full cold re-prefill.
        let mut usable_segments = path.len();
        let mut usable_matched = matched;

        let layers = loop {
            if usable_segments == 0 || usable_matched == 0 {
                return Ok(None);
            }
            let active_path = &path[..usable_segments];
            let need_sliding = usable_matched.min(self.sliding_window);
            let mut candidate_layers = Vec::with_capacity(self.layer_types.len());
            let mut valid = true;

            for (layer_idx, &lt) in self.layer_types.iter().enumerate() {
                match lt {
                    LayerType::FullAttention => {
                        let mut ks = Vec::with_capacity(active_path.len());
                        let mut vs = Vec::with_capacity(active_path.len());
                        for &(nid, take_len) in active_path {
                            let node = &self.nodes[&nid];
                            let Some((k, v)) = &node.kv[layer_idx] else {
                                valid = false;
                                break;
                            };
                            let tlen = take_len as i32;
                            if tlen < k.shape()[2] {
                                ks.push(k.index((.., .., ..tlen, ..)));
                                vs.push(v.index((.., .., ..tlen, ..)));
                            } else {
                                ks.push(k.clone());
                                vs.push(v.clone());
                            }
                        }
                        if !valid {
                            break;
                        }
                        let (k_cat, v_cat) = concat_kv(&ks, &vs)?;
                        candidate_layers.push(LayerCache::Full(FullKvCache::from_kv(k_cat, v_cat)));
                    }
                    LayerType::SlidingAttention => {
                        // Gather only the trailing `need_sliding` tokens along the path from tail backward.
                        let mut rem = need_sliding;
                        let mut rev_ks = Vec::new();
                        let mut rev_vs = Vec::new();
                        for &(nid, take_len) in active_path.iter().rev() {
                            if rem == 0 {
                                break;
                            }
                            let node = &self.nodes[&nid];
                            let Some((k, v)) = &node.kv[layer_idx] else {
                                valid = false;
                                break;
                            };
                            let avail = k.shape()[2] as usize;
                            // In a node of edge length `E`, `k` stores the last `avail` tokens of the edge.
                            // If we only matched `take_len < E`, check whether the requested tail falls inside `avail`.
                            let edge_len = node.tokens.len();
                            let skipped_head = edge_len.saturating_sub(avail);
                            if take_len <= skipped_head {
                                valid = false;
                                break;
                            }
                            let valid_end = take_len - skipped_head;
                            let take = rem.min(valid_end);
                            let start = (valid_end - take) as i32;
                            let end = valid_end as i32;
                            rev_ks.push(k.index((.., .., start..end, ..)));
                            rev_vs.push(v.index((.., .., start..end, ..)));
                            rem -= take;
                            if take < take_len && rem > 0 {
                                // Node didn't have enough sliding tokens to cover the full window
                                valid = false;
                                break;
                            }
                        }
                        if !valid || rem > 0 {
                            valid = false;
                            break;
                        }
                        rev_ks.reverse();
                        rev_vs.reverse();
                        let (k_cat, v_cat) = concat_kv(&rev_ks, &rev_vs)?;
                        candidate_layers.push(LayerCache::Sliding(
                            SlidingKvCache::from_temporal_kv(
                                k_cat,
                                v_cat,
                                usable_matched as i32,
                                self.sliding_window,
                            ),
                        ));
                    }
                }
            }

            if valid {
                break candidate_layers;
            }
            let (_, dropped_len) = path[usable_segments - 1];
            usable_segments -= 1;
            usable_matched = usable_matched.saturating_sub(dropped_len);
        };

        // Touch LRU timestamps along the matched path (keeps hot shared roots pinned!)
        self.clock += 1;
        let ts = self.clock;
        for &(nid, _) in &path[..usable_segments] {
            if let Some(n) = self.nodes.get_mut(&nid) {
                n.last_used = ts;
            }
        }

        Ok(Some((
            ModelCache {
                layers,
                sliding_window: self.sliding_window as i32,
            },
            usable_matched,
        )))
    }

    /// Insert a populated `(tokens, cache)` into the Radix tree, sharing all already-cached
    /// prefix nodes (splitting edges on divergence) and evicting LRU leaves to stay within
    /// `budget_bytes`.
    pub fn insert(&mut self, tokens: &[u32], cache: &ModelCache) -> Result<()> {
        if self.budget_bytes == 0 || tokens.is_empty() || cache.offset() as usize != tokens.len() {
            return Ok(());
        }

        // Extract per-layer temporal KV arrays once from `cache`.
        let mut full_kv: Vec<Option<(Array, Array)>> = Vec::with_capacity(self.layer_types.len());
        for (i, lc) in cache.layers.iter().enumerate() {
            match (self.layer_types[i], lc) {
                (LayerType::FullAttention, LayerCache::Full(fc)) => {
                    if fc.is_empty() {
                        full_kv.push(None);
                    } else {
                        full_kv.push(Some(fc.keys_and_values()?));
                    }
                }
                (LayerType::SlidingAttention, LayerCache::Sliding(sc)) => {
                    full_kv.push(sc.keys_and_values_temporal()?);
                }
                _ => full_kv.push(None),
            }
        }

        self.clock += 1;
        let ts = self.clock;

        let mut cur = self.root_id;
        let mut pos = 0usize;

        while pos < tokens.len() {
            let first = tokens[pos];
            let Some(&child_id) = self.nodes[&cur].children.get(&first) else {
                // Append entire remaining suffix as a new child node
                let suffix_kv =
                    slice_model_kv(&full_kv, &self.layer_types, tokens.len(), pos, tokens.len())?;
                self.add_child(cur, tokens[pos..].to_vec(), suffix_kv, ts);
                break;
            };

            let lcp = common_prefix_len(&self.nodes[&child_id].tokens, &tokens[pos..]);
            let child_len = self.nodes[&child_id].tokens.len();

            if lcp == child_len {
                // Full edge match — descend, bump LRU timestamp, and backfill any missing sliding KV.
                self.backfill_sliding_kv(child_id, &full_kv, tokens.len(), pos, pos + lcp)?;
                if let Some(n) = self.nodes.get_mut(&child_id) {
                    n.last_used = ts;
                }
                cur = child_id;
                pos += lcp;
            } else {
                // Mid-edge divergence! Split `child_id` at `lcp`, creating a shared parent node!
                let split_id = self.split_node(cur, child_id, lcp, ts)?;
                self.backfill_sliding_kv(split_id, &full_kv, tokens.len(), pos, pos + lcp)?;
                pos += lcp;
                if pos < tokens.len() {
                    let suffix_kv = slice_model_kv(
                        &full_kv,
                        &self.layer_types,
                        tokens.len(),
                        pos,
                        tokens.len(),
                    )?;
                    self.add_child(split_id, tokens[pos..].to_vec(), suffix_kv, ts);
                }
                break;
            }
        }

        self.evict_to_budget();
        Ok(())
    }

    fn add_child(
        &mut self,
        parent_id: u64,
        tokens: Vec<u32>,
        kv: Vec<Option<(Array, Array)>>,
        ts: u64,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let first_tok = tokens[0];
        let bytes = RadixNode::compute_bytes(&kv);
        self.total_bytes += bytes;
        self.nodes.insert(
            id,
            RadixNode {
                tokens,
                kv,
                parent: Some(parent_id),
                children: HashMap::new(),
                last_used: ts,
                bytes,
            },
        );
        self.nodes
            .get_mut(&parent_id)
            .unwrap()
            .children
            .insert(first_tok, id);
        id
    }

    fn backfill_sliding_kv(
        &mut self,
        node_id: u64,
        full_kv: &[Option<(Array, Array)>],
        total_tokens: usize,
        edge_start: usize,
        edge_end: usize,
    ) -> Result<()> {
        let mut updates: Vec<(usize, Array, Array)> = Vec::new();
        {
            let node = &self.nodes[&node_id];
            for (layer_idx, &lt) in self.layer_types.iter().enumerate() {
                if lt != LayerType::SlidingAttention {
                    continue;
                }
                let existing_len = node.kv[layer_idx]
                    .as_ref()
                    .map(|(k, _)| k.shape()[2] as usize)
                    .unwrap_or(0);
                if existing_len >= edge_end - edge_start {
                    continue;
                }
                let Some((k, v)) = &full_kv[layer_idx] else {
                    continue;
                };
                let avail = k.shape()[2] as usize;
                let win_start = total_tokens.saturating_sub(avail);
                let eff_start = edge_start.max(win_start);
                if eff_start < edge_end && (edge_end - eff_start) > existing_len {
                    let rel_s = (eff_start - win_start) as i32;
                    let rel_e = (edge_end - win_start) as i32;
                    let ks = compact_slice(k, rel_s, rel_e)?;
                    let vs = compact_slice(v, rel_s, rel_e)?;
                    updates.push((layer_idx, ks, vs));
                }
            }
        }
        if updates.is_empty() {
            return Ok(());
        }
        let to_eval: Vec<&Array> = updates.iter().flat_map(|(_, k, v)| [k, v]).collect();
        mlx_rs::transforms::eval(to_eval)?;

        let node = self.nodes.get_mut(&node_id).expect("node exists");
        self.total_bytes = self.total_bytes.saturating_sub(node.bytes);
        for (layer_idx, k, v) in updates {
            node.kv[layer_idx] = Some((k, v));
        }
        node.bytes = RadixNode::compute_bytes(&node.kv);
        self.total_bytes += node.bytes;
        Ok(())
    }

    fn split_node(
        &mut self,
        parent_id: u64,
        child_id: u64,
        split_at: usize,
        ts: u64,
    ) -> Result<u64> {
        // Compute & evaluate split slices while borrowing `child_id` so any MLX error
        // leaves the tree completely intact (never dangling `parent.children`).
        let (prefix_tokens, suffix_tokens, prefix_kv, suffix_kv) = {
            let old = &self.nodes[&child_id];
            let prefix_tokens = old.tokens[..split_at].to_vec();
            let suffix_tokens = old.tokens[split_at..].to_vec();
            let old_edge_len = old.tokens.len();

            let mut prefix_kv = Vec::with_capacity(old.kv.len());
            let mut suffix_kv = Vec::with_capacity(old.kv.len());

            for (layer_idx, kv_opt) in old.kv.iter().enumerate() {
                match (self.layer_types[layer_idx], kv_opt) {
                    (_, None) => {
                        prefix_kv.push(None);
                        suffix_kv.push(None);
                    }
                    (LayerType::FullAttention, Some((k, v))) => {
                        let s = split_at as i32;
                        let total = k.shape()[2];
                        let pk = compact_slice(k, 0, s)?;
                        let pv = compact_slice(v, 0, s)?;
                        let sk = compact_slice(k, s, total)?;
                        let sv = compact_slice(v, s, total)?;
                        prefix_kv.push(Some((pk, pv)));
                        suffix_kv.push(Some((sk, sv)));
                    }
                    (LayerType::SlidingAttention, Some((k, v))) => {
                        let avail = k.shape()[2] as usize;
                        let skipped = old_edge_len.saturating_sub(avail);
                        if split_at > skipped {
                            let p_end = (split_at - skipped) as i32;
                            let total = k.shape()[2];
                            let pk = compact_slice(k, 0, p_end)?;
                            let pv = compact_slice(v, 0, p_end)?;
                            let sk = compact_slice(k, p_end, total)?;
                            let sv = compact_slice(v, p_end, total)?;
                            prefix_kv.push(Some((pk, pv)));
                            suffix_kv.push(Some((sk, sv)));
                        } else {
                            prefix_kv.push(None);
                            suffix_kv.push(Some((k.clone(), v.clone())));
                        }
                    }
                }
            }

            let to_eval: Vec<&Array> = prefix_kv
                .iter()
                .chain(suffix_kv.iter())
                .filter_map(|opt| opt.as_ref())
                .flat_map(|(k, v)| [k, v])
                .collect();
            mlx_rs::transforms::eval(to_eval)?;

            (prefix_tokens, suffix_tokens, prefix_kv, suffix_kv)
        };

        let old = self.nodes.remove(&child_id).expect("child exists");
        self.total_bytes = self.total_bytes.saturating_sub(old.bytes);

        let split_id = self.next_id;
        self.next_id += 1;
        let p_first = prefix_tokens[0];
        let s_first = suffix_tokens[0];
        let p_bytes = RadixNode::compute_bytes(&prefix_kv);
        let s_bytes = RadixNode::compute_bytes(&suffix_kv);
        self.total_bytes += p_bytes + s_bytes;

        let mut split_children = HashMap::new();
        split_children.insert(s_first, child_id);

        self.nodes.insert(
            split_id,
            RadixNode {
                tokens: prefix_tokens,
                kv: prefix_kv,
                parent: Some(parent_id),
                children: split_children,
                last_used: ts.max(old.last_used),
                bytes: p_bytes,
            },
        );
        self.nodes.insert(
            child_id,
            RadixNode {
                tokens: suffix_tokens,
                kv: suffix_kv,
                parent: Some(split_id),
                children: old.children,
                last_used: old.last_used,
                bytes: s_bytes,
            },
        );
        self.nodes
            .get_mut(&parent_id)
            .unwrap()
            .children
            .insert(p_first, split_id);

        Ok(split_id)
    }

    fn evict_to_budget(&mut self) {
        while self.total_bytes > self.budget_bytes {
            let lru_leaf = self
                .nodes
                .iter()
                .filter(|(id, n)| **id != self.root_id && n.children.is_empty())
                .min_by_key(|(_, n)| n.last_used)
                .map(|(id, _)| *id);

            let Some(leaf_id) = lru_leaf else {
                break;
            };
            if let Some(removed) = self.nodes.remove(&leaf_id) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
                if let Some(pid) = removed.parent
                    && let Some(parent) = self.nodes.get_mut(&pid)
                    && let Some(&first_tok) = removed.tokens.first()
                {
                    parent.children.remove(&first_tok);
                }
            }
        }
    }
}

/// Slices `[1, H, L, D]` along axis 2 and compacts into an owned contiguous buffer when
/// `end - start < L` so split/suffix nodes never pin the full parent Metal buffer.
fn compact_slice(arr: &Array, start: i32, end: i32) -> Result<Array> {
    let orig_len = arr.shape()[2];
    if start == 0 && end == orig_len {
        return Ok(arr.clone());
    }
    let sliced = arr.index((.., .., start..end, ..));
    Ok(sliced.contiguous()?)
}

fn slice_model_kv(
    full_kv: &[Option<(Array, Array)>],
    layer_types: &[LayerType],
    total_tokens: usize,
    start: usize,
    end: usize,
) -> Result<Vec<Option<(Array, Array)>>> {
    let mut out = Vec::with_capacity(full_kv.len());
    for (i, kv_opt) in full_kv.iter().enumerate() {
        match (layer_types[i], kv_opt) {
            (_, None) => out.push(None),
            (LayerType::FullAttention, Some((k, v))) => {
                let ks = compact_slice(k, start as i32, end as i32)?;
                let vs = compact_slice(v, start as i32, end as i32)?;
                out.push(Some((ks, vs)));
            }
            (LayerType::SlidingAttention, Some((k, v))) => {
                // `k` stores the last `avail` tokens of `[0..total_tokens]`, i.e., `[win_start..total_tokens]`.
                let avail = k.shape()[2] as usize;
                let win_start = total_tokens.saturating_sub(avail);
                let eff_start = start.max(win_start);
                if eff_start < end {
                    let rel_s = (eff_start - win_start) as i32;
                    let rel_e = (end - win_start) as i32;
                    let ks = compact_slice(k, rel_s, rel_e)?;
                    let vs = compact_slice(v, rel_s, rel_e)?;
                    out.push(Some((ks, vs)));
                } else {
                    out.push(None);
                }
            }
        }
    }
    let to_eval: Vec<&Array> = out
        .iter()
        .filter_map(|opt| opt.as_ref())
        .flat_map(|(k, v)| [k, v])
        .collect();
    mlx_rs::transforms::eval(to_eval)?;
    Ok(out)
}

fn concat_kv(ks: &[Array], vs: &[Array]) -> Result<(Array, Array)> {
    if ks.len() == 1 {
        Ok((ks[0].clone(), vs[0].clone()))
    } else {
        let k_refs: Vec<&Array> = ks.iter().collect();
        let v_refs: Vec<&Array> = vs.iter().collect();
        Ok((ops::concatenate(&k_refs, 2)?, ops::concatenate(&v_refs, 2)?))
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MuseGlimmer;
    use mlx_rs::Dtype;

    #[test]
    fn radix_tree_shares_prefix_across_four_forked_attempts_with_1x_memory() {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let shared_prefix: Vec<u32> = (1..=12).collect(); // 12 tokens > sliding_window (8)!
        let forks: Vec<Vec<u32>> = vec![
            [shared_prefix.as_slice(), &[100, 101, 102]].concat(),
            [shared_prefix.as_slice(), &[110, 111, 112]].concat(),
            [shared_prefix.as_slice(), &[120, 121, 122]].concat(),
            [shared_prefix.as_slice(), &[130, 131, 132]].concat(),
        ];

        let mut tree = RadixCache::new(&model.config, 64 * 1024 * 1024);

        // First: shared exploration turn (12 tokens > sliding_window=8) populates the shared root.
        let mut root_cache = model.make_cache();
        let x_root: Vec<i32> = shared_prefix.iter().map(|&t| t as i32).collect();
        let _ = model
            .forward(
                &Array::from_slice(&x_root, &[1, x_root.len() as i32]),
                &mut root_cache,
            )
            .unwrap();
        tree.insert(&shared_prefix, &root_cache).unwrap();
        let root_bytes = tree.total_bytes();

        // Now run 4 parallel forked attempts off that 12-token root!
        for fork in &forks {
            let (mut c, hit) = tree.match_prefix(fork).unwrap().expect("prefix hit");
            assert_eq!(hit, shared_prefix.len());
            let suffix: Vec<i32> = fork[hit..].iter().map(|&t| t as i32).collect();
            let _ = model
                .forward(
                    &Array::from_slice(&suffix, &[1, suffix.len() as i32]),
                    &mut c,
                )
                .unwrap();
            tree.insert(fork, &c).unwrap();
        }
        let one_seq_bytes = root_bytes;

        // Tree should have 1 shared root node + 4 leaf suffix nodes = 5 nodes
        assert_eq!(tree.node_count(), 5);
        // Memory must be WAY less than 4x standalone (shared 12-token prefix stored ONCE!)
        assert!(
            tree.total_bytes() < one_seq_bytes * 3,
            "expected shared prefix savings: tree_bytes={} vs 1x_root={}",
            tree.total_bytes(),
            one_seq_bytes
        );

        // Verify exact greedy equivalence on fork 3 (past sliding_window!)
        let test_seq = [forks[2].as_slice(), &[200]].concat();
        let mut cold_c = model.make_cache();
        let x_cold: Vec<i32> = test_seq.iter().map(|&t| t as i32).collect();
        let cold_logits = model
            .forward(
                &Array::from_slice(&x_cold, &[1, x_cold.len() as i32]),
                &mut cold_c,
            )
            .unwrap();
        cold_logits.eval().unwrap();
        let cold_last = cold_logits.index((0, (test_seq.len() - 1) as i32, ..));
        let cold_tok: u32 = ops::indexing::argmax(&cold_last, None).unwrap().item_cast();

        let (mut warm_c, hit) = tree.match_prefix(&test_seq).unwrap().expect("radix hit");
        assert_eq!(hit, forks[2].len());
        let warm_logits = model
            .forward(&Array::from_slice(&[200i32], &[1, 1]), &mut warm_c)
            .unwrap();
        warm_logits.eval().unwrap();
        let warm_last = warm_logits.index((0, 0, ..));
        let warm_tok: u32 = ops::indexing::argmax(&warm_last, None).unwrap().item_cast();

        assert_eq!(
            cold_tok, warm_tok,
            "Radix warm greedy output must match cold"
        );
    }

    #[test]
    fn radix_tree_lru_evicts_coldest_leaf_under_tight_budget() {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let make = |toks: &[u32]| {
            let mut c = model.make_cache();
            let x: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
            let _ = model
                .forward(&Array::from_slice(&x, &[1, x.len() as i32]), &mut c)
                .unwrap();
            c
        };

        let s1 = vec![1, 2, 3, 4, 10, 11];
        let s2 = vec![1, 2, 3, 4, 20, 21];
        let s3 = vec![1, 2, 3, 4, 30, 31];

        let mut probe = RadixCache::new(&model.config, 64 * 1024 * 1024);
        probe.insert(&s1, &make(&s1)).unwrap();
        let one_bytes = probe.total_bytes();
        probe.insert(&s2, &make(&s2)).unwrap();
        let two_bytes = probe.total_bytes();

        // Budget fits root + 2 leaves, NOT 3 leaves!
        let mut tree = RadixCache::new(&model.config, two_bytes + 16);
        tree.insert(&s1, &make(&s1)).unwrap();
        tree.insert(&s2, &make(&s2)).unwrap();
        assert_eq!(tree.node_count(), 3); // root + s1_leaf + s2_leaf

        // Touch s1 so s2 becomes the LRU leaf!
        let _ = tree.match_prefix(&[1, 2, 3, 4, 10, 11, 99]).unwrap();

        // Inserting s3 must evict s2 (oldest leaf), keeping root + s1 + s3!
        tree.insert(&s3, &make(&s3)).unwrap();
        assert!(tree.total_bytes() <= two_bytes + 16);
        assert!(tree.total_bytes() >= one_bytes);
        // s1 still hits full 6 tokens
        let (_, hit1) = tree
            .match_prefix(&[1, 2, 3, 4, 10, 11, 99])
            .unwrap()
            .unwrap();
        assert_eq!(hit1, 6);
        // s2 only hits shared 4-token root (its leaf was evicted!)
        let (_, hit2) = tree
            .match_prefix(&[1, 2, 3, 4, 20, 21, 99])
            .unwrap()
            .unwrap();
        assert_eq!(hit2, 4);
    }

    #[test]
    fn radix_split_backfills_missing_sliding_kv_for_shorter_sessions() {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let make = |toks: &[u32]| {
            let mut c = model.make_cache();
            let x: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
            let _ = model
                .forward(&Array::from_slice(&x, &[1, x.len() as i32]), &mut c)
                .unwrap();
            c
        };

        // Session A exceeds sliding_window=8, so its edge [0..14] drops sliding KV for [0..6].
        let sess_a: Vec<u32> = (1..=14).collect();
        // Session B shares [1..=4] and diverges at index 4, staying within sliding_window=8.
        let sess_b: Vec<u32> = vec![1, 2, 3, 4, 90, 91];

        let mut tree = RadixCache::new(&model.config, 64 * 1024 * 1024);
        tree.insert(&sess_a, &make(&sess_a)).unwrap();
        tree.insert(&sess_b, &make(&sess_b)).unwrap();

        // Turn 2 of Session B must hit the shared 4-token prefix + its suffix (6 tokens)!
        let turn2 = vec![1, 2, 3, 4, 90, 91, 99];
        let (_, hit) = tree
            .match_prefix(&turn2)
            .unwrap()
            .expect("backfilled split prefix must hit");
        assert_eq!(hit, 6);
    }

    #[test]
    fn radix_match_prefix_backs_off_to_parent_when_child_head_exceeds_sliding_window() {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let make = |toks: &[u32]| {
            let mut c = model.make_cache();
            let x: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
            let _ = model
                .forward(&Array::from_slice(&x, &[1, x.len() as i32]), &mut c)
                .unwrap();
            c
        };

        // Parent covers 4 tokens (<= sliding_window=8, full sliding coverage).
        let parent: Vec<u32> = vec![1, 2, 3, 4];
        // Child extends parent to 18 tokens (> sliding_window=8), so its child edge's first
        // several tokens have rotated out of sliding KV.
        let child: Vec<u32> = (1..=18).collect();
        let mut tree = RadixCache::new(&model.config, 64 * 1024 * 1024);
        tree.insert(&parent, &make(&parent)).unwrap();
        tree.insert(&child, &make(&child)).unwrap();

        // Query diverges inside the rotated-out head of `child` (`[1..=6, 99]`): cannot use
        // `child` edge safely, so `match_prefix` must back off cleanly to `parent` (hit = 4)
        // and produce exact cold-equivalent greedy logits.
        let query = vec![1, 2, 3, 4, 5, 6, 99];
        let (mut warm_c, hit) = tree
            .match_prefix(&query)
            .unwrap()
            .expect("expected parent backoff hit");
        assert_eq!(hit, 4);
        let rem: Vec<i32> = query[hit..].iter().map(|&t| t as i32).collect();
        let warm_logits = model
            .forward(
                &Array::from_slice(&rem, &[1, rem.len() as i32]),
                &mut warm_c,
            )
            .unwrap();
        warm_logits.eval().unwrap();
        let warm_tok: u32 =
            ops::indexing::argmax(warm_logits.index((0, (rem.len() - 1) as i32, ..)), None)
                .unwrap()
                .item_cast();

        let mut cold_c = model.make_cache();
        let x_cold: Vec<i32> = query.iter().map(|&t| t as i32).collect();
        let cold_logits = model
            .forward(
                &Array::from_slice(&x_cold, &[1, x_cold.len() as i32]),
                &mut cold_c,
            )
            .unwrap();
        cold_logits.eval().unwrap();
        let cold_tok: u32 =
            ops::indexing::argmax(cold_logits.index((0, (query.len() - 1) as i32, ..)), None)
                .unwrap()
                .item_cast();
        assert_eq!(warm_tok, cold_tok);
    }
}

use crate::kv_cache::ModelCache;
use std::collections::HashMap;

struct CacheEntry {
    tokens: Vec<u32>,
    cache: ModelCache,
    last_used: u64,
    bytes: usize,
}

/// Memory-budgeted LRU prefix KV cache (NG3.5 foundation; upgraded to block Radix tree in NG3.6).
pub struct PrefixCache {
    entries: HashMap<String, CacheEntry>,
    budget_bytes: usize,
    total_bytes: usize,
    clock: u64,
}

impl PrefixCache {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            budget_bytes,
            total_bytes: 0,
            clock: 0,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Find the longest trimmable common prefix across cached sessions.
    /// Leaves at least 1 token un-cached so the final prompt logit is always computed cleanly.
    pub fn checkout(
        &mut self,
        session_key: Option<&str>,
        prompt_tokens: &[u32],
    ) -> Option<(ModelCache, usize)> {
        if self.budget_bytes == 0 || prompt_tokens.len() <= 1 {
            return None;
        }
        let max_reuse = prompt_tokens.len() - 1;

        // First check exact session key if given; otherwise search all cached entries for best prefix.
        let best_key = if let Some(sk) = session_key {
            if let Some(entry) = self.entries.get(sk) {
                let lcp = common_prefix_len(&entry.tokens, prompt_tokens).min(max_reuse);
                if lcp > 0 && entry.cache.can_trim_to(lcp as i32) {
                    Some((sk.to_string(), lcp, true))
                } else {
                    None
                }
            } else {
                self.find_best_prefix_entry(prompt_tokens, max_reuse)
            }
        } else {
            self.find_best_prefix_entry(prompt_tokens, max_reuse)
        };

        let (key, lcp, take_ownership) = best_key?;
        if take_ownership {
            let mut entry = self.entries.remove(&key)?;
            self.total_bytes = self.total_bytes.saturating_sub(entry.bytes);
            if entry.cache.trim_to(lcp as i32) {
                return Some((entry.cache, lcp));
            }
            None
        } else {
            // Clone MLX Array handles (zero-copy refcount bump until mutated) and trim.
            self.clock += 1;
            let entry = self.entries.get_mut(&key)?;
            entry.last_used = self.clock;
            let mut cloned = entry.cache.clone();
            if cloned.trim_to(lcp as i32) {
                Some((cloned, lcp))
            } else {
                None
            }
        }
    }

    fn find_best_prefix_entry(
        &self,
        prompt_tokens: &[u32],
        max_reuse: usize,
    ) -> Option<(String, usize, bool)> {
        let mut best: Option<(String, usize)> = None;
        for (k, entry) in &self.entries {
            let lcp = common_prefix_len(&entry.tokens, prompt_tokens).min(max_reuse);
            if lcp > 0 && entry.cache.can_trim_to(lcp as i32) {
                if best.as_ref().map(|(_, b)| lcp > *b).unwrap_or(true) {
                    best = Some((k.clone(), lcp));
                }
            }
        }
        best.map(|(k, lcp)| (k, lcp, false))
    }

    /// Store a session's updated `(tokens, cache)` subject to `budget_bytes` LRU eviction.
    pub fn store(&mut self, key: String, tokens: Vec<u32>, cache: ModelCache) {
        if self.budget_bytes == 0 {
            return;
        }
        let bytes = cache.nbytes();
        if bytes > self.budget_bytes {
            tracing::warn!(
                bytes,
                budget = self.budget_bytes,
                "skipping prefix cache store: single cache exceeds --kv-budget-gb"
            );
            return;
        }

        if let Some(old) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(old.bytes);
        }

        // Evict least-recently-used entries until we fit under budget.
        while self.total_bytes + bytes > self.budget_bytes {
            let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(removed) = self.entries.remove(&lru_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            }
        }

        self.clock += 1;
        self.total_bytes += bytes;
        self.entries.insert(
            key,
            CacheEntry {
                tokens,
                cache,
                last_used: self.clock,
                bytes,
            },
        );
    }
}

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::MuseGlimmer;
    use mlx_rs::{ops, Array, Dtype};

    #[test]
    fn prefix_cache_warm_matches_cold_greedy_output() {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let turn1: Vec<u32> = vec![1, 5, 9, 13, 17, 21];
        let turn2: Vec<u32> = vec![1, 5, 9, 13, 17, 21, 25, 29, 33];

        // Cold turn2
        let mut cold_cache = model.make_cache();
        let x_cold: Vec<i32> = turn2.iter().map(|&t| t as i32).collect();
        let cold_logits = model
            .forward(&Array::from_slice(&x_cold, &[1, x_cold.len() as i32]), &mut cold_cache)
            .unwrap();
        cold_logits.eval().unwrap();
        let cold_last = mlx_rs::ops::indexing::IndexOp::index(
            &cold_logits,
            (0, (turn2.len() - 1) as i32, ..),
        );
        let cold_tok: u32 = ops::indexing::argmax(&cold_last, None).unwrap().item_cast();

        // Warm turn1 -> store -> checkout for turn2 -> prefill only suffix
        let mut pcache = PrefixCache::new(64 * 1024 * 1024);
        let mut cache1 = model.make_cache();
        let x1: Vec<i32> = turn1.iter().map(|&t| t as i32).collect();
        let _ = model
            .forward(&Array::from_slice(&x1, &[1, x1.len() as i32]), &mut cache1)
            .unwrap();
        pcache.store("sess-1".into(), turn1.clone(), cache1);

        let (mut warm_cache, hit) = pcache.checkout(Some("sess-1"), &turn2).expect("cache hit");
        assert_eq!(hit, turn1.len());
        let suffix: Vec<i32> = turn2[hit..].iter().map(|&t| t as i32).collect();
        let warm_logits = model
            .forward(&Array::from_slice(&suffix, &[1, suffix.len() as i32]), &mut warm_cache)
            .unwrap();
        warm_logits.eval().unwrap();
        let warm_last = mlx_rs::ops::indexing::IndexOp::index(
            &warm_logits,
            (0, (suffix.len() - 1) as i32, ..),
        );
        let warm_tok: u32 = ops::indexing::argmax(&warm_last, None).unwrap().item_cast();

        assert_eq!(cold_tok, warm_tok);
    }

    #[test]
    fn prefix_cache_evicts_lru_under_tight_budget() {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).unwrap();
        let make_one = |toks: &[i32]| {
            let mut c = model.make_cache();
            let _ = model
                .forward(&Array::from_slice(toks, &[1, toks.len() as i32]), &mut c)
                .unwrap();
            c
        };
        let c1 = make_one(&[1, 2, 3, 4]);
        let one_bytes = c1.nbytes();
        assert!(one_bytes > 0);

        // Budget fits only 1 entry
        let mut pcache = PrefixCache::new(one_bytes + 16);
        pcache.store("s1".into(), vec![1, 2, 3, 4], c1);
        assert_eq!(pcache.len(), 1);

        let c2 = make_one(&[5, 6, 7, 8]);
        pcache.store("s2".into(), vec![5, 6, 7, 8], c2);
        assert_eq!(pcache.len(), 1);
        assert!(pcache.total_bytes() <= one_bytes + 16);
        assert!(pcache.checkout(Some("s1"), &[1, 2, 3, 4, 9]).is_none());
        assert!(pcache.checkout(Some("s2"), &[5, 6, 7, 8, 9]).is_some());
    }
}

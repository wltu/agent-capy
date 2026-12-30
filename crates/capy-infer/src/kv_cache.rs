use crate::config::{LayerType, MuseGlimmerConfig};
use mlx_rs::{
    Array,
    error::Result,
    fast::ScaledDotProductAttentionMask,
    ops::{
        self,
        indexing::{IndexMutOp, IndexOp},
    },
};

const KV_STEP: i32 = 256;

/// Owned attention mask that can borrow a `ScaledDotProductAttentionMask`.
pub enum AttentionMask {
    None,
    Causal,
    Array(Array),
}

impl AttentionMask {
    pub fn as_sdpa_mask(&self) -> Option<ScaledDotProductAttentionMask<'_>> {
        match self {
            AttentionMask::None => None,
            AttentionMask::Causal => Some(ScaledDotProductAttentionMask::Causal),
            AttentionMask::Array(arr) => Some(ScaledDotProductAttentionMask::Array(arr)),
        }
    }
}

/// Create a boolean causal attention mask of shape `[N, offset + N]`,
/// optionally bounded by `window_size`. Matches `mlx_lm.models.base.create_causal_mask`.
pub fn create_causal_mask(n: i32, offset: i32, window_size: Option<i32>) -> Result<Array> {
    let rinds = ops::arange::<_, i32>(0, offset + n, None)?;
    let linds = if offset > 0 {
        ops::arange::<_, i32>(offset, offset + n, None)?
    } else {
        rinds.clone()
    };
    let linds = linds.reshape(&[n, 1])?;
    let rinds = rinds.reshape(&[1, offset + n])?;

    let mut mask = linds.ge(&rinds)?;
    if let Some(win) = window_size {
        let win_arr = Array::from_int(win);
        let bound = rinds.add(&win_arr)?;
        let in_win = linds.lt(&bound)?;
        mask = mask.logical_and(&in_win)?;
    }
    Ok(mask)
}

/// Standard append-only KV cache (for the 13 `full_attention` layers).
#[derive(Debug, Clone)]
pub struct FullKvCache {
    keys: Option<Array>,
    values: Option<Array>,
    offset: i32,
}

impl Default for FullKvCache {
    fn default() -> Self {
        Self::new()
    }
}

impl FullKvCache {
    pub fn new() -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
        }
    }

    pub fn offset(&self) -> i32 {
        self.offset
    }

    pub fn update_and_fetch(&mut self, keys: Array, values: Array) -> Result<(Array, Array)> {
        let prev = self.offset;
        let num_steps = keys.shape()[2];

        let need_alloc = match &self.keys {
            None => true,
            Some(k) => (prev + num_steps) > k.shape()[2],
        };

        if need_alloc {
            let b = keys.shape()[0];
            let n_kv_heads = keys.shape()[1];
            let k_head_dim = keys.shape()[3];
            let v_head_dim = values.shape()[3];
            let n_steps = (KV_STEP + num_steps - 1) / KV_STEP;
            let alloc_len = n_steps * KV_STEP;

            let new_k = ops::zeros_dtype(&[b, n_kv_heads, alloc_len, k_head_dim], keys.dtype())?;
            let new_v = ops::zeros_dtype(&[b, n_kv_heads, alloc_len, v_head_dim], values.dtype())?;

            if let (Some(old_k), Some(old_v)) = (self.keys.take(), self.values.take()) {
                let (old_k, old_v) = if prev < old_k.shape()[2] {
                    (
                        old_k.index((.., .., ..prev, ..)),
                        old_v.index((.., .., ..prev, ..)),
                    )
                } else {
                    (old_k, old_v)
                };
                self.keys = Some(ops::concatenate(&[&old_k, &new_k], 2)?);
                self.values = Some(ops::concatenate(&[&old_v, &new_v], 2)?);
            } else {
                self.keys = Some(new_k);
                self.values = Some(new_v);
            }
        }

        self.offset += num_steps;
        let k_buf = self.keys.as_mut().unwrap();
        let v_buf = self.values.as_mut().unwrap();
        k_buf.index_mut((.., .., prev..self.offset, ..), &keys);
        v_buf.index_mut((.., .., prev..self.offset, ..), &values);

        self.keys_and_values()
    }

    pub fn keys_and_values(&self) -> Result<(Array, Array)> {
        let k = self.keys.as_ref().expect("cache not initialized");
        let v = self.values.as_ref().expect("cache not initialized");
        if self.offset < k.shape()[2] {
            Ok((
                k.index((.., .., ..self.offset, ..)),
                v.index((.., .., ..self.offset, ..)),
            ))
        } else {
            Ok((k.clone(), v.clone()))
        }
    }

    pub fn make_mask(&self, n: i32) -> Result<AttentionMask> {
        if n == 1 {
            Ok(AttentionMask::None)
        } else {
            Ok(AttentionMask::Causal)
        }
    }

    pub fn can_trim_to(&self, target_len: i32) -> bool {
        target_len >= 0 && target_len <= self.offset
    }

    pub fn trim_to(&mut self, target_len: i32) -> bool {
        if !self.can_trim_to(target_len) {
            return false;
        }
        self.offset = target_len;
        true
    }

    /// Construct a `FullKvCache` directly from existing `(K, V)` tensors of shape `[1, H, L, D]`.
    pub fn from_kv(keys: Array, values: Array) -> Self {
        let offset = keys.shape()[2];
        Self {
            keys: Some(keys),
            values: Some(values),
            offset,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_none() || self.offset == 0
    }

    pub fn nbytes(&self) -> usize {
        match (&self.keys, &self.values) {
            (Some(k), Some(v)) => k.nbytes() + v.nbytes(),
            _ => 0,
        }
    }
}

/// Fixed-window rotating KV cache (for the 39 `sliding_attention` layers, `max_size = 2048`).
/// Matches `mlx_lm.models.cache.RotatingKVCache(max_size=sliding_window, keep=0)`.
#[derive(Debug, Clone)]
pub struct SlidingKvCache {
    keys: Option<Array>,
    values: Option<Array>,
    /// Logical RoPE position offset (may exceed `stored` when prefix tokens were skipped via `advance_offset`).
    offset: i32,
    /// Actual number of valid tokens currently stored in `keys`/`values` (`0..=max_size`).
    stored: i32,
    max_size: i32,
    idx: i32,
}

impl SlidingKvCache {
    pub fn new(max_size: usize) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            stored: 0,
            max_size: max_size as i32,
            idx: 0,
        }
    }

    pub fn offset(&self) -> i32 {
        self.offset
    }

    pub fn stored_len(&self) -> i32 {
        self.stored
    }

    pub fn advance_offset(&mut self, delta: i32) {
        self.offset += delta;
    }

    /// Drops stored KV tensors while keeping the logical RoPE `offset` (used when skipping
    /// more than `max_size` context tokens so stale pre-gap entries are never concatenated).
    pub fn reset_storage(&mut self) {
        self.keys = None;
        self.values = None;
        self.stored = 0;
        self.idx = 0;
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_none() || self.stored == 0
    }

    fn temporal_order(&self, v: &Array) -> Result<Array> {
        let cap = v.shape()[2];
        if self.idx == cap {
            Ok(v.clone())
        } else if self.idx < self.stored {
            let tail = v.index((.., .., self.idx.., ..));
            let head = v.index((.., .., ..self.idx, ..));
            ops::concatenate(&[&tail, &head], 2)
        } else {
            Ok(v.index((.., .., ..self.idx, ..)))
        }
    }

    fn trim_and_append(trim_size: i32, v: &Array, append: Option<&Array>) -> Result<Array> {
        let base = if trim_size > 0 {
            v.index((.., .., trim_size.., ..))
        } else {
            v.clone()
        };
        if let Some(app) = append {
            ops::concatenate(&[&base, app], 2)
        } else {
            Ok(base)
        }
    }

    fn update_concat(&mut self, keys: Array, values: Array) -> Result<(Array, Array)> {
        let s = keys.shape()[2];
        if self.keys.is_none() {
            self.keys = Some(keys);
            self.values = Some(values);
        } else {
            let k_ord = self.temporal_order(self.keys.as_ref().unwrap())?;
            let v_ord = self.temporal_order(self.values.as_ref().unwrap())?;
            let cur_len = k_ord.shape()[2];
            let trim_size = cur_len - self.max_size + 1;
            self.keys = Some(Self::trim_and_append(trim_size, &k_ord, Some(&keys))?);
            self.values = Some(Self::trim_and_append(trim_size, &v_ord, Some(&values))?);
        }
        self.offset += s;
        let len = self.keys.as_ref().unwrap().shape()[2];
        self.idx = len;
        self.stored = len;
        Ok((
            self.keys.as_ref().unwrap().clone(),
            self.values.as_ref().unwrap().clone(),
        ))
    }

    fn update_in_place(&mut self, keys: Array, values: Array) -> Result<(Array, Array)> {
        let b = keys.shape()[0];
        let n_kv_heads = keys.shape()[1];
        let s = keys.shape()[2];
        let k_head_dim = keys.shape()[3];
        let v_head_dim = values.shape()[3];
        let prev = self.stored;

        let need_grow = match &self.keys {
            None => true,
            Some(k) => prev >= k.shape()[2] && k.shape()[2] < self.max_size,
        };

        if need_grow {
            let new_size = KV_STEP.min(self.max_size - prev).max(s);
            let new_k = ops::zeros_dtype(&[b, n_kv_heads, new_size, k_head_dim], keys.dtype())?;
            let new_v = ops::zeros_dtype(&[b, n_kv_heads, new_size, v_head_dim], values.dtype())?;
            if let (Some(old_k), Some(old_v)) = (self.keys.take(), self.values.take()) {
                let (old_k, old_v) = if prev < old_k.shape()[2] {
                    (
                        old_k.index((.., .., ..prev, ..)),
                        old_v.index((.., .., ..prev, ..)),
                    )
                } else {
                    (old_k, old_v)
                };
                self.keys = Some(ops::concatenate(&[&old_k, &new_k], 2)?);
                self.values = Some(ops::concatenate(&[&old_v, &new_v], 2)?);
            } else {
                self.keys = Some(new_k);
                self.values = Some(new_v);
            }
            self.idx = prev;
        }

        let cur_cap = self.keys.as_ref().unwrap().shape()[2];
        let trim_size = cur_cap - self.max_size;
        if trim_size > 0 {
            let old_k = self.keys.take().unwrap();
            let old_v = self.values.take().unwrap();
            self.keys = Some(Self::trim_and_append(trim_size, &old_k, None)?);
            self.values = Some(Self::trim_and_append(trim_size, &old_v, None)?);
            self.idx = self.max_size;
            self.stored = self.max_size;
        }

        if self.idx == self.max_size {
            self.idx = 0;
        }

        let start = self.idx;
        let end = self.idx + s;
        self.keys
            .as_mut()
            .unwrap()
            .index_mut((.., .., start..end, ..), &keys);
        self.values
            .as_mut()
            .unwrap()
            .index_mut((.., .., start..end, ..), &values);
        self.offset += s;
        self.stored = (self.stored + s).min(self.max_size);
        self.idx += s;

        self.keys_and_values()
    }

    pub fn update_and_fetch(&mut self, keys: Array, values: Array) -> Result<(Array, Array)> {
        if keys.shape()[2] == 1 {
            self.update_in_place(keys, values)
        } else {
            self.update_concat(keys, values)
        }
    }

    pub fn keys_and_values(&self) -> Result<(Array, Array)> {
        let k = self.keys.as_ref().expect("cache not initialized");
        let v = self.values.as_ref().expect("cache not initialized");
        if self.stored < k.shape()[2] {
            Ok((
                k.index((.., .., ..self.stored, ..)),
                v.index((.., .., ..self.stored, ..)),
            ))
        } else {
            Ok((k.clone(), v.clone()))
        }
    }

    pub fn make_mask(&self, n: i32, window_size: i32) -> Result<AttentionMask> {
        if n > 1 {
            let eff_offset = (self.max_size - 1).min(self.stored);
            if eff_offset + n > window_size {
                Ok(AttentionMask::Array(create_causal_mask(
                    n,
                    eff_offset,
                    Some(window_size),
                )?))
            } else {
                Ok(AttentionMask::Causal)
            }
        } else {
            Ok(AttentionMask::None)
        }
    }

    pub fn can_trim_to(&self, target_len: i32) -> bool {
        if target_len == self.offset {
            return true;
        }
        let delta = self.offset - target_len;
        target_len >= 0
            && delta > 0
            && delta <= self.stored
            && self.stored <= self.max_size
            && self.idx == self.stored
    }

    pub fn trim_to(&mut self, target_len: i32) -> bool {
        if target_len == self.offset {
            return true;
        }
        if !self.can_trim_to(target_len) {
            return false;
        }
        let delta = self.offset - target_len;
        self.offset = target_len;
        self.stored -= delta;
        self.idx = self.stored;
        true
    }

    /// Return `(K, V)` rearranged in strict temporal order `[1, H, min(stored, max_size), D]`.
    pub fn keys_and_values_temporal(&self) -> Result<Option<(Array, Array)>> {
        let (Some(k), Some(v)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        if self.stored == 0 {
            return Ok(None);
        }
        let k_t = self.temporal_order(k)?;
        let v_t = self.temporal_order(v)?;
        let keep = self.stored.min(self.max_size);
        if k_t.shape()[2] > keep {
            let start = k_t.shape()[2] - keep;
            Ok(Some((
                k_t.index((.., .., start.., ..)),
                v_t.index((.., .., start.., ..)),
            )))
        } else {
            Ok(Some((k_t, v_t)))
        }
    }

    /// Construct a `SlidingKvCache` from temporally-ordered trailing `(K, V)` tensors and total logical `offset`.
    pub fn from_temporal_kv(keys: Array, values: Array, offset: i32, max_size: usize) -> Self {
        let len = keys.shape()[2];
        Self {
            keys: Some(keys),
            values: Some(values),
            offset,
            stored: len,
            max_size: max_size as i32,
            idx: len,
        }
    }

    pub fn nbytes(&self) -> usize {
        match (&self.keys, &self.values) {
            (Some(k), Some(v)) => k.nbytes() + v.nbytes(),
            _ => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub enum LayerCache {
    Full(FullKvCache),
    Sliding(SlidingKvCache),
}

impl LayerCache {
    pub fn offset(&self) -> i32 {
        match self {
            LayerCache::Full(c) => c.offset(),
            LayerCache::Sliding(c) => c.offset(),
        }
    }

    pub fn update_and_fetch(&mut self, keys: Array, values: Array) -> Result<(Array, Array)> {
        match self {
            LayerCache::Full(c) => c.update_and_fetch(keys, values),
            LayerCache::Sliding(c) => c.update_and_fetch(keys, values),
        }
    }

    pub fn nbytes(&self) -> usize {
        match self {
            LayerCache::Full(c) => c.nbytes(),
            LayerCache::Sliding(c) => c.nbytes(),
        }
    }
}

/// Complete per-sequence cache across all 52 Muse Glimmer layers.
#[derive(Debug, Clone)]
pub struct ModelCache {
    pub layers: Vec<LayerCache>,
    pub sliding_window: i32,
}

/// Lightweight rollback snapshot for 1-step `async_eval` lookahead that avoids cloning
/// `FullKvCache` layers (up to 32K tokens) and non-wrapped `SlidingKvCache` layers so MLX
/// can donate KV buffers in place instead of Copy-on-Write copying all 52 layers per token.
#[derive(Debug, Clone)]
pub struct LookaheadSnapshot {
    prev_offset: i32,
    full_sliding_layers: Vec<(usize, SlidingKvCache)>,
}

impl ModelCache {
    pub fn for_config(cfg: &MuseGlimmerConfig) -> Self {
        let layers = cfg
            .layer_types
            .iter()
            .map(|&lt| match lt {
                LayerType::FullAttention => LayerCache::Full(FullKvCache::new()),
                LayerType::SlidingAttention => {
                    LayerCache::Sliding(SlidingKvCache::new(cfg.sliding_window))
                }
            })
            .collect();
        Self {
            layers,
            sliding_window: cfg.sliding_window as i32,
        }
    }

    pub fn offset(&self) -> i32 {
        self.layers.first().map(|c| c.offset()).unwrap_or(0)
    }

    /// Capture the minimal state needed to roll back a single 1-token decode step.
    /// `FullKvCache` and non-full `SlidingKvCache` layers roll back via O(1) `trim_to`
    /// without holding any extra MLX `Array` handles (preventing COW copies on `index_mut`).
    pub fn capture_lookahead_snapshot(&self) -> LookaheadSnapshot {
        let prev_offset = self.offset();
        let mut full_sliding_layers = Vec::new();
        for (idx, layer) in self.layers.iter().enumerate() {
            if let LayerCache::Sliding(s) = layer
                && s.stored >= s.max_size
            {
                full_sliding_layers.push((idx, s.clone()));
            }
        }
        LookaheadSnapshot {
            prev_offset,
            full_sliding_layers,
        }
    }

    /// Restore cache state captured by [`Self::capture_lookahead_snapshot`].
    pub fn restore_lookahead_snapshot(&mut self, snap: LookaheadSnapshot) {
        let mut snap_iter = snap.full_sliding_layers.into_iter().peekable();
        for (idx, layer) in self.layers.iter_mut().enumerate() {
            if snap_iter.peek().is_some_and(|(si, _)| *si == idx) {
                let (_, saved) = snap_iter.next().unwrap();
                *layer = LayerCache::Sliding(saved);
                continue;
            }
            match layer {
                LayerCache::Full(f) => {
                    let ok = f.trim_to(snap.prev_offset);
                    debug_assert!(ok, "FullKvCache::trim_to({}) failed", snap.prev_offset);
                }
                LayerCache::Sliding(s) => {
                    let ok = s.trim_to(snap.prev_offset);
                    debug_assert!(ok, "SlidingKvCache::trim_to({}) failed", snap.prev_offset);
                }
            }
        }
    }

    /// Roll back a multi-token (`verify_len >= 2`) speculative verification cache in place
    /// to retain `keep_new` accepted tokens (`1 <= keep_new <= verify_len`) WITHOUT cloning
    /// `prev_cache` before the forward pass and WITHOUT a second `update_concat` copy.
    ///
    /// Exact across BOTH `FullKvCache` and `SlidingKvCache` (even past `sliding_window`):
    /// because `update_concat` trims `cur_len - max_size + 1` tokens, the trailing `max_size - 1`
    /// pre-verify tokens plus all `verify_len` newly computed tokens are already contiguous in
    /// temporal order inside `s.keys`, so any `keep_new >= 1` window of length `<= max_size`
    /// is an O(1) view slice `(end - keep)..end`.
    pub fn rollback_speculative_in_place(
        &mut self,
        prev_offset: i32,
        verify_len: i32,
        keep_new: i32,
    ) -> Result<()> {
        debug_assert!(verify_len >= 1 && keep_new >= 1 && keep_new <= verify_len);
        if keep_new == verify_len {
            return Ok(());
        }
        let target_offset = prev_offset + keep_new;
        for layer in &mut self.layers {
            match layer {
                LayerCache::Full(f) => {
                    let ok = f.trim_to(target_offset);
                    debug_assert!(ok, "FullKvCache::trim_to({target_offset}) failed");
                }
                LayerCache::Sliding(s) => {
                    if s.can_trim_to(target_offset) {
                        let ok = s.trim_to(target_offset);
                        debug_assert!(ok, "SlidingKvCache::trim_to({target_offset}) failed");
                    } else {
                        // `verify_len >= 2` ran `update_concat`, so `s.keys` & `s.values` are
                        // already temporally ordered with `verify_len` new entries at the tail.
                        let k = s.keys.as_ref().expect("sliding cache initialized");
                        let v = s.values.as_ref().expect("sliding cache initialized");
                        let cur_len = k.shape()[2];
                        let end = (cur_len - verify_len) + keep_new;
                        let keep = end.min(s.max_size);
                        let start = end - keep;
                        debug_assert!(start >= 0 && end <= cur_len);
                        let k_trimmed = k.index((.., .., start..end, ..));
                        let v_trimmed = v.index((.., .., start..end, ..));
                        s.keys = Some(k_trimmed);
                        s.values = Some(v_trimmed);
                        s.offset = target_offset;
                        s.stored = keep;
                        s.idx = keep;
                    }
                }
            }
        }
        Ok(())
    }

    /// Roll back a speculative verification cache after feeding `verify_len = draft.len() + 1`
    /// tokens onto `prev_cache` when only `keep_new = accepted + 1` tokens should be retained.
    /// Exact across BOTH `FullKvCache` and rotated `SlidingKvCache` (even past `sliding_window`).
    pub fn rollback_speculative(
        &mut self,
        prev_cache: ModelCache,
        verify_len: i32,
        keep_new: i32,
    ) -> Result<()> {
        let prev_offset = prev_cache.offset();
        drop(prev_cache);
        self.rollback_speculative_in_place(prev_offset, verify_len, keep_new)
    }

    pub fn nbytes(&self) -> usize {
        self.layers.iter().map(|c| c.nbytes()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::Dtype;

    #[test]
    fn sliding_cache_advance_offset_handles_single_token_updates_below_and_above_max_size() {
        for initial_offset in [500i32, 2500i32] {
            let mut cache = SlidingKvCache::new(2047);
            cache.advance_offset(initial_offset);
            assert!(cache.is_empty());

            let k1 = ops::ones_dtype(&[1, 2, 1, 8], Dtype::Float32).unwrap();
            let v1 = ops::ones_dtype(&[1, 2, 1, 8], Dtype::Float32).unwrap();
            let (fk, fv) = cache.update_and_fetch(k1, v1).unwrap();
            fk.eval().unwrap();
            fv.eval().unwrap();
            assert_eq!(fk.shape(), &[1, 2, 1, 8]);
            assert_eq!(cache.offset(), initial_offset + 1);
            assert_eq!(cache.stored_len(), 1);

            let k2 = ops::ones_dtype(&[1, 2, 3, 8], Dtype::Float32).unwrap();
            let v2 = ops::ones_dtype(&[1, 2, 3, 8], Dtype::Float32).unwrap();
            let (fk2, _) = cache.update_and_fetch(k2, v2).unwrap();
            fk2.eval().unwrap();
            assert_eq!(fk2.shape(), &[1, 2, 4, 8]);
            assert_eq!(cache.offset(), initial_offset + 4);
            assert_eq!(cache.stored_len(), 4);
        }
    }

    #[test]
    fn full_kv_cache_trim_and_regrow_at_step_boundary_drops_dead_slots() {
        let mut cache = FullKvCache::new();
        let k = ops::ones_dtype(&[1, 2, 300, 4], Dtype::Float32).unwrap();
        let v = ops::ones_dtype(&[1, 2, 300, 4], Dtype::Float32).unwrap();
        let _ = cache.update_and_fetch(k, v).unwrap();
        assert!(cache.trim_to(256));

        let k2 = ops::ones_dtype(&[1, 2, 300, 4], Dtype::Float32).unwrap();
        let v2 = ops::ones_dtype(&[1, 2, 300, 4], Dtype::Float32).unwrap();
        let (fk, _) = cache.update_and_fetch(k2, v2).unwrap();
        fk.eval().unwrap();
        assert_eq!(fk.shape(), &[1, 2, 556, 4]);
    }

    #[test]
    fn model_cache_lookahead_snapshot_rolls_back_below_crossing_and_past_sliding_window() {
        let mut cache = ModelCache {
            layers: vec![
                LayerCache::Sliding(SlidingKvCache::new(3)),
                LayerCache::Full(FullKvCache::new()),
            ],
            sliding_window: 4,
        };
        let step_kv = |val: f32| {
            (
                Array::from_slice(&[val, val], &[1, 1, 1, 2]),
                Array::from_slice(&[val, val], &[1, 1, 1, 2]),
            )
        };
        let push_one = |c: &mut ModelCache, val: f32| {
            for layer in &mut c.layers {
                let (k, v) = step_kv(val);
                let (fk, fv) = layer.update_and_fetch(k, v).unwrap();
                fk.eval().unwrap();
                fv.eval().unwrap();
            }
        };

        // Test rollback at offsets 1 (below max_size), 2 (crossing max_size-1 -> max_size),
        // and 4 (past wraparound).
        for step in 1..=5 {
            push_one(&mut cache, step as f32);
            let before_offset = cache.offset();
            let snap = cache.capture_lookahead_snapshot();
            // Speculatively advance by 1 lookahead token, then roll back.
            push_one(&mut cache, 999.0);
            assert_eq!(cache.offset(), before_offset + 1);
            cache.restore_lookahead_snapshot(snap);
            assert_eq!(cache.offset(), before_offset);
            // Verify temporal KV of both layers contains no `999.0` after rollback.
            for layer in &cache.layers {
                let k = match layer {
                    LayerCache::Full(f) => f.keys_and_values().unwrap().0,
                    LayerCache::Sliding(s) => s.keys_and_values_temporal().unwrap().unwrap().0,
                };
                let flat = k.contiguous().unwrap().reshape(&[-1]).unwrap();
                flat.eval().unwrap();
                assert!(
                    flat.as_slice::<f32>().iter().all(|&v| v != 999.0),
                    "rolled-back KV leaked lookahead value at step {step}"
                );
            }
        }
    }
}

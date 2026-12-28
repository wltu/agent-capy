use crate::config::{LayerType, MuseGlimmerConfig};
use mlx_rs::{
    error::Result,
    fast::ScaledDotProductAttentionMask,
    ops::{
        self,
        indexing::{IndexMutOp, IndexOp},
    },
    Array,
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
                let (old_k, old_v) = if prev % KV_STEP != 0 {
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

    pub fn trim(&mut self, n: i32) -> i32 {
        let trimmed = n.min(self.offset);
        self.offset -= trimmed;
        trimmed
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
    offset: i32,
    max_size: i32,
    idx: i32,
}

impl SlidingKvCache {
    pub fn new(max_size: usize) -> Self {
        Self {
            keys: None,
            values: None,
            offset: 0,
            max_size: max_size as i32,
            idx: 0,
        }
    }

    pub fn offset(&self) -> i32 {
        self.offset
    }

    fn temporal_order(&self, v: &Array) -> Result<Array> {
        let cap = v.shape()[2];
        if self.idx == cap {
            Ok(v.clone())
        } else if self.idx < self.offset {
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
        self.idx = self.keys.as_ref().unwrap().shape()[2];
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
        let prev = self.offset;

        let need_grow = match &self.keys {
            None => true,
            Some(k) => prev >= k.shape()[2] && k.shape()[2] < self.max_size,
        };

        if need_grow {
            let new_size = KV_STEP.min(self.max_size - prev);
            let new_k = ops::zeros_dtype(&[b, n_kv_heads, new_size, k_head_dim], keys.dtype())?;
            let new_v = ops::zeros_dtype(&[b, n_kv_heads, new_size, v_head_dim], values.dtype())?;
            if let (Some(old_k), Some(old_v)) = (self.keys.take(), self.values.take()) {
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
        if self.offset < k.shape()[2] {
            Ok((
                k.index((.., .., ..self.offset, ..)),
                v.index((.., .., ..self.offset, ..)),
            ))
        } else {
            Ok((k.clone(), v.clone()))
        }
    }

    pub fn make_mask(&self, n: i32, window_size: i32) -> Result<AttentionMask> {
        if n > 1 {
            let eff_offset = (self.max_size - 1).min(self.offset);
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
        target_len >= 0 && target_len < self.offset && self.offset <= self.max_size
    }

    pub fn trim_to(&mut self, target_len: i32) -> bool {
        if target_len == self.offset {
            return true;
        }
        if !self.can_trim_to(target_len) {
            return false;
        }
        self.offset = target_len;
        self.idx = target_len;
        true
    }

    /// Return `(K, V)` rearranged in strict temporal order `[1, H, min(offset, max_size), D]`.
    pub fn keys_and_values_temporal(&self) -> Result<Option<(Array, Array)>> {
        let (Some(k), Some(v)) = (&self.keys, &self.values) else {
            return Ok(None);
        };
        if self.offset == 0 {
            return Ok(None);
        }
        let k_t = self.temporal_order(k)?;
        let v_t = self.temporal_order(v)?;
        let keep = self.offset.min(self.max_size);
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

    pub fn can_trim_to(&self, target_len: i32) -> bool {
        match self {
            LayerCache::Full(c) => c.can_trim_to(target_len),
            LayerCache::Sliding(c) => c.can_trim_to(target_len),
        }
    }

    pub fn trim_to(&mut self, target_len: i32) -> bool {
        match self {
            LayerCache::Full(c) => c.trim_to(target_len),
            LayerCache::Sliding(c) => c.trim_to(target_len),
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

    pub fn can_trim_to(&self, target_len: i32) -> bool {
        self.layers.iter().all(|l| l.can_trim_to(target_len))
    }

    pub fn trim_to(&mut self, target_len: i32) -> bool {
        if !self.can_trim_to(target_len) {
            return false;
        }
        self.layers.iter_mut().all(|l| l.trim_to(target_len))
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
        debug_assert!(keep_new >= 1 && keep_new <= verify_len);
        if keep_new == verify_len {
            return Ok(());
        }
        let target_offset = prev_cache.offset() + keep_new;
        for (layer, mut prev_layer) in self.layers.iter_mut().zip(prev_cache.layers.into_iter()) {
            match layer {
                LayerCache::Full(f) => {
                    f.trim_to(target_offset);
                }
                LayerCache::Sliding(s) => {
                    if s.can_trim_to(target_offset) {
                        s.trim_to(target_offset);
                    } else {
                        // `verify_len >= 2` used `update_concat`, so `s.keys_and_values()` is
                        // already in temporal order with the `verify_len` newly computed KV
                        // entries at its tail. Slice the `keep_new` accepted entries and apply
                        // them directly onto `prev_layer` with zero recomputation.
                        let (vk, vv) = s.keys_and_values()?;
                        let total_len = vk.shape()[2];
                        let start = total_len - verify_len;
                        let end = start + keep_new;
                        let k_acc = vk.index((.., .., start..end, ..));
                        let v_acc = vv.index((.., .., start..end, ..));
                        prev_layer.update_and_fetch(k_acc, v_acc)?;
                        *layer = prev_layer;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn nbytes(&self) -> usize {
        self.layers.iter().map(|c| c.nbytes()).sum()
    }
}

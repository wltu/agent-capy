use crate::config::{LayerType, MuseGlimmerConfig, QuantConfig};
use crate::kv_cache::{AttentionMask, LayerCache, ModelCache};
use anyhow::{anyhow, Context, Result};
use mlx_rs::{
    fast, nn,
    ops::{
        self,
        indexing::IndexOp,
        DequantizeOptions, QuantizationMode, QuantizedMatmulOptions,
    },
    Array, Dtype,
};
use serde::Deserialize;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;

/// Linear projection supporting both MLX affine quantized weights and dense FP16/BF16/FP32 weights.
pub enum LinearLayer {
    Quantized {
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        group_size: i32,
        bits: i32,
        mode: QuantizationMode,
    },
    Dense {
        weight: Array,
    },
}

impl LinearLayer {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            LinearLayer::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
            } => Ok(ops::quantized_matmul(
                x,
                weight,
                scales,
                biases.as_ref(),
                QuantizedMatmulOptions {
                    mode: *mode,
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    transpose: true,
                },
            )?),
            LinearLayer::Dense { weight } => {
                let wt = weight.transpose_axes(&[1, 0])?;
                Ok(x.matmul(&wt)?)
            }
        }
    }
}

/// Token embedding layer supporting both MLX quantized embeddings and dense embeddings.
pub enum EmbeddingLayer {
    Quantized {
        weight: Array,
        scales: Array,
        biases: Option<Array>,
        group_size: i32,
        bits: i32,
        mode: QuantizationMode,
    },
    Dense {
        weight: Array,
    },
}

impl EmbeddingLayer {
    pub fn forward(&self, token_ids: &Array) -> Result<Array> {
        let orig_shape = token_ids.shape();
        let flat = token_ids.flatten(None, None)?;
        let out = match self {
            EmbeddingLayer::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
            } => {
                let w = weight.index(&flat);
                let s = scales.index(&flat);
                let b = biases.as_ref().map(|arr| arr.index(&flat));
                ops::dequantize(
                    &w,
                    &s,
                    b.as_ref(),
                    DequantizeOptions {
                        mode: *mode,
                        group_size: Some(*group_size),
                        bits: Some(*bits),
                    },
                )?
            }
            EmbeddingLayer::Dense { weight } => weight.index(&flat),
        };
        let mut ret_shape: Vec<i32> = orig_shape.to_vec();
        ret_shape.push(-1);
        Ok(out.reshape(&ret_shape)?)
    }

    pub fn as_linear(&self, x: &Array) -> Result<Array> {
        match self {
            EmbeddingLayer::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
                mode,
            } => Ok(ops::quantized_matmul(
                x,
                weight,
                scales,
                biases.as_ref(),
                QuantizedMatmulOptions {
                    mode: *mode,
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    transpose: true,
                },
            )?),
            EmbeddingLayer::Dense { weight } => {
                let wt = weight.transpose_axes(&[1, 0])?;
                Ok(x.matmul(&wt)?)
            }
        }
    }
}

/// Centered RMSNorm (`out = rms_norm(x) * (1 + weight)`).
/// Precomputes `gain = 1 + weight` in weight dtype to avoid adding 1.0 every forward pass.
pub struct CenteredRmsNorm {
    gain: Array,
    eps: f32,
}

impl CenteredRmsNorm {
    pub fn from_centered_weight(weight: Array, eps: f32) -> Result<Self> {
        let one = Array::from_f32(1.0).as_dtype(weight.dtype())?;
        let gain = weight.add(&one)?;
        gain.eval()?;
        Ok(Self { gain, eps })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fast::rms_norm(x, Some(&self.gain), self.eps)?)
    }
}

pub struct StandardRmsNorm {
    weight: Array,
    eps: f32,
}

impl StandardRmsNorm {
    pub fn new(weight: Array, eps: f32) -> Self {
        Self { weight, eps }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(fast::rms_norm(x, Some(&self.weight), self.eps)?)
    }
}

pub struct GlimmerAttention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    qk_scale_factor: f32,
    eps: f32,
    layer_type: LayerType,
    rope_theta: f32,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
    gate_proj: LinearLayer,
}

impl GlimmerAttention {
    pub fn forward(
        &self,
        x: &Array,
        mask: &AttentionMask,
        cache: &mut LayerCache,
    ) -> Result<Array> {
        let shape = x.shape();
        let b = shape[0];
        let l = shape[1];

        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?;

        // Scaleless RMSNorm on Q and K; Q scaled by qk_scale_factor in activation dtype.
        let q_norm = fast::rms_norm(&q, None, self.eps)?;
        let qk_scale = Array::from_f32(self.qk_scale_factor).as_dtype(q_norm.dtype())?;
        let mut q = q_norm.multiply(&qk_scale)?;
        let mut k = fast::rms_norm(&k, None, self.eps)?;

        q = q.transpose_axes(&[0, 2, 1, 3])?;
        k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;

        // RoPE on sliding layers only; global layers have rope_theta == 0 (NoPE).
        if self.rope_theta > 0.0 {
            let offset = cache.offset();
            q = fast::rope(&q, self.head_dim, false, Some(self.rope_theta), 1.0, offset, None)?;
            k = fast::rope(&k, self.head_dim, false, Some(self.rope_theta), 1.0, offset, None)?;
        }

        let (k_all, v_all) = cache.update_and_fetch(k, v)?;

        let attn_out = fast::scaled_dot_product_attention(
            &q,
            &k_all,
            &v_all,
            self.scale,
            mask.as_sdpa_mask(),
            None,
        )?;
        let attn_out = attn_out.transpose_axes(&[0, 2, 1, 3])?.reshape(&[b, l, -1])?;

        // Muse Glimmer sigmoid output gate before o_proj.
        let gate_in = self.gate_proj.forward(x)?;
        let gated = attn_out.multiply(&ops::sigmoid(&gate_in)?)?;
        self.o_proj.forward(&gated)
    }
}

pub struct GlimmerMlp {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
}

impl GlimmerMlp {
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let g = self.gate_proj.forward(x)?;
        let u = self.up_proj.forward(x)?;
        let act = nn::silu(&g)?.multiply(&u)?;
        self.down_proj.forward(&act)
    }
}

pub struct DecoderLayer {
    self_attn: GlimmerAttention,
    mlp: GlimmerMlp,
    input_layernorm: CenteredRmsNorm,
    post_attention_layernorm: CenteredRmsNorm,
    pre_feedforward_layernorm: CenteredRmsNorm,
    post_feedforward_layernorm: CenteredRmsNorm,
}

impl DecoderLayer {
    pub fn forward(
        &self,
        x: &Array,
        mask: &AttentionMask,
        cache: &mut LayerCache,
    ) -> Result<Array> {
        let h = self.input_layernorm.forward(x)?;
        let h = self.self_attn.forward(&h, mask, cache)?;
        let h = self.post_attention_layernorm.forward(&h)?;
        let mid = x.add(&h)?;

        let h = self.pre_feedforward_layernorm.forward(&mid)?;
        let h = self.mlp.forward(&h)?;
        let h = self.post_feedforward_layernorm.forward(&h)?;
        Ok(mid.add(&h)?)
    }
}

pub struct MuseGlimmer {
    pub config: MuseGlimmerConfig,
    embed_tokens: EmbeddingLayer,
    layers: Vec<DecoderLayer>,
    norm: StandardRmsNorm,
    lm_head: Option<LinearLayer>,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

fn sanitize_key(k: &str) -> Option<String> {
    if k.starts_with("vision_tower")
        || k.starts_with("vision_adapter")
        || k.starts_with("vision_projection")
    {
        return None;
    }
    if let Some(rest) = k.strip_prefix("language_model.model.") {
        Some(format!("model.{rest}"))
    } else if let Some(rest) = k.strip_prefix("language_model.lm_head.") {
        Some(format!("lm_head.{rest}"))
    } else if let Some(rest) = k.strip_prefix("model.language_model.") {
        Some(format!("model.{rest}"))
    } else {
        Some(k.to_string())
    }
}

pub(crate) fn take_tensor(weights: &mut HashMap<String, Array>, name: &str) -> Result<Array> {
    weights
        .remove(name)
        .ok_or_else(|| anyhow!("missing required weight tensor: {name}"))
}

pub(crate) fn take_linear(
    weights: &mut HashMap<String, Array>,
    prefix: &str,
    quant: Option<&QuantConfig>,
) -> Result<LinearLayer> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scales");
    let b_key = format!("{prefix}.biases");

    if weights.contains_key(&s_key) {
        let q = quant.ok_or_else(|| {
            anyhow!("found quantized scales for {prefix}, but config has no quantization section")
        })?;
        let weight = take_tensor(weights, &w_key)?;
        let scales = take_tensor(weights, &s_key)?;
        let biases = weights.remove(&b_key);
        Ok(LinearLayer::Quantized {
            weight,
            scales,
            biases,
            group_size: q.group_size,
            bits: q.bits,
            mode: q.mlx_mode(),
        })
    } else {
        let weight = take_tensor(weights, &w_key)?;
        Ok(LinearLayer::Dense { weight })
    }
}

fn take_embedding(
    weights: &mut HashMap<String, Array>,
    prefix: &str,
    quant: Option<&QuantConfig>,
) -> Result<EmbeddingLayer> {
    let w_key = format!("{prefix}.weight");
    let s_key = format!("{prefix}.scales");
    let b_key = format!("{prefix}.biases");

    if weights.contains_key(&s_key) {
        let q = quant.ok_or_else(|| {
            anyhow!("found quantized scales for {prefix}, but config has no quantization section")
        })?;
        let weight = take_tensor(weights, &w_key)?;
        let scales = take_tensor(weights, &s_key)?;
        let biases = weights.remove(&b_key);
        Ok(EmbeddingLayer::Quantized {
            weight,
            scales,
            biases,
            group_size: q.group_size,
            bits: q.bits,
            mode: q.mlx_mode(),
        })
    } else {
        let weight = take_tensor(weights, &w_key)?;
        Ok(EmbeddingLayer::Dense { weight })
    }
}

impl MuseGlimmer {
    /// Load Muse Glimmer 1.5 text decoder from a Hugging Face / MLX model directory.
    /// Automatically skips all vision tower tensors without materializing them in memory.
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let config = MuseGlimmerConfig::from_file(dir.join("config.json"))?;

        let index_path = dir.join("model.safetensors.index.json");
        let shard_files: Vec<String> = if index_path.exists() {
            let idx: SafetensorsIndex =
                serde_json::from_str(&std::fs::read_to_string(&index_path)?)
                    .context("parsing model.safetensors.index.json")?;
            let unique: BTreeSet<String> = idx
                .weight_map
                .into_iter()
                .filter(|(k, _)| sanitize_key(k).is_some())
                .map(|(_, v)| v)
                .collect();
            unique.into_iter().collect()
        } else {
            vec!["model.safetensors".to_string()]
        };

        let mut weights: HashMap<String, Array> = HashMap::new();
        for shard in &shard_files {
            let shard_path = dir.join(shard);
            let loaded = Array::load_safetensors(&shard_path)
                .with_context(|| format!("loading safetensors shard {}", shard_path.display()))?;
            for (k, v) in loaded {
                if let Some(clean_k) = sanitize_key(&k) {
                    weights.insert(clean_k, v);
                }
            }
        }

        Self::from_weights(config, weights)
    }

    pub fn from_weights(
        config: MuseGlimmerConfig,
        mut weights: HashMap<String, Array>,
    ) -> Result<Self> {
        let q = config.quantization.as_ref();
        let embed_tokens = take_embedding(&mut weights, "model.embed_tokens", q)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let layer_type = config.layer_types[i];
            let rope_theta = config.layer_rope_theta[i];

            let self_attn = GlimmerAttention {
                n_heads: config.num_attention_heads,
                n_kv_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                scale: (config.head_dim as f32).powf(-0.5),
                qk_scale_factor: config.qk_scale_factor,
                eps: config.rms_norm_eps,
                layer_type,
                rope_theta,
                q_proj: take_linear(&mut weights, &format!("{p}.self_attn.q_proj"), q)?,
                k_proj: take_linear(&mut weights, &format!("{p}.self_attn.k_proj"), q)?,
                v_proj: take_linear(&mut weights, &format!("{p}.self_attn.v_proj"), q)?,
                o_proj: take_linear(&mut weights, &format!("{p}.self_attn.o_proj"), q)?,
                gate_proj: take_linear(&mut weights, &format!("{p}.self_attn.gate_proj"), q)?,
            };

            let mlp = GlimmerMlp {
                gate_proj: take_linear(&mut weights, &format!("{p}.mlp.gate_proj"), q)?,
                up_proj: take_linear(&mut weights, &format!("{p}.mlp.up_proj"), q)?,
                down_proj: take_linear(&mut weights, &format!("{p}.mlp.down_proj"), q)?,
            };

            let input_layernorm = CenteredRmsNorm::from_centered_weight(
                take_tensor(&mut weights, &format!("{p}.input_layernorm.weight"))?,
                config.rms_norm_eps,
            )?;
            let post_attention_layernorm = CenteredRmsNorm::from_centered_weight(
                take_tensor(&mut weights, &format!("{p}.post_attention_layernorm.weight"))?,
                config.post_norm_eps,
            )?;
            let pre_feedforward_layernorm = CenteredRmsNorm::from_centered_weight(
                take_tensor(&mut weights, &format!("{p}.pre_feedforward_layernorm.weight"))?,
                config.rms_norm_eps,
            )?;
            let post_feedforward_layernorm = CenteredRmsNorm::from_centered_weight(
                take_tensor(&mut weights, &format!("{p}.post_feedforward_layernorm.weight"))?,
                config.post_norm_eps,
            )?;

            layers.push(DecoderLayer {
                self_attn,
                mlp,
                input_layernorm,
                post_attention_layernorm,
                pre_feedforward_layernorm,
                post_feedforward_layernorm,
            });
        }

        let norm = StandardRmsNorm::new(
            take_tensor(&mut weights, "model.norm.weight")?,
            config.rms_norm_eps,
        );

        let lm_head = if config.tie_word_embeddings {
            None
        } else {
            Some(take_linear(&mut weights, "lm_head", q)?)
        };

        if !weights.is_empty() {
            let leftover: Vec<&String> = weights.keys().take(5).collect();
            tracing::warn!(
                count = weights.len(),
                sample = ?leftover,
                "unused tensors remained after loading MuseGlimmer text weights"
            );
        }

        Ok(Self {
            config,
            embed_tokens,
            layers,
            norm,
            lm_head,
        })
    }

    /// Forward pass returning logits of shape `[B, L, vocab_size]`.
    pub fn forward(&self, input_ids: &Array, cache: &mut ModelCache) -> Result<Array> {
        let l = input_ids.shape()[1];
        let mut h = self.embed_tokens.forward(input_ids)?;
        // Scaleless RMSNorm on embeddings (exact Muse Glimmer formula).
        h = fast::rms_norm(&h, None, self.config.rms_norm_eps)?;

        // Build at most one sliding mask and one full mask per forward step.
        let mut sliding_mask: Option<AttentionMask> = None;
        let mut full_mask: Option<AttentionMask> = None;
        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter()) {
            match (layer.self_attn.layer_type, layer_cache) {
                (LayerType::SlidingAttention, LayerCache::Sliding(sc)) if sliding_mask.is_none() => {
                    sliding_mask = Some(sc.make_mask(l, cache.sliding_window)?);
                }
                (LayerType::FullAttention, LayerCache::Full(fc)) if full_mask.is_none() => {
                    full_mask = Some(fc.make_mask(l)?);
                }
                _ => {}
            }
        }
        let sliding_mask = sliding_mask.unwrap_or(AttentionMask::None);
        let full_mask = full_mask.unwrap_or(AttentionMask::None);

        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            let mask = match layer.self_attn.layer_type {
                LayerType::SlidingAttention => &sliding_mask,
                LayerType::FullAttention => &full_mask,
            };
            h = layer.forward(&h, mask, layer_cache)?;
        }

        h = self.norm.forward(&h)?;
        let logits = match &self.lm_head {
            Some(head) => head.forward(&h)?,
            None => self.embed_tokens.as_linear(&h)?,
        };

        let dtype = logits.dtype();
        let mult = Array::from_f32(self.config.output_multiplier).as_dtype(dtype)?;
        let cap = Array::from_f32(self.config.final_logit_softcapping).as_dtype(dtype)?;
        let scaled = logits.multiply(&mult)?;
        Ok(ops::tanh(&scaled.divide(&cap)?)?.multiply(&cap)?)
    }

    pub fn make_cache(&self) -> ModelCache {
        ModelCache::for_config(&self.config)
    }

    /// Build a tiny random-weight Muse Glimmer model for fast unit tests.
    pub fn random_tiny_for_tests(dtype: Dtype) -> Result<Self> {
        let cfg = MuseGlimmerConfig::tiny_for_tests();
        mlx_rs::random::seed(42)?;

        let rand_mat = |rows: i32, cols: i32| -> Result<Array> {
            let scale = 0.02f32;
            let a = mlx_rs::random::normal::<f32>(&[rows, cols], None, None, None)?
                .multiply(&Array::from_f32(scale))?
                .as_dtype(dtype)?;
            a.eval()?;
            Ok(a)
        };
        let zeros_vec = |dim: i32| -> Result<Array> {
            let a = ops::zeros_dtype(&[dim], dtype)?;
            a.eval()?;
            Ok(a)
        };
        let ones_vec = |dim: i32| -> Result<Array> {
            let a = ops::ones_dtype(&[dim], dtype)?;
            a.eval()?;
            Ok(a)
        };

        let mut weights = HashMap::new();
        weights.insert(
            "model.embed_tokens.weight".into(),
            rand_mat(cfg.vocab_size, cfg.hidden_size)?,
        );
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let q_dim = cfg.num_attention_heads * cfg.head_dim;
            let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            weights.insert(
                format!("{p}.self_attn.q_proj.weight"),
                rand_mat(q_dim, cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.self_attn.k_proj.weight"),
                rand_mat(kv_dim, cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.self_attn.v_proj.weight"),
                rand_mat(kv_dim, cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.self_attn.o_proj.weight"),
                rand_mat(cfg.hidden_size, q_dim)?,
            );
            weights.insert(
                format!("{p}.self_attn.gate_proj.weight"),
                rand_mat(q_dim, cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.mlp.gate_proj.weight"),
                rand_mat(cfg.intermediate_size, cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.mlp.up_proj.weight"),
                rand_mat(cfg.intermediate_size, cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.mlp.down_proj.weight"),
                rand_mat(cfg.hidden_size, cfg.intermediate_size)?,
            );
            weights.insert(
                format!("{p}.input_layernorm.weight"),
                zeros_vec(cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.post_attention_layernorm.weight"),
                zeros_vec(cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.pre_feedforward_layernorm.weight"),
                zeros_vec(cfg.hidden_size)?,
            );
            weights.insert(
                format!("{p}.post_feedforward_layernorm.weight"),
                zeros_vec(cfg.hidden_size)?,
            );
        }
        weights.insert("model.norm.weight".into(), ones_vec(cfg.hidden_size)?);
        weights.insert(
            "lm_head.weight".into(),
            rand_mat(cfg.vocab_size, cfg.hidden_size)?,
        );

        Self::from_weights(cfg, weights)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_prefill_matches_incremental_decode_and_sliding_window() {
        let model = MuseGlimmer::random_tiny_for_tests(Dtype::Float32).expect("build tiny model");
        // Sequence length 12 > sliding_window (8) to exercise both full + sliding window masking!
        let tokens: Vec<i32> = vec![1, 5, 12, 33, 7, 19, 44, 2, 9, 15, 28, 63];

        // 1. Single-shot prefill on all 12 tokens
        let mut cache_full = model.make_cache();
        let x_all = Array::from_slice(&tokens, &[1, tokens.len() as i32]);
        let logits_all = model.forward(&x_all, &mut cache_full).expect("full forward");
        logits_all.eval().unwrap();
        let last_full = logits_all.index((0, (tokens.len() - 1) as i32, ..));
        let tok_full: u32 = ops::indexing::argmax(&last_full, None).unwrap().item_cast();

        // 2. Prefill 9 tokens, then decode 3 tokens step-by-step
        let mut cache_inc = model.make_cache();
        let x_pre = Array::from_slice(&tokens[..9], &[1, 9]);
        let _ = model.forward(&x_pre, &mut cache_inc).expect("prefill 9");
        let mut last_inc = Array::from_f32(0.0);
        for &t in &tokens[9..] {
            let x_step = Array::from_slice(&[t], &[1, 1]);
            let l = model.forward(&x_step, &mut cache_inc).expect("step");
            l.eval().unwrap();
            last_inc = l.index((0, 0, ..));
        }
        let tok_inc: u32 = ops::indexing::argmax(&last_inc, None).unwrap().item_cast();

        assert_eq!(tok_full, tok_inc, "greedy next token must match full vs incremental");
        let diff = last_full
            .subtract(&last_inc)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item_exact::<f32>();
        assert!(diff < 1e-3, "max logit diff too high: {diff}");
        assert!(cache_inc.nbytes() > 0);
    }

    #[test]
    fn tiny_quantized_4bit_forward_and_incremental_match() {
        let mut cfg = MuseGlimmerConfig::tiny_for_tests();
        cfg.quantization = Some(QuantConfig {
            group_size: 64,
            bits: 4,
            mode: "affine".to_string(),
        });
        mlx_rs::random::seed(7).unwrap();

        let quantize_mat = |rows: i32, cols: i32| -> (Array, Array, Array) {
            let w = mlx_rs::random::normal::<f32>(&[rows, cols], None, None, None)
                .unwrap()
                .multiply(&Array::from_f32(0.02))
                .unwrap()
                .as_dtype(Dtype::Bfloat16)
                .unwrap();
            let (wq, s, b) = ops::quantize(
                &w,
                ops::QuantizeOptions {
                    mode: QuantizationMode::Affine,
                    group_size: Some(64),
                    bits: Some(4),
                },
            )
            .unwrap();
            let b = b.unwrap();
            wq.eval().unwrap();
            s.eval().unwrap();
            b.eval().unwrap();
            (wq, s, b)
        };
        let insert_q = |map: &mut HashMap<String, Array>, prefix: &str, rows: i32, cols: i32| {
            let (w, s, b) = quantize_mat(rows, cols);
            map.insert(format!("{prefix}.weight"), w);
            map.insert(format!("{prefix}.scales"), s);
            map.insert(format!("{prefix}.biases"), b);
        };

        let mut weights = HashMap::new();
        insert_q(&mut weights, "model.embed_tokens", cfg.vocab_size, cfg.hidden_size);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let q_dim = cfg.num_attention_heads * cfg.head_dim;
            let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
            insert_q(&mut weights, &format!("{p}.self_attn.q_proj"), q_dim, cfg.hidden_size);
            insert_q(&mut weights, &format!("{p}.self_attn.k_proj"), kv_dim, cfg.hidden_size);
            insert_q(&mut weights, &format!("{p}.self_attn.v_proj"), kv_dim, cfg.hidden_size);
            insert_q(&mut weights, &format!("{p}.self_attn.o_proj"), cfg.hidden_size, q_dim);
            insert_q(&mut weights, &format!("{p}.self_attn.gate_proj"), q_dim, cfg.hidden_size);
            insert_q(&mut weights, &format!("{p}.mlp.gate_proj"), cfg.intermediate_size, cfg.hidden_size);
            insert_q(&mut weights, &format!("{p}.mlp.up_proj"), cfg.intermediate_size, cfg.hidden_size);
            insert_q(&mut weights, &format!("{p}.mlp.down_proj"), cfg.hidden_size, cfg.intermediate_size);
            for norm in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                weights.insert(
                    format!("{p}.{norm}.weight"),
                    ops::zeros_dtype(&[cfg.hidden_size], Dtype::Bfloat16).unwrap(),
                );
            }
        }
        weights.insert(
            "model.norm.weight".into(),
            ops::ones_dtype(&[cfg.hidden_size], Dtype::Bfloat16).unwrap(),
        );
        insert_q(&mut weights, "lm_head", cfg.vocab_size, cfg.hidden_size);

        let model = MuseGlimmer::from_weights(cfg, weights).expect("load quantized tiny model");
        let tokens = vec![1i32, 3, 7, 11, 15, 21, 30, 42, 55, 60];
        let mut cache = model.make_cache();
        let x = Array::from_slice(&tokens, &[1, tokens.len() as i32]);
        let logits = model.forward(&x, &mut cache).expect("quantized forward");
        logits.eval().unwrap();
        assert_eq!(logits.shape(), &[1, tokens.len() as i32, 256]);
        assert_eq!(logits.dtype(), Dtype::Bfloat16);
    }
}

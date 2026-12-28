//! Native MLX implementation of Meta's **DFlash-2** block-diffusion speculative drafter
//! (`Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit`, 5 layers, 1.87 GB).
//!
//! Matches `mlx_vlm/speculative/drafters/dflash2/dflash2.py` equation-for-equation:
//! - Target hidden-state tap at `target_layer_ids = [1, 13, 25, 37, 49]` -> `fc` -> `hidden_norm`
//! - 5 bidirectional sliding-window (`2048`) transformer layers with QK-norm, RoPE,
//!   `GroupedDynamicCausalConv` (`attention_conv` & `mlp_conv`), and SwiGLU MLP
//! - Target-shared `embed_tokens` and `lm_head` (zero duplicate 202K vocab weights!)
//! - Bilinear `CandidateSelector` (`top_k=16`, `rank=256`, predecessor/successor codebooks)
//! - 100% lossless when paired with `speculative::verify_draft_logits` + `ModelCache::rollback_speculative`!

use crate::config::QuantConfig;
use crate::kv_cache::SlidingKvCache;
use crate::model::{
    LinearLayer, MuseGlimmer, StandardRmsNorm, fused_swiglu, take_linear, take_tensor,
};
use crate::speculative::{DraftProposal, StochasticDraft};
use anyhow::{Context, Result};
use mlx_rs::{
    Array, Dtype, fast,
    ops::{self, indexing::IndexOp},
};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct DFlash2Config {
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub vocab_size: i32,
    pub sliding_window: usize,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub target_layer_ids: Vec<usize>,
    pub conv_kernel_size: usize,
    pub conv_group_size: i32,
    pub selector_rank: i32,
    pub selector_top_k: i32,
    pub quantization: Option<QuantConfig>,
}

#[derive(Debug, Deserialize)]
struct RawDFlash2Config {
    hidden_size: i32,
    intermediate_size: i32,
    num_hidden_layers: usize,
    num_attention_heads: i32,
    num_key_value_heads: i32,
    head_dim: i32,
    #[serde(default = "default_eps")]
    rms_norm_eps: f32,
    #[serde(default)]
    rope_parameters: Option<RawRopeParams>,
    #[serde(default)]
    rope_theta: Option<f32>,
    vocab_size: i32,
    #[serde(default = "default_window")]
    sliding_window: usize,
    dflash_config: RawDFlashInner,
    #[serde(default)]
    quantization: Option<QuantConfig>,
    #[serde(default)]
    quantization_config: Option<QuantConfig>,
}

#[derive(Debug, Deserialize)]
struct RawRopeParams {
    rope_theta: f32,
}

#[derive(Debug, Deserialize)]
struct RawDFlashInner {
    block_size: usize,
    mask_token_id: u32,
    target_layer_ids: Vec<usize>,
    conv_kernel_size: usize,
    conv_group_size: i32,
    selector_rank: i32,
    selector_top_k: i32,
}

fn default_eps() -> f32 {
    1e-5
}
fn default_window() -> usize {
    2048
}

impl DFlash2Config {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw: RawDFlash2Config = serde_json::from_str(
            &std::fs::read_to_string(path.as_ref())
                .with_context(|| format!("reading {}", path.as_ref().display()))?,
        )
        .context("parsing DFlash-2 config.json")?;
        let rope_theta = raw
            .rope_parameters
            .map(|r| r.rope_theta)
            .or(raw.rope_theta)
            .unwrap_or(500_000.0);
        let cfg = Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta,
            vocab_size: raw.vocab_size,
            sliding_window: raw.sliding_window,
            block_size: raw.dflash_config.block_size,
            mask_token_id: raw.dflash_config.mask_token_id,
            target_layer_ids: raw.dflash_config.target_layer_ids,
            conv_kernel_size: raw.dflash_config.conv_kernel_size,
            conv_group_size: raw.dflash_config.conv_group_size,
            selector_rank: raw.dflash_config.selector_rank,
            selector_top_k: raw.dflash_config.selector_top_k,
            quantization: raw.quantization.or(raw.quantization_config),
        };
        anyhow::ensure!(
            cfg.conv_group_size > 0
                && cfg.hidden_size > 0
                && cfg.hidden_size % cfg.conv_group_size == 0,
            "invalid DFlash-2 conv_group_size {} for hidden_size {}",
            cfg.conv_group_size,
            cfg.hidden_size
        );
        anyhow::ensure!(
            cfg.sliding_window >= 2,
            "invalid DFlash-2 sliding_window {}",
            cfg.sliding_window
        );
        anyhow::ensure!(
            cfg.block_size >= 2,
            "invalid DFlash-2 block_size {}",
            cfg.block_size
        );
        Ok(cfg)
    }

    pub fn context_window_limit(&self) -> usize {
        self.sliding_window.saturating_sub(1)
    }
}

/// Per-sequence DFlash-2 sliding KV cache across the 5 draft layers.
#[derive(Debug, Clone)]
pub struct DFlashCache {
    pub layers: Vec<SlidingKvCache>,
    pub window_limit: usize,
}

impl DFlashCache {
    pub fn for_config(cfg: &DFlash2Config) -> Self {
        let limit = cfg.context_window_limit().max(1);
        let layers = (0..cfg.num_hidden_layers)
            .map(|_| SlidingKvCache::new(limit))
            .collect();
        Self {
            layers,
            window_limit: limit,
        }
    }

    pub fn advance_all_offsets(&mut self, delta: i32) {
        if delta > 0 {
            for l in &mut self.layers {
                l.advance_offset(delta);
            }
        }
    }

    pub fn reset_all_storage(&mut self) {
        for l in &mut self.layers {
            l.reset_storage();
        }
    }
}

/// Exact `GroupedDynamicCausalConv` from `dflash2.py`.
struct GroupedDynamicCausalConv {
    base_kernel_0: Array, // [K, D]
    base_kernel_1: Array, // [K, D]
    kernel_projection: LinearLayer,
    kernel_size: i32,
    group_size: i32,
}

impl GroupedDynamicCausalConv {
    fn from_weights(
        weights: &mut HashMap<String, Array>,
        prefix: &str,
        kernel_size: usize,
        group_size: i32,
        quant: Option<&QuantConfig>,
    ) -> Result<Self> {
        let base = take_tensor(weights, &format!("{prefix}.base_kernel"))?;
        let base_kernel_0 = base.index((0, .., ..));
        let base_kernel_1 = base.index((1, .., ..));
        let kernel_projection =
            take_linear(weights, &format!("{prefix}.kernel_projection"), quant)?;
        Ok(Self {
            base_kernel_0,
            base_kernel_1,
            kernel_projection,
            kernel_size: kernel_size as i32,
            group_size,
        })
    }

    fn convolve(hidden: &Array, dynamic: &Array, base: &Array, group_size: i32) -> Result<Array> {
        let shape = hidden.shape();
        let (b, l, d) = (shape[0], shape[1], shape[2]);
        anyhow::ensure!(
            group_size > 0 && d % group_size == 0,
            "invalid conv group_size {group_size} for hidden_size {d}"
        );
        let groups = d / group_size;
        let k_len = base.shape()[0];
        let blocks = hidden.reshape(&[b, l, groups, group_size])?;
        let dyn_r = dynamic.reshape(&[b, l, k_len, groups, 1])?;

        let mut output: Option<Array> = None;
        for offset in 0..k_len {
            let values = if offset == 0 {
                blocks.clone()
            } else if offset >= l {
                ops::zeros_dtype(&[b, l, groups, group_size], hidden.dtype())?
            } else {
                let pad = ops::zeros_dtype(&[b, offset, groups, group_size], hidden.dtype())?;
                let shifted = blocks.index((.., ..(l - offset), .., ..));
                ops::concatenate(&[&pad, &shifted], 1)?
            };
            let base_o = base
                .index((offset, ..))
                .reshape(&[1, 1, groups, group_size])?
                .as_dtype(hidden.dtype())?;
            let dyn_o = dyn_r.index((.., .., offset, .., ..));
            let term = base_o.add(&dyn_o)?.multiply(&values)?;
            output = Some(match output {
                None => term,
                Some(acc) => acc.add(&term)?,
            });
        }
        let out = match output {
            Some(acc) => acc,
            None => ops::zeros_like(hidden)?,
        };
        Ok(out.reshape(&[b, l, d])?)
    }

    fn prepare(&self, hidden: &Array) -> Result<(Array, Array)> {
        let shape = hidden.shape();
        let (b, l, d) = (shape[0], shape[1], shape[2]);
        let groups = d / self.group_size;
        let dyn_all = self.kernel_projection.forward(hidden)?.reshape(&[
            b,
            l,
            2,
            self.kernel_size,
            groups,
        ])?;
        let dyn0 = dyn_all.index((.., .., 0, .., ..));
        let dyn1 = dyn_all.index((.., .., 1, .., ..));
        let prepared = Self::convolve(hidden, &dyn0, &self.base_kernel_0, self.group_size)?;
        Ok((prepared, dyn1))
    }

    fn finish(&self, hidden: &Array, dyn1: &Array) -> Result<Array> {
        Self::convolve(hidden, dyn1, &self.base_kernel_1, self.group_size)
    }

    fn eval_weights(&self) -> Result<()> {
        self.base_kernel_0.eval()?;
        self.base_kernel_1.eval()?;
        eval_linear_layer(&self.kernel_projection)?;
        Ok(())
    }
}

struct DFlash2Attention {
    n_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    scale: f32,
    rope_theta: f32,
    q_proj: LinearLayer,
    k_proj: LinearLayer,
    v_proj: LinearLayer,
    o_proj: LinearLayer,
    q_norm: StandardRmsNorm,
    k_norm: StandardRmsNorm,
}

impl DFlash2Attention {
    fn forward(
        &self,
        x: &Array,
        x_ctx: Option<&Array>,
        cache: &mut SlidingKvCache,
    ) -> Result<Array> {
        let shape = x.shape();
        let (b, l) = (shape[0], shape[1]);
        let s = x_ctx.map(|c| c.shape()[1]).unwrap_or(0);

        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, l, self.n_heads, self.head_dim])?;
        let q = self.q_norm.forward(&q)?.transpose_axes(&[0, 2, 1, 3])?;

        let prop_k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?;
        let prop_k = self
            .k_norm
            .forward(&prop_k)?
            .transpose_axes(&[0, 2, 1, 3])?;
        let prop_v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, l, self.n_kv_heads, self.head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;

        let base_offset = cache.offset();
        let q = fast::rope(
            &q,
            self.head_dim,
            false,
            Some(self.rope_theta),
            1.0,
            base_offset + s,
            None,
        )?;
        let prop_k = fast::rope(
            &prop_k,
            self.head_dim,
            false,
            Some(self.rope_theta),
            1.0,
            base_offset + s,
            None,
        )?;

        let (keys, values) = if let Some(ctx) = x_ctx.filter(|c| c.shape()[1] > 0) {
            let ctx_k =
                self.k_proj
                    .forward(ctx)?
                    .reshape(&[b, s, self.n_kv_heads, self.head_dim])?;
            let ctx_k = self.k_norm.forward(&ctx_k)?.transpose_axes(&[0, 2, 1, 3])?;
            let ctx_k = fast::rope(
                &ctx_k,
                self.head_dim,
                false,
                Some(self.rope_theta),
                1.0,
                base_offset,
                None,
            )?;
            let ctx_v = self
                .v_proj
                .forward(ctx)?
                .reshape(&[b, s, self.n_kv_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let (cached_k, cached_v) = cache.update_and_fetch(ctx_k, ctx_v)?;
            (
                ops::concatenate(&[&cached_k, &prop_k], 2)?,
                ops::concatenate(&[&cached_v, &prop_v], 2)?,
            )
        } else if !cache.is_empty() {
            let (cached_k, cached_v) = cache.keys_and_values()?;
            (
                ops::concatenate(&[&cached_k, &prop_k], 2)?,
                ops::concatenate(&[&cached_v, &prop_v], 2)?,
            )
        } else {
            (prop_k, prop_v)
        };

        // Bidirectional attention across cached context + current block (`is_causal = false`).
        let attn = fast::scaled_dot_product_attention(&q, &keys, &values, self.scale, None, None)?;
        let attn =
            attn.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, l, self.n_heads * self.head_dim])?;
        self.o_proj.forward(&attn)
    }

    fn eval_weights(&self) -> Result<()> {
        eval_linear_layer(&self.q_proj)?;
        eval_linear_layer(&self.k_proj)?;
        eval_linear_layer(&self.v_proj)?;
        eval_linear_layer(&self.o_proj)?;
        self.q_norm.eval_weight()?;
        self.k_norm.eval_weight()?;
        Ok(())
    }
}

struct DFlash2Mlp {
    gate_proj: LinearLayer,
    up_proj: LinearLayer,
    down_proj: LinearLayer,
}

impl DFlash2Mlp {
    fn forward(&self, x: &Array) -> Result<Array> {
        let g = self.gate_proj.forward(x)?;
        let u = self.up_proj.forward(x)?;
        let act = fused_swiglu(&g, &u)?;
        self.down_proj.forward(&act)
    }

    fn eval_weights(&self) -> Result<()> {
        eval_linear_layer(&self.gate_proj)?;
        eval_linear_layer(&self.up_proj)?;
        eval_linear_layer(&self.down_proj)?;
        Ok(())
    }
}

struct DFlash2Layer {
    self_attn: DFlash2Attention,
    mlp: DFlash2Mlp,
    input_layernorm: StandardRmsNorm,
    post_attention_layernorm: StandardRmsNorm,
    attention_conv: GroupedDynamicCausalConv,
    mlp_conv: GroupedDynamicCausalConv,
}

impl DFlash2Layer {
    fn forward(
        &self,
        x: &Array,
        x_ctx: Option<&Array>,
        cache: &mut SlidingKvCache,
    ) -> Result<Array> {
        let normed = self.input_layernorm.forward(x)?;
        let (attn_in, attn_dyn) = self.attention_conv.prepare(&normed)?;
        let attn_out = self.self_attn.forward(&attn_in, x_ctx, cache)?;
        let h = x.add(&self.attention_conv.finish(&attn_out, &attn_dyn)?)?;

        let normed2 = self.post_attention_layernorm.forward(&h)?;
        let (mlp_in, mlp_dyn) = self.mlp_conv.prepare(&normed2)?;
        let mlp_out = self.mlp.forward(&mlp_in)?;
        Ok(h.add(&self.mlp_conv.finish(&mlp_out, &mlp_dyn)?)?)
    }

    fn eval_weights(&self) -> Result<()> {
        self.self_attn.eval_weights()?;
        self.mlp.eval_weights()?;
        self.input_layernorm.eval_weight()?;
        self.post_attention_layernorm.eval_weight()?;
        self.attention_conv.eval_weights()?;
        self.mlp_conv.eval_weights()?;
        Ok(())
    }
}

/// Exact `CandidateSelector` from `dflash2.py`: top-k candidates from unary logits +
/// bilinear transition scores over predecessor/successor codebooks.
struct CandidateSelector {
    top_k: i32,
    rank: i32,
    predecessor_codebook: Array, // [vocab_size, rank]
    successor_codebook: Array,   // [vocab_size, rank]
    hidden_projection: LinearLayer,
}

impl CandidateSelector {
    fn select(
        &self,
        hidden: &Array,
        logits: &Array,
        anchor_id: u32,
        temperature: f32,
        output_multiplier: f32,
    ) -> Result<DraftProposal> {
        // hidden: [1, P, D], logits: [1, P, V]
        let p = hidden.shape()[1];
        let v = logits.shape()[2];
        let top_k = self.top_k.min(v);
        anyhow::ensure!(
            p > 0 && top_k > 0,
            "CandidateSelector requires positive proposal_len ({p}) and top_k ({top_k})"
        );

        let part = ops::argpartition_axis(logits, -top_k, -1)?;
        let candidates = part.index((.., .., (v - top_k)..)); // [1, P, top_k]
        let unary = logits.take_along_axis(&candidates, -1)?; // [1, P, top_k]
        let h_proj = self.hidden_projection.forward(hidden)?; // [1, P, rank]

        let mut pred = Array::from_slice(&[anchor_id as i32], &[1]);
        let mut path = Vec::with_capacity(p as usize);
        let stochastic = temperature.is_finite() && temperature > 0.0;
        let inv_t = if stochastic {
            // Match target's natural logit scale (`output_multiplier / temperature`) so
            // stochastic draft distribution `q` closely tracks target `p` (maximizing
            // Leviathan Theorem 1 acceptance `min(1, p/q)` while staying 100% lossless).
            Some(Array::from_f32(output_multiplier / temperature))
        } else {
            None
        };
        let mut q_prob_rows: Vec<Array> = Vec::with_capacity(p as usize);
        let mut sel_indices: Vec<Array> = Vec::with_capacity(p as usize);

        for pos in 0..p {
            let pred_emb = self
                .predecessor_codebook
                .index(&pred)
                .reshape(&[1, 1, self.rank])?;
            let h_pos = h_proj.index((.., pos..pos + 1, ..)); // [1, 1, rank]
            let cand_pos = candidates.index((0, pos, ..)); // [top_k]
            let succ_emb = self
                .successor_codebook
                .index(&cand_pos)
                .reshape(&[1, top_k, self.rank])?;

            let edges = pred_emb
                .multiply(&h_pos)?
                .multiply(&succ_emb)?
                .sum_axis(-1, false)?; // [1, top_k]
            let u_pos = unary.index((.., pos, ..)); // [1, top_k]
            let scores = u_pos.add(&edges)?; // [1, top_k]
            let sel = if let Some(ref it) = inv_t {
                let scaled = scores.as_dtype(Dtype::Float32)?.multiply(it)?;
                let q_row = ops::softmax_axis(&scaled, -1, None)?; // [1, top_k]
                let s = mlx_rs::random::categorical(&scaled, None, None, None)?; // [1]
                q_prob_rows.push(q_row);
                sel_indices.push(s.clone());
                s
            } else {
                ops::indexing::argmax_axis(&scores, -1, false)? // [1]
            };
            pred = cand_pos.index(&sel); // [1]
            path.push(pred.clone());
        }

        let refs: Vec<&Array> = path.iter().collect();
        let out = ops::concatenate(&refs, 0)?.as_dtype(Dtype::Uint32)?;

        if !stochastic {
            out.eval()?;
            return Ok(DraftProposal {
                tokens: out.as_slice::<u32>().to_vec(),
                stochastic: None,
            });
        }

        let q_refs: Vec<&Array> = q_prob_rows.iter().collect();
        let q_all = ops::concatenate(&q_refs, 0)?
            .as_dtype(Dtype::Float32)?
            .reshape(&[-1])?; // [P * top_k], contiguous
        let sel_refs: Vec<&Array> = sel_indices.iter().collect();
        let sel_all = ops::concatenate(&sel_refs, 0)?
            .as_dtype(Dtype::Uint32)?
            .reshape(&[-1])?; // [P], contiguous
        let cands_u32 = candidates
            .index((0, .., ..))
            .as_dtype(Dtype::Uint32)?
            .reshape(&[-1])?; // [P * top_k], contiguous (was strided slice of argpartition!)
        mlx_rs::transforms::eval([&out, &q_all, &sel_all, &cands_u32])?;

        let tokens = out.as_slice::<u32>().to_vec();
        let q_flat = q_all.as_slice::<f32>();
        let sel_slice = sel_all.as_slice::<u32>();
        let cands_flat = cands_u32.as_slice::<u32>();

        let p_usize = p as usize;
        let k_usize = top_k as usize;
        let mut cand_rows = Vec::with_capacity(p_usize);
        let mut prob_rows = Vec::with_capacity(p_usize);
        let mut chosen_probs = Vec::with_capacity(p_usize);
        for (i, &sel_raw) in sel_slice.iter().enumerate().take(p_usize) {
            let start = i * k_usize;
            let end = start + k_usize;
            cand_rows.push(cands_flat[start..end].to_vec());
            prob_rows.push(q_flat[start..end].to_vec());
            let sel_k = (sel_raw as usize).min(k_usize - 1);
            chosen_probs.push(q_flat[start + sel_k]);
        }

        Ok(DraftProposal {
            tokens,
            stochastic: Some(StochasticDraft {
                candidates: cand_rows,
                probs: prob_rows,
                chosen_probs,
            }),
        })
    }

    fn eval_weights(&self) -> Result<()> {
        self.predecessor_codebook.eval()?;
        self.successor_codebook.eval()?;
        eval_linear_layer(&self.hidden_projection)?;
        Ok(())
    }
}

fn eval_linear_layer(l: &LinearLayer) -> Result<()> {
    match l {
        LinearLayer::Quantized {
            weight,
            scales,
            biases,
            ..
        } => {
            weight.eval()?;
            scales.eval()?;
            if let Some(b) = biases {
                b.eval()?;
            }
        }
        LinearLayer::Dense { weight } => {
            weight.eval()?;
        }
    }
    Ok(())
}

pub struct DFlash2DraftModel {
    pub config: DFlash2Config,
    fc: LinearLayer,
    hidden_norm: StandardRmsNorm,
    layers: Vec<DFlash2Layer>,
    norm: StandardRmsNorm,
    candidate_selector: CandidateSelector,
}

impl DFlash2DraftModel {
    pub fn load_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let config = DFlash2Config::from_file(dir.join("config.json"))?;
        let raw_weights = Array::load_safetensors(dir.join("model.safetensors"))
            .with_context(|| format!("loading DFlash-2 weights from {}", dir.display()))?;
        let mut weights = HashMap::with_capacity(raw_weights.len());
        for (k, v) in raw_weights {
            let mut clean = k.strip_prefix("model.").unwrap_or(&k).to_string();
            if clean == "candidate_selector.predecessor_codebook"
                || clean == "candidate_selector.successor_codebook"
            {
                clean.push_str(".weight");
            }
            weights.insert(clean, v);
        }
        Self::from_weights(config, weights)
    }

    pub fn from_weights(
        config: DFlash2Config,
        mut weights: HashMap<String, Array>,
    ) -> Result<Self> {
        let q = config.quantization.as_ref();
        let fc = take_linear(&mut weights, "fc", q)?;
        let hidden_norm = StandardRmsNorm::new(
            take_tensor(&mut weights, "hidden_norm.weight")?,
            config.rms_norm_eps,
        );

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let p = format!("layers.{i}");
            let self_attn = DFlash2Attention {
                n_heads: config.num_attention_heads,
                n_kv_heads: config.num_key_value_heads,
                head_dim: config.head_dim,
                scale: (config.head_dim as f32).powf(-0.5),
                rope_theta: config.rope_theta,
                q_proj: take_linear(&mut weights, &format!("{p}.self_attn.q_proj"), q)?,
                k_proj: take_linear(&mut weights, &format!("{p}.self_attn.k_proj"), q)?,
                v_proj: take_linear(&mut weights, &format!("{p}.self_attn.v_proj"), q)?,
                o_proj: take_linear(&mut weights, &format!("{p}.self_attn.o_proj"), q)?,
                q_norm: StandardRmsNorm::new(
                    take_tensor(&mut weights, &format!("{p}.self_attn.q_norm.weight"))?,
                    config.rms_norm_eps,
                ),
                k_norm: StandardRmsNorm::new(
                    take_tensor(&mut weights, &format!("{p}.self_attn.k_norm.weight"))?,
                    config.rms_norm_eps,
                ),
            };
            let mlp = DFlash2Mlp {
                gate_proj: take_linear(&mut weights, &format!("{p}.mlp.gate_proj"), q)?,
                up_proj: take_linear(&mut weights, &format!("{p}.mlp.up_proj"), q)?,
                down_proj: take_linear(&mut weights, &format!("{p}.mlp.down_proj"), q)?,
            };
            let input_layernorm = StandardRmsNorm::new(
                take_tensor(&mut weights, &format!("{p}.input_layernorm.weight"))?,
                config.rms_norm_eps,
            );
            let post_attention_layernorm = StandardRmsNorm::new(
                take_tensor(
                    &mut weights,
                    &format!("{p}.post_attention_layernorm.weight"),
                )?,
                config.rms_norm_eps,
            );
            let attention_conv = GroupedDynamicCausalConv::from_weights(
                &mut weights,
                &format!("{p}.attention_conv"),
                config.conv_kernel_size,
                config.conv_group_size,
                q,
            )?;
            let mlp_conv = GroupedDynamicCausalConv::from_weights(
                &mut weights,
                &format!("{p}.mlp_conv"),
                config.conv_kernel_size,
                config.conv_group_size,
                q,
            )?;
            layers.push(DFlash2Layer {
                self_attn,
                mlp,
                input_layernorm,
                post_attention_layernorm,
                attention_conv,
                mlp_conv,
            });
        }

        let norm = StandardRmsNorm::new(
            take_tensor(&mut weights, "norm.weight")?,
            config.rms_norm_eps,
        );
        let candidate_selector = CandidateSelector {
            top_k: config.selector_top_k,
            rank: config.selector_rank,
            predecessor_codebook: take_tensor(
                &mut weights,
                "candidate_selector.predecessor_codebook.weight",
            )?,
            successor_codebook: take_tensor(
                &mut weights,
                "candidate_selector.successor_codebook.weight",
            )?,
            hidden_projection: take_linear(
                &mut weights,
                "candidate_selector.hidden_projection",
                q,
            )?,
        };

        if !weights.is_empty() {
            let leftover: Vec<&String> = weights.keys().take(5).collect();
            tracing::warn!(
                count = weights.len(),
                sample = ?leftover,
                "unused tensors remained after loading DFlash-2 weights"
            );
        }

        Ok(Self {
            config,
            fc,
            hidden_norm,
            layers,
            norm,
            candidate_selector,
        })
    }

    pub fn make_cache(&self) -> DFlashCache {
        DFlashCache::for_config(&self.config)
    }

    pub fn eval_weights(&self) -> Result<()> {
        eval_linear_layer(&self.fc)?;
        self.hidden_norm.eval_weight()?;
        for layer in &self.layers {
            layer.eval_weights()?;
        }
        self.norm.eval_weight()?;
        self.candidate_selector.eval_weights()?;
        Ok(())
    }

    /// Draft `block_size - 1` speculative continuation tokens in ONE forward pass.
    ///
    /// - `anchor_id`: last committed target token ID (at position `t`)
    /// - `target_hidden`: newly committed concatenated target hidden states `[1, S, K*D]`
    ///   (trimmed automatically to `sliding_window - 1` while advancing RoPE offset!)
    /// - `cache`: per-sequence DFlash sliding KV cache
    /// - `block_size`: total block length (`>= 2`; produces `block_size - 1` draft tokens)
    pub fn draft_block(
        &self,
        target: &MuseGlimmer,
        anchor_id: u32,
        target_hidden: Option<&Array>,
        cache: &mut DFlashCache,
        block_size: usize,
        temperature: f32,
    ) -> Result<DraftProposal> {
        let proposal_len = block_size.saturating_sub(1);
        if proposal_len == 0 {
            return Ok(DraftProposal {
                tokens: Vec::new(),
                stochastic: None,
            });
        }

        // Build `[anchor_id, mask_token_id, ..., mask_token_id]` of shape `[1, block_size]`.
        let mut block_ids = Vec::with_capacity(block_size);
        block_ids.push(anchor_id as i32);
        for _ in 0..proposal_len {
            block_ids.push(self.config.mask_token_id as i32);
        }
        let inputs = Array::from_slice(&block_ids, &[1, block_size as i32]);
        let mut h = target.embed_raw(&inputs)?;

        // Window context hidden states to `sliding_window - 1` while preserving RoPE offset.
        let x_ctx = match target_hidden {
            Some(th) if th.shape()[1] > 0 => {
                let s = th.shape()[1] as usize;
                let windowed = if s > cache.window_limit {
                    let skip = (s - cache.window_limit) as i32;
                    // Incoming slice fills the entire sliding window; clear any stale cached slots
                    // so `SlidingKvCache` does not mix pre-skip entries with post-skip positions.
                    cache.reset_all_storage();
                    cache.advance_all_offsets(skip);
                    th.index((.., skip.., ..))
                } else {
                    th.clone()
                };
                let proj = self.fc.forward(&windowed)?;
                Some(self.hidden_norm.forward(&proj)?)
            }
            _ => None,
        };

        for (layer, layer_cache) in self.layers.iter().zip(cache.layers.iter_mut()) {
            h = layer.forward(&h, x_ctx.as_ref(), layer_cache)?;
        }

        let draft_hidden = self.norm.forward(&h)?.index((.., 1.., ..)); // [1, proposal_len, D]
        let draft_logits = target.lm_head_raw(&draft_hidden)?;
        self.candidate_selector.select(
            &draft_hidden,
            &draft_logits,
            anchor_id,
            temperature,
            target.config.output_multiplier,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speculative::verify_draft_logits;
    use mlx_rs::random;

    fn random_dflash_for_tiny_target(target: &MuseGlimmer) -> Result<DFlash2DraftModel> {
        let d = target.config.hidden_size;
        let inter = target.config.intermediate_size;
        let vocab = target.config.vocab_size;
        let target_layer_ids = vec![0usize, 2usize];
        let k_conv = 2usize;
        let g_sz = 8i32;
        let groups = d / g_sz;
        let rank = 16i32;
        let cfg = DFlash2Config {
            hidden_size: d,
            intermediate_size: inter,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            vocab_size: vocab,
            sliding_window: 16,
            block_size: 6,
            mask_token_id: (vocab - 1) as u32,
            target_layer_ids: target_layer_ids.clone(),
            conv_kernel_size: k_conv,
            conv_group_size: g_sz,
            selector_rank: rank,
            selector_top_k: 8,
            quantization: None,
        };

        let mut w = HashMap::new();
        fn add(w: &mut HashMap<String, Array>, name: String, shape: &[i32]) -> Result<()> {
            let a = random::normal::<f32>(shape, Some(0.0), Some(0.05), None)?;
            w.insert(name, a);
            Ok(())
        }
        fn add_ones(w: &mut HashMap<String, Array>, name: String, shape: &[i32]) -> Result<()> {
            w.insert(name, ops::ones::<f32>(shape)?);
            Ok(())
        }

        add(
            &mut w,
            "fc.weight".into(),
            &[d, d * target_layer_ids.len() as i32],
        )?;
        add_ones(&mut w, "hidden_norm.weight".into(), &[d])?;
        add_ones(&mut w, "norm.weight".into(), &[d])?;
        add(
            &mut w,
            "candidate_selector.predecessor_codebook.weight".into(),
            &[vocab, rank],
        )?;
        add(
            &mut w,
            "candidate_selector.successor_codebook.weight".into(),
            &[vocab, rank],
        )?;
        add(
            &mut w,
            "candidate_selector.hidden_projection.weight".into(),
            &[rank, d],
        )?;

        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            add(&mut w, format!("{p}.self_attn.q_proj.weight"), &[4 * 16, d])?;
            add(&mut w, format!("{p}.self_attn.k_proj.weight"), &[2 * 16, d])?;
            add(&mut w, format!("{p}.self_attn.v_proj.weight"), &[2 * 16, d])?;
            add(&mut w, format!("{p}.self_attn.o_proj.weight"), &[d, 4 * 16])?;
            add_ones(&mut w, format!("{p}.self_attn.q_norm.weight"), &[16])?;
            add_ones(&mut w, format!("{p}.self_attn.k_norm.weight"), &[16])?;
            add(&mut w, format!("{p}.mlp.gate_proj.weight"), &[inter, d])?;
            add(&mut w, format!("{p}.mlp.up_proj.weight"), &[inter, d])?;
            add(&mut w, format!("{p}.mlp.down_proj.weight"), &[d, inter])?;
            add_ones(&mut w, format!("{p}.input_layernorm.weight"), &[d])?;
            add_ones(&mut w, format!("{p}.post_attention_layernorm.weight"), &[d])?;
            add(
                &mut w,
                format!("{p}.attention_conv.base_kernel"),
                &[2, k_conv as i32, d],
            )?;
            add(
                &mut w,
                format!("{p}.attention_conv.kernel_projection.weight"),
                &[2 * k_conv as i32 * groups, d],
            )?;
            add(
                &mut w,
                format!("{p}.mlp_conv.base_kernel"),
                &[2, k_conv as i32, d],
            )?;
            add(
                &mut w,
                format!("{p}.mlp_conv.kernel_projection.weight"),
                &[2 * k_conv as i32 * groups, d],
            )?;
        }

        DFlash2DraftModel::from_weights(cfg, w)
    }

    #[test]
    fn dflash2_draft_and_verify_matches_target_greedy_exact_past_sliding_window() -> Result<()> {
        let target = MuseGlimmer::random_tiny_for_tests(Dtype::Float32)?;
        let draft_model = random_dflash_for_tiny_target(&target)?;
        let prompt: Vec<u32> = (1..=22).collect(); // > sliding_window = 16
        let gen_len = 20usize;

        // 1. Reference standard greedy decode
        let p_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
        let x_p = Array::from_slice(&p_i32, &[1, p_i32.len() as i32]);
        let mut ref_cache = target.make_cache();
        let l0 = target.forward(&x_p, &mut ref_cache)?;
        let t0 = ops::indexing::argmax(l0.index((0, (p_i32.len() - 1) as i32, ..)), None)?;
        t0.eval()?;
        let mut ref_gen = vec![t0.item_cast::<u32>()];
        while ref_gen.len() < gen_len {
            let x = Array::from_slice(&[*ref_gen.last().unwrap() as i32], &[1, 1]);
            let l = target.forward(&x, &mut ref_cache)?;
            let nt = ops::indexing::argmax(l.index((0, 0, ..)), None)?;
            nt.eval()?;
            ref_gen.push(nt.item_cast());
        }

        // 2. Full DFlash-2 draft -> verify -> rollback loop
        let mut target_cache = target.make_cache();
        let mut draft_cache = draft_model.make_cache();
        let (l_s0, mut pending_hidden) = target.forward_capture_hidden(
            &x_p,
            &mut target_cache,
            &draft_model.config.target_layer_ids,
        )?;
        let ts0 = ops::indexing::argmax(l_s0.index((0, (p_i32.len() - 1) as i32, ..)), None)?;
        ts0.eval()?;
        let mut spec_gen = vec![ts0.item_cast::<u32>()];

        while spec_gen.len() < gen_len {
            let rem = gen_len - spec_gen.len();
            let block_size = (rem + 1).min(draft_model.config.block_size);
            let anchor = *spec_gen.last().unwrap();
            let proposal = draft_model.draft_block(
                &target,
                anchor,
                Some(&pending_hidden),
                &mut draft_cache,
                block_size,
                0.0,
            )?;
            let draft_tokens = proposal.tokens;
            assert_eq!(draft_tokens.len(), block_size - 1);

            let prev_cache = target_cache.clone();
            let mut verify_ids = Vec::with_capacity(block_size);
            verify_ids.push(anchor as i32);
            for &t in &draft_tokens {
                verify_ids.push(t as i32);
            }
            let x_v = Array::from_slice(&verify_ids, &[1, block_size as i32]);
            let (logits_v, captured_v) = target.forward_capture_hidden(
                &x_v,
                &mut target_cache,
                &draft_model.config.target_layer_ids,
            )?;
            let outcome = verify_draft_logits(&logits_v, &draft_tokens, 0.0)?;
            let keep_new = (outcome.accepted + 1) as i32;
            target_cache.rollback_speculative(prev_cache, block_size as i32, keep_new)?;
            pending_hidden = captured_v.index((.., ..keep_new, ..));

            for tok in outcome.emitted {
                spec_gen.push(tok);
                if spec_gen.len() >= gen_len {
                    break;
                }
            }
        }

        assert_eq!(
            spec_gen, ref_gen,
            "DFlash-2 speculative loop diverged from exact greedy target output!"
        );

        // 3. Also smoke-test stochastic temperature > 0.0 path (exercises contiguous slice readback)
        let mut st_cache = target.make_cache();
        let mut st_dc = draft_model.make_cache();
        let (_, st_h) = target.forward_capture_hidden(
            &x_p,
            &mut st_cache,
            &draft_model.config.target_layer_ids,
        )?;
        let st_prop =
            draft_model.draft_block(&target, ref_gen[0], Some(&st_h), &mut st_dc, 5, 0.6)?;
        assert_eq!(st_prop.tokens.len(), 4);
        assert!(st_prop.stochastic.is_some());
        Ok(())
    }

    #[test]
    fn dflash2_warm_prefix_advance_offsets_and_window_overflow_succeed() -> Result<()> {
        let target = MuseGlimmer::random_tiny_for_tests(Dtype::Float32)?;
        let draft_model = random_dflash_for_tiny_target(&target)?;
        draft_model.eval_weights()?;

        // Simulate a warm RadixCache hit: advance RoPE offsets past sliding_window before
        // feeding a single-token suffix (`s == 1`), which previously crashed on empty storage.
        let mut dc = draft_model.make_cache();
        dc.advance_all_offsets(64);
        let x1 = Array::from_slice(&[5i32], &[1, 1]);
        let mut tc = target.make_cache();
        let (_, h1) =
            target.forward_capture_hidden(&x1, &mut tc, &draft_model.config.target_layer_ids)?;
        let p1 = draft_model.draft_block(&target, 5, Some(&h1), &mut dc, 4, 0.0)?;
        assert_eq!(p1.tokens.len(), 3);
        assert_eq!(dc.layers[0].offset(), 65);
        assert_eq!(dc.layers[0].stored_len(), 1);

        // Next, push a hidden chunk larger than `window_limit` (`24 > 15`) onto a non-empty cache.
        let ids: Vec<i32> = (1..=24).collect();
        let x_big = Array::from_slice(&ids, &[1, 24]);
        let (_, h_big) =
            target.forward_capture_hidden(&x_big, &mut tc, &draft_model.config.target_layer_ids)?;
        let p2 = draft_model.draft_block(&target, 24, Some(&h_big), &mut dc, 4, 0.0)?;
        assert_eq!(p2.tokens.len(), 3);
        assert_eq!(dc.layers[0].offset(), 65 + 24);
        assert_eq!(dc.layers[0].stored_len(), dc.window_limit as i32);
        Ok(())
    }
}

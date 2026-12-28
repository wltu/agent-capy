use anyhow::{Context, Result};
use mlx_rs::ops::QuantizationMode;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantConfig {
    pub group_size: i32,
    pub bits: i32,
    #[serde(default = "default_quant_mode")]
    pub mode: String,
}

fn default_quant_mode() -> String {
    "affine".to_string()
}

impl QuantConfig {
    pub fn mlx_mode(&self) -> QuantizationMode {
        match self.mode.as_str() {
            "mxfp4" => QuantizationMode::Mxfp4,
            "mxfp8" => QuantizationMode::Mxfp8,
            "nvfp4" => QuantizationMode::Nvfp4,
            _ => QuantizationMode::Affine,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    Single(u32),
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            EosTokenIds::Single(id) => vec![id],
            EosTokenIds::Multiple(ids) => ids,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawTextConfig {
    #[serde(default = "default_hidden_size")]
    hidden_size: i32,
    #[serde(default = "default_num_hidden_layers")]
    num_hidden_layers: usize,
    #[serde(default = "default_intermediate_size")]
    intermediate_size: i32,
    #[serde(default = "default_num_attention_heads")]
    num_attention_heads: i32,
    #[serde(default = "default_num_key_value_heads")]
    num_key_value_heads: i32,
    #[serde(default = "default_head_dim")]
    head_dim: i32,
    #[serde(default = "default_vocab_size")]
    vocab_size: i32,
    #[serde(default = "default_rms_norm_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_post_norm_eps")]
    post_norm_eps: f32,
    #[serde(default = "default_sliding_window")]
    sliding_window: usize,
    #[serde(default = "default_qk_scale_factor")]
    qk_scale_factor: f32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    rope_parameters: Option<RopeParameters>,
    layer_types: Option<Vec<String>>,
    layer_rope_theta: Option<Vec<f32>>,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default = "default_final_logit_softcapping")]
    final_logit_softcapping: f32,
    #[serde(default = "default_output_multiplier")]
    output_multiplier: f32,
    #[serde(default = "default_bos_token_id")]
    bos_token_id: u32,
    eos_token_id: Option<EosTokenIds>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawTopConfig {
    text_config: Option<RawTextConfig>,
    quantization: Option<QuantConfig>,
    quantization_config: Option<QuantConfig>,
    eos_token_id: Option<EosTokenIds>,
    #[serde(flatten)]
    flat: RawTextConfig,
}

fn default_hidden_size() -> i32 {
    6656
}
fn default_num_hidden_layers() -> usize {
    52
}
fn default_intermediate_size() -> i32 {
    19968
}
fn default_num_attention_heads() -> i32 {
    32
}
fn default_num_key_value_heads() -> i32 {
    2
}
fn default_head_dim() -> i32 {
    128
}
fn default_vocab_size() -> i32 {
    202048
}
fn default_rms_norm_eps() -> f32 {
    1e-5
}
fn default_post_norm_eps() -> f32 {
    1e-8
}
fn default_sliding_window() -> usize {
    2048
}
fn default_qk_scale_factor() -> f32 {
    3.87
}
fn default_rope_theta() -> f32 {
    500_000.0
}
fn default_final_logit_softcapping() -> f32 {
    20.0
}
fn default_output_multiplier() -> f32 {
    0.196_116_13
}
fn default_bos_token_id() -> u32 {
    200000
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    SlidingAttention,
    FullAttention,
}

#[derive(Debug, Clone)]
pub struct MuseGlimmerConfig {
    pub hidden_size: i32,
    pub num_hidden_layers: usize,
    pub intermediate_size: i32,
    pub num_attention_heads: i32,
    pub num_key_value_heads: i32,
    pub head_dim: i32,
    pub vocab_size: i32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub sliding_window: usize,
    pub qk_scale_factor: f32,
    pub rope_theta: f32,
    pub layer_types: Vec<LayerType>,
    pub layer_rope_theta: Vec<f32>,
    pub tie_word_embeddings: bool,
    pub final_logit_softcapping: f32,
    pub output_multiplier: f32,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub quantization: Option<QuantConfig>,
}

impl MuseGlimmerConfig {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let raw_str = std::fs::read_to_string(path.as_ref())
            .with_context(|| format!("reading config {}", path.as_ref().display()))?;
        Self::from_json_str(&raw_str)
    }

    pub fn from_json_str(raw_str: &str) -> Result<Self> {
        let top: RawTopConfig = serde_json::from_str(raw_str).context("parsing config.json")?;
        let text = top.text_config.unwrap_or(top.flat);

        let rope_theta = text
            .rope_parameters
            .as_ref()
            .and_then(|rp| rp.rope_theta)
            .unwrap_or(text.rope_theta);

        let layer_types: Vec<LayerType> = match text.layer_types {
            Some(types) => types
                .into_iter()
                .map(|t| {
                    if t == "full_attention" {
                        LayerType::FullAttention
                    } else {
                        LayerType::SlidingAttention
                    }
                })
                .collect(),
            None => (0..text.num_hidden_layers)
                .map(|i| {
                    if (i + 1) % 4 == 0 {
                        LayerType::FullAttention
                    } else {
                        LayerType::SlidingAttention
                    }
                })
                .collect(),
        };

        let layer_rope_theta: Vec<f32> = match text.layer_rope_theta {
            Some(v) => v,
            None => layer_types
                .iter()
                .map(|&lt| match lt {
                    LayerType::FullAttention => 0.0,
                    LayerType::SlidingAttention => rope_theta,
                })
                .collect(),
        };

        anyhow::ensure!(text.num_hidden_layers > 0, "num_hidden_layers must be > 0");
        anyhow::ensure!(text.vocab_size > 0, "vocab_size must be > 0");
        anyhow::ensure!(text.sliding_window > 0, "sliding_window must be > 0");
        anyhow::ensure!(
            layer_types.len() == text.num_hidden_layers,
            "layer_types length ({}) does not match num_hidden_layers ({})",
            layer_types.len(),
            text.num_hidden_layers
        );
        anyhow::ensure!(
            layer_rope_theta.len() == text.num_hidden_layers,
            "layer_rope_theta length ({}) does not match num_hidden_layers ({})",
            layer_rope_theta.len(),
            text.num_hidden_layers
        );

        let eos_token_ids = top
            .eos_token_id
            .or(text.eos_token_id)
            .map(EosTokenIds::into_vec)
            .unwrap_or_else(|| vec![200001, 200008]);

        let quantization = top.quantization.or(top.quantization_config);

        Ok(Self {
            hidden_size: text.hidden_size,
            num_hidden_layers: text.num_hidden_layers,
            intermediate_size: text.intermediate_size,
            num_attention_heads: text.num_attention_heads,
            num_key_value_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            vocab_size: text.vocab_size,
            rms_norm_eps: text.rms_norm_eps,
            post_norm_eps: text.post_norm_eps,
            sliding_window: text.sliding_window,
            qk_scale_factor: text.qk_scale_factor,
            rope_theta,
            layer_types,
            layer_rope_theta,
            tie_word_embeddings: text.tie_word_embeddings,
            final_logit_softcapping: text.final_logit_softcapping,
            output_multiplier: text.output_multiplier,
            bos_token_id: text.bos_token_id,
            eos_token_ids,
            quantization,
        })
    }

    /// Tiny synthetic config (4 layers: 3 sliding + 1 full) for fast `cargo test` coverage.
    pub fn tiny_for_tests() -> Self {
        let layer_types = vec![
            LayerType::SlidingAttention,
            LayerType::SlidingAttention,
            LayerType::SlidingAttention,
            LayerType::FullAttention,
        ];
        let layer_rope_theta = vec![500_000.0, 500_000.0, 500_000.0, 0.0];
        Self {
            hidden_size: 128,
            num_hidden_layers: 4,
            intermediate_size: 256,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            vocab_size: 256,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-8,
            sliding_window: 8,
            qk_scale_factor: 3.87,
            rope_theta: 500_000.0,
            layer_types,
            layer_rope_theta,
            tie_word_embeddings: false,
            final_logit_softcapping: 20.0,
            output_multiplier: 0.196_116_13,
            bos_token_id: 1,
            eos_token_ids: vec![2],
            quantization: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_real_muse_glimmer_meta_config() {
        let meta = Path::new(env!("CARGO_MANIFEST_DIR")).join("bench/model_meta/config.json");
        if !meta.exists() {
            return;
        }
        let cfg = MuseGlimmerConfig::from_file(&meta).expect("parse config.json");
        assert_eq!(cfg.num_hidden_layers, 52);
        assert_eq!(cfg.hidden_size, 6656);
        assert_eq!(cfg.intermediate_size, 19968);
        assert_eq!(cfg.num_attention_heads, 32);
        assert_eq!(cfg.num_key_value_heads, 2);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.sliding_window, 2048);
        assert_eq!(cfg.vocab_size, 202048);
        assert_eq!(cfg.eos_token_ids, vec![200001, 200008]);
        assert_eq!(cfg.layer_types[0], LayerType::SlidingAttention);
        assert_eq!(cfg.layer_types[3], LayerType::FullAttention);
        assert_eq!(cfg.layer_rope_theta[0], 500_000.0);
        assert_eq!(cfg.layer_rope_theta[3], 0.0);
        let q = cfg.quantization.expect("quantization config");
        assert_eq!(q.bits, 4);
        assert_eq!(q.group_size, 64);
    }

    #[test]
    fn from_json_str_rejects_mismatched_layer_arrays_and_zero_dimensions() {
        assert!(
            MuseGlimmerConfig::from_json_str(
                r#"{"num_hidden_layers": 4, "layer_types": ["full_attention"]}"#
            )
            .is_err()
        );
        assert!(
            MuseGlimmerConfig::from_json_str(
                r#"{"num_hidden_layers": 4, "layer_rope_theta": [500000.0]}"#
            )
            .is_err()
        );
        assert!(MuseGlimmerConfig::from_json_str(r#"{"sliding_window": 0}"#).is_err());
        assert!(MuseGlimmerConfig::from_json_str(r#"{"vocab_size": 0}"#).is_err());
    }
}

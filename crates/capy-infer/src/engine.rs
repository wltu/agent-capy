use crate::chat::ChatTemplate;
use crate::grammar::{GrammarFactory, TwoStageGrammar};
use crate::model::MuseGlimmer;
use anyhow::{Context, Result};
use mlx_rs::{
    Array, Dtype,
    ops::{self, indexing::IndexOp},
};
use serde::Serialize;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;
use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

#[derive(Debug, Clone)]
pub struct GenerateParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub stop_token_ids: Vec<u32>,
    pub prefill_step_size: usize,
}

impl Default for GenerateParams {
    fn default() -> Self {
        Self {
            max_tokens: 128,
            temperature: 0.0,
            stop_token_ids: Vec::new(),
            prefill_step_size: 2048,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateResult {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cache_hit_tokens: usize,
    pub generated_ids: Vec<u32>,
    pub text: String,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub cache_bytes: usize,
    pub finish_reason: String,
    pub grammar_masked_steps: usize,
    pub grammar_avg_mask_us: f64,
    pub ff_tokens_skipped: usize,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
}

pub struct Engine {
    pub model: MuseGlimmer,
    pub tokenizer: Arc<Tokenizer>,
    pub chat_template: Option<ChatTemplate>,
    pub grammar_factory: Option<Arc<GrammarFactory>>,
    pub load_s: f64,
}

impl Engine {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let dir = model_dir.as_ref();
        let t0 = Instant::now();
        let tokenizer = Arc::new(
            tokenizers::from_file(dir.join("tokenizer.json"))
                .map_err(|e| anyhow::anyhow!("loading tokenizer.json: {e}"))?,
        );
        let chat_template = if dir.join("chat_template.jinja").exists() {
            Some(ChatTemplate::from_dir(dir).context("loading chat_template.jinja")?)
        } else {
            None
        };
        let model = MuseGlimmer::load_dir(dir).context("loading MuseGlimmer weights")?;
        let eos = model
            .config
            .eos_token_ids
            .first()
            .copied()
            .unwrap_or(200001);
        let grammar_factory = match GrammarFactory::from_model_dir(dir, tokenizer.clone(), eos) {
            Ok(gf) => Some(Arc::new(gf)),
            Err(e) => {
                tracing::warn!(error = %e, "llguidance GrammarFactory unavailable; constrained decoding disabled");
                None
            }
        };
        let load_s = t0.elapsed().as_secs_f64();
        Ok(Self {
            model,
            tokenizer,
            chat_template,
            grammar_factory,
            load_s,
        })
    }

    pub fn encode_prompt(&self, prompt: &str) -> Result<Vec<u32>> {
        self.encode_with_options(prompt, true)
    }

    pub fn encode_chat_prompt(&self, rendered: &str) -> Result<Vec<u32>> {
        // Rendered chat templates already start with `<|begin_of_text|>`; avoid double BOS.
        self.encode_with_options(rendered, false)
    }

    pub fn encode_with_options(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = add_special_tokens;
        let encs = self
            .tokenizer
            .encode(text, &opts)
            .wait()
            .map_err(|e| anyhow::anyhow!("tokenize error: {e}"))?;
        Ok(encs[0].ids().to_vec())
    }

    pub fn decode_tokens(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer
            .decode(ids, &DecodeOptions::default())
            .map_err(|e| anyhow::anyhow!("decode error: {e}"))
    }

    pub fn decode_raw(&self, ids: &[u32]) -> Result<String> {
        let mut opts = DecodeOptions::default();
        opts.skip_special_tokens = false;
        self.tokenizer
            .decode(ids, &opts)
            .map_err(|e| anyhow::anyhow!("decode raw error: {e}"))
    }

    /// Generate tokens from pre-tokenized `prompt_ids` (used for parity & CLI).
    pub fn generate_ids<F>(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        mut on_token: F,
    ) -> Result<GenerateResult>
    where
        F: FnMut(u32, &str) -> bool,
    {
        anyhow::ensure!(!prompt_ids.is_empty(), "prompt_ids must not be empty");
        let vocab = self.model.config.vocab_size as u32;
        if let Some(&bad) = prompt_ids.iter().find(|&&id| id >= vocab) {
            anyhow::bail!("prompt token id {bad} out of bounds for vocab_size {vocab}");
        }
        if params.max_tokens == 0 {
            return Ok(GenerateResult {
                prompt_tokens: prompt_ids.len(),
                completion_tokens: 0,
                cache_hit_tokens: 0,
                generated_ids: Vec::new(),
                text: String::new(),
                prefill_ms: 0.0,
                decode_ms: 0.0,
                prefill_tok_s: 0.0,
                decode_tok_s: 0.0,
                cache_bytes: 0,
                finish_reason: "length".to_string(),
                grammar_masked_steps: 0,
                grammar_avg_mask_us: 0.0,
                ff_tokens_skipped: 0,
                spec_drafted: 0,
                spec_accepted: 0,
            });
        }

        let stop_ids: &[u32] = if params.stop_token_ids.is_empty() {
            &self.model.config.eos_token_ids
        } else {
            &params.stop_token_ids
        };

        let mut cache = self.model.make_cache();
        let step_size = params.prefill_step_size.max(1);

        // Chunked prefill for memory stability on 32K+ prompts
        let t_prefill = Instant::now();
        let mut last_logits: Option<Array> = None;
        let mut pos = 0;
        while pos < prompt_ids.len() {
            let end = (pos + step_size).min(prompt_ids.len());
            let chunk_i32: Vec<i32> = prompt_ids[pos..end].iter().map(|&id| id as i32).collect();
            let x = Array::from_slice(&chunk_i32, &[1, chunk_i32.len() as i32]);
            let logits = self.model.forward(&x, &mut cache)?;
            if end == prompt_ids.len() {
                last_logits = Some(logits.index((0, (chunk_i32.len() - 1) as i32, ..)));
            } else {
                // Materialize intermediate KV chunk in one batched Metal submission.
                let mut pairs = Vec::with_capacity(cache.layers.len() * 2);
                for lc in &cache.layers {
                    if let Ok((k, v)) = match lc {
                        crate::kv_cache::LayerCache::Full(f) => f.keys_and_values(),
                        crate::kv_cache::LayerCache::Sliding(s) => s.keys_and_values(),
                    } {
                        pairs.push(k);
                        pairs.push(v);
                    }
                }
                mlx_rs::transforms::eval(pairs.iter())?;
            }
            pos = end;
        }

        let first_logits = last_logits.expect("prompt_ids was non-empty");
        let first_id = sample_with_optional_grammar(&first_logits, params.temperature, None)?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut generated_ids = Vec::with_capacity(params.max_tokens);
        let mut committed_text = String::new();
        let mut finish_reason = "length".to_string();
        generated_ids.push(first_id);

        let decoded = self.decode_tokens(&generated_ids)?;
        let delta = next_utf8_delta(&decoded, &mut committed_text);
        let keep_going = on_token(first_id, &delta);

        let t_decode = Instant::now();
        if stop_ids.contains(&first_id) {
            finish_reason = "stop".to_string();
        } else if !keep_going {
            finish_reason = "cancelled".to_string();
        } else {
            let mut cur_id = first_id;
            for _ in 1..params.max_tokens {
                let x_step = Array::from_slice(&[cur_id as i32], &[1, 1]);
                let logits = self.model.forward(&x_step, &mut cache)?;
                let step_logits = logits.index((0, 0, ..));
                let next_id = sample_with_optional_grammar(&step_logits, params.temperature, None)?;
                generated_ids.push(next_id);

                let decoded = self.decode_tokens(&generated_ids)?;
                let delta = next_utf8_delta(&decoded, &mut committed_text);
                let keep = on_token(next_id, &delta);

                cur_id = next_id;
                if stop_ids.contains(&next_id) {
                    finish_reason = "stop".to_string();
                    break;
                }
                if !keep {
                    finish_reason = "cancelled".to_string();
                    break;
                }
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;

        // Flush any trailing incomplete UTF-8 replacement bytes if generation stopped mid-codepoint.
        let final_decoded = self.decode_tokens(&generated_ids)?;
        if final_decoded.len() > committed_text.len()
            && final_decoded.is_char_boundary(committed_text.len())
        {
            let tail = &final_decoded[committed_text.len()..];
            if !tail.is_empty() {
                let _ = on_token(0, tail);
            }
            committed_text = final_decoded;
        }

        let cache_bytes = cache.nbytes();
        let prompt_len = prompt_ids.len().max(1);
        let prefill_tok_s = if prefill_ms > 0.0 {
            (prompt_len as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if generated_ids.len() > 1 && decode_ms > 0.0 {
            ((generated_ids.len() - 1) as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        Ok(GenerateResult {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated_ids.len(),
            cache_hit_tokens: 0,
            generated_ids,
            text: committed_text,
            prefill_ms,
            decode_ms,
            prefill_tok_s,
            decode_tok_s,
            cache_bytes,
            finish_reason,
            grammar_masked_steps: 0,
            grammar_avg_mask_us: 0.0,
            ff_tokens_skipped: 0,
            spec_drafted: 0,
            spec_accepted: 0,
        })
    }
}

/// Computes the next valid UTF-8 streaming delta while holding back trailing `\u{FFFD}`
/// sequences so multi-byte characters split across BPE tokens are never dropped.
pub(crate) fn next_utf8_delta(decoded: &str, committed: &mut String) -> String {
    if decoded.ends_with('\u{FFFD}') {
        return String::new();
    }
    if decoded.len() >= committed.len() && decoded.is_char_boundary(committed.len()) {
        let delta = decoded[committed.len()..].to_string();
        committed.clear();
        committed.push_str(decoded);
        delta
    } else {
        committed.clear();
        committed.push_str(decoded);
        String::new()
    }
}

pub(crate) fn sample_with_optional_grammar(
    logits: &Array,
    temperature: f32,
    grammar: Option<&mut TwoStageGrammar>,
) -> Result<u32> {
    if let Some(g) = grammar
        && g.is_active()
    {
        // Kick off Metal GPU forward evaluation BEFORE CPU `llguidance` mask computation so
        // mask construction overlaps 100% with the Metal GPU pass instead of idling the GPU.
        let logits_f32 = logits.as_dtype(Dtype::Float32)?;
        let _ = mlx_rs::transforms::async_eval([&logits_f32]);
        if let Some(mask) = g.compute_mask()? {
            logits_f32.eval()?;
            return crate::grammar::sample_with_bitmask(
                logits_f32.as_slice::<f32>(),
                &mask,
                temperature,
            );
        }
        let next_arr = sample_token(&logits_f32, temperature)?;
        next_arr.eval()?;
        return Ok(next_arr.item_cast());
    }
    let next_arr = sample_token(logits, temperature)?;
    next_arr.eval()?;
    Ok(next_arr.item_cast())
}

pub(crate) fn sample_token(logits: &Array, temperature: f32) -> Result<Array> {
    if !temperature.is_finite() || temperature <= 0.0 {
        Ok(ops::indexing::argmax(logits, None)?)
    } else {
        let logits_f32 = logits.as_dtype(Dtype::Float32)?;
        let inv_temp = Array::from_f32(1.0 / temperature);
        let scaled = logits_f32.multiply(&inv_temp)?;
        Ok(mlx_rs::random::categorical(&scaled, None, None, None)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_token_treats_nan_and_non_positive_temperature_as_greedy() {
        let logits = Array::from_slice(&[0.1f32, 5.0, 2.0, -1.0], &[4]);
        for temp in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            let tok = sample_token(&logits, temp).unwrap();
            tok.eval().unwrap();
            assert_eq!(tok.item_cast::<u32>(), 1, "temp={temp}");
        }
    }

    #[test]
    fn next_utf8_delta_holds_back_split_multibyte_codepoints() {
        let mut committed = String::new();
        assert_eq!(next_utf8_delta("hi \u{FFFD}", &mut committed), "");
        assert_eq!(committed, "");
        assert_eq!(next_utf8_delta("hi 🚀", &mut committed), "hi 🚀");
        assert_eq!(committed, "hi 🚀");
        assert_eq!(next_utf8_delta("hi 🚀!", &mut committed), "!");
    }
}

use crate::chat::{ChatTemplate, MuseStreamParser, ParsedEvent};
use crate::grammar::{apply_mask_to_logits, sample_masked_logits, GrammarFactory, TwoStageGrammar};
use crate::model::MuseGlimmer;
use crate::prefix_cache::PrefixCache;
use anyhow::{Context, Result};
use mlx_rs::{
    ops::{self, indexing::IndexOp},
    Array, Dtype,
};
use serde::Serialize;
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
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
}

pub struct Engine {
    pub model: MuseGlimmer,
    pub tokenizer: Arc<Tokenizer>,
    pub chat_template: Option<ChatTemplate>,
    pub grammar_factory: Option<GrammarFactory>,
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
        let eos = model.config.eos_token_ids.first().copied().unwrap_or(200001);
        let grammar_factory = match GrammarFactory::from_model_dir(dir, tokenizer.clone(), eos) {
            Ok(gf) => Some(gf),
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

    /// Generate tokens from pre-tokenized `prompt_ids` (no prefix cache; used for parity & CLI).
    pub fn generate_ids<F>(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        mut on_token: F,
    ) -> Result<GenerateResult>
    where
        F: FnMut(u32, &str) -> bool,
    {
        let cancel = Arc::new(AtomicBool::new(false));
        self.generate_ids_cached(
            prompt_ids,
            params,
            None,
            None,
            false,
            None,
            cancel,
            |tok, raw_delta, _parsed| on_token(tok, raw_delta),
        )
    }

    /// Full streaming generation with optional LRU prefix cache, chunked prefill,
    /// two-stage `llguidance` constrained decoding, incremental Muse Glimmer parsing,
    /// and cooperative cancellation.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_ids_cached<F>(
        &self,
        prompt_ids: &[u32],
        params: &GenerateParams,
        mut prefix_cache: Option<&mut PrefixCache>,
        session_key: Option<&str>,
        parse_muse_channels: bool,
        mut grammar: Option<TwoStageGrammar>,
        cancel: Arc<AtomicBool>,
        mut on_step: F,
    ) -> Result<GenerateResult>
    where
        F: FnMut(u32, &str, Vec<ParsedEvent>) -> bool,
    {
        anyhow::ensure!(!prompt_ids.is_empty(), "prompt_ids must not be empty");
        let stop_ids: &[u32] = if params.stop_token_ids.is_empty() {
            &self.model.config.eos_token_ids
        } else {
            &params.stop_token_ids
        };

        let (mut cache, cache_hit_tokens) = match prefix_cache.as_deref_mut() {
            Some(pc) => pc
                .checkout(session_key, prompt_ids)
                .unwrap_or_else(|| (self.model.make_cache(), 0)),
            None => (self.model.make_cache(), 0),
        };

        let uncached = &prompt_ids[cache_hit_tokens..];
        let step_size = params.prefill_step_size.max(1);

        // Chunked prefill for memory stability on 32K+ prompts
        let t_prefill = Instant::now();
        let mut last_logits: Option<Array> = None;
        let mut pos = 0;
        while pos < uncached.len() {
            if cancel.load(Ordering::Relaxed) {
                return Ok(GenerateResult {
                    prompt_tokens: prompt_ids.len(),
                    completion_tokens: 0,
                    cache_hit_tokens,
                    generated_ids: Vec::new(),
                    text: String::new(),
                    prefill_ms: t_prefill.elapsed().as_secs_f64() * 1000.0,
                    decode_ms: 0.0,
                    prefill_tok_s: 0.0,
                    decode_tok_s: 0.0,
                    cache_bytes: cache.nbytes(),
                    finish_reason: "cancelled".to_string(),
                    grammar_masked_steps: 0,
                    grammar_avg_mask_us: 0.0,
                    ff_tokens_skipped: 0,
                });
            }
            let end = (pos + step_size).min(uncached.len());
            let chunk_i32: Vec<i32> = uncached[pos..end].iter().map(|&id| id as i32).collect();
            let x = Array::from_slice(&chunk_i32, &[1, chunk_i32.len() as i32]);
            let logits = self.model.forward(&x, &mut cache)?;
            if end == uncached.len() {
                last_logits = Some(logits.index((0, (chunk_i32.len() - 1) as i32, ..)));
            } else {
                // Materialize intermediate KV chunk so graph stays bounded on long prompts
                for lc in &cache.layers {
                    if let Ok((k, v)) = match lc {
                        crate::kv_cache::LayerCache::Full(f) => f.keys_and_values(),
                        crate::kv_cache::LayerCache::Sliding(s) => s.keys_and_values(),
                    } {
                        k.eval()?;
                        v.eval()?;
                    }
                }
            }
            pos = end;
        }

        let first_logits = last_logits.expect("uncached slice was non-empty");
        let first_id = sample_with_optional_grammar(
            &first_logits,
            params.temperature,
            grammar.as_mut(),
        )?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        let mut generated_ids = Vec::with_capacity(params.max_tokens);
        let mut prev_decoded = String::new();
        let mut parser = if parse_muse_channels {
            Some(MuseStreamParser::new(false))
        } else {
            None
        };

        let mut finish_reason = "length".to_string();
        generated_ids.push(first_id);

        let need_raw_decode = parse_muse_channels || grammar.is_some();
        let decode_fn = |ids: &[u32]| -> Result<String> {
            if need_raw_decode {
                self.decode_raw(ids)
            } else {
                self.decode_tokens(ids)
            }
        };

        let decoded = decode_fn(&generated_ids)?;
        let delta = &decoded[prev_decoded.len().min(decoded.len())..];
        if let Some(g) = grammar.as_mut() {
            let _ = g.on_token(first_id, delta);
        }
        let parsed = parser.as_mut().map(|p| p.push(delta)).unwrap_or_default();
        let keep_going = on_step(first_id, delta, parsed);
        prev_decoded = decoded;

        let t_decode = Instant::now();
        if stop_ids.contains(&first_id) {
            finish_reason = "stop".to_string();
        } else if !keep_going || cancel.load(Ordering::Relaxed) {
            finish_reason = "cancelled".to_string();
        } else {
            let mut cur_id = first_id;
            for _ in 1..params.max_tokens {
                if cancel.load(Ordering::Relaxed) {
                    finish_reason = "cancelled".to_string();
                    break;
                }
                let x_step = Array::from_slice(&[cur_id as i32], &[1, 1]);
                let logits = self.model.forward(&x_step, &mut cache)?;
                let step_logits = logits.index((0, 0, ..));
                let next_id = sample_with_optional_grammar(
                    &step_logits,
                    params.temperature,
                    grammar.as_mut(),
                )?;
                generated_ids.push(next_id);

                let decoded = decode_fn(&generated_ids)?;
                let delta = if decoded.len() >= prev_decoded.len()
                    && decoded.is_char_boundary(prev_decoded.len())
                {
                    &decoded[prev_decoded.len()..]
                } else {
                    ""
                };
                if let Some(g) = grammar.as_mut() {
                    let _ = g.on_token(next_id, delta);
                }
                let parsed = parser.as_mut().map(|p| p.push(delta)).unwrap_or_default();
                let keep = on_step(next_id, delta, parsed);
                prev_decoded = decoded;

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

        if let Some(p) = parser.as_mut() {
            let tail = p.flush();
            if !tail.is_empty() {
                let _ = on_step(0, "", tail);
            }
        }

        let cache_bytes = cache.nbytes();
        // Store the populated prompt+completion KV cache (except the very last generated token,
        // which wasn't fed back through forward() yet).
        if let Some(pc) = prefix_cache {
            let mut cached_tokens = Vec::with_capacity(prompt_ids.len() + generated_ids.len());
            cached_tokens.extend_from_slice(prompt_ids);
            if generated_ids.len() > 1 {
                cached_tokens.extend_from_slice(&generated_ids[..generated_ids.len() - 1]);
            }
            if cached_tokens.len() == cache.offset() as usize {
                let key = session_key
                    .map(str::to_owned)
                    .unwrap_or_else(|| format!("anon-{}", uuid::Uuid::now_v7()));
                pc.store(key, cached_tokens, cache);
            }
        }

        let uncached_len = uncached.len().max(1);
        let prefill_tok_s = if prefill_ms > 0.0 {
            (uncached_len as f64) / (prefill_ms / 1000.0)
        } else {
            0.0
        };
        let decode_tok_s = if generated_ids.len() > 1 && decode_ms > 0.0 {
            ((generated_ids.len() - 1) as f64) / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let (grammar_masked_steps, grammar_avg_mask_us, ff_tokens_skipped) = match &grammar {
            Some(g) if g.masked_steps > 0 => (
                g.masked_steps,
                g.total_mask_us as f64 / g.masked_steps as f64,
                g.ff_tokens_skipped,
            ),
            Some(g) => (0, 0.0, g.ff_tokens_skipped),
            None => (0, 0.0, 0),
        };

        Ok(GenerateResult {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: generated_ids.len(),
            cache_hit_tokens,
            generated_ids,
            text: prev_decoded,
            prefill_ms,
            decode_ms,
            prefill_tok_s,
            decode_tok_s,
            cache_bytes,
            finish_reason,
            grammar_masked_steps,
            grammar_avg_mask_us,
            ff_tokens_skipped,
        })
    }
}

fn sample_with_optional_grammar(
    logits: &Array,
    temperature: f32,
    grammar: Option<&mut TwoStageGrammar>,
) -> Result<u32> {
    if let Some(g) = grammar {
        if let Some(mask) = g.compute_mask()? {
            let logits_f32 = logits.as_dtype(Dtype::Float32)?;
            logits_f32.eval()?;
            let mut host = logits_f32.as_slice::<f32>().to_vec();
            apply_mask_to_logits(&mut host, &mask);
            return Ok(sample_masked_logits(&host, temperature));
        }
    }
    let next_arr = sample_token(logits, temperature)?;
    next_arr.eval()?;
    Ok(next_arr.item_cast())
}

fn sample_token(logits: &Array, temperature: f32) -> Result<Array> {
    if temperature <= 0.0 {
        Ok(ops::indexing::argmax(logits, None)?)
    } else {
        let inv_temp = Array::from_f32(1.0 / temperature).as_dtype(logits.dtype())?;
        let scaled = logits.multiply(&inv_temp)?;
        Ok(mlx_rs::random::categorical(&scaled, None, None, None)?)
    }
}

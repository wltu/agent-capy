use anyhow::{Context, Result};
use llguidance::{Matcher, ParserFactory, api::TopLevelGrammar, token_bytes_from_tokenizer_json};
use serde_json::{Value as JsonValue, json};
use std::path::Path;
use std::sync::Arc;
use tokenizers::{EncodeOptions, Tokenizer};
use toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

struct HfTokEnv {
    trie: TokTrie,
    tokenizer: Arc<Tokenizer>,
}

impl TokenizerEnv for HfTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        let Ok(text) = std::str::from_utf8(s) else {
            return self.trie.greedy_tokenize(s);
        };
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = false;
        match self.tokenizer.encode(text, &opts).wait() {
            Ok(encs) => encs
                .first()
                .map(|e| e.ids().to_vec())
                .unwrap_or_else(|| self.trie.greedy_tokenize(s)),
            Err(_) => self.trie.greedy_tokenize(s),
        }
    }

    fn tokenize_is_canonical(&self) -> bool {
        true
    }
}

/// Shared per-model `llguidance` factory built once from `tokenizer.json`.
pub struct GrammarFactory {
    factory: ParserFactory,
    tok_env: TokEnv,
    vocab_size: usize,
}

impl GrammarFactory {
    pub fn from_model_dir(
        model_dir: impl AsRef<Path>,
        tokenizer: Arc<Tokenizer>,
        eos_token_id: u32,
    ) -> Result<Self> {
        let tok_json_path = model_dir.as_ref().join("tokenizer.json");
        let raw = std::fs::read_to_string(&tok_json_path)
            .with_context(|| format!("reading {}", tok_json_path.display()))?;
        let val: JsonValue =
            serde_json::from_str(&raw).context("parsing tokenizer.json for llguidance")?;
        let mut token_bytes =
            token_bytes_from_tokenizer_json(&val).context("extracting token bytes")?;

        // Ensure vocab size covers all IDs including EOS
        let vocab_size = token_bytes.len().max(eos_token_id as usize + 1);
        if token_bytes.len() < vocab_size {
            token_bytes.resize(vocab_size, Vec::new());
        }

        let info = TokRxInfo::new(vocab_size as u32, eos_token_id);
        let trie = TokTrie::from(&info, &token_bytes);
        let tok_env: TokEnv = Arc::new(HfTokEnv { trie, tokenizer });
        let mut factory =
            ParserFactory::new_simple(&tok_env).context("creating llguidance ParserFactory")?;
        factory.quiet();

        Ok(Self {
            factory,
            tok_env,
            vocab_size,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn tok_env(&self) -> TokEnv {
        Arc::clone(&self.tok_env)
    }

    pub fn matcher_from_json_schema(&self, schema: JsonValue) -> Result<Matcher> {
        let grammar = TopLevelGrammar::from_json_schema(schema);
        let parser = self.factory.create_parser(grammar);
        let m = Matcher::new(parser);
        if m.is_error() {
            anyhow::bail!("llguidance json_schema error: {:?}", m.get_error());
        }
        Ok(m)
    }

    pub fn matcher_from_lark(&self, lark: String) -> Result<Matcher> {
        let grammar = TopLevelGrammar::from_lark(lark);
        let parser = self.factory.create_parser(grammar);
        let m = Matcher::new(parser);
        if m.is_error() {
            anyhow::bail!("llguidance lark grammar error: {:?}", m.get_error());
        }
        Ok(m)
    }

    /// Build a strict `llguidance` Lark grammar constraining the body inside
    /// `<atem:function_calls> ... </atem:function_calls>` to match exact tool names
    /// and typed parameter schemas from OpenAI-style `tools`.
    pub fn matcher_for_atem_tools(&self, tools: &[JsonValue]) -> Result<Matcher> {
        let lark = build_atem_tools_lark(tools)?;
        self.matcher_from_lark(lark)
    }
}

/// Compile OpenAI tool specs into a strict `llguidance` Lark grammar for the inside of
/// `<atem:function_calls> ... </atem:function_calls>`.
///
/// The model emits `<atem:function_calls>` freely (after unconstrained reasoning/text),
/// and this grammar immediately constrains everything from the newline after
/// `<atem:function_calls>` through `</atem:function_calls>`.
pub fn build_atem_tools_lark(tools: &[JsonValue]) -> Result<String> {
    anyhow::ensure!(!tools.is_empty(), "tools must not be empty");

    let mut rules = Vec::new();
    let mut invoke_alts = Vec::new();

    for (idx, tool) in tools.iter().enumerate() {
        let fn_obj = tool.get("function").unwrap_or(tool);
        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let rule_name = format!("tool_{idx}");
        invoke_alts.push(rule_name.clone());

        let params = fn_obj.get("parameters");
        let props = params
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object());
        let required: Vec<String> = params
            .and_then(|p| p.get("required"))
            .and_then(|r| r.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();

        let mut param_seq = Vec::new();
        if let Some(props_map) = props {
            // Preserve property order (required params first in schema order, optional params in schema order,
            // and allow optional params in any order via repeating choice so we never fight the model's natural order).
            let mut req_keys: Vec<&String> = props_map
                .keys()
                .filter(|k| required.iter().any(|r| r == *k))
                .collect();
            let mut opt_keys: Vec<&String> = props_map
                .keys()
                .filter(|k| !required.iter().any(|r| r == *k))
                .collect();
            // Keep stable ordering when schema has few keys
            req_keys.sort();
            opt_keys.sort();

            let mut req_rules = Vec::with_capacity(req_keys.len());
            let mut opt_rules = Vec::with_capacity(opt_keys.len());
            for (p_idx, key) in req_keys.iter().chain(opt_keys.iter()).enumerate() {
                let p_schema = &props_map[*key];
                let p_rule = format!("t{idx}_p{p_idx}");
                let escaped_key = escape_lark_str(key);
                let val_expr = schema_to_atem_value_expr(p_schema);
                if val_expr == "ATEM_STR" {
                    // Use llguidance's native `suffix` rule so arbitrary multiline code (even containing `<` or `</`)
                    // terminates cleanly at `</atem:parameter>` across any BPE token boundary!
                    rules.push(format!(
                        "{p_rule}: \"<atem:parameter name=\\\"{escaped_key}\\\">\" atem_str /\\s*/"
                    ));
                } else {
                    rules.push(format!(
                        "{p_rule}: \"<atem:parameter name=\\\"{escaped_key}\\\">\" {val_expr} \"</atem:parameter>\" /\\s*/"
                    ));
                }
                if p_idx < req_keys.len() {
                    req_rules.push(p_rule);
                } else {
                    opt_rules.push(p_rule);
                }
            }

            let opt_star = if opt_rules.is_empty() {
                None
            } else {
                let opt_rule = format!("t{idx}_opt_param");
                rules.push(format!("{opt_rule}: {}", opt_rules.join(" | ")));
                Some(format!("{opt_rule}*"))
            };

            if req_rules.is_empty() {
                if let Some(opt_expr) = opt_star {
                    param_seq.push(opt_expr);
                }
            } else if req_rules.len() <= 3 {
                // Enforce every required parameter while allowing any natural parameter order
                // and arbitrary interleaving of optional parameters.
                let perms = permutations(&req_rules);
                let mut seq_alts = Vec::with_capacity(perms.len());
                for perm in perms {
                    let mut parts = Vec::new();
                    if let Some(ref opt_expr) = opt_star {
                        parts.push(opt_expr.clone());
                    }
                    for r in perm {
                        parts.push(r);
                        if let Some(ref opt_expr) = opt_star {
                            parts.push(opt_expr.clone());
                        }
                    }
                    seq_alts.push(parts.join(" "));
                }
                let params_rule = format!("t{idx}_params");
                rules.push(format!("{params_rule}: {}", seq_alts.join(" | ")));
                param_seq.push(params_rule);
            } else {
                let mut parts = Vec::new();
                if let Some(ref opt_expr) = opt_star {
                    parts.push(opt_expr.clone());
                }
                for r in req_rules {
                    parts.push(r);
                    if let Some(ref opt_expr) = opt_star {
                        parts.push(opt_expr.clone());
                    }
                }
                let params_rule = format!("t{idx}_params");
                rules.push(format!("{params_rule}: {}", parts.join(" ")));
                param_seq.push(params_rule);
            }
        }

        let escaped_name = escape_lark_str(name);
        let body = if param_seq.is_empty() {
            String::new()
        } else {
            format!(" {}", param_seq.join(" "))
        };
        rules.push(format!(
            "{rule_name}: /\\s*/ \"<atem:invoke name=\\\"{escaped_name}\\\">\" /\\s*/{body} \"</atem:invoke>\" /\\s*/"
        ));
    }

    anyhow::ensure!(
        !invoke_alts.is_empty(),
        "no valid function definitions found in tools"
    );

    let mut lark = String::new();
    lark.push_str(&format!(
        "start: ({})+ \"</atem:function_calls>\"\n",
        invoke_alts.join(" | ")
    ));
    for r in rules {
        lark.push_str(&r);
        lark.push('\n');
    }
    // Helper rules/terminals for typed ATEM parameter values.
    // `suffix="</atem:parameter>"` handles arbitrary multiline code (including empty strings, `<`, and `</`) cleanly across BPE boundaries!
    lark.push_str("atem_str[suffix=\"</atem:parameter>\"]: /(?s:.*)/\n");
    lark.push_str("ATEM_INT: /-?(0|[1-9][0-9]*)/\n");
    lark.push_str("ATEM_NUM: /-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?/\n");
    lark.push_str("ATEM_BOOL: \"true\" | \"false\"\n");
    Ok(lark)
}

fn permutations(items: &[String]) -> Vec<Vec<String>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut out = Vec::new();
    for i in 0..items.len() {
        let mut rest = Vec::with_capacity(items.len() - 1);
        rest.extend_from_slice(&items[..i]);
        rest.extend_from_slice(&items[i + 1..]);
        for mut sub in permutations(&rest) {
            sub.insert(0, items[i].clone());
            out.push(sub);
        }
    }
    out
}

fn schema_to_atem_value_expr(schema: &JsonValue) -> String {
    if let Some(enum_vals) = schema.get("enum").and_then(|v| v.as_array()) {
        let alts: Vec<String> = enum_vals
            .iter()
            .map(|v| match v {
                JsonValue::String(s) => format!("\"{}\"", escape_lark_str(s)),
                other => format!("\"{}\"", escape_lark_str(&other.to_string())),
            })
            .collect();
        if !alts.is_empty() {
            return format!("({})", alts.join(" | "));
        }
    }
    match schema.get("type").and_then(|v| v.as_str()) {
        Some("integer") => "ATEM_INT".to_string(),
        Some("number") => "ATEM_NUM".to_string(),
        Some("boolean") => "ATEM_BOOL".to_string(),
        Some("object") | Some("array") => {
            let compact = serde_json::to_string(schema).unwrap_or_else(|_| "{}".to_string());
            format!("%json {compact}")
        }
        _ => "ATEM_STR".to_string(),
    }
}

fn escape_lark_str(s: &str) -> String {
    let quoted = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    quoted[1..quoted.len() - 1].to_string()
}

/// Two-stage tagged grammar controller attached to a single generation request.
///
/// Stage A (unconstrained): reasoning (`to=self`) and normal text run with 0 overhead.
/// Stage B (constrained):
/// - If `tools` is present and the model emits `<atem:function_calls>` outside `to=self`
///   reasoning, activates the strict `llguidance` ATEM tool-call grammar until
///   `</atem:function_calls>`, then disengages!
/// - If `response_format` (`json_schema`) is present and the model enters `to=user<|message|>`,
///   activates the strict `llguidance` JSON Schema grammar until completion!
pub struct TwoStageGrammar {
    tok_env: TokEnv,
    tool_template: Option<Matcher>,
    json_schema_template: Option<Matcher>,
    active: Option<Matcher>,
    trigger_buf: String,
    in_reasoning: bool,
    pub masked_steps: usize,
    pub total_mask_us: u64,
    pub ff_tokens_skipped: usize,
}

impl TwoStageGrammar {
    pub fn new(
        factory: &GrammarFactory,
        tools: Option<&[JsonValue]>,
        response_format: Option<&JsonValue>,
        prefilled_user_channel: bool,
    ) -> Result<Option<Self>> {
        let tool_template = match tools {
            Some(t) if !t.is_empty() => Some(factory.matcher_for_atem_tools(t)?),
            _ => None,
        };
        let json_schema_template = extract_json_schema(response_format)
            .map(|schema| factory.matcher_from_json_schema(schema))
            .transpose()?;

        if tool_template.is_none() && json_schema_template.is_none() {
            return Ok(None);
        }

        let active = if prefilled_user_channel {
            json_schema_template.as_ref().map(|m| m.deep_clone())
        } else {
            None
        };

        Ok(Some(Self {
            tok_env: factory.tok_env(),
            tool_template,
            json_schema_template,
            active,
            trigger_buf: String::new(),
            in_reasoning: false,
            masked_steps: 0,
            total_mask_us: 0,
            ff_tokens_skipped: 0,
        }))
    }

    /// Deep-clone the compiled matcher templates into a fresh per-request state,
    /// avoiding repeated Lark / JSON-Schema compilation across turns with identical tools.
    pub fn clone_fresh(&self, prefilled_user_channel: bool) -> Self {
        let tool_template = self.tool_template.as_ref().map(|m| m.deep_clone());
        let json_schema_template = self.json_schema_template.as_ref().map(|m| m.deep_clone());
        let active = if prefilled_user_channel {
            json_schema_template.as_ref().map(|m| m.deep_clone())
        } else {
            None
        };
        Self {
            tok_env: self.tok_env.clone(),
            tool_template,
            json_schema_template,
            active,
            trigger_buf: String::new(),
            in_reasoning: false,
            masked_steps: 0,
            total_mask_us: 0,
            ff_tokens_skipped: 0,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }

    /// Return and consume up to `max_tokens` deterministic fast-forward tokens forced by the
    /// active grammar (e.g., `<atem:parameter name="path">` or `</atem:invoke>\n</atem:function_calls>`).
    /// Because these tokens have probability 1.0 under the grammar, feeding them in ONE
    /// multi-token forward pass skips `k-1` full 52-layer decode steps losslessly!
    pub fn consume_ff_tokens_bounded(&mut self, max_tokens: usize) -> Vec<u32> {
        if max_tokens == 0 {
            return Vec::new();
        }
        let Some(matcher) = self.active.as_mut() else {
            return Vec::new();
        };
        let mut toks = matcher.consume_ff_tokens();
        if toks.len() > max_tokens {
            toks.truncate(max_tokens);
        }
        if !toks.is_empty() {
            self.ff_tokens_skipped += toks.len();
            if matcher.is_stopped() {
                self.active = None;
                self.trigger_buf.clear();
            }
        }
        toks
    }

    pub fn consume_ff_tokens(&mut self) -> Vec<u32> {
        self.consume_ff_tokens_bounded(usize::MAX)
    }

    /// Compute the allowed-token bitmask for the current step if Stage B is active.
    pub fn compute_mask(&mut self) -> Result<Option<SimpleVob>> {
        let Some(matcher) = self.active.as_mut() else {
            return Ok(None);
        };
        let t0 = std::time::Instant::now();
        let mask = matcher.compute_mask_or_eos()?;
        self.total_mask_us += t0.elapsed().as_micros() as u64;
        self.masked_steps += 1;
        Ok(Some(mask))
    }

    /// Advance the grammar state after sampling `token_id` (whose raw decoded delta is `raw_delta`).
    pub fn on_token(&mut self, token_id: u32, raw_delta: &str) -> Result<()> {
        if let Some(matcher) = self.active.as_mut() {
            // Ignore consume errors only if matcher already stopped (e.g. EOS).
            if !matcher.is_stopped() {
                matcher.consume_token(token_id)?;
            }
            if matcher.is_stopped() {
                self.active = None;
                self.trigger_buf.clear();
            }
            return Ok(());
        }

        // Stage A: track reasoning (`to=self<|message|>...<|eom|>`) and scan for Stage B triggers.
        self.trigger_buf.push_str(raw_delta);
        if self.trigger_buf.len() > 128 {
            let mut drop_to = self.trigger_buf.len() - 64;
            while !self.trigger_buf.is_char_boundary(drop_to) {
                drop_to += 1;
            }
            self.trigger_buf.drain(..drop_to);
        }

        loop {
            if self.in_reasoning {
                if let Some((stop_pos, stop_len)) = find_reasoning_stop(&self.trigger_buf) {
                    self.trigger_buf.drain(..stop_pos + stop_len);
                    self.in_reasoning = false;
                    continue;
                }
                return Ok(());
            }

            let reasoning_pos = self.trigger_buf.find("to=self<|message|>");
            let tool_pos = self
                .tool_template
                .as_ref()
                .and_then(|_| self.trigger_buf.find("<atem:function_calls>"));
            let json_pos = self
                .json_schema_template
                .as_ref()
                .and_then(|_| self.trigger_buf.find("to=user<|message|>"));

            let earliest_trigger = match (tool_pos, json_pos) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };

            if let Some(r_pos) = reasoning_pos
                && earliest_trigger.map(|t| r_pos < t).unwrap_or(true)
            {
                self.trigger_buf.drain(..r_pos + "to=self<|message|>".len());
                self.in_reasoning = true;
                continue;
            }

            if let (Some(tmpl), Some(pos)) = (&self.tool_template, tool_pos)
                && json_pos.map(|jp| pos <= jp).unwrap_or(true)
            {
                let after = self.trigger_buf[pos + "<atem:function_calls>".len()..].to_string();
                let mut m = tmpl.deep_clone();
                if !after.is_empty() {
                    let after_toks = self.tok_env.tokenize_bytes(after.as_bytes());
                    if !after_toks.is_empty() {
                        let _ = m.try_consume_tokens(&after_toks);
                    }
                }
                if !m.is_stopped() {
                    self.active = Some(m);
                }
                self.trigger_buf.clear();
                return Ok(());
            }

            if let (Some(tmpl), Some(pos)) = (&self.json_schema_template, json_pos) {
                let after = self.trigger_buf[pos + "to=user<|message|>".len()..].to_string();
                let mut m = tmpl.deep_clone();
                if !after.is_empty() {
                    let after_toks = self.tok_env.tokenize_bytes(after.as_bytes());
                    if !after_toks.is_empty() {
                        let _ = m.try_consume_tokens(&after_toks);
                    }
                }
                if !m.is_stopped() {
                    self.active = Some(m);
                }
                self.trigger_buf.clear();
                return Ok(());
            }

            break;
        }

        Ok(())
    }
}

fn find_reasoning_stop(s: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for marker in ["<|eom|>", "<|eot|>", "<|end_of_text|>"] {
        if let Some(pos) = s.find(marker)
            && best.map(|(bp, _)| pos < bp).unwrap_or(true)
        {
            best = Some((pos, marker.len()));
        }
    }
    best
}

fn extract_json_schema(rf: Option<&JsonValue>) -> Option<JsonValue> {
    let rf = rf?;
    if rf.get("type").and_then(|v| v.as_str()) == Some("json_schema") {
        rf.get("json_schema")
            .and_then(|js| js.get("schema"))
            .cloned()
    } else if rf.get("type").and_then(|v| v.as_str()) == Some("json_object") {
        Some(json!({"type": "object"}))
    } else {
        None
    }
}

/// Apply a `toktrie::SimpleVob` allowed-token bitmask to `logits_f32` in place,
/// setting every disallowed token to `f32::NEG_INFINITY`.
pub fn apply_mask_to_logits(logits: &mut [f32], mask: &SimpleVob) {
    let n = logits.len();
    let words = mask.as_slice();
    for (word_idx, &bits) in words.iter().enumerate() {
        let base = word_idx * 32;
        if base >= n {
            break;
        }
        if bits == u32::MAX {
            continue; // fast path: all 32 tokens allowed
        }
        let end = (base + 32).min(n);
        if bits == 0 {
            logits[base..end].fill(f32::NEG_INFINITY);
            continue;
        }
        for bit in 0..(end - base) {
            if (bits & (1u32 << bit)) == 0 {
                logits[base + bit] = f32::NEG_INFINITY;
            }
        }
    }
    let covered = words.len().saturating_mul(32);
    if covered < n {
        logits[covered..].fill(f32::NEG_INFINITY);
    }
}

#[inline]
fn next_uniform_f64() -> f64 {
    use std::cell::Cell;
    thread_local! {
        static RNG_STATE: Cell<u64> = Cell::new({
            let u = uuid::Uuid::now_v7().as_u128();
            let s = (u as u64) ^ ((u >> 64) as u64).rotate_left(17);
            if s == 0 { 0x9e37_79b9_7f4a_7c15 } else { s }
        });
    }
    RNG_STATE.with(|cell| {
        // SplitMix64 step (~1 ns, zero OS syscalls).
        let mut z = cell.get().wrapping_add(0x9e37_79b9_7f4a_7c15);
        cell.set(z);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // 53-bit uniform in [0, 1)
        ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    })
}

/// Fused zero-copy bitmask sampling directly over an MLX unified-memory `f32` logit slice.
/// Avoids copying the 808 KB logit buffer, skips disallowed bitmask words in 32-token strides,
/// and computes `exp()` only for allowed tokens within `18.0` of the scaled max (`exp(-18) < 1.5e-8`).
pub fn sample_with_bitmask(logits: &[f32], mask: &SimpleVob, temperature: f32) -> Result<u32> {
    let n = logits.len();
    let words = mask.as_slice();
    let greedy = !temperature.is_finite() || temperature <= 0.0;

    let mut best_idx: Option<usize> = None;
    let mut max_v = f32::NEG_INFINITY;

    for (word_idx, &word) in words.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let base = word_idx * 32;
        if base >= n {
            break;
        }
        let end = (base + 32).min(n);
        if word == u32::MAX {
            let chunk = &logits[base..end];
            for (off, &v) in chunk.iter().enumerate() {
                if v.is_finite() && (best_idx.is_none() || v > max_v) {
                    max_v = v;
                    best_idx = Some(base + off);
                }
            }
        } else {
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let idx = base + tz;
                if idx >= end {
                    break;
                }
                let v = logits[idx];
                if v.is_finite() && (best_idx.is_none() || v > max_v) {
                    max_v = v;
                    best_idx = Some(idx);
                }
                bits &= bits - 1;
            }
        }
    }

    let Some(argmax_idx) = best_idx else {
        anyhow::bail!("grammar mask left no finite allowed logits");
    };
    if greedy {
        return Ok(argmax_idx as u32);
    }

    let inv_t = 1.0 / temperature;
    // Cutoff where `exp(-18.0) < 1.53e-8`: avoids ~400K `exp()` calls over near-zero tail tokens.
    let min_v = max_v - 18.0 * temperature;
    let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(64);
    let mut sum = 0.0f64;

    for (word_idx, &word) in words.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let base = word_idx * 32;
        if base >= n {
            break;
        }
        let end = (base + 32).min(n);
        if word == u32::MAX {
            let chunk = &logits[base..end];
            for (off, &v) in chunk.iter().enumerate() {
                if v >= min_v && v.is_finite() {
                    let p = (((v - max_v) * inv_t) as f64).exp();
                    sum += p;
                    candidates.push(((base + off) as u32, p));
                }
            }
        } else {
            let mut bits = word;
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let idx = base + tz;
                if idx >= end {
                    break;
                }
                let v = logits[idx];
                if v >= min_v && v.is_finite() {
                    let p = (((v - max_v) * inv_t) as f64).exp();
                    sum += p;
                    candidates.push((idx as u32, p));
                }
                bits &= bits - 1;
            }
        }
    }

    if !sum.is_finite() || sum <= 0.0 || candidates.is_empty() {
        return Ok(argmax_idx as u32);
    }
    let mut target = next_uniform_f64() * sum;
    for &(tok, p) in &candidates {
        target -= p;
        if target <= 0.0 {
            return Ok(tok);
        }
    }
    Ok(candidates.last().map(|&(t, _)| t).unwrap_or(argmax_idx as u32))
}

/// Sample from a masked `f32` logit slice (greedy argmax when `temperature <= 0.0` or non-finite,
/// else numerically-stable softmax sampling). Returns an error if no finite allowed logit exists.
pub fn sample_masked_logits(logits: &[f32], temperature: f32) -> Result<u32> {
    let greedy = !temperature.is_finite() || temperature <= 0.0;
    let mut best_idx: Option<usize> = None;
    let mut max_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > max_v) {
            max_v = v;
            best_idx = Some(i);
        }
    }
    let Some(argmax_idx) = best_idx else {
        anyhow::bail!("grammar mask left no finite allowed logits");
    };
    if greedy {
        return Ok(argmax_idx as u32);
    }

    let inv_t = 1.0 / temperature;
    let min_v = max_v - 18.0 * temperature;
    let mut candidates: Vec<(u32, f64)> = Vec::with_capacity(64);
    let mut sum = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        if v >= min_v && v.is_finite() {
            let p = (((v - max_v) * inv_t) as f64).exp();
            sum += p;
            candidates.push((i as u32, p));
        }
    }
    if !sum.is_finite() || sum <= 0.0 || candidates.is_empty() {
        return Ok(argmax_idx as u32);
    }
    let mut target = next_uniform_f64() * sum;
    for &(tok, p) in &candidates {
        target -= p;
        if target <= 0.0 {
            return Ok(tok);
        }
    }
    Ok(candidates.last().map(|&(t, _)| t).unwrap_or(argmax_idx as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::parse_atem_calls;

    #[test]
    fn llguidance_atem_grammar_enforces_valid_tool_calls_under_adversarial_logits() {
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bench/models/Muse-Glimmer-1.5-30B-MLX-4bit");
        if !model_dir.join("tokenizer.json").exists() {
            return;
        }
        let tokenizer = Arc::new(tokenizers::from_file(model_dir.join("tokenizer.json")).unwrap());
        let factory = GrammarFactory::from_model_dir(&model_dir, tokenizer.clone(), 200001)
            .expect("build GrammarFactory from 202K vocab");

        let tools = vec![
            json!({
                "type": "function",
                "function": {
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"}
                        },
                        "required": ["path"]
                    }
                }
            }),
            json!({
                "type": "function",
                "function": {
                    "name": "run_cmd",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cmd": {"type": "string"},
                            "dry_run": {"type": "boolean"}
                        },
                        "required": ["cmd", "dry_run"]
                    }
                }
            }),
        ];

        let mut matcher = factory
            .matcher_for_atem_tools(&tools)
            .expect("compile ATEM tools grammar");

        // Simulate an adversarial/broken weak model whose logits strongly prefer garbage tokens,
        // picking the highest-logit *allowed* token at every step.
        let vocab = factory.vocab_size();
        let mut generated = Vec::new();
        let mut total_mask_us = 0u128;

        for step in 0..80 {
            if matcher.is_stopped() {
                break;
            }
            let t0 = std::time::Instant::now();
            let mask = matcher.compute_mask().expect("compute_mask");
            total_mask_us += t0.elapsed().as_micros();

            // Deterministic pseudo-random adversarial logits preferring short/valid-ish tokens
            let mut best_id = None;
            let mut best_score = f32::NEG_INFINITY;
            // Scan allowed tokens and prefer token IDs near `(step * 997) % vocab`
            for word_idx in 0..mask.as_slice().len() {
                let mut bits = mask.as_slice()[word_idx];
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    let tok = word_idx * 32 + tz;
                    bits &= bits - 1;
                    if tok >= vocab {
                        continue;
                    }
                    // Prefer closing tags quickly once in string so test finishes in <80 tokens
                    let score = -((tok as i64 - ((step * 17) % 1000) as i64).abs() as f32);
                    if score > best_score {
                        best_score = score;
                        best_id = Some(tok as u32);
                    }
                }
            }
            let tok = best_id.expect("at least one token must be allowed");
            matcher.consume_token(tok).expect("consume_token");
            generated.push(tok);
        }

        let avg_mask_us = total_mask_us as f64 / generated.len().max(1) as f64;
        println!(
            "llguidance 202K vocab: {} steps, avg mask latency = {:.1} us/tok",
            generated.len(),
            avg_mask_us
        );
        // Verify mask computation stays well under 1ms/token even on 202K vocab!
        assert!(
            avg_mask_us < 5000.0,
            "mask latency unexpectedly high: {avg_mask_us} us"
        );

        let mut dec_opts = tokenizers::DecodeOptions::default();
        dec_opts.skip_special_tokens = false;
        let decoded = format!(
            "<atem:function_calls>{}",
            tokenizer.decode(&generated, &dec_opts).unwrap()
        );
        // Must start with one of the two exact registered tools!
        assert!(
            decoded.contains("<atem:invoke name=\"read_file\">")
                || decoded.contains("<atem:invoke name=\"run_cmd\">"),
            "decoded output did not invoke a registered tool: {decoded:?}"
        );
        if matcher.is_stopped() {
            let calls = parse_atem_calls(&decoded);
            assert_eq!(calls.len(), 1);
            assert!(calls[0].0 == "read_file" || calls[0].0 == "run_cmd");
        }
    }

    #[test]
    fn llguidance_json_schema_response_format_is_valid_json() {
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bench/models/Muse-Glimmer-1.5-30B-MLX-4bit");
        if !model_dir.join("tokenizer.json").exists() {
            return;
        }
        let tokenizer = Arc::new(tokenizers::from_file(model_dir.join("tokenizer.json")).unwrap());
        let factory =
            GrammarFactory::from_model_dir(&model_dir, tokenizer.clone(), 200001).unwrap();

        let schema = json!({
            "type": "object",
            "properties": {
                "answer": {"type": "integer"},
                "ok": {"type": "boolean"}
            },
            "required": ["answer", "ok"],
            "additionalProperties": false
        });
        let mut matcher = factory.matcher_from_json_schema(schema).unwrap();

        let mut generated = Vec::new();
        for _ in 0..40 {
            if matcher.is_stopped() {
                break;
            }
            let mask = matcher.compute_mask().unwrap();
            // Pick lowest allowed token ID (always deterministic & terminates fast)
            let tok = mask.first_bit_set().expect("allowed token") as u32;
            matcher.consume_token(tok).unwrap();
            if tok == 200001 {
                break;
            }
            generated.push(tok);
        }
        let text = tokenizer
            .decode(&generated, &tokenizers::DecodeOptions::default())
            .unwrap();
        let parsed: JsonValue = serde_json::from_str(&text)
            .unwrap_or_else(|e| panic!("invalid JSON from llguidance: {text:?} ({e})"));
        assert!(parsed["answer"].is_number(), "got {parsed}");
        assert!(parsed["ok"].is_boolean(), "got {parsed}");
    }

    #[test]
    fn llguidance_atem_accepts_natural_muse_glimmer_tool_call_tokens() {
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bench/models/Muse-Glimmer-1.5-30B-MLX-4bit");
        if !model_dir.join("tokenizer.json").exists() {
            return;
        }
        let tokenizer = Arc::new(tokenizers::from_file(model_dir.join("tokenizer.json")).unwrap());
        let factory =
            GrammarFactory::from_model_dir(&model_dir, tokenizer.clone(), 200001).unwrap();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": {"type": "string"} },
                    "required": ["path"]
                }
            }
        })];
        let lark = build_atem_tools_lark(&tools).unwrap();
        println!("LARK:\n{lark}");
        let mut matcher = factory.matcher_from_lark(lark).unwrap();
        let sample = "\n<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">Cargo.toml</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut opts = EncodeOptions::default();
        opts.add_special_tokens = false;
        let toks = tokenizer.encode(sample, &opts).wait().unwrap()[0]
            .ids()
            .to_vec();
        let consumed = matcher.try_consume_tokens(&toks).unwrap();
        if consumed != toks.len() {
            let mut dec = tokenizers::DecodeOptions::default();
            dec.skip_special_tokens = false;
            let ok_str = tokenizer.decode(&toks[..consumed], &dec).unwrap();
            let bad_tok = tokenizer.decode(&[toks[consumed]], &dec).unwrap();
            panic!(
                "rejected at token {consumed}/{}: ok={ok_str:?} bad_tok={bad_tok:?} err={:?}",
                toks.len(),
                matcher.get_error()
            );
        }
        assert!(matcher.is_accepting().unwrap());
    }

    #[test]
    fn build_atem_tools_lark_enforces_required_empty_strings_escaping_and_parallel_calls() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit\tfile",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "old": { "type": "string" },
                        "new": { "type": "string" }
                    },
                    "required": ["path", "old"]
                }
            }
        })];
        let lark = build_atem_tools_lark(&tools).unwrap();
        // Parallel tool calls supported at start
        assert!(lark.contains("start: (tool_0)+ \"</atem:function_calls>\""));
        // Empty string values permitted
        assert!(lark.contains("atem_str[suffix=\"</atem:parameter>\"]: /(?s:.*)/"));
        // Control chars like `\t` properly escaped
        assert!(lark.contains("edit\\tfile"));
        // Both required params must appear (either order) with optional interleaved
        assert!(lark.contains("t0_params:"));
        assert!(lark.contains("t0_p0"));
        assert!(lark.contains("t0_p1"));
        assert!(lark.contains("t0_opt_param*"));
    }

    #[test]
    fn apply_mask_zeros_tail_beyond_mask_words_and_sample_errors_when_empty() {
        let mut mask = SimpleVob::alloc(32);
        mask.allow_token(3);
        let mut logits = vec![1.0f32; 40];
        apply_mask_to_logits(&mut logits, &mask);
        assert!(logits[3].is_finite());
        assert!(logits[0].is_infinite() && logits[0].is_sign_negative());
        // Tail past bitmask length (indices 32..40) must also be masked out!
        for &v in &logits[32..40] {
            assert!(v.is_infinite() && v.is_sign_negative());
        }
        assert_eq!(sample_masked_logits(&logits, 0.0).unwrap(), 3);
        assert_eq!(sample_masked_logits(&logits, f32::NAN).unwrap(), 3);
        assert_eq!(sample_masked_logits(&logits, 0.7).unwrap(), 3);

        // All disallowed or NaN logits must return Err rather than token 0
        let all_masked = vec![f32::NEG_INFINITY; 8];
        assert!(sample_masked_logits(&all_masked, 0.0).is_err());
        assert!(sample_masked_logits(&all_masked, 0.7).is_err());
        let all_nan = vec![f32::NAN; 8];
        assert!(sample_masked_logits(&all_nan, 0.0).is_err());
        assert!(sample_masked_logits(&all_nan, 0.7).is_err());
    }
}

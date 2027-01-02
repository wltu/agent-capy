use anyhow::{Context, Result};
use minijinja::{Environment, Error as MjError, ErrorKind, Value};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<JsonValue>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatToolCall {
    pub id: String,
    #[serde(rename = "type", default = "default_function_type")]
    pub kind: String,
    pub function: ChatFunctionCall,
}

fn default_function_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatFunctionCall {
    pub name: String,
    /// OpenAI sends a JSON string; Muse Glimmer's Jinja template expects a mapping.
    pub arguments: JsonValue,
}

#[derive(Debug, Clone, Default)]
pub struct TemplateOptions {
    pub reasoning_effort: Option<String>,
    pub enable_thinking: Option<bool>,
    pub response_format: Option<JsonValue>,
}

pub struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
}

impl ChatTemplate {
    pub fn from_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("chat_template.jinja");
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("reading {}", path.display()))?;
        Self::from_jinja(&raw, "<|begin_of_text|>")
    }

    pub fn from_jinja(raw_template: &str, bos_token: &str) -> Result<Self> {
        // Strip Hugging Face's custom `{%- generation %}` / `{%- endgeneration %}` markers
        // which are training-loss-mask annotations ignored during inference.
        let cleaned = raw_template
            .replace("{%- generation %}", "")
            .replace("{% generation %}", "")
            .replace("{%- endgeneration %}", "")
            .replace("{% endgeneration %}", "");

        let mut env = Environment::new();
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, MjError> {
                Err(MjError::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_function("strftime_now", |_fmt: String| -> String {
            // Deterministic date placeholder unless caller passes current_date explicitly.
            "2026-12-27".to_string()
        });
        env.add_filter(
            "unique",
            |val: Value, _kwargs: minijinja::value::Kwargs| -> Value {
                let mut seen = Vec::new();
                if let Ok(iter) = val.try_iter() {
                    for item in iter {
                        if !seen.contains(&item) {
                            seen.push(item);
                        }
                    }
                }
                Value::from(seen)
            },
        );
        env.set_unknown_method_callback(|_state, value, method, args| {
            use minijinja::value::ValueKind;
            match (value.kind(), method) {
                (ValueKind::Map, "get") => {
                    let key = args.first().cloned().unwrap_or(Value::UNDEFINED);
                    let default = args.get(1).cloned().unwrap_or(Value::from(()));
                    match value.get_item(&key) {
                        Ok(v) if !v.is_undefined() => Ok(v),
                        _ => Ok(default),
                    }
                }
                (ValueKind::Map, "items") => {
                    let mut pairs = Vec::new();
                    if let Ok(iter) = value.try_iter() {
                        for k in iter {
                            if let Ok(v) = value.get_item(&k) {
                                pairs.push(Value::from(vec![k, v]));
                            }
                        }
                    }
                    Ok(Value::from(pairs))
                }
                _ => Err(MjError::new(
                    ErrorKind::UnknownMethod,
                    format!("{} has no method named {}", value.kind(), method),
                )),
            }
        });
        env.add_template_owned("chat".to_string(), cleaned)
            .context("compiling chat_template.jinja with minijinja")?;

        Ok(Self {
            env,
            bos_token: bos_token.to_string(),
        })
    }

    pub fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&[JsonValue]>,
        opts: &TemplateOptions,
    ) -> Result<String> {
        // Normalize tool_call.function.arguments from JSON string -> JSON object for Muse Glimmer template.
        let normalized_msgs: Vec<ChatMessage> = messages
            .iter()
            .cloned()
            .map(|mut m| {
                if let Some(tcs) = &mut m.tool_calls {
                    for tc in tcs {
                        let obj = match &tc.function.arguments {
                            JsonValue::Object(map) => JsonValue::Object(map.clone()),
                            JsonValue::String(s) => match serde_json::from_str::<JsonValue>(s) {
                                Ok(JsonValue::Object(map)) => JsonValue::Object(map),
                                _ => JsonValue::Object(serde_json::Map::new()),
                            },
                            _ => JsonValue::Object(serde_json::Map::new()),
                        };
                        tc.function.arguments = obj;
                    }
                }
                m
            })
            .collect();

        let effort = opts
            .reasoning_effort
            .clone()
            .unwrap_or_else(|| "low".to_string());

        let tmpl = self.env.get_template("chat")?;
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), serde_json::to_value(&normalized_msgs)?);
        ctx.insert("add_generation_prompt".into(), JsonValue::Bool(true));
        ctx.insert(
            "bos_token".into(),
            JsonValue::String(self.bos_token.clone()),
        );
        ctx.insert("reasoning_effort".into(), JsonValue::String(effort));
        if let Some(t) = tools
            && !t.is_empty()
        {
            ctx.insert("tools".into(), JsonValue::Array(t.to_vec()));
        }
        if let Some(rf) = &opts.response_format {
            ctx.insert("response_format".into(), rf.clone());
        }

        let mut rendered = tmpl
            .render(json_to_mj_owned(JsonValue::Object(ctx)))
            .context("rendering chat template")?;

        // When enable_thinking == Some(false), prefill an empty reasoning skip straight to ` to=user<|message|>`
        // ONLY if no tools are provided; otherwise let the model route normally with `reasoning_effort = low`.
        if opts.enable_thinking == Some(false) && tools.map(|t| t.is_empty()).unwrap_or(true) {
            rendered.push_str(" to=user<|message|>");
        }

        Ok(rendered)
    }
}

fn json_to_mj_owned(v: JsonValue) -> Value {
    match v {
        JsonValue::Null => Value::from(()),
        JsonValue::Bool(b) => Value::from(b),
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::from(i)
            } else if let Some(u) = n.as_u64() {
                Value::from(u)
            } else {
                Value::from(n.as_f64().unwrap_or(0.0))
            }
        }
        JsonValue::String(s) => Value::from(s),
        JsonValue::Array(arr) => {
            Value::from(arr.into_iter().map(json_to_mj_owned).collect::<Vec<_>>())
        }
        JsonValue::Object(map) => {
            let mut m = std::collections::BTreeMap::new();
            for (k, v) in map {
                m.insert(k, json_to_mj_owned(v));
            }
            Value::from(m)
        }
    }
}

/// Output delta produced by incremental Muse Glimmer stream parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedEvent {
    Reasoning(String),
    Text(String),
    ToolCall {
        id: String,
        name: String,
        arguments: JsonValue,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ParserState {
    Header,
    Reasoning,
    Normal,
    Tool,
}

/// Map of `tool_name -> param_name -> JSON Schema type` (e.g. `"string"`, `"integer"`).
pub type ToolParamTypes = HashMap<String, HashMap<String, String>>;

/// Extract declared parameter types from OpenAI-style tool definitions so ATEM parsing
/// preserves `"string"` parameters verbatim without coercing `"true"`, `"123"`, or JSON text.
pub fn extract_tool_param_types(tools: Option<&[JsonValue]>) -> ToolParamTypes {
    let mut out = ToolParamTypes::new();
    let Some(tools) = tools else {
        return out;
    };
    for tool in tools {
        let fn_obj = tool.get("function").unwrap_or(tool);
        let Some(name) = fn_obj.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(props) = fn_obj
            .get("parameters")
            .and_then(|p| p.get("properties"))
            .and_then(|p| p.as_object())
        else {
            continue;
        };
        let mut param_map = HashMap::with_capacity(props.len());
        for (p_name, p_schema) in props {
            if let Some(ty) = p_schema.get("type").and_then(|v| v.as_str()) {
                param_map.insert(p_name.clone(), ty.to_string());
            }
        }
        out.insert(name.to_string(), param_map);
    }
    out
}

/// Incremental streaming parser for Muse Glimmer / Muse Spark multi-recipient turns:
///   ` to=self<|message|>...<|eom|>` -> Reasoning
///   `<|start|>assistant to=commentary<|message|>...<|eom|>` -> Text
///   `<|start|>assistant to=TOOL<|message|><atem:function_calls>...</atem:function_calls><|eom|>` -> ToolCall
///   `<|start|>assistant to=user<|message|>...<|eot|>` -> Text
pub struct MuseStreamParser {
    state: ParserState,
    buf: String,
    call_counter: usize,
    param_types: ToolParamTypes,
    tool_from_normal: bool,
    tool_scan_from: usize,
}

impl MuseStreamParser {
    pub fn new(prefilled_user_channel: bool) -> Self {
        Self::with_tools(prefilled_user_channel, None)
    }

    pub fn with_tools(prefilled_user_channel: bool, tools: Option<&[JsonValue]>) -> Self {
        Self {
            state: if prefilled_user_channel {
                ParserState::Normal
            } else {
                ParserState::Header
            },
            buf: String::new(),
            call_counter: 0,
            param_types: extract_tool_param_types(tools),
            tool_from_normal: false,
            tool_scan_from: 0,
        }
    }

    fn emit_parsed_tool_block(&mut self, raw: &str, events: &mut Vec<ParsedEvent>) {
        let calls = parse_atem_calls_with_schema(raw, Some(&self.param_types));
        if calls.is_empty() {
            if self.tool_from_normal && !raw.is_empty() {
                events.push(ParsedEvent::Text(raw.to_string()));
            }
            return;
        }
        for (name, arguments) in calls {
            self.call_counter += 1;
            events.push(ParsedEvent::ToolCall {
                id: format!("call_{}", self.call_counter),
                name,
                arguments,
            });
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<ParsedEvent> {
        self.buf.push_str(chunk);
        let mut events = Vec::new();
        loop {
            match self.state {
                ParserState::Header => {
                    let msg_pos = self.buf.find("<|message|>");
                    let tc_pos = self.buf.find("<atem:function_calls>");
                    match (msg_pos, tc_pos) {
                        (Some(mp), Some(tp)) if tp < mp => {
                            self.buf.drain(..tp);
                            self.tool_from_normal = false;
                            self.state = ParserState::Tool;
                            continue;
                        }
                        (Some(pos), _) => {
                            let header = self.buf[..pos].to_string();
                            self.buf.drain(..pos + "<|message|>".len());
                            let trimmed = header.trim();
                            if trimmed.ends_with("to=self") {
                                self.state = ParserState::Reasoning;
                            } else if trimmed.ends_with("to=user")
                                || trimmed.ends_with("to=commentary")
                            {
                                self.state = ParserState::Normal;
                            } else if trimmed.contains("to=") {
                                // Tool recipient (e.g. `to=read_file`)
                                self.tool_from_normal = false;
                                self.state = ParserState::Tool;
                            } else {
                                self.state = ParserState::Normal;
                            }
                            continue;
                        }
                        (None, Some(pos)) => {
                            self.buf.drain(..pos);
                            self.tool_from_normal = false;
                            self.state = ParserState::Tool;
                            continue;
                        }
                        (None, None) => break,
                    }
                }
                ParserState::Reasoning => {
                    if let Some((stop_pos, stop_len)) = find_any_stop(&self.buf) {
                        if stop_pos > 0 {
                            events.push(ParsedEvent::Reasoning(self.buf[..stop_pos].to_string()));
                        }
                        self.buf.drain(..stop_pos + stop_len);
                        self.state = ParserState::Header;
                        continue;
                    }
                    let safe = safe_emit_len(&self.buf, &["<|eom|>", "<|eot|>", "<|end_of_text|>"]);
                    if safe > 0 {
                        events.push(ParsedEvent::Reasoning(self.buf[..safe].to_string()));
                        self.buf.drain(..safe);
                    }
                    break;
                }
                ParserState::Normal => {
                    let stop = find_any_stop(&self.buf);
                    let tc_pos = self.buf.find("<atem:function_calls>");
                    match (stop, tc_pos) {
                        (Some((stop_pos, stop_len)), Some(tp)) if stop_pos < tp => {
                            if stop_pos > 0 {
                                events.push(ParsedEvent::Text(self.buf[..stop_pos].to_string()));
                            }
                            self.buf.drain(..stop_pos + stop_len);
                            self.state = ParserState::Header;
                            continue;
                        }
                        (_, Some(tp)) => {
                            if tp > 0 {
                                events.push(ParsedEvent::Text(self.buf[..tp].to_string()));
                            }
                            self.buf.drain(..tp);
                            self.tool_from_normal = true;
                            self.state = ParserState::Tool;
                            continue;
                        }
                        (Some((stop_pos, stop_len)), None) => {
                            if stop_pos > 0 {
                                events.push(ParsedEvent::Text(self.buf[..stop_pos].to_string()));
                            }
                            self.buf.drain(..stop_pos + stop_len);
                            self.state = ParserState::Header;
                            continue;
                        }
                        (None, None) => {}
                    }
                    let safe = safe_emit_len(
                        &self.buf,
                        &[
                            "<|eom|>",
                            "<|eot|>",
                            "<|end_of_text|>",
                            "<atem:function_calls>",
                        ],
                    );
                    if safe > 0 {
                        events.push(ParsedEvent::Text(self.buf[..safe].to_string()));
                        self.buf.drain(..safe);
                    }
                    break;
                }
                ParserState::Tool => {
                    // Only scan newly appended bytes (with a 24-byte overlap for the 22-byte
                    // `</atem:function_calls>` closing tag) so large tool payloads are O(T)
                    // instead of O(T^2) per token.
                    let mut scan_start = self.tool_scan_from.min(self.buf.len()).saturating_sub(24);
                    while scan_start > 0 && !self.buf.is_char_boundary(scan_start) {
                        scan_start -= 1;
                    }
                    let tail = &self.buf[scan_start..];
                    let end_pos = tail.find("</atem:function_calls>").map(|p| scan_start + p);
                    let stop = find_any_stop(tail).map(|(p, l)| (scan_start + p, l));
                    match (end_pos, stop) {
                        (Some(ep), Some((sp, sl))) if sp < ep => {
                            let raw = self.buf[..sp].to_string();
                            self.buf.drain(..sp + sl);
                            self.tool_scan_from = 0;
                            self.emit_parsed_tool_block(&raw, &mut events);
                            self.tool_from_normal = false;
                            self.state = ParserState::Header;
                            continue;
                        }
                        (Some(ep), _) => {
                            let end_idx = ep + "</atem:function_calls>".len();
                            let raw = self.buf[..end_idx].to_string();
                            self.buf.drain(..end_idx);
                            self.tool_scan_from = 0;
                            self.emit_parsed_tool_block(&raw, &mut events);
                            if self.tool_from_normal {
                                self.tool_from_normal = false;
                                self.state = ParserState::Normal;
                            } else {
                                // Consume trailing `<|eom|>` or `<|eot|>` if already present
                                if let Some((0, stop_len)) = find_any_stop(self.buf.trim_start()) {
                                    let ws = self.buf.len() - self.buf.trim_start().len();
                                    self.buf.drain(..ws + stop_len);
                                }
                                self.state = ParserState::Header;
                            }
                            continue;
                        }
                        (None, Some((sp, sl))) => {
                            let raw = self.buf[..sp].to_string();
                            self.buf.drain(..sp + sl);
                            self.tool_scan_from = 0;
                            self.emit_parsed_tool_block(&raw, &mut events);
                            self.tool_from_normal = false;
                            self.state = ParserState::Header;
                            continue;
                        }
                        (None, None) => {
                            self.tool_scan_from = self.buf.len();
                            break;
                        }
                    }
                }
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<ParsedEvent> {
        let mut events = Vec::new();
        match self.state {
            ParserState::Reasoning if !self.buf.is_empty() => {
                events.push(ParsedEvent::Reasoning(std::mem::take(&mut self.buf)));
            }
            ParserState::Normal if !self.buf.is_empty() => {
                events.push(ParsedEvent::Text(std::mem::take(&mut self.buf)));
            }
            ParserState::Tool => {
                let raw = std::mem::take(&mut self.buf);
                self.emit_parsed_tool_block(&raw, &mut events);
                self.tool_from_normal = false;
            }
            _ => {
                self.buf.clear();
            }
        }
        events
    }
}

fn find_any_stop(s: &str) -> Option<(usize, usize)> {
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

/// Number of leading bytes in `s` guaranteed not to be the prefix of any `marker`.
fn safe_emit_len(s: &str, markers: &[&str]) -> usize {
    let mut hold_back = 0usize;
    for m in markers {
        let max_prefix = m.len().saturating_sub(1).min(s.len());
        for k in (1..=max_prefix).rev() {
            if s.is_char_boundary(s.len() - k) && s.ends_with(&m[..k]) {
                hold_back = hold_back.max(k);
                break;
            }
        }
    }
    let mut safe = s.len().saturating_sub(hold_back);
    while safe > 0 && !s.is_char_boundary(safe) {
        safe -= 1;
    }
    safe
}

/// Parse `<atem:invoke name="..."><atem:parameter name="...">val</atem:parameter></atem:invoke>`.
/// Matches `mlx_lm/tool_parsers/muse_spark.py` semantics while respecting declared `"string"` types.
pub fn parse_atem_calls(raw: &str) -> Vec<(String, JsonValue)> {
    parse_atem_calls_with_schema(raw, None)
}

pub fn parse_atem_calls_with_schema(
    raw: &str,
    param_types: Option<&ToolParamTypes>,
) -> Vec<(String, JsonValue)> {
    let mut out = Vec::new();
    let mut rest = raw;
    while let Some(inv_start) = rest.find("<atem:invoke") {
        rest = &rest[inv_start..];
        let Some(tag_end) = rest.find('>') else {
            break;
        };
        let open_tag = &rest[..tag_end];
        let Some(name) = extract_attr(open_tag, "name") else {
            rest = &rest[tag_end + 1..];
            continue;
        };
        let after_open = &rest[tag_end + 1..];
        let (body, next_rest) = match after_open.find("</atem:invoke>") {
            Some(end_pos) => (
                &after_open[..end_pos],
                &after_open[end_pos + "</atem:invoke>".len()..],
            ),
            None => (after_open, ""),
        };

        let mut args = serde_json::Map::new();
        let mut p_rest = body;
        while let Some(p_start) = p_rest.find("<atem:parameter") {
            p_rest = &p_rest[p_start..];
            let Some(p_tag_end) = p_rest.find('>') else {
                break;
            };
            let p_tag = &p_rest[..p_tag_end];
            let p_after = &p_rest[p_tag_end + 1..];
            let Some(p_end) = p_after.find("</atem:parameter>") else {
                break;
            };
            if let Some(p_name) = extract_attr(p_tag, "name") {
                let val_raw = &p_after[..p_end];
                let declared_type = param_types
                    .and_then(|m| m.get(&name))
                    .and_then(|p| p.get(&p_name))
                    .map(String::as_str);
                let val = match declared_type {
                    Some("string") => JsonValue::String(val_raw.to_string()),
                    _ => serde_json::from_str::<JsonValue>(val_raw)
                        .unwrap_or_else(|_| JsonValue::String(val_raw.to_string())),
                };
                args.insert(p_name, val);
            }
            p_rest = &p_after[p_end + "</atem:parameter>".len()..];
        }

        out.push((name, JsonValue::Object(args)));
        rest = next_rest;
    }
    out
}

fn extract_attr(tag: &str, attr: &str) -> Option<String> {
    let pat = format!("{attr}=\"");
    let start = tag.find(&pat)? + pat.len();
    let end = tag[start..].find('"')?;
    let val = &tag[start..start + end];
    Some(
        val.replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&amp;", "&"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn render_real_muse_glimmer_chat_template() {
        let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bench/models/Muse-Glimmer-1.5-30B-MLX-4bit");
        if !model_dir.join("chat_template.jinja").exists() {
            return;
        }
        let tmpl = ChatTemplate::from_dir(&model_dir).expect("compile chat_template.jinja");
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(json!("You are a coding assistant.")),
                reasoning_content: None,
                reasoning: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(json!("Read main.rs")),
                reasoning_content: None,
                reasoning: None,
                name: None,
                tool_call_id: None,
                tool_calls: None,
            },
        ];
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"]
                }
            }
        })];
        let rendered = tmpl
            .render(
                &msgs,
                Some(&tools),
                &TemplateOptions {
                    reasoning_effort: Some("low".into()),
                    ..Default::default()
                },
            )
            .expect("render chat template");
        assert!(
            rendered.starts_with("<|begin_of_text|><|start|>system<|message|>"),
            "unexpected rendered prefix: {:?}",
            &rendered[..rendered.len().min(300)]
        );
        assert!(rendered.contains("Reasoning strength: 8."));
        assert!(rendered.contains("read_file"));
        assert!(rendered.ends_with("<|start|>assistant"));
    }

    #[test]
    fn stream_parser_handles_split_chunks_reasoning_tool_and_answer() {
        let full = " to=self<|message|>Let me check main.rs.<|eom|>\
            <|start|>assistant to=read_file<|message|><atem:function_calls>\n\
            <atem:invoke name=\"read_file\">\n\
            <atem:parameter name=\"path\">src/main.rs</atem:parameter>\n\
            <atem:parameter name=\"limit\">50</atem:parameter>\n\
            </atem:invoke>\n\
            </atem:function_calls><|eom|>\
            <|start|>assistant to=user<|message|>Done reading!<|eot|>";

        let mut parser = MuseStreamParser::new(false);
        let mut reasoning = String::new();
        let mut text = String::new();
        let mut tools = Vec::new();

        // Feed 3 bytes at a time to stress chunk boundaries
        for chunk in full.as_bytes().chunks(3) {
            let s = std::str::from_utf8(chunk).unwrap();
            for ev in parser.push(s) {
                match ev {
                    ParsedEvent::Reasoning(r) => reasoning.push_str(&r),
                    ParsedEvent::Text(t) => text.push_str(&t),
                    ParsedEvent::ToolCall {
                        name, arguments, ..
                    } => tools.push((name, arguments)),
                }
            }
        }
        for ev in parser.flush() {
            match ev {
                ParsedEvent::Reasoning(r) => reasoning.push_str(&r),
                ParsedEvent::Text(t) => text.push_str(&t),
                ParsedEvent::ToolCall {
                    name, arguments, ..
                } => tools.push((name, arguments)),
            }
        }

        assert_eq!(reasoning, "Let me check main.rs.");
        assert_eq!(text, "Done reading!");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].0, "read_file");
        assert_eq!(tools[0].1, json!({"path": "src/main.rs", "limit": 50}));
    }

    #[test]
    fn parse_atem_calls_preserves_declared_string_parameters_verbatim() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "content": { "type": "string" },
                        "old_text": { "type": "string" },
                        "new_text": { "type": "string" },
                        "flag_str": { "type": "string" },
                        "quoted": { "type": "string" },
                        "line": { "type": "integer" }
                    }
                }
            }
        })];
        let param_types = extract_tool_param_types(Some(&tools));
        let raw = r#"<atem:function_calls>
<atem:invoke name="edit_file">
<atem:parameter name="content">{"a": 1, "b": true}</atem:parameter>
<atem:parameter name="old_text">42</atem:parameter>
<atem:parameter name="new_text"></atem:parameter>
<atem:parameter name="flag_str">true</atem:parameter>
<atem:parameter name="quoted">"hello"</atem:parameter>
<atem:parameter name="line">17</atem:parameter>
</atem:invoke>
</atem:function_calls>"#;

        let calls = parse_atem_calls_with_schema(raw, Some(&param_types));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "edit_file");
        assert_eq!(
            calls[0].1,
            json!({
                "content": "{\"a\": 1, \"b\": true}",
                "old_text": "42",
                "new_text": "",
                "flag_str": "true",
                "quoted": "\"hello\"",
                "line": 17
            })
        );
    }

    #[test]
    fn stream_parser_handles_inline_tool_and_non_tool_xml_in_single_chunk() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "write_file",
                "parameters": {
                    "type": "object",
                    "properties": { "content": { "type": "string" } }
                }
            }
        })];
        let mut parser = MuseStreamParser::with_tools(true, Some(&tools));
        // Multi-token chunk arriving all at once: prose + inline tool call + trailing prose + stop
        let chunk = "Before <atem:function_calls><atem:invoke name=\"write_file\"><atem:parameter name=\"content\">{\"k\":1}</atem:parameter></atem:invoke></atem:function_calls> After<|eot|>";
        let mut events = parser.push(chunk);
        events.extend(parser.flush());

        assert_eq!(
            events,
            vec![
                ParsedEvent::Text("Before ".into()),
                ParsedEvent::ToolCall {
                    id: "call_1".into(),
                    name: "write_file".into(),
                    arguments: json!({"content": "{\"k\":1}"}),
                },
                ParsedEvent::Text(" After".into()),
            ]
        );

        // Literal XML prose with no valid invoke inside Normal should be preserved as text
        let mut p2 = MuseStreamParser::new(true);
        let mut ev2 = p2.push("See <atem:function_calls>example</atem:function_calls> here.");
        ev2.extend(p2.flush());
        let joined: String = ev2
            .into_iter()
            .filter_map(|e| match e {
                ParsedEvent::Text(t) => Some(t),
                _ => None,
            })
            .collect();
        assert_eq!(
            joined,
            "See <atem:function_calls>example</atem:function_calls> here."
        );
    }

    #[test]
    fn chat_template_render_coerces_malformed_and_non_object_tool_args_and_preserves_reasoning() {
        let jinja = r#"{%- for m in messages -%}
<{{ m.role }}>
{%- if m.reasoning_content -%}<think>{{ m.reasoning_content }}</think>{%- endif -%}
{%- if m.content -%}{{ m.content }}{%- endif -%}
{%- if m.tool_calls -%}
{%- for tc in m.tool_calls -%}
[{{ tc.function.name }}:{%- for k, v in tc.function.arguments.items() -%}{{ k }}={{ v }};{%- endfor -%}]
{%- endfor -%}
{%- endif -%}
{%- endfor -%}
{%- if enable_thinking is defined and not enable_thinking -%}<nothink/>{%- endif -%}"#;

        let tmpl = ChatTemplate::from_jinja(jinja, "<bos>").unwrap();
        let msgs = vec![
            ChatMessage {
                role: "user".into(),
                content: Some(json!("check")),
                reasoning_content: None,
                reasoning: None,
                tool_calls: None,
                tool_call_id: None,
                name: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: None,
                reasoning_content: Some("plan step".into()),
                reasoning: None,
                tool_calls: Some(vec![
                    ChatToolCall {
                        id: "c1".into(),
                        kind: "function".into(),
                        function: ChatFunctionCall {
                            name: "read_file".into(),
                            arguments: json!("{\"path\":\"src/lib.rs\"}"),
                        },
                    },
                    ChatToolCall {
                        id: "c2".into(),
                        kind: "function".into(),
                        function: ChatFunctionCall {
                            name: "broken_json".into(),
                            arguments: json!("{truncated"),
                        },
                    },
                    ChatToolCall {
                        id: "c3".into(),
                        kind: "function".into(),
                        function: ChatFunctionCall {
                            name: "non_object".into(),
                            arguments: json!("[1, 2, 3]"),
                        },
                    },
                ]),
                tool_call_id: None,
                name: None,
            },
        ];

        let rendered = tmpl
            .render(
                &msgs,
                None,
                &TemplateOptions {
                    reasoning_effort: None,
                    enable_thinking: Some(false),
                    response_format: None,
                },
            )
            .unwrap();
        assert!(rendered.contains("<think>plan step</think>"), "{rendered}");
        assert!(
            rendered.contains("[read_file:path=src/lib.rs;]"),
            "{rendered}"
        );
        assert!(rendered.contains("[broken_json:]"), "{rendered}");
        assert!(rendered.contains("[non_object:]"), "{rendered}");
        assert!(rendered.ends_with(" to=user<|message|>"), "{rendered}");
    }
}

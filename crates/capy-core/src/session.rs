use crate::agent::{self, ApprovalDecision};
const DIM: &str = "\x1b[2m";
const RESET: &str = "\x1b[0m";
use crate::message::{Message, ToolCall};
use crate::tool::ToolSpec;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use uuid::Uuid;

pub const SCHEMA_VERSION: u32 = 1;
const SNIPPET_CHARS: usize = 60;

#[derive(Debug, thiserror::Error)]
pub enum SessionError {
    #[error("couldn't determine user data directory for sessions")]
    NoDataDir,
    #[error("session I/O error at {path}: {source}", path = path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to serialize session event: {0}")]
    Serialize(#[from] serde_json::Error),
    #[error("no matching session found: {0}")]
    NotFound(String),
    #[error("ambiguous session prefix `{prefix}` matches: {}", matches.join(", "))]
    Ambiguous {
        prefix: String,
        matches: Vec<String>,
    },
    #[error("corrupt session transcript {path}:{line}: {message}", path = path.display())]
    Corrupt {
        path: PathBuf,
        line: usize,
        message: String,
    },
}

/// Fork lineage recorded on a session created via `/fork`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ForkOrigin {
    pub session_id: String,
    pub step: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RequestKind {
    Main,
    Stage2Summary,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointKind {
    GitRef,
    Cow,
    Skipped,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    SessionStarted {
        v: u32,
        id: String,
        project_root: PathBuf,
        model: String,
        ts: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        chain_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        parent_session_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        role: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        forked_from: Option<ForkOrigin>,
    },
    SessionResumed {
        model: String,
        ts: String,
    },
    SessionRenamed {
        name: String,
        ts: String,
    },
    SessionSnapshot {
        system_prompt: String,
        tool_specs: Vec<ToolSpec>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context_budget: Option<crate::context::ContextBudget>,
        ts: String,
    },
    RequestSent {
        step: u32,
        kind: RequestKind,
        messages_hash: String,
        tools_hash: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        temperature: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning_effort: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_json: Option<Value>,
        ts: String,
    },
    ApprovalRecorded {
        call_id: String,
        tool: String,
        decision: ApprovalDecision,
        ts: String,
    },
    UserMessage {
        text: String,
        ts: String,
    },
    AssistantMessage {
        text: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
        ts: String,
    },
    ToolResult {
        call_id: String,
        content: String,
        is_error: bool,
        ts: String,
    },
    Usage {
        prompt_tokens: u32,
        completion_tokens: u32,
        ts: String,
    },
    CompactionStage1 {
        elided_count: usize,
        kept_recent: usize,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        reasoning_only: bool,
        ts: String,
    },
    Compaction {
        summary: String,
        kept_tail: usize,
        ts: String,
    },
    Checkpoint {
        step: u32,
        kind: CheckpointKind,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        git_ref: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cow_path: Option<PathBuf>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        external_tools: Vec<String>,
        ts: String,
    },
    Rewind {
        to_step: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        safety_checkpoint: Option<String>,
        ts: String,
    },
    Redo {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        restored_checkpoint: Option<String>,
        ts: String,
    },
    Handoff {
        feature_id: String,
        synthesized: bool,
        ts: String,
    },
    EarlyWrapUp {
        feature_id: String,
        attempt: u8,
        check_passed: bool,
        summary: String,
        ts: String,
    },
    /// Forward-compatibility catch-all so newer event types in transcripts are
    /// skipped cleanly instead of failing deserialization as corrupt.
    #[serde(other)]
    Unknown,
}

/// Streams `value` as compact canonical JSON (object keys sorted) directly into `w`
/// without deep-cloning the JSON tree.
fn write_canonical_json(w: &mut impl Write, value: &Value) -> io::Result<()> {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by_key(|(a, _)| *a);
            w.write_all(b"{")?;
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    w.write_all(b",")?;
                }
                serde_json::to_writer(&mut *w, k).map_err(io::Error::other)?;
                w.write_all(b":")?;
                write_canonical_json(w, v)?;
            }
            w.write_all(b"}")
        }
        Value::Array(items) => {
            w.write_all(b"[")?;
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    w.write_all(b",")?;
                }
                write_canonical_json(w, item)?;
            }
            w.write_all(b"]")
        }
        other => serde_json::to_writer(w, other).map_err(io::Error::other),
    }
}

/// Recursively canonicalizes JSON values with sorted object keys.
pub fn canonicalize_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k.clone(), canonicalize_json(v));
            }
            let mut out = serde_json::Map::new();
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonicalize_json).collect()),
        other => other.clone(),
    }
}

pub fn canonical_json_string(value: &Value) -> String {
    let mut buf = Vec::new();
    write_canonical_json(&mut buf, value).expect("canonical JSON always serializes");
    String::from_utf8(buf).expect("JSON is valid UTF-8")
}

fn sha256_hex_canonical(value: &Value) -> String {
    let mut hasher = Sha256::new();
    write_canonical_json(&mut hasher, value).expect("canonical JSON hashes without I/O failure");
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn sha256_hex_bytes(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub fn hash_messages(messages: &[Message]) -> String {
    let val = serde_json::to_value(messages).expect("messages serialize to JSON");
    sha256_hex_canonical(&val)
}

pub fn hash_tool_specs(specs: &[ToolSpec]) -> String {
    let val = serde_json::to_value(specs).expect("tool specs serialize to JSON");
    sha256_hex_canonical(&val)
}

/// Chain lineage metadata attached when spawning a linked project-memory or role session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionChainMeta {
    pub chain_id: String,
    pub parent_session_id: Option<String>,
    pub role: Option<String>,
}

pub use crate::config::user_data_dir;

/// Deterministic, collision-resistant, filesystem-safe directory name for a project root.
pub fn project_key(project_root: &Path) -> String {
    let canonical = fs::canonicalize(project_root).unwrap_or_else(|_| project_root.to_path_buf());
    let raw_name = canonical
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("project");
    let slug: String = raw_name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .chars()
        .take(32)
        .collect();
    let slug = if slug.is_empty() { "project" } else { &slug };
    let hash = fnv1a_64(canonical.as_os_str().as_encoded_bytes());
    format!("{slug}-{hash:016x}")
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x00000100000001b3);
    }
    hash
}

pub fn sessions_dir_for(base_dir: &Path, project_root: &Path) -> PathBuf {
    base_dir.join("sessions").join(project_key(project_root))
}

pub fn utc_now_rfc3339() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .expect("UTC OffsetDateTime always formats as RFC 3339")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SessionSummary {
    pub id: String,
    pub name: Option<String>,
    pub started_at: Option<String>,
    pub updated_at: Option<String>,
    pub model: Option<String>,
    pub turns: usize,
    pub first_prompt: Option<String>,
    pub chain_id: Option<String>,
    pub parent_session_id: Option<String>,
    pub role: Option<String>,
    pub forked_from: Option<ForkOrigin>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TokenTotals {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub model_calls: u32,
}

impl TokenTotals {
    pub fn record(&mut self, prompt: u32, completion: u32) {
        self.prompt_tokens += u64::from(prompt);
        self.completion_tokens += u64::from(completion);
        self.model_calls += 1;
    }

    pub fn format_with_price(self, price: Option<crate::config::ModelPrice>) -> String {
        let call_word = if self.model_calls == 1 {
            "call"
        } else {
            "calls"
        };
        match price {
            Some(p) => {
                let usd = crate::config::format_usd(
                    p.cost_usd(self.prompt_tokens, self.completion_tokens),
                );
                format!(
                    "session total: {} in, {} out ({usd}, {} {call_word})",
                    self.prompt_tokens, self.completion_tokens, self.model_calls
                )
            }
            None => self.to_string(),
        }
    }
}

impl std::fmt::Display for TokenTotals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let call_word = if self.model_calls == 1 {
            "call"
        } else {
            "calls"
        };
        write!(
            f,
            "session total: {} in, {} out ({} {call_word})",
            self.prompt_tokens, self.completion_tokens, self.model_calls
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedCheckpoint {
    pub step: u32,
    pub git_ref: Option<String>,
    pub cow_path: Option<PathBuf>,
    pub external_tools: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct UndoneSlice {
    pub events: Vec<SessionEvent>,
    pub from_step: u32,
    pub safety_checkpoint: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ActiveTimeline {
    pub events: Vec<SessionEvent>,
    pub active_step: u32,
    pub undone_stack: Vec<UndoneSlice>,
    pub checkpoints: Vec<RecordedCheckpoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LoadedSession {
    pub id: String,
    pub name: Option<String>,
    pub path: PathBuf,
    pub project_root: Option<PathBuf>,
    pub model: Option<String>,
    pub chain_id: Option<String>,
    pub parent_session_id: Option<String>,
    pub role: Option<String>,
    pub forked_from: Option<ForkOrigin>,
    pub active_step: u32,
    pub system_prompt: Option<String>,
    pub tool_specs: Vec<ToolSpec>,
    pub checkpoints: Vec<RecordedCheckpoint>,
    pub redo_depth: usize,
    pub messages: Vec<Message>,
    pub usage: TokenTotals,
    pub warnings: Vec<String>,
    pub truncate_to: Option<u64>,
    pub repair_events: Vec<SessionEvent>,
}

struct RawLine {
    line_num: usize,
    start_offset: u64,
    bytes: Vec<u8>,
}

fn read_next_non_empty(
    reader: &mut BufReader<File>,
    path: &Path,
    line_num: &mut usize,
    offset: &mut u64,
) -> Result<Option<RawLine>, SessionError> {
    loop {
        let mut buf = Vec::new();
        let n = reader
            .read_until(b'\n', &mut buf)
            .map_err(|source| SessionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if n == 0 {
            return Ok(None);
        }
        let start_offset = *offset;
        *offset += n as u64;
        *line_num += 1;

        while buf.last().is_some_and(|&b| b == b'\n' || b == b'\r') {
            buf.pop();
        }
        if buf.iter().all(|b| b.is_ascii_whitespace()) {
            continue;
        }
        return Ok(Some(RawLine {
            line_num: *line_num,
            start_offset,
            bytes: buf,
        }));
    }
}

struct StreamMeta {
    warnings: Vec<String>,
    truncate_to: Option<u64>,
    count: usize,
}

fn stream_raw_events<T, F>(path: &Path, mut on_event: F) -> Result<StreamMeta, SessionError>
where
    T: serde::de::DeserializeOwned,
    F: FnMut(T),
{
    let file = File::open(path).map_err(|source| SessionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut reader = BufReader::new(file);
    let mut line_num = 0usize;
    let mut offset = 0u64;
    let mut warnings = Vec::new();
    let mut truncate_to = None;
    let mut count = 0usize;

    let mut current = read_next_non_empty(&mut reader, path, &mut line_num, &mut offset)?;
    while let Some(raw) = current {
        let next = read_next_non_empty(&mut reader, path, &mut line_num, &mut offset)?;
        let is_last = next.is_none();
        let parsed: Result<T, String> = match std::str::from_utf8(&raw.bytes) {
            Ok(s) => serde_json::from_str(s).map_err(|e| e.to_string()),
            Err(e) => Err(format!("invalid UTF-8: {e}")),
        };
        match parsed {
            Ok(event) => {
                count += 1;
                on_event(event);
            }
            Err(_) if is_last => {
                warnings.push(format!(
                    "skipped truncated trailing line {} in {}",
                    raw.line_num,
                    path.display()
                ));
                truncate_to = Some(raw.start_offset);
            }
            Err(message) => {
                return Err(SessionError::Corrupt {
                    path: path.to_path_buf(),
                    line: raw.line_num,
                    message,
                });
            }
        }
        current = next;
    }

    Ok(StreamMeta {
        warnings,
        truncate_to,
        count,
    })
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SummaryEvent {
    SessionStarted {
        id: String,
        model: String,
        ts: String,
        #[serde(default)]
        chain_id: Option<String>,
        #[serde(default)]
        parent_session_id: Option<String>,
        #[serde(default)]
        role: Option<String>,
        #[serde(default)]
        forked_from: Option<ForkOrigin>,
    },
    SessionResumed {
        model: String,
        ts: String,
    },
    SessionRenamed {
        name: String,
        ts: String,
    },
    SessionSnapshot {
        ts: String,
    },
    RequestSent {
        ts: String,
    },
    ApprovalRecorded {
        ts: String,
    },
    UserMessage {
        text: String,
        ts: String,
    },
    AssistantMessage {
        ts: String,
    },
    ToolResult {
        ts: String,
    },
    Usage {
        ts: String,
    },
    CompactionStage1 {
        ts: String,
    },
    Compaction {
        ts: String,
    },
    Checkpoint {
        ts: String,
    },
    Rewind {
        ts: String,
    },
    Redo {
        ts: String,
    },
    Handoff {
        ts: String,
    },
    EarlyWrapUp {
        ts: String,
    },
    #[serde(other)]
    Unknown,
}

pub fn list(project_root: &Path) -> Result<(Vec<SessionSummary>, Vec<String>), SessionError> {
    let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
    list_in(&base_dir, project_root)
}

pub fn list_in(
    base_dir: &Path,
    project_root: &Path,
) -> Result<(Vec<SessionSummary>, Vec<String>), SessionError> {
    let entries = session_files_in(base_dir, project_root)?;
    let mut summaries = Vec::with_capacity(entries.len());
    let mut warnings = Vec::new();
    for (id, path) in entries {
        match summarize_file(&id, &path) {
            Ok(Some(summary)) => summaries.push(summary),
            Ok(None) => {}
            Err(err) => warnings.push(format!("skipping unreadable session {id}: {err}")),
        }
    }
    Ok((summaries, warnings))
}

pub fn find_latest(project_root: &Path) -> Result<(PathBuf, Vec<String>), SessionError> {
    let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
    find_latest_in(&base_dir, project_root)
}

pub fn find_latest_in(
    base_dir: &Path,
    project_root: &Path,
) -> Result<(PathBuf, Vec<String>), SessionError> {
    let entries = session_files_in(base_dir, project_root)?;
    let mut warnings = Vec::new();
    for (id, path) in entries {
        match summarize_file(&id, &path) {
            Ok(Some(summary)) if summary.turns > 0 => return Ok((path, warnings)),
            Ok(Some(_)) => {}
            Ok(None) => warnings.push(format!("skipping empty session file {}", path.display())),
            Err(err) => warnings.push(format!("skipping unreadable session {id}: {err}")),
        }
    }
    Err(SessionError::NotFound(
        "no saved sessions for this project".into(),
    ))
}

pub fn list_chain(
    project_root: &Path,
    chain_id_or_prefix: &str,
) -> Result<Vec<SessionSummary>, SessionError> {
    let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
    list_chain_in(&base_dir, project_root, chain_id_or_prefix)
}

pub fn list_chain_in(
    base_dir: &Path,
    project_root: &Path,
    chain_id_or_prefix: &str,
) -> Result<Vec<SessionSummary>, SessionError> {
    let needle = chain_id_or_prefix.trim();
    if needle.is_empty() {
        return Err(SessionError::NotFound(chain_id_or_prefix.to_string()));
    }
    let (summaries, _) = list_in(base_dir, project_root)?;
    let mut by_chain: std::collections::BTreeMap<String, Vec<SessionSummary>> =
        std::collections::BTreeMap::new();
    for s in summaries {
        if let Some(cid) = s.chain_id.clone() {
            by_chain.entry(cid).or_default().push(s);
        }
    }

    let matched = if let Some(list) = by_chain.remove(needle) {
        list
    } else {
        let mut prefix_matches: Vec<(String, Vec<SessionSummary>)> = by_chain
            .into_iter()
            .filter(|(cid, _)| cid.starts_with(needle))
            .collect();
        match prefix_matches.len() {
            0 => return Err(SessionError::NotFound(needle.to_string())),
            1 => prefix_matches.pop().expect("checked len == 1").1,
            _ => {
                return Err(SessionError::Ambiguous {
                    prefix: needle.to_string(),
                    matches: prefix_matches.into_iter().map(|(cid, _)| cid).collect(),
                });
            }
        }
    };

    // Order chronologically (oldest UUIDv7 first).
    let mut ordered = matched;
    ordered.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(ordered)
}

pub fn resolve_id(project_root: &Path, id_or_prefix: &str) -> Result<PathBuf, SessionError> {
    let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
    resolve_id_in(&base_dir, project_root, id_or_prefix)
}

pub fn resolve_id_in(
    base_dir: &Path,
    project_root: &Path,
    id_or_prefix: &str,
) -> Result<PathBuf, SessionError> {
    let needle = id_or_prefix.trim();
    if needle.is_empty() {
        return Err(SessionError::NotFound(id_or_prefix.to_string()));
    }
    let entries = session_files_in(base_dir, project_root)?;
    if let Some((_, path)) = entries.iter().find(|(id, _)| id == needle) {
        return Ok(path.clone());
    }
    let matches: Vec<(String, PathBuf)> = entries
        .iter()
        .filter(|(id, _)| id.starts_with(needle))
        .cloned()
        .collect();
    match matches.len() {
        1 => return Ok(matches.into_iter().next().expect("checked len == 1").1),
        n if n > 1 => {
            return Err(SessionError::Ambiguous {
                prefix: needle.to_string(),
                matches: matches.into_iter().map(|(id, _)| id).collect(),
            });
        }
        _ => {}
    }

    // Next, match by session name (exact case-insensitive first, then unique prefix).
    let needle_lower = needle.to_ascii_lowercase();
    let mut exact_name_matches: Vec<(String, String, PathBuf)> = Vec::new();
    let mut prefix_name_matches: Vec<(String, String, PathBuf)> = Vec::new();
    let mut chain_latest: std::collections::BTreeMap<String, PathBuf> =
        std::collections::BTreeMap::new();
    for (id, path) in entries {
        if let Ok(Some(summary)) = summarize_file(&id, &path) {
            if let Some(name) = summary.name.as_deref() {
                let name_lower = name.to_ascii_lowercase();
                if name_lower == needle_lower {
                    exact_name_matches.push((name.to_string(), id.clone(), path.clone()));
                } else if name_lower.starts_with(&needle_lower) {
                    prefix_name_matches.push((name.to_string(), id.clone(), path.clone()));
                }
            }
            if let Some(cid) = summary.chain_id {
                // `entries` is already sorted newest-first, so first entry wins.
                chain_latest.entry(cid).or_insert(path);
            }
        }
    }
    if exact_name_matches.len() == 1 {
        return Ok(exact_name_matches.into_iter().next().unwrap().2);
    }
    if exact_name_matches.len() > 1 {
        return Err(SessionError::Ambiguous {
            prefix: needle.to_string(),
            matches: exact_name_matches
                .into_iter()
                .map(|(n, id, _)| format!("{n} ({})", short_id_str(&id)))
                .collect(),
        });
    }
    if prefix_name_matches.len() == 1 {
        return Ok(prefix_name_matches.into_iter().next().unwrap().2);
    }
    if prefix_name_matches.len() > 1 {
        return Err(SessionError::Ambiguous {
            prefix: needle.to_string(),
            matches: prefix_name_matches
                .into_iter()
                .map(|(n, id, _)| format!("{n} ({})", short_id_str(&id)))
                .collect(),
        });
    }
    if let Some(path) = chain_latest.get(needle) {
        return Ok(path.clone());
    }
    let chain_matches: Vec<(String, PathBuf)> = chain_latest
        .into_iter()
        .filter(|(cid, _)| cid.starts_with(needle))
        .collect();
    match chain_matches.len() {
        0 => Err(SessionError::NotFound(needle.to_string())),
        1 => Ok(chain_matches
            .into_iter()
            .next()
            .expect("checked len == 1")
            .1),
        _ => Err(SessionError::Ambiguous {
            prefix: needle.to_string(),
            matches: chain_matches.into_iter().map(|(cid, _)| cid).collect(),
        }),
    }
}

pub type RawTranscript = (Vec<SessionEvent>, Vec<String>, Option<u64>);

/// Reads all valid raw `SessionEvent`s from a JSONL transcript, returning
/// `(events, warnings, truncate_to)`.
pub fn read_raw_events(path: &Path) -> Result<RawTranscript, SessionError> {
    let mut raw = Vec::new();
    let meta = stream_raw_events::<SessionEvent, _>(path, |ev| raw.push(ev))?;
    Ok((raw, meta.warnings, meta.truncate_to))
}

fn snapshot_hash(system_prompt: &str, tool_specs: &[ToolSpec]) -> String {
    let mut h = Sha256::new();
    h.update(system_prompt.as_bytes());
    h.update(b"\0");
    h.update(hash_tool_specs(tool_specs).as_bytes());
    sha256_hex_bytes(&h.finalize())
}

fn count_assistant_steps(events: &[SessionEvent]) -> u32 {
    events
        .iter()
        .filter(|e| matches!(e, SessionEvent::AssistantMessage { .. }))
        .count() as u32
}

/// Returns the index in `events` right after the end of `target_step`.
/// - `target_step == 0`: index right before the first `UserMessage` (keeping session metadata).
/// - `target_step == k`: index after the `k`-th `AssistantMessage` and its trailing
///   `ToolResult` / `Usage` / `ApprovalRecorded` / `Checkpoint(<=k)` / `Handoff` / `EarlyWrapUp`.
pub fn step_split_index(events: &[SessionEvent], target_step: u32) -> usize {
    if target_step == 0 {
        return events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    SessionEvent::UserMessage { .. }
                        | SessionEvent::RequestSent { .. }
                        | SessionEvent::AssistantMessage { .. }
                )
            })
            .unwrap_or(events.len());
    }

    let mut seen_steps = 0u32;
    let mut idx = 0usize;
    while idx < events.len() {
        if matches!(events[idx], SessionEvent::AssistantMessage { .. }) {
            seen_steps += 1;
            if seen_steps == target_step {
                idx += 1;
                while idx < events.len() {
                    match &events[idx] {
                        SessionEvent::ToolResult { .. }
                        | SessionEvent::ApprovalRecorded { .. }
                        | SessionEvent::Handoff { .. }
                        | SessionEvent::EarlyWrapUp { .. } => idx += 1,
                        // Legacy v1 transcripts write `Usage` right before the next
                        // `AssistantMessage`, so don't swallow the next step's usage.
                        SessionEvent::Usage { .. }
                            if !matches!(
                                events.get(idx + 1),
                                Some(SessionEvent::AssistantMessage { .. })
                            ) =>
                        {
                            idx += 1;
                        }
                        SessionEvent::Checkpoint { step, .. } if *step <= target_step => idx += 1,
                        _ => break,
                    }
                }
                return idx;
            }
        }
        idx += 1;
    }
    events.len()
}

/// Resolves an append-only raw event log containing `Rewind` and `Redo` events
/// into the active post-rewind timeline, remaining redo stack, and checkpoints.
pub fn resolve_active_timeline(raw: &[SessionEvent]) -> ActiveTimeline {
    let mut committed: Vec<SessionEvent> = Vec::with_capacity(raw.len());
    let mut undone_stack: Vec<UndoneSlice> = Vec::new();
    let mut step0_checkpoint: Option<RecordedCheckpoint> = None;

    for ev in raw {
        match ev {
            SessionEvent::Unknown => {}
            SessionEvent::Rewind {
                to_step,
                safety_checkpoint,
                ..
            } => {
                let from_step = count_assistant_steps(&committed);
                let split = step_split_index(&committed, *to_step);
                let mut popped = Vec::new();
                let mut preserved_meta = Vec::new();
                for pev in committed.drain(split..) {
                    if let SessionEvent::Checkpoint {
                        step: 0,
                        git_ref,
                        cow_path,
                        external_tools,
                        ..
                    } = &pev
                        && step0_checkpoint.is_none()
                    {
                        step0_checkpoint = Some(RecordedCheckpoint {
                            step: 0,
                            git_ref: git_ref.clone(),
                            cow_path: cow_path.clone(),
                            external_tools: external_tools.clone(),
                        });
                    }
                    // Session renames apply to the session header, not to a specific turn.
                    if matches!(pev, SessionEvent::SessionRenamed { .. }) {
                        preserved_meta.push(pev);
                    } else {
                        popped.push(pev);
                    }
                }
                committed.extend(preserved_meta);
                undone_stack.push(UndoneSlice {
                    events: popped,
                    from_step,
                    safety_checkpoint: safety_checkpoint.clone(),
                });
            }
            SessionEvent::Redo { .. } => {
                if let Some(slice) = undone_stack.pop() {
                    committed.extend(slice.events);
                }
            }
            other => {
                if matches!(
                    other,
                    SessionEvent::UserMessage { .. }
                        | SessionEvent::AssistantMessage { .. }
                        | SessionEvent::ToolResult { .. }
                        | SessionEvent::Compaction { .. }
                ) {
                    undone_stack.clear();
                }
                if let SessionEvent::Checkpoint {
                    step: 0,
                    git_ref,
                    cow_path,
                    external_tools,
                    ..
                } = other
                    && step0_checkpoint.is_none()
                {
                    step0_checkpoint = Some(RecordedCheckpoint {
                        step: 0,
                        git_ref: git_ref.clone(),
                        cow_path: cow_path.clone(),
                        external_tools: external_tools.clone(),
                    });
                }
                committed.push(other.clone());
            }
        }
    }

    let active_step = count_assistant_steps(&committed);
    let mut checkpoints = Vec::new();
    let mut has_step0 = false;
    for ev in &committed {
        if let SessionEvent::Checkpoint {
            step,
            git_ref,
            cow_path,
            external_tools,
            ..
        } = ev
        {
            if *step == 0 {
                has_step0 = true;
            }
            checkpoints.push(RecordedCheckpoint {
                step: *step,
                git_ref: git_ref.clone(),
                cow_path: cow_path.clone(),
                external_tools: external_tools.clone(),
            });
        }
    }
    if !has_step0 && let Some(cp0) = step0_checkpoint {
        checkpoints.insert(0, cp0);
    }

    ActiveTimeline {
        events: committed,
        active_step,
        undone_stack,
        checkpoints,
    }
}

/// Computes the target `to_step` to rewind `n_prompts` user prompts in `active_events`.
/// Returns `None` if `n_prompts == 0` or there are no user prompts to undo.
pub fn prompt_rewind_target(active_events: &[SessionEvent], n_prompts: usize) -> Option<u32> {
    if n_prompts == 0 {
        return None;
    }
    let mut step = 0u32;
    let mut step_before_prompt = Vec::new();
    for ev in active_events {
        match ev {
            SessionEvent::UserMessage { text, .. } if !text.starts_with("[HARNESS NOTICE]") => {
                step_before_prompt.push(step);
            }
            SessionEvent::AssistantMessage { .. } => step += 1,
            _ => {}
        }
    }
    if step_before_prompt.is_empty() {
        return None;
    }
    if n_prompts >= step_before_prompt.len() {
        Some(0)
    } else {
        Some(step_before_prompt[step_before_prompt.len() - n_prompts])
    }
}

/// Computes the target `to_step` to rewind `n_steps` model steps in `active_events`.
pub fn step_rewind_target(active_events: &[SessionEvent], n_steps: usize) -> Option<u32> {
    if n_steps == 0 {
        return None;
    }
    let current = count_assistant_steps(active_events);
    if current == 0 {
        return None;
    }
    Some(current.saturating_sub(n_steps as u32))
}

pub fn load_session(path: &Path) -> Result<LoadedSession, SessionError> {
    let (raw_events, mut warnings, truncate_to) = read_raw_events(path)?;
    let timeline = resolve_active_timeline(&raw_events);

    let mut id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let mut name = None;
    let mut project_root = None;
    let mut model = None;
    let mut chain_id = None;
    let mut parent_session_id = None;
    let mut role = None;
    let mut forked_from = None;
    let mut system_prompt = None;
    let mut tool_specs = Vec::new();
    let mut messages = Vec::new();
    let mut usage = TokenTotals::default();

    for event in timeline.events {
        match event {
            SessionEvent::SessionStarted {
                id: started_id,
                project_root: started_root,
                model: started_model,
                chain_id: started_chain,
                parent_session_id: started_parent,
                role: started_role,
                forked_from: started_fork,
                ..
            } => {
                id = started_id;
                project_root = Some(started_root);
                model = Some(started_model);
                chain_id = started_chain;
                parent_session_id = started_parent;
                role = started_role;
                forked_from = started_fork;
            }
            SessionEvent::SessionResumed {
                model: resumed_model,
                ..
            } => {
                model = Some(resumed_model);
            }
            SessionEvent::SessionRenamed { name: renamed, .. } => {
                let trimmed = renamed.trim();
                name = (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            SessionEvent::SessionSnapshot {
                system_prompt: sp,
                tool_specs: specs,
                ..
            } => {
                system_prompt = Some(sp);
                tool_specs = specs;
            }
            SessionEvent::UserMessage { text, .. } => {
                messages.push(Message::User(text));
            }
            SessionEvent::AssistantMessage {
                text,
                reasoning,
                tool_calls,
                ..
            } => {
                messages.push(Message::Assistant {
                    text,
                    reasoning,
                    tool_calls,
                });
            }
            SessionEvent::ToolResult {
                call_id,
                content,
                is_error,
                ..
            } => {
                messages.push(Message::ToolResult {
                    call_id,
                    content,
                    is_error,
                });
            }
            SessionEvent::Usage {
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                usage.record(prompt_tokens, completion_tokens);
            }
            SessionEvent::CompactionStage1 {
                kept_recent,
                reasoning_only,
                ..
            } => {
                if reasoning_only {
                    crate::context::elide_old_reasoning_and_prose(&mut messages, kept_recent);
                } else {
                    crate::context::elide_old_tool_outputs(&mut messages, kept_recent);
                }
            }
            SessionEvent::Compaction {
                summary, kept_tail, ..
            } => {
                crate::context::apply_compaction_to_messages(&mut messages, kept_tail, &summary);
            }
            SessionEvent::RequestSent { .. }
            | SessionEvent::ApprovalRecorded { .. }
            | SessionEvent::Checkpoint { .. }
            | SessionEvent::Rewind { .. }
            | SessionEvent::Redo { .. }
            | SessionEvent::Handoff { .. }
            | SessionEvent::EarlyWrapUp { .. }
            | SessionEvent::Unknown => {}
        }
    }

    let repair = agent::repair_resumed_history(&mut messages);
    warnings.extend(repair.warnings);

    Ok(LoadedSession {
        id,
        name,
        path: path.to_path_buf(),
        project_root,
        model,
        chain_id,
        parent_session_id,
        role,
        forked_from,
        active_step: timeline.active_step,
        system_prompt,
        tool_specs,
        checkpoints: timeline.checkpoints,
        redo_depth: timeline.undone_stack.len(),
        messages,
        usage,
        warnings,
        truncate_to,
        repair_events: repair.events,
    })
}

fn session_files_in(
    base_dir: &Path,
    project_root: &Path,
) -> Result<Vec<(String, PathBuf)>, SessionError> {
    let dir = sessions_dir_for(base_dir, project_root);
    let read_dir = match fs::read_dir(&dir) {
        Ok(rd) => rd,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(source) => return Err(SessionError::Io { path: dir, source }),
    };
    let mut entries = Vec::new();
    for entry_res in read_dir {
        let entry = entry_res.map_err(|source| SessionError::Io {
            path: dir.clone(),
            source,
        })?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("jsonl") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        entries.push((stem.to_string(), path));
    }
    // UUIDv7 IDs sort chronologically in lexicographical order; newest first.
    entries.sort_by(|a, b| b.0.cmp(&a.0));
    Ok(entries)
}

fn summarize_file(id: &str, path: &Path) -> Result<Option<SessionSummary>, SessionError> {
    let mut summary = SessionSummary {
        id: id.to_string(),
        name: None,
        started_at: None,
        updated_at: None,
        model: None,
        turns: 0,
        first_prompt: None,
        chain_id: None,
        parent_session_id: None,
        role: None,
        forked_from: None,
    };

    let meta = stream_raw_events::<SummaryEvent, _>(path, |event| match event {
        SummaryEvent::SessionStarted {
            id: started_id,
            model,
            ts,
            chain_id,
            parent_session_id,
            role,
            forked_from,
        } => {
            summary.id = started_id;
            summary.model = Some(model);
            summary.chain_id = chain_id;
            summary.parent_session_id = parent_session_id;
            summary.role = role;
            summary.forked_from = forked_from;
            if summary.started_at.is_none() {
                summary.started_at = Some(ts.clone());
            }
            summary.updated_at = Some(ts);
        }
        SummaryEvent::SessionResumed { model, ts } => {
            summary.model = Some(model);
            summary.updated_at = Some(ts);
        }
        SummaryEvent::SessionRenamed { name, ts } => {
            let trimmed = name.trim();
            summary.name = (!trimmed.is_empty()).then(|| trimmed.to_string());
            summary.updated_at = Some(ts);
        }
        SummaryEvent::UserMessage { text, ts } => {
            summary.turns += 1;
            if summary.first_prompt.is_none() {
                summary.first_prompt = Some(prompt_snippet(&text));
            }
            summary.updated_at = Some(ts);
        }
        SummaryEvent::SessionSnapshot { ts }
        | SummaryEvent::RequestSent { ts }
        | SummaryEvent::ApprovalRecorded { ts }
        | SummaryEvent::AssistantMessage { ts }
        | SummaryEvent::ToolResult { ts }
        | SummaryEvent::Usage { ts }
        | SummaryEvent::CompactionStage1 { ts }
        | SummaryEvent::Compaction { ts }
        | SummaryEvent::Checkpoint { ts }
        | SummaryEvent::Rewind { ts }
        | SummaryEvent::Redo { ts }
        | SummaryEvent::Handoff { ts }
        | SummaryEvent::EarlyWrapUp { ts } => {
            summary.updated_at = Some(ts);
        }
        SummaryEvent::Unknown => {}
    })?;

    if meta.count == 0 {
        return Ok(None);
    }
    Ok(Some(summary))
}

fn prompt_snippet(text: &str) -> String {
    let single_line: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single_line.chars();
    let snippet: String = chars.by_ref().take(SNIPPET_CHARS).collect();
    if chars.next().is_some() {
        format!("{snippet}…")
    } else {
        snippet
    }
}

pub fn short_id_str(id: &str) -> &str {
    // First 8 hex chars of a UUIDv7 only change every ~65.5 s; 18 chars
    // (`xxxxxxxx-xxxx-xxxx`) include the full 48-bit ms timestamp and 12-bit
    // sub-millisecond random/counter field so back-to-back sessions stay unique.
    let target = if id.starts_with("ch-") { 21 } else { 18 };
    &id[..id.floor_char_boundary(target)]
}

/// Generates a chronologically sortable chain identifier distinct from session UUIDs
/// so chain prefixes (`ch-...`) never collide with session ID prefixes in `--resume`.
pub fn new_chain_id() -> String {
    format!("ch-{}", Uuid::now_v7())
}

pub struct SessionWriter {
    id: String,
    name: Option<String>,
    path: PathBuf,
    writer: BufWriter<File>,
    usage: TokenTotals,
    current_step: u32,
    last_snapshot_hash: Option<String>,
    record_full_requests: bool,
    has_step0_checkpoint: bool,
    warned_write_err: bool,
    quiet: bool,
}

/// Appends a `SessionRenamed` event to any saved session JSONL file by ID or path.
pub fn rename_session(
    project_root: &Path,
    id_or_name: &str,
    new_name: &str,
) -> Result<String, SessionError> {
    let path = resolve_id(project_root, id_or_name)?;
    rename_session_file(&path, new_name)
}

/// Trims any recoverable crash tail, ensures the file ends with `\n`, and opens it for append.
fn open_for_clean_append(path: &Path, truncate_to: Option<u64>) -> Result<File, SessionError> {
    if let Some(valid_end) = truncate_to {
        let trunc_file = OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|source| SessionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        trunc_file
            .set_len(valid_end)
            .map_err(|source| SessionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
    }
    let mut file = OpenOptions::new()
        .read(true)
        .append(true)
        .open(path)
        .map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let len = file
        .metadata()
        .map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();
    if len > 0 {
        file.seek(SeekFrom::End(-1))
            .map_err(|source| SessionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        let mut last = [0u8; 1];
        file.read_exact(&mut last)
            .map_err(|source| SessionError::Io {
                path: path.to_path_buf(),
                source,
            })?;
        if last[0] != b'\n' {
            file.write_all(b"\n")
                .and_then(|()| file.flush())
                .map_err(|source| SessionError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
        }
    }
    Ok(file)
}

/// Creates the project session directory (`0700`) and a fresh `0600` UUIDv7 JSONL file.
fn create_writer_file(
    base_dir: &Path,
    project_root: &Path,
) -> Result<(String, PathBuf, PathBuf, File), SessionError> {
    let dir = sessions_dir_for(base_dir, project_root);
    fs::create_dir_all(&dir).map_err(|source| SessionError::Io {
        path: dir.clone(),
        source,
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Some(sessions_root) = dir.parent() {
            let _ = fs::set_permissions(sessions_root, fs::Permissions::from_mode(0o700));
        }
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).map_err(|source| {
            SessionError::Io {
                path: dir.clone(),
                source,
            }
        })?;
    }

    let id = Uuid::now_v7().to_string();
    let path = dir.join(format!("{id}.jsonl"));
    let mut open_opts = OpenOptions::new();
    open_opts.create_new(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.mode(0o600);
    }
    let file = open_opts.open(&path).map_err(|source| SessionError::Io {
        path: path.clone(),
        source,
    })?;
    let canonical_root =
        fs::canonicalize(project_root).unwrap_or_else(|_| project_root.to_path_buf());
    Ok((id, path, canonical_root, file))
}

pub fn rename_session_file(path: &Path, new_name: &str) -> Result<String, SessionError> {
    let cleaned = sanitize_session_name(new_name);
    // Trim any half-written trailing crash line before appending so rename never turns
    // a recoverable crash tail into mid-file corruption.
    let meta = stream_raw_events::<SummaryEvent, _>(path, |_| {})?;
    let mut file = open_for_clean_append(path, meta.truncate_to)?;
    let event = SessionEvent::SessionRenamed {
        name: cleaned.clone(),
        ts: utc_now_rfc3339(),
    };
    let mut line = serde_json::to_string(&event)?;
    line.push('\n');
    file.write_all(line.as_bytes())
        .and_then(|()| file.flush())
        .map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    Ok(cleaned)
}

fn sanitize_session_name(raw: &str) -> String {
    let single: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    single.chars().take(64).collect()
}

impl SessionWriter {
    pub fn create(project_root: &Path, model: &str) -> Result<Self, SessionError> {
        let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
        Self::create_in_with_chain(&base_dir, project_root, model, None)
    }

    pub fn create_with_chain(
        project_root: &Path,
        model: &str,
        chain: Option<SessionChainMeta>,
    ) -> Result<Self, SessionError> {
        let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
        Self::create_in_with_chain(&base_dir, project_root, model, chain)
    }

    pub fn open_append(loaded: &LoadedSession, model: &str) -> Result<Self, SessionError> {
        let path = &loaded.path;
        let file = open_for_clean_append(path, loaded.truncate_to)?;

        let last_snapshot_hash = loaded
            .system_prompt
            .as_deref()
            .map(|sp| snapshot_hash(sp, &loaded.tool_specs));
        let has_step0_checkpoint = loaded.checkpoints.iter().any(|cp| cp.step == 0);
        let mut session = Self {
            id: loaded.id.clone(),
            name: loaded.name.clone(),
            path: path.clone(),
            writer: BufWriter::new(file),
            usage: loaded.usage,
            current_step: loaded.active_step,
            last_snapshot_hash,
            record_full_requests: false,
            has_step0_checkpoint,
            warned_write_err: false,
            quiet: false,
        };
        for event in &loaded.repair_events {
            session.append(event)?;
        }
        session.append(&SessionEvent::SessionResumed {
            model: model.to_string(),
            ts: utc_now_rfc3339(),
        })?;
        Ok(session)
    }

    pub fn create_in(
        base_dir: &Path,
        project_root: &Path,
        model: &str,
    ) -> Result<Self, SessionError> {
        Self::create_in_with_chain(base_dir, project_root, model, None)
    }

    pub fn create_in_with_chain(
        base_dir: &Path,
        project_root: &Path,
        model: &str,
        chain: Option<SessionChainMeta>,
    ) -> Result<Self, SessionError> {
        let (id, path, canonical_root, file) = create_writer_file(base_dir, project_root)?;
        let mut session = Self {
            id: id.clone(),
            name: None,
            path,
            writer: BufWriter::new(file),
            usage: TokenTotals::default(),
            current_step: 0,
            last_snapshot_hash: None,
            record_full_requests: false,
            has_step0_checkpoint: false,
            warned_write_err: false,
            quiet: false,
        };
        let (chain_id, parent_session_id, role) = match chain {
            Some(meta) => (Some(meta.chain_id), meta.parent_session_id, meta.role),
            None => (None, None, None),
        };
        session.append(&SessionEvent::SessionStarted {
            v: SCHEMA_VERSION,
            id,
            project_root: canonical_root,
            model: model.to_string(),
            ts: utc_now_rfc3339(),
            chain_id,
            parent_session_id,
            role,
            forked_from: None,
        })?;
        Ok(session)
    }

    /// Creates a brand-new forked session containing `SessionStarted` with `forked_from`
    /// lineage followed by `prefix_events` (skipping any prior `SessionStarted` header).
    pub fn create_fork_in(
        base_dir: &Path,
        project_root: &Path,
        model: &str,
        origin: ForkOrigin,
        prefix_events: &[SessionEvent],
    ) -> Result<Self, SessionError> {
        let (id, path, canonical_root, file) = create_writer_file(base_dir, project_root)?;
        let mut session = Self {
            id: id.clone(),
            name: None,
            path,
            writer: BufWriter::new(file),
            usage: TokenTotals::default(),
            current_step: 0,
            last_snapshot_hash: None,
            record_full_requests: false,
            has_step0_checkpoint: false,
            warned_write_err: false,
            quiet: false,
        };
        session.append(&SessionEvent::SessionStarted {
            v: SCHEMA_VERSION,
            id,
            project_root: canonical_root,
            model: model.to_string(),
            ts: utc_now_rfc3339(),
            chain_id: None,
            parent_session_id: None,
            role: None,
            forked_from: Some(origin),
        })?;
        for ev in prefix_events {
            if matches!(
                ev,
                SessionEvent::SessionStarted { .. }
                    | SessionEvent::SessionRenamed { .. }
                    | SessionEvent::SessionResumed { .. }
            ) {
                continue;
            }
            if let SessionEvent::SessionSnapshot {
                system_prompt,
                tool_specs,
                ..
            } = ev
            {
                session.last_snapshot_hash = Some(snapshot_hash(system_prompt, tool_specs));
            }
            session.append(ev)?;
        }
        Ok(session)
    }

    /// Synchronizes in-memory writer state (`current_step`, `usage`, `last_snapshot_hash`,
    /// `has_step0_checkpoint`, `name`) with a freshly loaded post-rewind/redo session.
    pub fn sync_from_loaded(&mut self, loaded: &LoadedSession) {
        self.current_step = loaded.active_step;
        self.usage = loaded.usage;
        self.name = loaded.name.clone();
        self.has_step0_checkpoint = loaded.checkpoints.iter().any(|cp| cp.step == 0);
        self.last_snapshot_hash = loaded
            .system_prompt
            .as_deref()
            .map(|sp| snapshot_hash(sp, &loaded.tool_specs));
    }

    pub fn with_record_full_requests(mut self, enabled: bool) -> Self {
        self.record_full_requests = enabled;
        self
    }

    pub fn record_full_requests(&self) -> bool {
        self.record_full_requests
    }

    pub fn current_step(&self) -> u32 {
        self.current_step
    }

    pub fn has_step0_checkpoint(&self) -> bool {
        self.has_step0_checkpoint
    }

    /// Emits `SessionEvent::SessionSnapshot` only if `(system_prompt, tool_specs)` has not
    /// been recorded yet or changed since the last snapshot.
    pub fn ensure_snapshot(&mut self, system_prompt: &str, tool_specs: &[ToolSpec]) {
        self.ensure_snapshot_with_budget(system_prompt, tool_specs, None);
    }

    pub fn ensure_snapshot_with_budget(
        &mut self,
        system_prompt: &str,
        tool_specs: &[ToolSpec],
        context_budget: Option<crate::context::ContextBudget>,
    ) {
        let digest = snapshot_hash(system_prompt, tool_specs);
        if self.last_snapshot_hash.as_deref() == Some(digest.as_str()) {
            return;
        }
        self.last_snapshot_hash = Some(digest);
        self.append_or_warn(&SessionEvent::SessionSnapshot {
            system_prompt: system_prompt.to_string(),
            tool_specs: tool_specs.to_vec(),
            context_budget,
            ts: utc_now_rfc3339(),
        });
    }

    pub fn name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub fn rename(&mut self, new_name: &str) -> Result<String, SessionError> {
        let cleaned = sanitize_session_name(new_name);
        self.append(&SessionEvent::SessionRenamed {
            name: cleaned.clone(),
            ts: utc_now_rfc3339(),
        })?;
        self.name = (!cleaned.is_empty()).then(|| cleaned.clone());
        Ok(cleaned)
    }

    pub fn append(&mut self, event: &SessionEvent) -> Result<(), SessionError> {
        match event {
            SessionEvent::Usage {
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                self.usage.record(*prompt_tokens, *completion_tokens);
            }
            SessionEvent::AssistantMessage { .. } => {
                self.current_step = self.current_step.saturating_add(1);
            }
            SessionEvent::Rewind { .. } | SessionEvent::Redo { .. } => {
                self.last_snapshot_hash = None;
            }
            SessionEvent::Checkpoint { step: 0, .. } => {
                self.has_step0_checkpoint = true;
            }
            _ => {}
        }
        let mut line = serde_json::to_string(event)?;
        line.push('\n');
        self.writer
            .write_all(line.as_bytes())
            .and_then(|()| self.writer.flush())
            .map_err(|source| SessionError::Io {
                path: self.path.clone(),
                source,
            })
    }

    pub fn usage(&self) -> TokenTotals {
        self.usage
    }

    pub fn with_quiet(mut self, quiet: bool) -> Self {
        self.quiet = quiet;
        self
    }

    pub fn append_or_warn(&mut self, event: &SessionEvent) {
        if let Err(err) = self.append(event)
            && !self.warned_write_err
        {
            self.warned_write_err = true;
            if !self.quiet {
                eprintln!("{DIM}warning: failed to persist session transcript: {err}{RESET}");
            }
        }
    }

    pub fn short_id(&self) -> &str {
        short_id_str(&self.id)
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;

    #[test]
    fn project_key_is_deterministic_distinct_and_filesystem_safe() {
        let dir = TempDir::new("key");
        let a = dir.mkdir("a/my app");
        let b = dir.mkdir("b/my app");

        let ka1 = project_key(&a);
        let ka2 = project_key(&a);
        let kb = project_key(&b);

        assert_eq!(ka1, ka2);
        assert_ne!(ka1, kb);
        assert!(ka1.starts_with("my-app-"), "{ka1}");
        assert!(
            ka1.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
            "{ka1}"
        );
    }

    #[test]
    fn create_in_writes_and_flushes_session_started_immediately() {
        let dir = TempDir::new("create");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let writer = SessionWriter::create_in(&data_dir, &project, "qwen3.8-27b").unwrap();
        assert!(writer.path().exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let file_mode = fs::metadata(writer.path()).unwrap().permissions().mode() & 0o777;
            let dir_mode = fs::metadata(writer.path().parent().unwrap())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(file_mode, 0o600, "session file mode {file_mode:o}");
            assert_eq!(dir_mode, 0o700, "session dir mode {dir_mode:o}");
        }
        assert_eq!(
            writer.path().file_name().unwrap().to_str().unwrap(),
            format!("{}.jsonl", writer.id())
        );

        // Read while writer is STILL open to prove flush() ran immediately.
        let raw = fs::read_to_string(writer.path()).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 1);

        let parsed: SessionEvent = serde_json::from_str(lines[0]).unwrap();
        match parsed {
            SessionEvent::SessionStarted {
                v,
                id,
                project_root,
                model,
                ts,
                chain_id,
                parent_session_id,
                role,
                ..
            } => {
                assert_eq!(v, SCHEMA_VERSION);
                assert_eq!(id, writer.id());
                assert_eq!(project_root, fs::canonicalize(&project).unwrap());
                assert_eq!(model, "qwen3.8-27b");
                assert!(OffsetDateTime::parse(&ts, &Rfc3339).is_ok(), "{ts}");
                assert_eq!(chain_id, None);
                assert_eq!(parent_session_id, None);
                assert_eq!(role, None);
            }
            other => panic!("expected SessionStarted, got {other:?}"),
        }
    }

    #[test]
    fn append_flushes_every_event_as_single_line_json_and_round_trips() {
        let dir = TempDir::new("append");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let events = [
            SessionEvent::UserMessage {
                text: "line1\nline2".into(),
                ts: utc_now_rfc3339(),
            },
            SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("checking\nfile".into()),
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"Cargo.toml"}"#.into(),
                    opaque_metadata: None,
                }],
                ts: utc_now_rfc3339(),
            },
            SessionEvent::ToolResult {
                call_id: "c1".into(),
                content: "a\nb\nc".into(),
                is_error: false,
                ts: utc_now_rfc3339(),
            },
            SessionEvent::Usage {
                prompt_tokens: 120,
                completion_tokens: 45,
                ts: utc_now_rfc3339(),
            },
        ];

        for (idx, event) in events.iter().enumerate() {
            writer.append(event).unwrap();
            // Verify flushed immediately while writer is still alive.
            let raw = fs::read_to_string(writer.path()).unwrap();
            let lines: Vec<&str> = raw.lines().collect();
            assert_eq!(lines.len(), idx + 2);
            let round_tripped: SessionEvent = serde_json::from_str(lines[idx + 1]).unwrap();
            assert_eq!(&round_tripped, event);
        }

        let raw = fs::read_to_string(writer.path()).unwrap();
        let types: Vec<String> = raw
            .lines()
            .map(|l| {
                let v: serde_json::Value = serde_json::from_str(l).unwrap();
                v["type"].as_str().unwrap().to_string()
            })
            .collect();
        assert_eq!(
            types,
            vec![
                "session_started",
                "user_message",
                "assistant_message",
                "tool_result",
                "usage"
            ]
        );
    }

    #[test]
    fn list_in_empty_and_scoped_per_project_newest_first() {
        let dir = TempDir::new("list");
        let data_dir = dir.mkdir("data");
        let repo_a = dir.mkdir("repo_a");
        let repo_b = dir.mkdir("repo_b");

        assert!(list_in(&data_dir, &repo_a).unwrap().0.is_empty());

        let mut s1 = SessionWriter::create_in(&data_dir, &repo_a, "m1").unwrap();
        s1.append(&SessionEvent::UserMessage {
            text: format!("first prompt {}", "é".repeat(70)),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        std::thread::sleep(std::time::Duration::from_millis(2));

        let mut s2 = SessionWriter::create_in(&data_dir, &repo_a, "m2").unwrap();
        s2.append(&SessionEvent::UserMessage {
            text: "second prompt".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        s2.append(&SessionEvent::UserMessage {
            text: "follow up".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();

        let _other = SessionWriter::create_in(&data_dir, &repo_b, "m3").unwrap();

        let (listed_a, warnings_a) = list_in(&data_dir, &repo_a).unwrap();
        assert!(warnings_a.is_empty());
        assert_eq!(listed_a.len(), 2);
        assert_eq!(listed_a[0].id, s2.id());
        assert_eq!(listed_a[0].turns, 2);
        assert_eq!(listed_a[0].first_prompt.as_deref(), Some("second prompt"));
        assert_eq!(listed_a[0].model.as_deref(), Some("m2"));

        assert_eq!(listed_a[1].id, s1.id());
        assert_eq!(listed_a[1].turns, 1);
        let snippet = listed_a[1].first_prompt.as_deref().unwrap();
        assert!(snippet.ends_with('…'), "{snippet}");
        assert_eq!(snippet.chars().count(), SNIPPET_CHARS + 1);

        let (listed_b, _) = list_in(&data_dir, &repo_b).unwrap();
        assert_eq!(listed_b.len(), 1);
        assert_eq!(listed_b[0].model.as_deref(), Some("m3"));

        assert_eq!(find_latest_in(&data_dir, &repo_a).unwrap().0, s2.path());

        // A newer 0-turn session (e.g. opened and closed without a prompt) must not hijack --continue.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _empty = SessionWriter::create_in(&data_dir, &repo_a, "m2").unwrap();
        assert_eq!(find_latest_in(&data_dir, &repo_a).unwrap().0, s2.path());
    }

    #[test]
    fn resolve_id_matches_exact_unique_prefix_missing_and_ambiguous() {
        let dir = TempDir::new("resolve");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");
        let sdir = sessions_dir_for(&data_dir, &project);
        fs::create_dir_all(&sdir).unwrap();

        let p1 = sdir.join("019b1111-0000-7000-8000-000000000001.jsonl");
        let p2 = sdir.join("019b1111-0000-7000-8000-000000000002.jsonl");
        let p3 = sdir.join("019b2222-0000-7000-8000-000000000003.jsonl");
        for p in [&p1, &p2, &p3] {
            fs::write(p, "").unwrap();
        }

        assert_eq!(
            resolve_id_in(&data_dir, &project, "019b1111-0000-7000-8000-000000000001").unwrap(),
            p1
        );
        assert_eq!(resolve_id_in(&data_dir, &project, "019b22").unwrap(), p3);
        assert!(matches!(
            resolve_id_in(&data_dir, &project, "deadbeef"),
            Err(SessionError::NotFound(_))
        ));
        assert!(matches!(
            resolve_id_in(&data_dir, &project, "019b1111"),
            Err(SessionError::Ambiguous { matches, .. }) if matches.len() == 2
        ));
    }

    #[test]
    fn load_session_and_open_append_replay_exact_history() {
        let dir = TempDir::new("replay");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let path = writer.path().to_path_buf();
        let id = writer.id().to_string();

        let call = ToolCall {
            id: "c1".into(),
            name: "read_file".into(),
            arguments: r#"{"path":"Cargo.toml"}"#.into(),
            opaque_metadata: None,
        };
        writer
            .append(&SessionEvent::UserMessage {
                text: "check Cargo.toml".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: None,
                tool_calls: vec![call.clone()],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::ToolResult {
                call_id: "c1".into(),
                content: "[package]\nname = \"capy\"".into(),
                is_error: false,
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::Usage {
                prompt_tokens: 100,
                completion_tokens: 20,
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("It is agent-capy.".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.id, id);
        assert_eq!(loaded.model.as_deref(), Some("fake"));
        assert_eq!(
            loaded.messages,
            vec![
                Message::User("check Cargo.toml".into()),
                Message::Assistant {
                    reasoning: None,
                    text: None,
                    tool_calls: vec![call.clone()],
                },
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: "[package]\nname = \"capy\"".into(),
                    is_error: false,
                },
                Message::Assistant {
                    reasoning: None,
                    text: Some("It is agent-capy.".into()),
                    tool_calls: vec![],
                },
            ]
        );

        // Resume with open_append and append a follow-up turn.
        assert_eq!(loaded.usage.prompt_tokens, 100);
        assert_eq!(loaded.usage.completion_tokens, 20);
        assert_eq!(loaded.usage.model_calls, 1);
        let mut resumed = SessionWriter::open_append(&loaded, "fake").unwrap();
        resumed
            .append(&SessionEvent::UserMessage {
                text: "thanks".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        resumed
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("you're welcome".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();

        let reloaded = load_session(&path).unwrap();
        assert_eq!(reloaded.messages.len(), 6);
        assert_eq!(reloaded.messages[4], Message::User("thanks".into()));
        assert_eq!(
            reloaded.messages[5],
            Message::Assistant {
                reasoning: None,
                text: Some("you're welcome".into()),
                tool_calls: vec![],
            }
        );
    }

    #[test]
    fn truncated_trailing_json_and_utf8_lines_skip_with_warning_and_append_cleanly() {
        let dir = TempDir::new("crash_tail");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "hello".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("world".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        // Append truncated UTF-8 JSON without trailing newline (simulating SIGKILL mid-write).
        let mut raw = fs::read(&path).unwrap();
        raw.extend_from_slice(br#"{"type":"user_message","text":"cut "#);
        raw.extend_from_slice(&[0xE2, 0x82]); // incomplete 3-byte UTF-8 sequence for '€'
        fs::write(&path, &raw).unwrap();

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.messages.len(), 2);
        assert!(
            loaded
                .warnings
                .iter()
                .any(|w| w.contains("truncated trailing line 4")),
            "{:?}",
            loaded.warnings
        );

        // open_append must clean the tail so new events land cleanly and reload without error.
        let mut resumed = SessionWriter::open_append(&loaded, "fake").unwrap();
        resumed
            .append(&SessionEvent::UserMessage {
                text: "after crash".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        resumed
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("back online".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();

        let reloaded = load_session(&path).unwrap();
        assert!(reloaded.warnings.is_empty(), "{:?}", reloaded.warnings);
        assert_eq!(reloaded.messages.len(), 4);
        assert_eq!(reloaded.messages[2], Message::User("after crash".into()));
    }

    #[test]
    fn open_append_adds_newline_when_valid_tail_lacks_one() {
        let dir = TempDir::new("no_nl");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "hi".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("yo".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        let mut bytes = fs::read(&path).unwrap();
        assert_eq!(bytes.pop(), Some(b'\n'));
        fs::write(&path, bytes).unwrap();

        let loaded = load_session(&path).unwrap();
        let mut resumed = SessionWriter::open_append(&loaded, "fake").unwrap();
        resumed
            .append(&SessionEvent::UserMessage {
                text: "second".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        resumed
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("ok".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();

        let reloaded = load_session(&path).unwrap();
        assert!(reloaded.warnings.is_empty(), "{:?}", reloaded.warnings);
        assert_eq!(reloaded.messages.len(), 4);
    }

    #[test]
    fn corrupt_line_in_middle_returns_corrupt_error_with_line_number() {
        let dir = TempDir::new("mid_corrupt");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let path = writer.path().to_path_buf();
        drop(writer);

        let mut raw = fs::read_to_string(&path).unwrap();
        raw.push_str("{broken json in middle\n");
        raw.push_str(
            &serde_json::to_string(&SessionEvent::UserMessage {
                text: "later".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap(),
        );
        raw.push('\n');
        fs::write(&path, raw).unwrap();

        let err = load_session(&path).unwrap_err();
        assert!(
            matches!(err, SessionError::Corrupt { line: 2, .. }),
            "{err:?}"
        );
        assert!(err.to_string().contains(":2:"), "{err}");
    }

    #[test]
    fn crash_mid_tool_loop_and_after_user_repair_cleanly() {
        let dir = TempDir::new("mid_turn");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        // Case 1: crashed between ToolResult c1 and c2.
        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "check two files".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: None,
                tool_calls: vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"a"}"#.into(),
                        opaque_metadata: None,
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "read_file".into(),
                        arguments: r#"{"path":"b"}"#.into(),
                        opaque_metadata: None,
                    },
                ],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::ToolResult {
                call_id: "c1".into(),
                content: "contents of a".into(),
                is_error: false,
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.messages.len(), 5);
        assert_eq!(
            loaded.messages[2],
            Message::ToolResult {
                call_id: "c1".into(),
                content: "contents of a".into(),
                is_error: false,
            }
        );
        assert!(matches!(
            &loaded.messages[3],
            Message::ToolResult {
                call_id,
                content,
                is_error: true,
            } if call_id == "c2" && content.contains("Interrupted")
        ));
        assert_eq!(
            loaded.messages[4],
            Message::Assistant {
                reasoning: None,
                text: Some("[interrupted]".into()),
                tool_calls: vec![],
            }
        );
        assert!(!loaded.warnings.is_empty());
        assert_eq!(loaded.repair_events.len(), 2);

        // Persisting the repairs via open_append and adding a follow-up turn must keep
        // a SECOND resume clean with zero orphaned tool calls and zero warnings.
        let mut resumed = SessionWriter::open_append(&loaded, "fake").unwrap();
        resumed
            .append(&SessionEvent::UserMessage {
                text: "try again".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        resumed
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("all fixed".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(resumed);

        let second_resume = load_session(&path).unwrap();
        assert!(
            second_resume.warnings.is_empty(),
            "{:?}",
            second_resume.warnings
        );
        assert!(second_resume.repair_events.is_empty());
        assert_eq!(second_resume.messages.len(), 7);
        assert!(matches!(
            &second_resume.messages[3],
            Message::ToolResult {
                call_id,
                content,
                is_error: true,
            } if call_id == "c2" && content.contains("Interrupted")
        ));
        assert_eq!(
            second_resume.messages[4],
            Message::Assistant {
                reasoning: None,
                text: Some("[interrupted]".into()),
                tool_calls: vec![],
            }
        );
        assert_eq!(second_resume.messages[5], Message::User("try again".into()));

        // Case 2: crashed immediately after UserMessage (no reply).
        let mut w2 = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let p2 = w2.path().to_path_buf();
        w2.append(&SessionEvent::UserMessage {
            text: "unanswered".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        drop(w2);

        let loaded2 = load_session(&p2).unwrap();
        assert_eq!(
            loaded2.messages,
            vec![
                Message::User("unanswered".into()),
                Message::Assistant {
                    reasoning: None,
                    text: Some("[interrupted]".into()),
                    tool_calls: vec![],
                },
            ]
        );
        assert!(
            loaded2
                .warnings
                .iter()
                .any(|w| w.contains("interrupted before a reply")),
            "{:?}",
            loaded2.warnings
        );
        assert_eq!(loaded2.repair_events.len(), 1);
        let mut resumed2 = SessionWriter::open_append(&loaded2, "fake").unwrap();
        resumed2
            .append(&SessionEvent::UserMessage {
                text: "retry".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        resumed2
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("done".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(resumed2);

        let second_resume2 = load_session(&p2).unwrap();
        assert!(
            second_resume2.warnings.is_empty(),
            "{:?}",
            second_resume2.warnings
        );
        assert_eq!(second_resume2.messages.len(), 4);
    }

    #[test]
    fn list_in_and_find_latest_skip_zero_byte_crash_files() {
        let dir = TempDir::new("zero_byte");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let mut valid = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        valid
            .append(&SessionEvent::UserMessage {
                text: "hello".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        let valid_id = valid.id().to_string();
        let valid_path = valid.path().to_path_buf();
        drop(valid);

        // Create a newer-looking 0-byte leftover file.
        let sdir = sessions_dir_for(&data_dir, &project);
        let dead = sdir.join("ffff9999-0000-7000-8000-000000000000.jsonl");
        fs::write(&dead, b"").unwrap();

        let (summaries, _) = list_in(&data_dir, &project).unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].id, valid_id);
        let (latest_path, latest_warnings) = find_latest_in(&data_dir, &project).unwrap();
        assert_eq!(latest_path, valid_path);
        assert_eq!(latest_warnings.len(), 1);
        assert!(latest_warnings[0].contains("empty session file"));
    }

    #[test]
    fn token_totals_accumulate_format_and_restore_across_resume() {
        let mut totals = TokenTotals::default();
        assert_eq!(totals.model_calls, 0);

        totals.record(1000, 150);
        assert_eq!(
            totals.to_string(),
            "session total: 1000 in, 150 out (1 call)"
        );

        totals.record(2500, 300);
        assert_eq!(
            totals.to_string(),
            "session total: 3500 in, 450 out (2 calls)"
        );

        let dir = TempDir::new("usage_resume");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");
        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::Usage {
                prompt_tokens: 1000,
                completion_tokens: 150,
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.usage.prompt_tokens, 1000);
        assert_eq!(loaded.usage.completion_tokens, 150);
        assert_eq!(loaded.usage.model_calls, 1);

        let mut resumed = SessionWriter::open_append(&loaded, "fake").unwrap();
        resumed
            .append(&SessionEvent::Usage {
                prompt_tokens: 2500,
                completion_tokens: 300,
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        assert_eq!(resumed.usage(), totals);
        drop(resumed);

        let reloaded = load_session(&path).unwrap();
        assert_eq!(reloaded.usage, totals);
    }

    #[test]
    fn compaction_event_replays_from_checkpoint_without_reinflating_old_turns() {
        let dir = TempDir::new("compaction_replay");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let mut writer = SessionWriter::create_in(&data_dir, &project, "fake").unwrap();
        let path = writer.path().to_path_buf();

        for i in 1..=4 {
            writer
                .append(&SessionEvent::UserMessage {
                    text: format!("turn {i} prompt"),
                    ts: utc_now_rfc3339(),
                })
                .unwrap();
            writer
                .append(&SessionEvent::AssistantMessage {
                    reasoning: None,
                    text: Some(format!("turn {i} answer")),
                    tool_calls: vec![],
                    ts: utc_now_rfc3339(),
                })
                .unwrap();
        }
        // Compact turns 2-3 while keeping turn 4 (2 messages) verbatim.
        writer
            .append(&SessionEvent::Compaction {
                summary: "Summary of turns 1-3: edited src/parse.rs.".into(),
                kept_tail: 2,
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        // Append turn 5 after compaction.
        writer
            .append(&SessionEvent::UserMessage {
                text: "turn 5 prompt".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("turn 5 answer".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        let loaded = load_session(&path).unwrap();
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        // Expected: [User("turn 1 prompt"), Assistant("[Summary...]"), User("turn 4"), Assistant("turn 4"), User("turn 5"), Assistant("turn 5")]
        assert_eq!(loaded.messages.len(), 6, "{:#?}", loaded.messages);
        assert_eq!(loaded.messages[0], Message::User("turn 1 prompt".into()));
        assert!(matches!(
            &loaded.messages[1],
            Message::Assistant { text: Some(t), tool_calls, .. }
                if tool_calls.is_empty() && t.contains("edited src/parse.rs.")
        ));
        assert_eq!(loaded.messages[2], Message::User("turn 4 prompt".into()));
        assert_eq!(loaded.messages[4], Message::User("turn 5 prompt".into()));
    }

    #[test]
    fn short_id_distinguishes_sessions_within_same_minute() {
        let a = Uuid::now_v7().to_string();
        std::thread::sleep(std::time::Duration::from_millis(2));
        let b = Uuid::now_v7().to_string();
        assert_ne!(short_id_str(&a), short_id_str(&b));
        assert_eq!(short_id_str(&a).len(), 18);
    }

    #[test]
    fn open_append_logs_session_resumed_and_updates_summary_model() {
        let dir = TempDir::new("resumed_event");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        let mut writer = SessionWriter::create_in(&data_dir, &project, "model-a").unwrap();
        let path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "hello".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("hi".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.model.as_deref(), Some("model-a"));

        let resumed = SessionWriter::open_append(&loaded, "model-b").unwrap();
        drop(resumed);

        let raw = fs::read_to_string(&path).unwrap();
        assert!(raw.contains("\"type\":\"session_resumed\""), "{raw}");

        let reloaded = load_session(&path).unwrap();
        assert_eq!(reloaded.model.as_deref(), Some("model-b"));
        assert_eq!(reloaded.messages.len(), 2);

        let (listed, _) = list_in(&data_dir, &project).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].model.as_deref(), Some("model-b"));
    }

    #[test]
    fn session_chains_link_list_chronologically_and_resolve_latest_without_breaking_v1() {
        let dir = TempDir::new("chains");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("repo");

        // Write a legacy v1 JSONL file with no chain_id/parent_session_id fields.
        let v1_dir = sessions_dir_for(&data_dir, &project);
        fs::create_dir_all(&v1_dir).unwrap();
        let v1_id = "01900000-0000-7000-8000-000000000001";
        let v1_path = v1_dir.join(format!("{v1_id}.jsonl"));
        fs::write(
            &v1_path,
            format!(
                "{{\"type\":\"session_started\",\"v\":1,\"id\":\"{v1_id}\",\"project_root\":\"/tmp\",\"model\":\"old\",\"ts\":\"2026-01-01T00:00:00Z\"}}\n\
                 {{\"type\":\"user_message\",\"text\":\"legacy\",\"ts\":\"2026-01-01T00:00:01Z\"}}\n"
            ),
        )
        .unwrap();
        let v1_loaded = load_session(&v1_path).unwrap();
        assert_eq!(v1_loaded.chain_id, None);
        assert_eq!(v1_loaded.parent_session_id, None);

        // Create a 2-session chain with Handoff and EarlyWrapUp events.
        let chain_id = new_chain_id();
        let mut s1 = SessionWriter::create_in_with_chain(
            &data_dir,
            &project,
            "qwen3",
            Some(SessionChainMeta {
                chain_id: chain_id.clone(),
                parent_session_id: None,
                role: Some("generator".into()),
            }),
        )
        .unwrap();
        s1.append(&SessionEvent::UserMessage {
            text: "session 1".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        s1.append(&SessionEvent::EarlyWrapUp {
            feature_id: "F001".into(),
            attempt: 1,
            check_passed: false,
            summary: "check failed".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        s1.append(&SessionEvent::Handoff {
            feature_id: "F001".into(),
            synthesized: false,
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        let s1_id = s1.id().to_string();
        drop(s1);
        std::thread::sleep(std::time::Duration::from_millis(2));

        let mut s2 = SessionWriter::create_in_with_chain(
            &data_dir,
            &project,
            "qwen3",
            Some(SessionChainMeta {
                chain_id: chain_id.clone(),
                parent_session_id: Some(s1_id.clone()),
                role: Some("evaluator".into()),
            }),
        )
        .unwrap();
        s2.append(&SessionEvent::UserMessage {
            text: "session 2".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        let s2_id = s2.id().to_string();
        let s2_path = s2.path().to_path_buf();
        drop(s2);

        let (listed, warnings) = list_in(&data_dir, &project).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(listed.len(), 3);

        let chain_prefix = short_id_str(&chain_id);
        let chain = list_chain_in(&data_dir, &project, chain_prefix).unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!(chain[0].id, s1_id);
        assert_eq!(chain[0].parent_session_id, None);
        assert_eq!(chain[1].id, s2_id);
        assert_eq!(chain[1].parent_session_id.as_deref(), Some(s1_id.as_str()));

        // Resolving by chain short ID picks the newest session in the chain (s2).
        let resolved = resolve_id_in(&data_dir, &project, chain_prefix).unwrap();
        assert_eq!(resolved, s2_path);
        let loaded_s2 = load_session(&resolved).unwrap();
        assert_eq!(loaded_s2.chain_id.as_deref(), Some(chain_id.as_str()));
        assert_eq!(loaded_s2.parent_session_id.as_deref(), Some(s1_id.as_str()));
    }

    #[test]
    fn session_rename_persists_in_summary_and_resolves_by_name() {
        let dir = TempDir::new("session_rename");
        let data_dir = dir.root.join("data");
        let project = dir.root.join("proj");
        fs::create_dir_all(&project).unwrap();

        let mut writer = SessionWriter::create_in(&data_dir, &project, "qwen3:8b").unwrap();
        writer
            .append(&SessionEvent::UserMessage {
                text: "fix auth bug".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        let cleaned = writer.rename("  Auth   Fix  ").unwrap();
        assert_eq!(cleaned, "Auth Fix");
        assert_eq!(writer.name(), Some("Auth Fix"));
        let path = writer.path().to_path_buf();
        drop(writer);

        let (listed, _) = list_in(&data_dir, &project).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name.as_deref(), Some("Auth Fix"));

        // Case-insensitive exact and prefix resolution by session name.
        assert_eq!(
            resolve_id_in(&data_dir, &project, "auth fix").unwrap(),
            path
        );
        assert_eq!(resolve_id_in(&data_dir, &project, "auth").unwrap(), path);

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.name.as_deref(), Some("Auth Fix"));

        // Renaming a crash-truncated session trims the broken tail instead of corrupting it.
        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        f.write_all(b"{\"type\":\"user_message\",\"text\":\"truncated")
            .unwrap();
        drop(f);
        assert_eq!(
            rename_session_file(&path, "Recovered").unwrap(),
            "Recovered"
        );
        let reloaded = load_session(&path).unwrap();
        assert_eq!(reloaded.name.as_deref(), Some("Recovered"));

        // Clearing a name with blank string removes it.
        assert_eq!(rename_session_file(&path, "   ").unwrap(), "");
        assert_eq!(load_session(&path).unwrap().name, None);

        // Ambiguous duplicate names include short session IDs in the error.
        let mut w2 = SessionWriter::create_in(&data_dir, &project, "qwen3:8b").unwrap();
        w2.rename("Dup").unwrap();
        rename_session_file(&path, "Dup").unwrap();
        let err = resolve_id_in(&data_dir, &project, "dup").unwrap_err();
        match err {
            SessionError::Ambiguous { matches, .. } => {
                assert_eq!(matches.len(), 2);
                assert!(
                    matches
                        .iter()
                        .all(|m| m.starts_with("Dup (") && m.ends_with(')'))
                );
            }
            other => panic!("expected Ambiguous, got {other:?}"),
        }
    }

    #[test]
    fn unknown_event_types_are_skipped_cleanly_by_list_and_load() {
        let dir = TempDir::new("unknown_events");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("proj");

        let mut writer = SessionWriter::create_in(&data_dir, &project, "qwen3:8b").unwrap();
        let path = writer.path().to_path_buf();
        writer
            .append(&SessionEvent::UserMessage {
                text: "hello".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("hi".into()),
                tool_calls: Vec::new(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        drop(writer);

        let mut f = OpenOptions::new().append(true).open(&path).unwrap();
        writeln!(
            f,
            r#"{{"type":"future_v3_event","nested":{{"a":1}},"ts":"2026-12-27T00:00:00Z"}}"#
        )
        .unwrap();
        drop(f);

        let (listed, warnings) = list_in(&data_dir, &project).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].turns, 1);

        let loaded = load_session(&path).unwrap();
        assert!(loaded.warnings.is_empty(), "{:?}", loaded.warnings);
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.active_step, 1);
    }

    #[test]
    fn rewind_and_redo_resolve_active_timeline_and_clear_on_new_prompt() {
        let dir = TempDir::new("rewind_redo");
        let data_dir = dir.mkdir("data");
        let project = dir.mkdir("proj");

        let mut w = SessionWriter::create_in(&data_dir, &project, "qwen3:8b").unwrap();
        let path = w.path().to_path_buf();
        w.append(&SessionEvent::UserMessage {
            text: "p1".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::AssistantMessage {
            reasoning: None,
            text: Some("a1".into()),
            tool_calls: Vec::new(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::UserMessage {
            text: "p2".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::AssistantMessage {
            reasoning: None,
            text: Some("a2".into()),
            tool_calls: Vec::new(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();

        let (raw, _, _) = read_raw_events(&path).unwrap();
        let tl = resolve_active_timeline(&raw);
        assert_eq!(tl.active_step, 2);
        assert_eq!(prompt_rewind_target(&tl.events, 1), Some(1));
        assert_eq!(prompt_rewind_target(&tl.events, 2), Some(0));
        assert_eq!(step_rewind_target(&tl.events, 1), Some(1));

        // Undo 1 prompt -> back to step 1
        w.append(&SessionEvent::Rewind {
            to_step: 1,
            safety_checkpoint: Some("refs/capy/test/safety-1".into()),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.active_step, 1);
        assert_eq!(loaded.redo_depth, 1);
        assert_eq!(loaded.messages.len(), 2);

        // Undo another prompt -> back to step 0
        w.append(&SessionEvent::Rewind {
            to_step: 0,
            safety_checkpoint: Some("refs/capy/test/safety-2".into()),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.active_step, 0);
        assert_eq!(loaded.redo_depth, 2);
        assert!(loaded.messages.is_empty());

        // Redo once -> back to step 1
        w.append(&SessionEvent::Redo {
            restored_checkpoint: Some("refs/capy/test/safety-2".into()),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.active_step, 1);
        assert_eq!(loaded.redo_depth, 1);
        assert_eq!(loaded.messages.len(), 2);

        // New user prompt clears redo stack
        w.append(&SessionEvent::UserMessage {
            text: "p3".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::AssistantMessage {
            reasoning: None,
            text: Some("a3".into()),
            tool_calls: Vec::new(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.active_step, 2);
        assert_eq!(loaded.redo_depth, 0);
        assert_eq!(loaded.messages.len(), 4);
    }

    #[test]
    fn canonical_hashes_are_key_order_independent_and_deterministic() {
        let a = serde_json::json!({"b": 1, "a": {"d": 4, "c": 3}});
        let b = serde_json::json!({"a": {"c": 3, "d": 4}, "b": 1});
        assert_eq!(canonical_json_string(&a), canonical_json_string(&b));

        let msgs = vec![Message::System("sys".into()), Message::User("hello".into())];
        assert_eq!(hash_messages(&msgs), hash_messages(&msgs));
    }

    #[test]
    fn rewind_preserves_rename_legacy_usage_split_and_repair_step_count() {
        let dir = TempDir::new("rewind_rename_repair");
        let base = dir.root.join("data");
        let project = dir.root.join("proj");
        fs::create_dir_all(&project).unwrap();

        // 1. Legacy v1 Usage right before next AssistantMessage must NOT be swallowed into step 1.
        let legacy_events = vec![
            SessionEvent::UserMessage {
                text: "go".into(),
                ts: utc_now_rfc3339(),
            },
            SessionEvent::Usage {
                prompt_tokens: 10,
                completion_tokens: 5,
                ts: utc_now_rfc3339(),
            },
            SessionEvent::AssistantMessage {
                reasoning: None,
                text: None,
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            },
            SessionEvent::ToolResult {
                call_id: "c1".into(),
                content: "ok".into(),
                is_error: false,
                ts: utc_now_rfc3339(),
            },
            SessionEvent::Usage {
                prompt_tokens: 20,
                completion_tokens: 8,
                ts: utc_now_rfc3339(),
            },
            SessionEvent::AssistantMessage {
                reasoning: None,
                text: Some("done".into()),
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            },
        ];
        let split = step_split_index(&legacy_events, 1);
        assert_eq!(split, 4, "must stop before step 2's Usage at index 4");

        // 2. Rename survives Rewind + new prompt; open_append advances current_step on repair_events.
        let mut w = SessionWriter::create_in(&base, &project, "m1").unwrap();
        let path = w.path().to_path_buf();
        w.append(&SessionEvent::UserMessage {
            text: "p1".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::AssistantMessage {
            reasoning: None,
            text: Some("a1".into()),
            tool_calls: vec![],
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.rename("my-session").unwrap();
        w.append(&SessionEvent::Rewind {
            to_step: 0,
            safety_checkpoint: None,
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        // Crash right after a UserMessage (no AssistantMessage yet).
        w.append(&SessionEvent::UserMessage {
            text: "crashed".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        drop(w);

        let loaded = load_session(&path).unwrap();
        assert_eq!(loaded.name.as_deref(), Some("my-session"));
        assert_eq!(loaded.active_step, 0);
        assert!(!loaded.repair_events.is_empty());

        let reopened = SessionWriter::open_append(&loaded, "m1").unwrap();
        assert_eq!(
            reopened.current_step(),
            1,
            "open_append must advance current_step for synthesized [interrupted] AssistantMessage"
        );
    }

    #[test]
    fn compaction_stage1_reasoning_only_round_trips_and_preserves_tool_outputs() {
        let dir = TempDir::new("stage1_reasoning_only");
        let base = dir.root.join("data");
        let project = dir.root.join("proj");
        fs::create_dir_all(&project).unwrap();

        let big_output = "line\n".repeat(400);
        let mut w = SessionWriter::create_in(&base, &project, "m1").unwrap();
        let path = w.path().to_path_buf();
        w.append(&SessionEvent::UserMessage {
            text: "inspect".into(),
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::AssistantMessage {
            reasoning: Some("long chain of thought".repeat(40)),
            text: None,
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"a.rs"}"#.into(),
                opaque_metadata: None,
            }],
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::ToolResult {
            call_id: "c1".into(),
            content: big_output.clone(),
            is_error: false,
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::AssistantMessage {
            reasoning: Some("recent thought".into()),
            text: Some("done".into()),
            tool_calls: vec![],
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        w.append(&SessionEvent::CompactionStage1 {
            elided_count: 1,
            kept_recent: 1,
            reasoning_only: true,
            ts: utc_now_rfc3339(),
        })
        .unwrap();
        drop(w);

        let loaded = load_session(&path).unwrap();
        match &loaded.messages[1] {
            Message::Assistant { reasoning, .. } => {
                assert!(reasoning.is_none(), "old reasoning must be elided");
            }
            other => panic!("expected old assistant message, got {other:?}"),
        }
        match &loaded.messages[2] {
            Message::ToolResult { content, .. } => {
                assert_eq!(
                    content, &big_output,
                    "reasoning_only Stage 1 must keep tool outputs verbatim on replay"
                );
            }
            other => panic!("expected tool result, got {other:?}"),
        }
        match &loaded.messages[3] {
            Message::Assistant { reasoning, .. } => {
                assert_eq!(reasoning.as_deref(), Some("recent thought"));
            }
            other => panic!("expected recent assistant message, got {other:?}"),
        }

        // Legacy JSONL without `reasoning_only` field defaults to false and elides tool outputs.
        let legacy_line = r#"{"type":"compaction_stage1","elided_count":1,"kept_recent":1,"ts":"2026-01-01T00:00:00Z"}"#;
        let parsed: SessionEvent = serde_json::from_str(legacy_line).unwrap();
        assert!(matches!(
            parsed,
            SessionEvent::CompactionStage1 {
                reasoning_only: false,
                kept_recent: 1,
                ..
            }
        ));
    }

    #[test]
    fn prompt_rewind_target_ignores_synthetic_harness_notices() {
        let events = vec![
            SessionEvent::UserMessage {
                text: "refactor auth".into(),
                ts: utc_now_rfc3339(),
            },
            SessionEvent::AssistantMessage {
                text: Some("step 1".into()),
                reasoning: None,
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            },
            SessionEvent::UserMessage {
                text: "[HARNESS NOTICE] Turn budget low.".into(),
                ts: utc_now_rfc3339(),
            },
            SessionEvent::AssistantMessage {
                text: Some("step 2".into()),
                reasoning: None,
                tool_calls: vec![],
                ts: utc_now_rfc3339(),
            },
        ];
        // Undoing 1 prompt must rewind to step 0 (before "refactor auth"), not step 1.
        assert_eq!(prompt_rewind_target(&events, 1), Some(0));
    }
}

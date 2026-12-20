use crate::cli::{DIM, RESET};
use crate::message::{Message, ToolCall};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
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
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEvent {
    SessionStarted {
        v: u32,
        id: String,
        project_root: PathBuf,
        model: String,
        ts: String,
    },
    UserMessage {
        text: String,
        ts: String,
    },
    AssistantMessage {
        text: Option<String>,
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
}

/// Returns `$XDG_DATA_HOME/capy`, falling back to `~/.local/share/capy` on all platforms.
pub fn user_data_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("capy"));
    }
    directories::BaseDirs::new()
        .map(|dirs| dirs.home_dir().join(".local").join("share").join("capy"))
}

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    pub id: String,
    pub started_at: Option<String>,
    pub updated_at: Option<String>,
    pub model: Option<String>,
    pub turns: usize,
    pub first_prompt: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSession {
    pub id: String,
    pub path: PathBuf,
    pub model: Option<String>,
    pub messages: Vec<Message>,
}

pub fn list(project_root: &Path) -> Result<Vec<SessionSummary>, SessionError> {
    let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
    list_in(&base_dir, project_root)
}

pub fn list_in(base_dir: &Path, project_root: &Path) -> Result<Vec<SessionSummary>, SessionError> {
    let entries = session_files_in(base_dir, project_root)?;
    let mut summaries = Vec::with_capacity(entries.len());
    for (id, path) in entries {
        summaries.push(summarize_file(&id, &path)?);
    }
    Ok(summaries)
}

pub fn find_latest(project_root: &Path) -> Result<PathBuf, SessionError> {
    let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
    find_latest_in(&base_dir, project_root)
}

pub fn find_latest_in(base_dir: &Path, project_root: &Path) -> Result<PathBuf, SessionError> {
    let entries = session_files_in(base_dir, project_root)?;
    for (id, path) in entries {
        match summarize_file(&id, &path) {
            Ok(summary) if summary.turns > 0 => return Ok(path),
            Ok(_) => {}
            Err(err) => {
                eprintln!("{DIM}warning: skipping unreadable session {id}: {err}{RESET}");
            }
        }
    }
    Err(SessionError::NotFound(
        "no saved sessions for this project".into(),
    ))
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
        .into_iter()
        .filter(|(id, _)| id.starts_with(needle))
        .collect();
    match matches.len() {
        0 => Err(SessionError::NotFound(needle.to_string())),
        1 => Ok(matches.into_iter().next().expect("checked len == 1").1),
        _ => Err(SessionError::Ambiguous {
            prefix: needle.to_string(),
            matches: matches.into_iter().map(|(id, _)| id).collect(),
        }),
    }
}

pub fn load_session(path: &Path) -> Result<LoadedSession, SessionError> {
    let file = File::open(path).map_err(|source| SessionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(file);
    let mut id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let mut model = None;
    let mut messages = Vec::new();

    for line_res in reader.lines() {
        let line = line_res.map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let event: SessionEvent = serde_json::from_str(trimmed)?;
        match event {
            SessionEvent::SessionStarted {
                id: started_id,
                model: started_model,
                ..
            } => {
                id = started_id;
                model = Some(started_model);
            }
            SessionEvent::UserMessage { text, .. } => {
                messages.push(Message::User(text));
            }
            SessionEvent::AssistantMessage {
                text, tool_calls, ..
            } => {
                messages.push(Message::Assistant { text, tool_calls });
            }
            SessionEvent::ToolResult {
                call_id, content, ..
            } => {
                messages.push(Message::ToolResult { call_id, content });
            }
            SessionEvent::Usage { .. } => {}
        }
    }

    Ok(LoadedSession {
        id,
        path: path.to_path_buf(),
        model,
        messages,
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

fn summarize_file(id: &str, path: &Path) -> Result<SessionSummary, SessionError> {
    let file = File::open(path).map_err(|source| SessionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let reader = BufReader::new(file);
    let mut summary = SessionSummary {
        id: id.to_string(),
        started_at: None,
        updated_at: None,
        model: None,
        turns: 0,
        first_prompt: None,
    };

    for line_res in reader.lines() {
        let line = line_res.map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let event: SessionEvent = serde_json::from_str(trimmed)?;
        match event {
            SessionEvent::SessionStarted {
                id: started_id,
                model,
                ts,
                ..
            } => {
                summary.id = started_id;
                summary.model = Some(model);
                if summary.started_at.is_none() {
                    summary.started_at = Some(ts.clone());
                }
                summary.updated_at = Some(ts);
            }
            SessionEvent::UserMessage { text, ts } => {
                summary.turns += 1;
                if summary.first_prompt.is_none() {
                    summary.first_prompt = Some(prompt_snippet(&text));
                }
                summary.updated_at = Some(ts);
            }
            SessionEvent::AssistantMessage { ts, .. }
            | SessionEvent::ToolResult { ts, .. }
            | SessionEvent::Usage { ts, .. } => {
                summary.updated_at = Some(ts);
            }
        }
    }

    Ok(summary)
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
    &id[..id.floor_char_boundary(8)]
}

pub struct SessionWriter {
    id: String,
    path: PathBuf,
    writer: BufWriter<File>,
    warned_write_err: bool,
}

impl SessionWriter {
    pub fn create(project_root: &Path, model: &str) -> Result<Self, SessionError> {
        let base_dir = user_data_dir().ok_or(SessionError::NoDataDir)?;
        Self::create_in(&base_dir, project_root, model)
    }

    pub fn open_append(path: PathBuf, id: String) -> Result<Self, SessionError> {
        let file = OpenOptions::new()
            .append(true)
            .open(&path)
            .map_err(|source| SessionError::Io {
                path: path.clone(),
                source,
            })?;
        Ok(Self {
            id,
            path,
            writer: BufWriter::new(file),
            warned_write_err: false,
        })
    }

    pub fn create_in(
        base_dir: &Path,
        project_root: &Path,
        model: &str,
    ) -> Result<Self, SessionError> {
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
        let mut session = Self {
            id: id.clone(),
            path,
            writer: BufWriter::new(file),
            warned_write_err: false,
        };
        session.append(&SessionEvent::SessionStarted {
            v: SCHEMA_VERSION,
            id,
            project_root: canonical_root,
            model: model.to_string(),
            ts: utc_now_rfc3339(),
        })?;
        Ok(session)
    }

    pub fn append(&mut self, event: &SessionEvent) -> Result<(), SessionError> {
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

    pub fn append_or_warn(&mut self, event: &SessionEvent) {
        if let Err(err) = self.append(event)
            && !self.warned_write_err
        {
            self.warned_write_err = true;
            eprintln!("{DIM}warning: failed to persist session transcript: {err}{RESET}");
        }
    }

    pub fn short_id(&self) -> &str {
        short_id_str(&self.id)
    }

    #[cfg(test)]
    pub fn id(&self) -> &str {
        &self.id
    }

    #[cfg(test)]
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
            } => {
                assert_eq!(v, SCHEMA_VERSION);
                assert_eq!(id, writer.id());
                assert_eq!(project_root, fs::canonicalize(&project).unwrap());
                assert_eq!(model, "qwen3.8-27b");
                assert!(OffsetDateTime::parse(&ts, &Rfc3339).is_ok(), "{ts}");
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
                text: Some("checking\nfile".into()),
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"Cargo.toml"}"#.into(),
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

        assert!(list_in(&data_dir, &repo_a).unwrap().is_empty());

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

        let listed_a = list_in(&data_dir, &repo_a).unwrap();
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

        let listed_b = list_in(&data_dir, &repo_b).unwrap();
        assert_eq!(listed_b.len(), 1);
        assert_eq!(listed_b[0].model.as_deref(), Some("m3"));

        assert_eq!(find_latest_in(&data_dir, &repo_a).unwrap(), s2.path());

        // A newer 0-turn session (e.g. opened and closed without a prompt) must not hijack --continue.
        std::thread::sleep(std::time::Duration::from_millis(2));
        let _empty = SessionWriter::create_in(&data_dir, &repo_a, "m2").unwrap();
        assert_eq!(find_latest_in(&data_dir, &repo_a).unwrap(), s2.path());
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
        };
        writer
            .append(&SessionEvent::UserMessage {
                text: "check Cargo.toml".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        writer
            .append(&SessionEvent::AssistantMessage {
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
                    text: None,
                    tool_calls: vec![call.clone()],
                },
                Message::ToolResult {
                    call_id: "c1".into(),
                    content: "[package]\nname = \"capy\"".into(),
                },
                Message::Assistant {
                    text: Some("It is agent-capy.".into()),
                    tool_calls: vec![],
                },
            ]
        );

        // Resume with open_append and append a follow-up turn.
        let mut resumed = SessionWriter::open_append(path.clone(), id).unwrap();
        resumed
            .append(&SessionEvent::UserMessage {
                text: "thanks".into(),
                ts: utc_now_rfc3339(),
            })
            .unwrap();
        resumed
            .append(&SessionEvent::AssistantMessage {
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
                text: Some("you're welcome".into()),
                tool_calls: vec![],
            }
        );
    }
}

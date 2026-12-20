use crate::cli::{DIM, RESET};
use crate::message::ToolCall;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use uuid::Uuid;

pub const SCHEMA_VERSION: u32 = 1;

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
        &self.id[..self.id.floor_char_boundary(8)]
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
}

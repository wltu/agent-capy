use crate::HarnessError;
use crate::features::FeatureId;
use capy_core::session::{project_key, user_data_dir, utc_now_rfc3339};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

pub const HANDOFF_REL_PATH: &str = ".capy/handoff.json";
pub const HANDOFF_SCHEMA_VERSION: u32 = 1;

const MIN_GOAL_CHARS: usize = 12;
const MIN_IN_PROGRESS_CHARS: usize = 8;
const MIN_STEP_CHARS: usize = 8;
const MIN_WHY_CHARS: usize = 5;

const PLACEHOLDER_STRINGS: &[&str] = &[
    "todo",
    "tbd",
    "none",
    "n/a",
    "na",
    "wip",
    "continue",
    "keep working",
    "more work",
    "continued working",
    "in progress",
    "working on it",
    "same",
    "fix it",
    "finish it",
    "see above",
    "various",
    "stuff",
    "things",
];

fn normalize_for_placeholder_check(s: &str) -> String {
    s.trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | '?' | ':' | ';' | '-' | '_'))
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

fn is_placeholder(s: &str) -> bool {
    let norm = normalize_for_placeholder_check(s);
    norm.is_empty() || PLACEHOLDER_STRINGS.contains(&norm.as_str())
}

fn validate_text_field(
    field_name: &str,
    raw: &str,
    min_chars: usize,
) -> Result<String, HarnessError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HarnessError::Validation(format!(
            "handoff `{field_name}` must not be empty"
        )));
    }
    if is_placeholder(trimmed) {
        return Err(HarnessError::Validation(format!(
            "handoff `{field_name}` is too vague/placeholder (`{trimmed}`); be specific"
        )));
    }
    if trimmed.chars().count() < min_chars {
        return Err(HarnessError::Validation(format!(
            "handoff `{field_name}` must be at least {min_chars} characters (got `{trimmed}`)"
        )));
    }
    Ok(trimmed.to_string())
}

fn validate_optional_list(
    field_name: &str,
    items: Vec<String>,
) -> Result<Vec<String>, HarnessError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            return Err(HarnessError::Validation(format!(
                "handoff `{field_name}` must not contain blank entries"
            )));
        }
        out.push(trimmed.to_string());
    }
    Ok(out)
}

/// Normalizes a project-relative file path and rejects absolute paths,
/// parent traversal (`..`), and `.git/` internals.
pub fn normalize_relative_path(raw: &str) -> Result<String, HarnessError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HarnessError::Validation(
            "handoff `files_touched[].path` must not be empty".into(),
        ));
    }
    if trimmed.contains('\0') {
        return Err(HarnessError::Validation(
            "handoff `files_touched[].path` must not contain NUL bytes".into(),
        ));
    }

    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(HarnessError::Validation(format!(
            "handoff `files_touched` path `{trimmed}` must be relative to the project root"
        )));
    }

    let mut parts = Vec::new();
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(seg) => {
                let s = seg.to_str().ok_or_else(|| {
                    HarnessError::Validation(format!(
                        "handoff `files_touched` path `{trimmed}` must be valid UTF-8"
                    ))
                })?;
                parts.push(s);
            }
            Component::ParentDir => {
                return Err(HarnessError::Validation(format!(
                    "handoff `files_touched` path `{trimmed}` must not contain `..`"
                )));
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(HarnessError::Validation(format!(
                    "handoff `files_touched` path `{trimmed}` must be relative to the project root"
                )));
            }
        }
    }

    if parts.is_empty() {
        return Err(HarnessError::Validation(format!(
            "handoff `files_touched` path `{trimmed}` must name a file"
        )));
    }
    if parts[0] == ".git" {
        return Err(HarnessError::Validation(format!(
            "handoff `files_touched` path `{trimmed}` must not reference `.git`"
        )));
    }

    Ok(parts.join("/"))
}

/// Validated file reference describing a modified or inspected file that matters
/// to the next session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileNote {
    path: String,
    why: String,
}

impl FileNote {
    pub fn new(path: impl Into<String>, why: impl Into<String>) -> Result<Self, HarnessError> {
        let path = normalize_relative_path(&path.into())?;
        let why = validate_text_field("files_touched[].why", &why.into(), MIN_WHY_CHARS)?;
        Ok(Self { path, why })
    }

    pub fn path(&self) -> &str {
        &self.path
    }

    pub fn why(&self) -> &str {
        &self.why
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFileNote {
    path: String,
    why: String,
}

impl TryFrom<RawFileNote> for FileNote {
    type Error = HarnessError;

    fn try_from(raw: RawFileNote) -> Result<Self, Self::Error> {
        FileNote::new(raw.path, raw.why)
    }
}

impl<'de> Deserialize<'de> for FileNote {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = RawFileNote::deserialize(deserializer)?;
        FileNote::try_from(raw).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone)]
pub struct HandoffNoteInput {
    pub feature_id: FeatureId,
    pub goal: String,
    pub completed: Vec<String>,
    pub in_progress: String,
    pub next_steps: Vec<String>,
    pub open_problems: Vec<String>,
    pub files_touched: Vec<FileNote>,
    pub key_commands: Vec<String>,
}

/// Validated, self-sufficient handoff note persisted at `.capy/handoff.json`.
/// Constructible only via `HandoffNote::new` (model-authored) or
/// `HandoffNote::synthesized` (harness forced-fallback), and re-validated on load.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "RawHandoffNote")]
pub struct HandoffNote {
    schema_version: u32,
    feature_id: FeatureId,
    goal: String,
    completed: Vec<String>,
    in_progress: String,
    next_steps: Vec<String>,
    open_problems: Vec<String>,
    files_touched: Vec<FileNote>,
    key_commands: Vec<String>,
    created_at: String,
    synthesized: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    chain_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_session_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHandoffNote {
    schema_version: u32,
    feature_id: FeatureId,
    goal: String,
    #[serde(default)]
    completed: Vec<String>,
    in_progress: String,
    next_steps: Vec<String>,
    #[serde(default)]
    open_problems: Vec<String>,
    #[serde(default)]
    files_touched: Vec<FileNote>,
    #[serde(default)]
    key_commands: Vec<String>,
    created_at: String,
    #[serde(default)]
    synthesized: bool,
    #[serde(default)]
    chain_id: Option<String>,
    #[serde(default)]
    source_session_id: Option<String>,
}

impl TryFrom<RawHandoffNote> for HandoffNote {
    type Error = HarnessError;

    fn try_from(raw: RawHandoffNote) -> Result<Self, Self::Error> {
        if raw.schema_version != HANDOFF_SCHEMA_VERSION {
            return Err(HarnessError::Validation(format!(
                "unsupported handoff schema_version {} (expected {HANDOFF_SCHEMA_VERSION})",
                raw.schema_version
            )));
        }
        if raw.created_at.trim().is_empty() {
            return Err(HarnessError::Validation(
                "handoff `created_at` must not be empty".into(),
            ));
        }
        let mut note = build_validated(
            HandoffNoteInput {
                feature_id: raw.feature_id,
                goal: raw.goal,
                completed: raw.completed,
                in_progress: raw.in_progress,
                next_steps: raw.next_steps,
                open_problems: raw.open_problems,
                files_touched: raw.files_touched,
                key_commands: raw.key_commands,
            },
            raw.created_at.trim().to_string(),
            raw.synthesized,
        )?;
        note.chain_id = raw.chain_id.filter(|s| !s.trim().is_empty());
        note.source_session_id = raw.source_session_id.filter(|s| !s.trim().is_empty());
        Ok(note)
    }
}

fn build_validated(
    input: HandoffNoteInput,
    created_at: String,
    synthesized: bool,
) -> Result<HandoffNote, HarnessError> {
    let goal = validate_text_field("goal", &input.goal, MIN_GOAL_CHARS)?;
    let in_progress =
        validate_text_field("in_progress", &input.in_progress, MIN_IN_PROGRESS_CHARS)?;
    let completed = validate_optional_list("completed", input.completed)?;
    let open_problems = validate_optional_list("open_problems", input.open_problems)?;
    let key_commands = validate_optional_list("key_commands", input.key_commands)?;

    if input.next_steps.is_empty() {
        return Err(HarnessError::Validation(
            "handoff `next_steps` must contain at least one concrete step".into(),
        ));
    }
    let mut next_steps = Vec::with_capacity(input.next_steps.len());
    for step in input.next_steps {
        next_steps.push(validate_text_field("next_steps[]", &step, MIN_STEP_CHARS)?);
    }

    if !synthesized && input.files_touched.is_empty() {
        return Err(HarnessError::Validation(
            "handoff `files_touched` must list at least one modified or inspected file".into(),
        ));
    }
    let mut seen_paths = HashSet::with_capacity(input.files_touched.len());
    let mut files_touched = Vec::with_capacity(input.files_touched.len());
    for file_note in input.files_touched {
        let validated = FileNote::new(file_note.path, file_note.why)?;
        if !seen_paths.insert(validated.path.clone()) {
            return Err(HarnessError::Validation(format!(
                "handoff `files_touched` contains duplicate path `{}`",
                validated.path
            )));
        }
        files_touched.push(validated);
    }

    Ok(HandoffNote {
        schema_version: HANDOFF_SCHEMA_VERSION,
        feature_id: input.feature_id,
        goal,
        completed,
        in_progress,
        next_steps,
        open_problems,
        files_touched,
        key_commands,
        created_at,
        synthesized,
        chain_id: None,
        source_session_id: None,
    })
}

impl HandoffNote {
    /// Constructs a validated model-authored handoff note.
    pub fn new(input: HandoffNoteInput) -> Result<Self, HarnessError> {
        build_validated(input, utc_now_rfc3339(), false)
    }

    /// Constructs a harness-synthesized fallback handoff note after a forced reset.
    /// Permits an empty `files_touched` only when the session saw zero files.
    pub(crate) fn synthesized(input: HandoffNoteInput) -> Result<Self, HarnessError> {
        build_validated(input, utc_now_rfc3339(), true)
    }

    pub fn with_chain_metadata(
        mut self,
        chain_id: Option<String>,
        source_session_id: Option<String>,
    ) -> Self {
        self.chain_id = chain_id.filter(|s| !s.trim().is_empty());
        self.source_session_id = source_session_id.filter(|s| !s.trim().is_empty());
        self
    }

    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    pub fn feature_id(&self) -> &FeatureId {
        &self.feature_id
    }

    pub fn goal(&self) -> &str {
        &self.goal
    }

    pub fn completed(&self) -> &[String] {
        &self.completed
    }

    pub fn in_progress(&self) -> &str {
        &self.in_progress
    }

    pub fn next_steps(&self) -> &[String] {
        &self.next_steps
    }

    pub fn open_problems(&self) -> &[String] {
        &self.open_problems
    }

    pub fn files_touched(&self) -> &[FileNote] {
        &self.files_touched
    }

    pub fn key_commands(&self) -> &[String] {
        &self.key_commands
    }

    pub fn created_at(&self) -> &str {
        &self.created_at
    }

    pub fn synthesized_flag(&self) -> bool {
        self.synthesized
    }

    pub fn chain_id(&self) -> Option<&str> {
        self.chain_id.as_deref()
    }

    pub fn source_session_id(&self) -> Option<&str> {
        self.source_session_id.as_deref()
    }

    /// Renders a concise, scannable Markdown brief for injecting into a fresh
    /// session's initial prompt.
    pub fn render_markdown(&self) -> String {
        let origin = if self.synthesized {
            " (harness-synthesized fallback)"
        } else {
            ""
        };
        let mut out = format!(
            "#### Handoff Note for `{}`{origin}\n\
             - **Goal:** {}\n\
             - **In progress:** {}\n",
            self.feature_id, self.goal, self.in_progress
        );

        out.push_str("\n**Next steps (start here):**\n");
        for (idx, step) in self.next_steps.iter().enumerate() {
            out.push_str(&format!("{}. {step}\n", idx + 1));
        }

        if !self.files_touched.is_empty() {
            out.push_str("\n**Key files (`files_touched`):**\n");
            for f in &self.files_touched {
                out.push_str(&format!("- `{}` — {}\n", f.path, f.why));
            }
        }

        if !self.key_commands.is_empty() {
            out.push_str("\n**Key commands:**\n");
            for cmd in &self.key_commands {
                out.push_str(&format!("- `{cmd}`\n"));
            }
        }

        if !self.completed.is_empty() {
            out.push_str("\n**Already completed:**\n");
            for item in &self.completed {
                out.push_str(&format!("- {item}\n"));
            }
        }

        if !self.open_problems.is_empty() {
            out.push_str("\n**Open problems / blockers:**\n");
            for prob in &self.open_problems {
                out.push_str(&format!("- {prob}\n"));
            }
        }

        out
    }
}

pub fn save_handoff_atomic(path: &Path, note: &HandoffNote) -> Result<(), HarnessError> {
    let mut bytes = serde_json::to_vec_pretty(note).map_err(|e| HarnessError::Serialize {
        context: path.display().to_string(),
        message: e.to_string(),
    })?;
    bytes.push(b'\n');
    capy_tools::write_atomic(path, &bytes)?;
    Ok(())
}

/// Loads and validates `.capy/handoff.json`. Returns `Ok(None)` if absent;
/// rejects symlinks and invalid schemas.
pub fn load_handoff(path: &Path) -> Result<Option<HandoffNote>, HarnessError> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            return Err(HarnessError::Validation(format!(
                "handoff file {} must not be a symlink",
                path.display()
            )));
        }
        Ok(meta) if !meta.is_file() => {
            return Err(HarnessError::Validation(format!(
                "handoff path {} is not a regular file",
                path.display()
            )));
        }
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to stat {}", path.display()),
                e,
            ));
        }
    }

    let raw = fs::read_to_string(path)
        .map_err(|e| HarnessError::io(format!("failed to read {}", path.display()), e))?;
    let note: HandoffNote = serde_json::from_str(&raw).map_err(|source| HarnessError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    Ok(Some(note))
}

pub fn handoffs_dir_for(base_dir: &Path, project_root: &Path) -> PathBuf {
    base_dir.join("handoffs").join(project_key(project_root))
}

fn sanitize_archive_label(label: &str) -> String {
    let safe: String = label
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if safe.is_empty() {
        "handoff".into()
    } else {
        safe
    }
}

fn write_archive_bytes(
    base_dir: &Path,
    project_root: &Path,
    label: &str,
    bytes: &[u8],
) -> Result<PathBuf, HarnessError> {
    let dir = handoffs_dir_for(base_dir, project_root);
    fs::create_dir_all(&dir)
        .map_err(|e| HarnessError::io(format!("failed to create {}", dir.display()), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Some(root) = dir.parent() {
            let _ = fs::set_permissions(root, fs::Permissions::from_mode(0o700));
        }
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    }

    let archive_path = dir.join(format!("{}.json", sanitize_archive_label(label)));
    capy_tools::write_atomic(&archive_path, bytes)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&archive_path, fs::Permissions::from_mode(0o600));
    }
    Ok(archive_path)
}

fn remove_handoff_if_present(project_root: &Path) -> Result<(), HarnessError> {
    let path = project_root.join(HANDOFF_REL_PATH);
    match fs::symlink_metadata(&path) {
        Ok(meta) if meta.is_dir() => fs::remove_dir_all(&path)
            .map_err(|e| HarnessError::io(format!("failed to remove {}", path.display()), e)),
        Ok(_) => fs::remove_file(&path)
            .map_err(|e| HarnessError::io(format!("failed to remove {}", path.display()), e)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(HarnessError::io(
            format!("failed to stat {}", path.display()),
            e,
        )),
    }
}

/// Archives `note` to `<base_dir>/handoffs/<project_key>/<label>.json` and
/// removes `.capy/handoff.json` from the repository so `git status` stays clean.
pub fn archive_handoff_in(
    base_dir: &Path,
    project_root: &Path,
    label: &str,
    note: &HandoffNote,
) -> Result<PathBuf, HarnessError> {
    let mut bytes = serde_json::to_vec_pretty(note).map_err(|e| HarnessError::Serialize {
        context: "handoff archive".into(),
        message: e.to_string(),
    })?;
    bytes.push(b'\n');
    let archived = write_archive_bytes(base_dir, project_root, label, &bytes)?;
    remove_handoff_if_present(project_root)?;
    Ok(archived)
}

/// Archives `note` under `user_data_dir()/handoffs/<project_key>/<label>.json`
/// and removes `.capy/handoff.json`.
pub fn archive_handoff(
    project_root: &Path,
    label: &str,
    note: &HandoffNote,
) -> Result<PathBuf, HarnessError> {
    let base_dir = user_data_dir().ok_or_else(|| {
        HarnessError::Validation("couldn't determine user data directory for handoffs".into())
    })?;
    archive_handoff_in(&base_dir, project_root, label, note)
}

/// Archives raw bytes of a corrupt/unparseable `.capy/handoff.json` outside the
/// repo and removes `.capy/handoff.json` so startup can proceed cleanly.
pub fn archive_raw_handoff_in(
    base_dir: &Path,
    project_root: &Path,
    label: &str,
    raw_bytes: &[u8],
) -> Result<PathBuf, HarnessError> {
    let archived = write_archive_bytes(base_dir, project_root, label, raw_bytes)?;
    remove_handoff_if_present(project_root)?;
    Ok(archived)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_input() -> HandoffNoteInput {
        HandoffNoteInput {
            feature_id: FeatureId::new("F001").unwrap(),
            goal: "Implement recursive markdown link validator".into(),
            completed: vec!["Added CLI flag --check-links in src/cli.rs".into()],
            in_progress: "Wiring relative path resolution in src/links.rs".into(),
            next_steps: vec![
                "Fix anchor fragment stripping in resolve_link()".into(),
                "Run cargo test --test links and verify F001".into(),
            ],
            open_problems: vec!["Percent-encoded spaces in filenames fail check".into()],
            files_touched: vec![
                FileNote::new("./src/links.rs", "Added link parser and resolver").unwrap(),
                FileNote::new("tests/links.rs", "Integration tests for broken links").unwrap(),
            ],
            key_commands: vec!["cargo test --test links".into()],
        }
    }

    #[test]
    fn valid_handoff_round_trips_json_and_renders_markdown() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join(HANDOFF_REL_PATH);
        let note = HandoffNote::new(sample_input())
            .unwrap()
            .with_chain_metadata(Some("chain-1".into()), Some("sess-1".into()));

        assert_eq!(note.schema_version(), HANDOFF_SCHEMA_VERSION);
        assert_eq!(note.files_touched()[0].path(), "src/links.rs");
        assert!(!note.synthesized_flag());
        assert_eq!(note.chain_id(), Some("chain-1"));
        assert_eq!(note.source_session_id(), Some("sess-1"));

        save_handoff_atomic(&path, &note).unwrap();
        let loaded = load_handoff(&path).unwrap().expect("handoff present");
        assert_eq!(loaded, note);

        let md = loaded.render_markdown();
        assert!(md.contains("F001"), "{md}");
        assert!(md.contains("`src/links.rs` — Added link parser"), "{md}");
        assert!(md.contains("`cargo test --test links`"), "{md}");
        assert!(md.contains("1. Fix anchor fragment stripping"), "{md}");
        assert!(md.contains("Percent-encoded spaces"), "{md}");
        assert!(!md.contains("synthesized fallback"), "{md}");
    }

    #[test]
    fn invalid_and_vague_notes_are_rejected_on_construct_and_load() {
        // Blank goal
        let mut inp = sample_input();
        inp.goal = "   ".into();
        assert!(HandoffNote::new(inp).is_err());

        // Placeholder goal / in_progress / step
        for bad in ["todo", "TBD.", "continue", "keep working", "N/A", "short"] {
            let mut i1 = sample_input();
            i1.goal = bad.into();
            assert!(HandoffNote::new(i1).is_err(), "goal `{bad}` should fail");

            let mut i2 = sample_input();
            i2.in_progress = bad.into();
            assert!(
                HandoffNote::new(i2).is_err(),
                "in_progress `{bad}` should fail"
            );

            let mut i3 = sample_input();
            i3.next_steps = vec![bad.into()];
            assert!(HandoffNote::new(i3).is_err(), "step `{bad}` should fail");
        }

        // Empty next_steps
        let mut inp = sample_input();
        inp.next_steps.clear();
        assert!(HandoffNote::new(inp).is_err());

        // Empty files_touched on model-authored note
        let mut inp = sample_input();
        inp.files_touched.clear();
        assert!(HandoffNote::new(inp).is_err());

        // Duplicate normalized file paths
        let mut inp = sample_input();
        inp.files_touched = vec![
            FileNote::new("src/lib.rs", "Edited parser").unwrap(),
            FileNote::new("./src/lib.rs", "Also edited tests").unwrap(),
        ];
        assert!(HandoffNote::new(inp).is_err());

        // Path traversal / absolute / .git
        for bad_path in ["../secret.txt", "/etc/passwd", ".git/HEAD", "a/../b.rs", ""] {
            assert!(
                FileNote::new(bad_path, "valid reason here").is_err(),
                "`{bad_path}` should fail"
            );
        }

        // Tampered JSON with vague fields fails load_handoff
        let dir = TempDir::new().unwrap();
        let path = dir.path().join(HANDOFF_REL_PATH);
        capy_tools::write_atomic(
            &path,
            br#"{
                "schema_version": 1,
                "feature_id": "F001",
                "goal": "todo",
                "completed": [],
                "in_progress": "working on it",
                "next_steps": ["continue"],
                "open_problems": [],
                "files_touched": [],
                "key_commands": [],
                "created_at": "2026-12-24T00:00:00Z",
                "synthesized": false
            }"#,
        )
        .unwrap();
        assert!(load_handoff(&path).is_err());
    }

    #[test]
    fn synthesized_note_allows_empty_files_touched_and_archives_out_of_repo() {
        let repo = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();

        let mut inp = sample_input();
        inp.files_touched.clear();
        let note = HandoffNote::synthesized(inp).unwrap();
        assert!(note.synthesized_flag());
        assert!(note.render_markdown().contains("synthesized fallback"));

        let repo_handoff = repo.path().join(HANDOFF_REL_PATH);
        save_handoff_atomic(&repo_handoff, &note).unwrap();
        assert!(repo_handoff.is_file());

        let archived =
            archive_handoff_in(data.path(), repo.path(), "019b-session-1", &note).unwrap();
        assert!(!repo_handoff.exists(), "repo handoff must be cleared");
        assert!(archived.is_file());
        assert!(archived.starts_with(data.path().join("handoffs")));
        assert_eq!(load_handoff(&archived).unwrap().unwrap(), note);
    }

    #[cfg(unix)]
    #[test]
    fn load_handoff_rejects_symlink() {
        let dir = TempDir::new().unwrap();
        let target = dir.path().join("real.json");
        let note = HandoffNote::new(sample_input()).unwrap();
        save_handoff_atomic(&target, &note).unwrap();

        let capy = dir.path().join(".capy");
        fs::create_dir_all(&capy).unwrap();
        let link = capy.join("handoff.json");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let err = load_handoff(&link).unwrap_err();
        assert!(matches!(err, HarnessError::Validation(_)), "{err:?}");
    }
}

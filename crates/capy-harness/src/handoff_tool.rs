use crate::features::FeatureId;
use crate::features_tool::SessionFeatureOutcome;
use crate::git::{self, TreeFingerprint};
use crate::guard::ProtectedFiles;
use crate::handoff::{
    FileNote, HANDOFF_REL_PATH, HandoffNote, HandoffNoteInput, save_handoff_atomic,
};
use capy_core::tool::{Tool, ToolError, ToolFuture, Typed, TypedTool};
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FileNoteArg {
    /// Project-relative path of a file modified or inspected that matters to the next session
    pub path: String,
    /// Concrete explanation of what changed or why the next session needs this file
    pub why: String,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HandoffArgs {
    /// Concrete goal for the active feature
    pub goal: String,
    /// Concrete work already finished in this session
    #[serde(default)]
    pub completed: Vec<String>,
    /// Exact sub-step currently in progress
    pub in_progress: String,
    /// Ordered, actionable next steps for the fresh session (must be non-empty)
    pub next_steps: Vec<String>,
    /// Unresolved blockers, failing tests, or subtle caveats discovered
    #[serde(default)]
    pub open_problems: Vec<String>,
    /// Key files modified or inspected with reasons (must be non-empty; paths are verified)
    pub files_touched: Vec<FileNoteArg>,
    /// Exact commands (e.g. failing test command) the next session should run
    #[serde(default)]
    pub key_commands: Vec<String>,
}

pub struct HandoffTool {
    pub project_root: PathBuf,
    pub active_feature: FeatureId,
    pub startup_fingerprint: TreeFingerprint,
    pub reset_requested: Arc<AtomicBool>,
    pub guard: Arc<Mutex<ProtectedFiles>>,
    pub feature_outcome: Arc<Mutex<SessionFeatureOutcome>>,
    pub recorded_handoff: Arc<Mutex<Option<HandoffNote>>>,
    pub stop_flag: Arc<AtomicBool>,
    pub chain_id: Option<String>,
    pub session_id: Option<String>,
}

impl HandoffTool {
    pub fn boxed(self) -> Box<dyn Tool> {
        let description = "End the current session cleanly for a context reset by writing a \
             structured, self-sufficient handoff note to `.capy/handoff.json`. \
             Call this when requested by the harness to reset, OR after making verifiable \
             progress / hitting a verified blocker. Do NOT call with zero progress before \
             reset threshold. Include concrete file paths (modified or inspected) with reasons, \
             exact failing commands in `key_commands`, and specific `next_steps` so a fresh \
             session can continue directly without reading this transcript.";
        Box::new(Typed::new("handoff", description, self))
    }

    fn verify_protected(&self) -> Result<(), ToolError> {
        crate::guard::verify_or_denied(&self.guard)
    }

    async fn run_handoff(&self, args: HandoffArgs) -> Result<String, ToolError> {
        self.verify_protected()?;

        let (already_passed, has_blocker) = {
            let outcome = self
                .feature_outcome
                .lock()
                .expect("feature outcome mutex poisoned");
            (outcome.passed, outcome.last_check_output.is_some())
        };
        if already_passed {
            return Err(ToolError::InvalidInput(format!(
                "feature `{}` is already marked passing; no handoff needed",
                self.active_feature
            )));
        }

        let reset_due = self.reset_requested.load(Ordering::SeqCst);
        let current_fp = git::working_tree_fingerprint(&self.project_root)
            .await
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        let tree_changed = current_fp != self.startup_fingerprint;

        if !(tree_changed || reset_due || has_blocker) {
            return Err(ToolError::InvalidInput(
                "cannot hand off yet: no progress made and context is below reset threshold; keep working".into(),
            ));
        }

        let mut files_touched = Vec::with_capacity(args.files_touched.len());
        for f in args.files_touched {
            let file_note =
                FileNote::new(f.path, f.why).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
            files_touched.push(file_note);
        }

        let note = HandoffNote::new(HandoffNoteInput {
            feature_id: self.active_feature.clone(),
            goal: args.goal,
            completed: args.completed,
            in_progress: args.in_progress,
            next_steps: args.next_steps,
            open_problems: args.open_problems,
            files_touched,
            key_commands: args.key_commands,
        })
        .map_err(|e| ToolError::InvalidInput(e.to_string()))?
        .with_chain_metadata(self.chain_id.clone(), self.session_id.clone());

        verify_files_touched(&self.project_root, note.files_touched()).await?;

        let handoff_path = self.project_root.join(HANDOFF_REL_PATH);
        save_handoff_atomic(&handoff_path, &note)
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        self.guard
            .lock()
            .expect("protected files mutex poisoned")
            .refresh_path(HANDOFF_REL_PATH)
            .map_err(|e| ToolError::Execution(e.to_string()))?;

        *self
            .recorded_handoff
            .lock()
            .expect("recorded handoff mutex poisoned") = Some(note);
        self.stop_flag.store(true, Ordering::SeqCst);

        Ok(format!(
            "Handoff note saved to {HANDOFF_REL_PATH} for `{}`; ending session for a clean context reset.",
            self.active_feature
        ))
    }
}

impl TypedTool for HandoffTool {
    type Input = HandoffArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move { self.run_handoff(input).await })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!(
            "handoff {} ({} next step(s), {} file(s))",
            self.active_feature,
            input.next_steps.len(),
            input.files_touched.len()
        ))
    }
}

async fn verify_files_touched(project_root: &Path, files: &[FileNote]) -> Result<(), ToolError> {
    let canonical_root = project_root
        .canonicalize()
        .unwrap_or_else(|_| project_root.to_path_buf());
    let mut git_paths: Option<HashSet<String>> = None;

    for note in files {
        let rel = note.path();
        let full = project_root.join(rel);
        if full.exists() {
            let canon = full.canonicalize().map_err(|e| {
                ToolError::InvalidInput(format!("cannot resolve `files_touched` path `{rel}`: {e}"))
            })?;
            if !canon.starts_with(&canonical_root) {
                return Err(ToolError::InvalidInput(format!(
                    "files_touched path `{rel}` escapes the project root"
                )));
            }
            continue;
        }

        // Allow deleted or renamed tracked files that appear in git status.
        if git_paths.is_none() {
            let porcelain = git::status_porcelain(project_root)
                .await
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            git_paths = Some(
                git::parse_porcelain_entries(&porcelain)
                    .into_iter()
                    .flat_map(|entry| entry.paths)
                    .collect(),
            );
        }
        if !git_paths.as_ref().expect("populated above").contains(rel) {
            return Err(ToolError::InvalidInput(format!(
                "files_touched path `{rel}` does not exist in the project or git status"
            )));
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handoff::load_handoff;
    use capy_tools::exec_in_dir;
    use serde_json::json;
    use std::fs;
    use std::time::Duration;
    use tempfile::TempDir;

    struct Fixture {
        dir: TempDir,
        tool: Box<dyn Tool>,
        reset_requested: Arc<AtomicBool>,
        guard: Arc<Mutex<ProtectedFiles>>,
        outcome: Arc<Mutex<SessionFeatureOutcome>>,
        recorded: Arc<Mutex<Option<HandoffNote>>>,
        stop_flag: Arc<AtomicBool>,
    }

    async fn git_cmd(root: &Path, args: &[&str]) {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let out = exec_in_dir(root, "git", &owned, Duration::from_secs(10))
            .await
            .unwrap();
        assert!(out.success(), "git {args:?} failed: {}", out.stderr);
    }

    async fn setup_fixture(with_git: bool) -> Fixture {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "pub fn init() {}\n").unwrap();
        fs::write(dir.path().join("src/old.rs"), "pub fn old() {}\n").unwrap();

        if with_git {
            git_cmd(dir.path(), &["init"]).await;
            git_cmd(dir.path(), &["config", "user.name", "Capy Test"]).await;
            git_cmd(dir.path(), &["config", "user.email", "capy@example.com"]).await;
            git_cmd(dir.path(), &["add", "-A"]).await;
            git_cmd(dir.path(), &["commit", "-m", "initial"]).await;
            // Pre-existing dirty file before session start!
            fs::write(dir.path().join("preexisting.txt"), "human wip\n").unwrap();
        }

        let startup_fp = git::working_tree_fingerprint(dir.path()).await.unwrap();
        let reset_requested = Arc::new(AtomicBool::new(false));
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let outcome = Arc::new(Mutex::new(SessionFeatureOutcome::default()));
        let recorded = Arc::new(Mutex::new(None));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let tool = HandoffTool {
            project_root: dir.path().to_path_buf(),
            active_feature: FeatureId::new("F001").unwrap(),
            startup_fingerprint: startup_fp,
            reset_requested: Arc::clone(&reset_requested),
            guard: Arc::clone(&guard),
            feature_outcome: Arc::clone(&outcome),
            recorded_handoff: Arc::clone(&recorded),
            stop_flag: Arc::clone(&stop_flag),
            chain_id: Some("chain-abc".into()),
            session_id: Some("sess-001".into()),
        }
        .boxed();

        Fixture {
            dir,
            tool,
            reset_requested,
            guard,
            outcome,
            recorded,
            stop_flag,
        }
    }

    fn valid_args(file_path: &str) -> serde_json::Value {
        json!({
            "goal": "Implement parser error recovery for malformed headers",
            "completed": ["Added HeaderError enum in src/lib.rs"],
            "in_progress": "Handling truncated header values in parse_line()",
            "next_steps": [
                "Finish parse_line() fallback branch in src/lib.rs",
                "Run cargo test parser_recovery and verify F001"
            ],
            "open_problems": ["Empty header value triggers panic on slice"],
            "files_touched": [
                { "path": file_path, "why": "Contains parser state machine and tests" }
            ],
            "key_commands": ["cargo test parser_recovery"]
        })
    }

    #[tokio::test]
    async fn rejects_zero_progress_bailout_even_on_pre_dirty_repo() {
        let fx = setup_fixture(true).await;

        let err = fx.tool.run(valid_args("src/lib.rs")).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("no progress made"), "{err}");
        assert!(!fx.stop_flag.load(Ordering::SeqCst));
        assert!(fx.recorded.lock().unwrap().is_none());
        assert!(!fx.dir.path().join(HANDOFF_REL_PATH).exists());
    }

    #[tokio::test]
    async fn accepts_handoff_after_file_edit_and_writes_protected_file() {
        let fx = setup_fixture(true).await;
        fs::write(fx.dir.path().join("src/lib.rs"), "pub fn updated() {}\n").unwrap();

        let res = fx.tool.run(valid_args("src/lib.rs")).await.unwrap();
        assert!(res.contains(HANDOFF_REL_PATH), "{res}");
        assert!(fx.stop_flag.load(Ordering::SeqCst));
        assert!(fx.guard.lock().unwrap().verify_and_restore().is_ok());

        let loaded = load_handoff(&fx.dir.path().join(HANDOFF_REL_PATH))
            .unwrap()
            .expect("handoff written");
        assert_eq!(loaded.feature_id().as_str(), "F001");
        assert_eq!(loaded.chain_id(), Some("chain-abc"));
        assert_eq!(loaded.source_session_id(), Some("sess-001"));
        assert_eq!(fx.recorded.lock().unwrap().as_ref(), Some(&loaded));
    }

    #[tokio::test]
    async fn accepts_threshold_triggered_handoff_with_inspected_only_files() {
        let fx = setup_fixture(true).await;
        fx.reset_requested.store(true, Ordering::SeqCst);

        let res = fx.tool.run(valid_args("src/lib.rs")).await.unwrap();
        assert!(res.contains("F001"), "{res}");
        assert!(fx.stop_flag.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn accepts_blocker_triggered_handoff_without_edits() {
        let fx = setup_fixture(false).await;
        fx.outcome.lock().unwrap().last_check_output = Some("cargo test failed: panic".into());

        let res = fx.tool.run(valid_args("src/lib.rs")).await.unwrap();
        assert!(res.contains("F001"), "{res}");
        assert!(fx.stop_flag.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn rejects_hallucinated_path_but_accepts_deleted_tracked_file() {
        let fx = setup_fixture(true).await;
        fx.reset_requested.store(true, Ordering::SeqCst);

        let err = fx
            .tool
            .run(valid_args("src/nonexistent.rs"))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::InvalidInput(_)), "{err:?}");
        assert!(err.to_string().contains("does not exist"), "{err}");
        assert!(!fx.stop_flag.load(Ordering::SeqCst));

        // Delete a tracked file and cite it in files_touched -> accepted via git status!
        fs::remove_file(fx.dir.path().join("src/old.rs")).unwrap();
        let res = fx.tool.run(valid_args("src/old.rs")).await.unwrap();
        assert!(res.contains("F001"), "{res}");
        assert!(fx.stop_flag.load(Ordering::SeqCst));
    }
}

use crate::HarnessError;
use crate::features::Feature;
use crate::features_tool::SessionFeatureOutcome;
use crate::git;
use crate::guard::ProtectedFiles;
use crate::handoff::{
    FileNote, HANDOFF_REL_PATH, HandoffNote, HandoffNoteInput, normalize_relative_path,
    save_handoff_atomic,
};
use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex};

const MAX_FALLBACK_FILES: usize = 12;
const MAX_SNIPPET_CHARS: usize = 240;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionOutcome {
    FeaturePassed,
    HandedOff { synthesized: bool },
    EarlyWrapUp,
    MaxResetsReached,
    Stopped,
}

/// Compiler-checked session lifecycle state machine for project-memory runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionPhase {
    Starting,
    Working,
    ResetRequested { reason: String },
    HandingOff(Box<HandoffNote>),
    Done(SessionOutcome),
}

impl SessionPhase {
    pub fn start() -> Self {
        Self::Starting
    }

    pub fn begin_work(self) -> Result<Self, HarnessError> {
        match self {
            Self::Starting => Ok(Self::Working),
            other => Err(HarnessError::Validation(format!(
                "invalid session phase transition: expected Starting, got {other:?}"
            ))),
        }
    }

    pub fn request_reset(self, reason: impl Into<String>) -> Result<Self, HarnessError> {
        match self {
            Self::Working | Self::ResetRequested { .. } => Ok(Self::ResetRequested {
                reason: reason.into(),
            }),
            other => Err(HarnessError::Validation(format!(
                "invalid session phase transition to ResetRequested from {other:?}"
            ))),
        }
    }

    pub fn hand_off(self, note: HandoffNote) -> Result<Self, HarnessError> {
        match self {
            Self::Working | Self::ResetRequested { .. } => Ok(Self::HandingOff(Box::new(note))),
            other => Err(HarnessError::Validation(format!(
                "invalid session phase transition to HandingOff from {other:?}"
            ))),
        }
    }

    pub fn complete_handoff(self) -> Result<Self, HarnessError> {
        match self {
            Self::HandingOff(note) => Ok(Self::Done(SessionOutcome::HandedOff {
                synthesized: note.synthesized_flag(),
            })),
            other => Err(HarnessError::Validation(format!(
                "invalid session phase transition to Done(HandedOff) from {other:?}"
            ))),
        }
    }

    pub fn finish(self, outcome: SessionOutcome) -> Result<Self, HarnessError> {
        match self {
            Self::Starting | Self::Working | Self::ResetRequested { .. } => Ok(Self::Done(outcome)),
            Self::HandingOff(_) => Ok(Self::Done(outcome)),
            Self::Done(_) => Err(HarnessError::Validation(
                "session phase is already Done".into(),
            )),
        }
    }

    pub fn into_outcome(self) -> Option<SessionOutcome> {
        match self {
            Self::Done(outcome) => Some(outcome),
            _ => None,
        }
    }
}

pub struct FallbackHandoffContext<'a> {
    pub project_root: &'a Path,
    pub feature: &'a Feature,
    pub reason: &'a str,
    pub outcome: &'a SessionFeatureOutcome,
    pub files_seen: &'a [String],
    pub chain_id: Option<String>,
    pub session_id: Option<String>,
}

/// Synthesizes a concrete fallback `HandoffNote` when the model exhausts its
/// reset grace turns without calling `handoff`, saves `.capy/handoff.json`,
/// and refreshes `ProtectedFiles`.
pub async fn synthesize_fallback_handoff(
    ctx: FallbackHandoffContext<'_>,
    guard: &Arc<Mutex<ProtectedFiles>>,
) -> Result<HandoffNote, HarnessError> {
    let porcelain = git::status_porcelain(ctx.project_root).await?;
    let diff_stat = git::diff_stat(ctx.project_root).await?;

    let mut seen = HashSet::new();
    let mut files_touched = Vec::new();

    for entry in git::parse_porcelain_entries(&porcelain) {
        if files_touched.len() >= MAX_FALLBACK_FILES {
            break;
        }
        let Some(path_str) = entry.paths.last() else {
            continue;
        };
        if let Ok(norm) = normalize_relative_path(path_str)
            && !norm.starts_with(".capy/")
            && seen.insert(norm.clone())
            && let Ok(note) = FileNote::new(
                norm,
                format!("Modified in working tree (git status: {})", entry.status),
            )
        {
            files_touched.push(note);
        }
    }

    for raw in ctx.files_seen {
        if files_touched.len() >= MAX_FALLBACK_FILES {
            break;
        }
        if let Ok(norm) = normalize_relative_path(raw)
            && !norm.starts_with(".capy/")
            && seen.insert(norm.clone())
            && let Ok(note) = FileNote::new(norm, "Inspected or edited during previous session")
        {
            files_touched.push(note);
        }
    }

    let mut completed = Vec::new();
    if !diff_stat.trim().is_empty() {
        let first_lines: Vec<&str> = diff_stat.lines().take(4).collect();
        completed.push(format!(
            "Uncommitted working-tree changes present: {}",
            first_lines.join("; ")
        ));
    }

    let mut open_problems = vec![format!("Forced context reset triggered: {}", ctx.reason)];
    if let Some(check_out) = &ctx.outcome.last_check_output {
        let snippet = truncate_one_line(check_out, MAX_SNIPPET_CHARS);
        if !snippet.is_empty() {
            open_problems.push(format!("Last check failure: {snippet}"));
        }
    }

    let check_cmd = ctx.feature.check.join(" ");
    let key_commands = if check_cmd.trim().is_empty() {
        Vec::new()
    } else {
        vec![check_cmd.clone()]
    };

    let goal = format!(
        "Complete feature {}: {}",
        ctx.feature.id,
        ctx.feature.description.trim()
    );
    let in_progress = format!(
        "Previous session hit forced reset ({}); inspect current working tree and continue {}",
        ctx.reason, ctx.feature.id
    );
    let mut next_steps = vec![format!(
        "Inspect current working-tree diff and run `{check_cmd}` to see exact remaining failures"
    )];
    next_steps.push(format!(
        "Finish implementing {} and call features(action=\"mark_passing\", id=\"{}\") once verified",
        ctx.feature.id, ctx.feature.id
    ));

    let note = HandoffNote::synthesized(HandoffNoteInput {
        feature_id: ctx.feature.id.clone(),
        goal,
        completed,
        in_progress,
        next_steps,
        open_problems,
        files_touched,
        key_commands,
    })?
    .with_chain_metadata(ctx.chain_id, ctx.session_id);

    let path = ctx.project_root.join(HANDOFF_REL_PATH);
    save_handoff_atomic(&path, &note)?;
    guard
        .lock()
        .expect("protected files mutex poisoned")
        .refresh_path(HANDOFF_REL_PATH)?;

    Ok(note)
}

fn truncate_one_line(raw: &str, max_chars: usize) -> String {
    let single: String = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = single.chars();
    let short: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{short}…")
    } else {
        short
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::FeatureId;
    use crate::handoff::load_handoff;
    use std::fs;
    use tempfile::TempDir;

    #[test]
    fn session_phase_enforces_valid_transitions() {
        let phase = SessionPhase::start()
            .begin_work()
            .unwrap()
            .request_reset("context threshold")
            .unwrap();
        let note = HandoffNote::synthesized(HandoffNoteInput {
            feature_id: FeatureId::new("F001").unwrap(),
            goal: "Complete feature F001 parser".into(),
            completed: vec![],
            in_progress: "Fixing parser edge case".into(),
            next_steps: vec!["Run cargo test and fix remaining failure".into()],
            open_problems: vec![],
            files_touched: vec![],
            key_commands: vec!["cargo test".into()],
        })
        .unwrap();
        let done = phase.hand_off(note).unwrap().complete_handoff().unwrap();
        assert_eq!(
            done.clone().into_outcome(),
            Some(SessionOutcome::HandedOff { synthesized: true })
        );
        assert!(done.finish(SessionOutcome::Stopped).is_err());
    }

    #[tokio::test]
    async fn synthesize_fallback_captures_inspected_files_and_last_check_error() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/lib.rs"), "pub fn a() {}\n").unwrap();

        let feat = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "core",
            "Add link parser",
            vec!["Run tests".into()],
            vec!["cargo".into(), "test".into()],
            1,
            None,
        );
        let outcome = SessionFeatureOutcome {
            passed: false,
            submitted_for_eval: false,
            summary: None,
            last_check_output: Some("test parse_links ... FAILED".into()),
            flaky_detected: false,
        };
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let seen = vec!["src/lib.rs".into(), ".capy/features.json".into()];

        let note = synthesize_fallback_handoff(
            FallbackHandoffContext {
                project_root: dir.path(),
                feature: &feat,
                reason: "context reached 60%",
                outcome: &outcome,
                files_seen: &seen,
                chain_id: Some("ch-1".into()),
                session_id: Some("s-1".into()),
            },
            &guard,
        )
        .await
        .unwrap();

        assert!(note.synthesized_flag());
        assert_eq!(note.files_touched().len(), 1);
        assert_eq!(note.files_touched()[0].path(), "src/lib.rs");
        assert!(
            note.open_problems()
                .iter()
                .any(|p| p.contains("parse_links ... FAILED"))
        );
        assert!(guard.lock().unwrap().verify_and_restore().is_ok());

        let loaded = load_handoff(&dir.path().join(HANDOFF_REL_PATH))
            .unwrap()
            .unwrap();
        assert_eq!(loaded, note);
    }
}

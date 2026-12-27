use crate::HarnessError;
use crate::features::{FEATURES_REL_PATH, Feature, FeatureId, FeatureList, load_features};
use crate::git::{self, TreeFingerprint};
use crate::guard::PROGRESS_REL_PATH;
use crate::handoff::{
    HANDOFF_REL_PATH, HandoffNote, archive_handoff_in, archive_raw_handoff_in, load_handoff,
};
use crate::trust::{TrustStore, project_trust_hash};
use crate::verify::{VERIFY_REL_PATH, VerifyConfig, load_or_detect_verify};
use capy_core::sandbox::SandboxRuntime;
use capy_core::session::user_data_dir;
use capy_tools::{exec_in_dir, exec_in_dir_sandboxed};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

const MAX_PROGRESS_TAIL_BYTES: usize = 4_000;
const GIT_LOG_LIMIT: usize = 10;

#[derive(Debug, Clone)]
pub struct SmokeResult {
    pub command: Vec<String>,
    pub passed: bool,
    pub status_display: String,
    pub output: String,
}

#[derive(Debug, Clone)]
pub struct StartupOptions {
    pub requested_feature: Option<FeatureId>,
    pub trust_override: bool,
    pub interactive: bool,
    pub default_timeout: Duration,
    /// Base directory for archiving consumed/stale handoff notes (defaults to `user_data_dir()`).
    pub handoff_archive_dir: Option<PathBuf>,
    /// Label (typically the new session ID) used when archiving a consumed handoff note.
    pub handoff_archive_label: Option<String>,
    /// Whether context resets (`handoff` tool) are active for this session.
    pub resets_enabled: bool,
    /// Optional OS sandbox runtime applied to the startup smoke check.
    pub sandbox: Option<Arc<SandboxRuntime>>,
}

#[derive(Debug, Clone)]
pub struct StartupContext {
    pub project_root: PathBuf,
    pub features: FeatureList,
    pub verify: VerifyConfig,
    pub picked_feature: Feature,
    pub smoke: Option<SmokeResult>,
    pub git_log: Vec<String>,
    pub git_status: String,
    pub is_git_repo: bool,
    pub startup_fingerprint: TreeFingerprint,
    pub progress_tail: String,
    pub handoff: Option<HandoffNote>,
    pub archived_handoff_path: Option<PathBuf>,
    pub warnings: Vec<String>,
    pub resets_enabled: bool,
    pub initial_prompt: String,
}

#[derive(Debug)]
pub enum StartupOutcome {
    AllPassing { project: String, total: usize },
    Ready(Box<StartupContext>),
}

/// Runs the harness-enforced startup routine:
/// 1. Loads and validates `.capy/features.json` and `.capy/verify.toml`
/// 2. Verifies project trust against `TrustStore` (prompting once or honoring `--trust`)
/// 3. Picks the target feature (or returns `AllPassing`)
/// 4. Snapshots working-tree state (dirty trees allowed!) and reads git log/status + progress tail
/// 5. Runs `verify.smoke` and builds the structured initial prompt
pub async fn prepare_session<F>(
    root: &Path,
    trust_store: &TrustStore,
    opts: StartupOptions,
    confirm_trust: F,
) -> Result<StartupOutcome, HarnessError>
where
    F: FnOnce(&str) -> bool,
{
    let project_root = root
        .canonicalize()
        .map_err(|e| HarnessError::io(format!("failed to canonicalize {}", root.display()), e))?;

    let features_path = project_root.join(FEATURES_REL_PATH);
    let features = load_features(&features_path)?;
    let verify = load_or_detect_verify(&project_root)?;

    let verify_path = project_root.join(VERIFY_REL_PATH);
    let verify_bytes = match fs::read(&verify_path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to read {}", verify_path.display()),
                e,
            ));
        }
    };

    verify_project_trust(
        &TrustCheck {
            project_root: &project_root,
            verify: &verify,
            verify_bytes: &verify_bytes,
            features: &features,
        },
        trust_store,
        &opts,
        confirm_trust,
    )?;

    let picked_feature = match opts.requested_feature {
        Some(ref id) => {
            let feat = features.get(id).ok_or_else(|| {
                HarnessError::Validation(format!("feature `{id}` not found in {FEATURES_REL_PATH}"))
            })?;
            if feat.passes() {
                return Err(HarnessError::Validation(format!(
                    "feature `{id}` is already marked passing"
                )));
            }
            feat.clone()
        }
        None => match features.pick_next() {
            Some(feat) => feat.clone(),
            None => {
                // Archive any leftover stale handoff note even when all features pass.
                let mut _warnings = Vec::new();
                let _ = consume_handoff(
                    &project_root,
                    None,
                    opts.handoff_archive_dir.as_deref(),
                    opts.handoff_archive_label.as_deref(),
                    &mut _warnings,
                )?;
                return Ok(StartupOutcome::AllPassing {
                    project: features.project,
                    total: features.features.len(),
                });
            }
        },
    };

    // Always run the smoke check BEFORE acting on any handoff note (never trust blindly).
    let smoke = if !verify.smoke.is_empty() {
        let timeout = verify
            .timeout_secs
            .map(Duration::from_secs)
            .unwrap_or(opts.default_timeout);
        Some(
            run_smoke(
                &project_root,
                &verify.smoke,
                timeout,
                opts.sandbox.as_deref(),
            )
            .await?,
        )
    } else {
        None
    };

    // Consume and archive `.capy/handoff.json` BEFORE taking `startup_fingerprint`
    // so removing the consumed file never falsely counts as model progress.
    let mut warnings = Vec::new();
    let (handoff, archived_handoff_path) = consume_handoff(
        &project_root,
        Some(&picked_feature.id),
        opts.handoff_archive_dir.as_deref(),
        opts.handoff_archive_label.as_deref(),
        &mut warnings,
    )?;

    let is_git_repo = git::is_git_repo(&project_root).await?;
    let git_log = git::log_oneline(&project_root, GIT_LOG_LIMIT).await?;
    let git_status = git::status_short(&project_root).await?;
    let startup_fingerprint = git::working_tree_fingerprint(&project_root).await?;
    let progress_tail = read_progress_tail(&project_root.join(PROGRESS_REL_PATH))?;

    let mut ctx = StartupContext {
        project_root,
        features,
        verify,
        picked_feature,
        smoke,
        git_log,
        git_status,
        is_git_repo,
        startup_fingerprint,
        progress_tail,
        handoff,
        archived_handoff_path,
        warnings,
        resets_enabled: opts.resets_enabled,
        initial_prompt: String::new(),
    };
    ctx.initial_prompt = build_startup_prompt(&ctx);

    Ok(StartupOutcome::Ready(Box::new(ctx)))
}

fn consume_handoff(
    project_root: &Path,
    picked_feature: Option<&FeatureId>,
    archive_dir_override: Option<&Path>,
    archive_label: Option<&str>,
    warnings: &mut Vec<String>,
) -> Result<(Option<HandoffNote>, Option<PathBuf>), HarnessError> {
    let handoff_path = project_root.join(HANDOFF_REL_PATH);
    let meta = match fs::symlink_metadata(&handoff_path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok((None, None)),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to stat {}", handoff_path.display()),
                e,
            ));
        }
    };

    let archive_base = archive_dir_override
        .map(Path::to_path_buf)
        .or_else(user_data_dir);
    let label_base = archive_label
        .map(ToString::to_string)
        .unwrap_or_else(|| format!("handoff-{}", capy_core::session::utc_now_rfc3339()));

    if meta.file_type().is_symlink() || !meta.is_file() {
        warnings.push(format!(
            "removing invalid non-regular {HANDOFF_REL_PATH} before starting fresh"
        ));
        if meta.is_dir() {
            fs::remove_dir_all(&handoff_path).map_err(|e| {
                HarnessError::io(format!("failed to remove {}", handoff_path.display()), e)
            })?;
        } else {
            fs::remove_file(&handoff_path).map_err(|e| {
                HarnessError::io(format!("failed to remove {}", handoff_path.display()), e)
            })?;
        }
        return Ok((None, None));
    }

    match load_handoff(&handoff_path) {
        Ok(Some(note)) => {
            if picked_feature.is_some_and(|id| note.feature_id() == id) {
                let archived = match archive_base {
                    Some(base) => {
                        Some(archive_handoff_in(&base, project_root, &label_base, &note)?)
                    }
                    None => {
                        let _ = fs::remove_file(&handoff_path);
                        None
                    }
                };
                Ok((Some(note), archived))
            } else {
                let active_desc = picked_feature
                    .map(|id| format!("active feature is `{id}`"))
                    .unwrap_or_else(|| "all features already pass".into());
                warnings.push(format!(
                    "ignoring stale {HANDOFF_REL_PATH} for feature `{}` ({active_desc}); archived and cleared",
                    note.feature_id()
                ));
                let stale_label = format!("stale-{label_base}");
                let archived = match archive_base {
                    Some(base) => Some(archive_handoff_in(
                        &base,
                        project_root,
                        &stale_label,
                        &note,
                    )?),
                    None => {
                        let _ = fs::remove_file(&handoff_path);
                        None
                    }
                };
                Ok((None, archived))
            }
        }
        Ok(None) => Ok((None, None)),
        Err(err) => {
            warnings.push(format!(
                "ignoring invalid {HANDOFF_REL_PATH} ({err}); archived and cleared"
            ));
            let raw = fs::read(&handoff_path).unwrap_or_default();
            let stale_label = format!("stale-invalid-{label_base}");
            let archived = match archive_base {
                Some(base) => Some(archive_raw_handoff_in(
                    &base,
                    project_root,
                    &stale_label,
                    &raw,
                )?),
                None => {
                    let _ = fs::remove_file(&handoff_path);
                    None
                }
            };
            Ok((None, archived))
        }
    }
}

struct TrustCheck<'a> {
    project_root: &'a Path,
    verify: &'a VerifyConfig,
    verify_bytes: &'a [u8],
    features: &'a FeatureList,
}

/// Verifies (and optionally prompts to approve) `.capy/verify.toml` and
/// `.capy/features.json` trust without running smoke checks or consuming
/// handoff notes. Used by `capy run` to settle trust prompts on the plain
/// terminal before entering the full-screen TUI.
pub fn ensure_project_trust<F>(
    project_root: &Path,
    trust_store: &TrustStore,
    trust_override: bool,
    interactive: bool,
    confirm_trust: F,
) -> Result<(), HarnessError>
where
    F: FnOnce(&str) -> bool,
{
    let project_root = project_root
        .canonicalize()
        .unwrap_or_else(|_| project_root.to_path_buf());
    let features = load_features(&project_root.join(FEATURES_REL_PATH))?;
    let verify = load_or_detect_verify(&project_root)?;
    let verify_path = project_root.join(VERIFY_REL_PATH);
    let verify_bytes = match fs::read(&verify_path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to read {}", verify_path.display()),
                e,
            ));
        }
    };
    let opts = StartupOptions {
        requested_feature: None,
        trust_override,
        interactive,
        default_timeout: Duration::from_secs(30),
        handoff_archive_dir: None,
        handoff_archive_label: None,
        resets_enabled: false,
        sandbox: None,
    };
    verify_project_trust(
        &TrustCheck {
            project_root: &project_root,
            verify: &verify,
            verify_bytes: &verify_bytes,
            features: &features,
        },
        trust_store,
        &opts,
        confirm_trust,
    )
}

fn verify_project_trust<F>(
    check: &TrustCheck<'_>,
    trust_store: &TrustStore,
    opts: &StartupOptions,
    confirm_trust: F,
) -> Result<(), HarnessError>
where
    F: FnOnce(&str) -> bool,
{
    let hash = project_trust_hash(check.verify_bytes, check.features);
    if trust_store.is_trusted(check.project_root, &hash)? || opts.trust_override {
        return Ok(());
    }

    if !opts.interactive {
        return Err(HarnessError::UntrustedProject(
            "project .capy/verify.toml or .capy/features.json has not been approved yet \
             (or changed out-of-band); review the commands in .capy/ and pass --trust to run headlessly"
                .into(),
        ));
    }

    let summary = render_trust_prompt(check.project_root, check.verify, check.features);
    if confirm_trust(&summary) {
        trust_store.record_trust(check.project_root, &hash)?;
        Ok(())
    } else {
        Err(HarnessError::UntrustedProject(
            "project verification commands were not approved".into(),
        ))
    }
}

fn render_trust_prompt(
    project_root: &Path,
    verify: &VerifyConfig,
    features: &FeatureList,
) -> String {
    let mut out = format!(
        "Project verification commands in {} are new or changed since last approval:\n",
        project_root.display(),
    );
    if !verify.build.is_empty() {
        out.push_str(&format!("- build: {}\n", verify.build.join(" ")));
    }
    out.push_str(&format!(
        "- smoke: {}\n\
         - test:  {}\n\
         Feature checks:\n",
        verify.smoke.join(" "),
        verify.test.join(" "),
    ));
    for f in &features.features {
        out.push_str(&format!("  - {}: {}\n", f.id, f.check.join(" ")));
    }
    out
}

async fn run_smoke(
    root: &Path,
    argv: &[String],
    timeout: Duration,
    sandbox: Option<&SandboxRuntime>,
) -> Result<SmokeResult, HarnessError> {
    let (program, args) = argv.split_first().ok_or_else(|| {
        HarnessError::Validation("verify.toml `smoke` command must not be empty".into())
    })?;
    let out = match sandbox {
        Some(rt) => {
            let policy = rt.policy_for_command(program, args, true);
            exec_in_dir_sandboxed(root, program, args, timeout, rt.sandbox(), &policy).await?
        }
        None => exec_in_dir(root, program, args, timeout).await?,
    };
    Ok(SmokeResult {
        command: argv.to_vec(),
        passed: out.success(),
        status_display: out.status_display.clone(),
        output: out.format_for_tool(),
    })
}

fn read_progress_tail(path: &Path) -> Result<String, HarnessError> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(String::new()),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to read {}", path.display()),
                e,
            ));
        }
    };
    if raw.len() <= MAX_PROGRESS_TAIL_BYTES {
        return Ok(raw);
    }
    let start = raw.ceil_char_boundary(raw.len() - MAX_PROGRESS_TAIL_BYTES);
    let snapped = raw[start..]
        .find('\n')
        .map(|offset| start + offset + 1)
        .unwrap_or(start);
    Ok(format!(
        "... (earlier entries omitted) ...\n{}",
        &raw[snapped..]
    ))
}

fn build_startup_prompt(ctx: &StartupContext) -> String {
    let passing = ctx.features.features.iter().filter(|f| f.passes()).count();
    let total = ctx.features.features.len();
    let picked = &ctx.picked_feature;
    let mut out = String::new();

    if let Some(s) = ctx.smoke.as_ref()
        && !s.passed
    {
        out.push_str(&format!(
            "## ⚠ FIX BROKEN BASELINE FIRST\n\
             The project smoke check failed at startup (`{}` — {}).\n\
             You MUST fix the broken baseline before implementing new functionality. \
             `features(action=\"mark_passing\")` will reject passing while the smoke check is red.\n\n\
             ```\n{}\n```\n\n",
            s.command.join(" "),
            s.status_display,
            s.output.trim_end()
        ));
    }

    out.push_str(&format!(
        "## Project Session Brief\n\
         - Project: `{}` ({passing}/{total} features passing)\n\
         - Working directory: `{}`\n",
        ctx.features.project,
        ctx.project_root.display()
    ));

    if let Some(s) = ctx.smoke.as_ref()
        && s.passed
    {
        out.push_str(&format!(
            "- Smoke check (`{}`): PASS\n",
            s.command.join(" ")
        ));
    }

    out.push_str("\n### Recent git history\n");
    if !ctx.is_git_repo {
        out.push_str("(not a git repository)\n");
    } else if ctx.git_log.is_empty() {
        out.push_str("(no commits yet)\n");
    } else {
        for line in &ctx.git_log {
            out.push_str(&format!("- {line}\n"));
        }
    }

    if !ctx.git_status.trim().is_empty() {
        out.push_str(&format!(
            "\n### Current working tree (`git status --short`)\n```\n{}\n```\n",
            ctx.git_status.trim_end()
        ));
    }

    if !ctx.progress_tail.trim().is_empty() {
        out.push_str(&format!(
            "\n### Recent progress log (`.capy/progress.md`)\n{}\n",
            ctx.progress_tail.trim_end()
        ));
    }

    out.push_str(&format!(
        "\n### Active Feature For This Session (ONE FEATURE ONLY)\n\
         - ID: `{}` (priority P{}, category: `{}`)\n\
         - Description: {}\n\
         - External check command: `{}`\n",
        picked.id,
        picked.priority,
        picked.category,
        picked.description,
        picked.check.join(" ")
    ));

    if !picked.verification_steps.is_empty() {
        out.push_str("- Verification steps:\n");
        for (i, step) in picked.verification_steps.iter().enumerate() {
            out.push_str(&format!("  {}. {step}\n", i + 1));
        }
    }

    if let Some(note) = &ctx.handoff {
        out.push_str(
            "\n### Handoff From Previous Session (Verify Against Current Code)\n\
             Start immediately from the next steps below. Read only the specific file(s) you are \
             about to edit (do not re-read files already marked complete) and make concrete edits \
             before requesting another handoff.\n\n",
        );
        out.push_str(&note.render_markdown());
    }

    out.push_str(&format!(
        "\n### Harness Rules\n\
         1. Implement ONLY feature `{}` in this session. Do not move on to other features.\n\
         2. Do not edit `.capy/features.json`, `.capy/verify.toml`, `.capy/progress.md`, or `.capy/handoff.json` directly (they are write-protected and tamper-guarded).\n\
         3. When `{}` is implemented and verified, call `features(action=\"mark_passing\", id=\"{}\", summary=\"<concise 1-line summary>\")`. \
            The harness will run the check twice plus the smoke check and end the session automatically once it passes.\n",
        picked.id, picked.id, picked.id
    ));
    if ctx.resets_enabled {
        out.push_str(
            "4. If the harness requests a context reset (or you hit a verified blocker after making progress), \
             call `handoff` with concrete `files_touched`, `key_commands`, and `next_steps` so a fresh session can continue cleanly.\n",
        );
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{PassingEvidence, save_features_atomic};
    use crate::verify::save_verify_config_atomic;
    use tempfile::TempDir;

    fn make_project(smoke_cmd: Vec<String>) -> (TempDir, TempDir, TrustStore) {
        let dir = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        let trust = TrustStore::at_path(data.path().join("trusted.json"));

        let f1 = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "cli",
            "Add item",
            vec!["Run add".into()],
            vec!["sh".into(), "-c".into(), "test -f f1_ok".into()],
            2,
            None,
        );
        let f2 = Feature::new_failing(
            FeatureId::new("F002").unwrap(),
            "cli",
            "High priority init",
            vec!["Run init".into()],
            vec!["sh".into(), "-c".into(), "test -f f2_ok".into()],
            1,
            None,
        );
        let list = FeatureList::new("todo", vec![f1, f2]);
        save_features_atomic(&dir.path().join(FEATURES_REL_PATH), &list).unwrap();

        let verify = VerifyConfig {
            language: "shell".into(),
            build: vec![],
            test: smoke_cmd.clone(),
            smoke: smoke_cmd,
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![],
        };
        save_verify_config_atomic(&dir.path().join(VERIFY_REL_PATH), &verify).unwrap();

        let verify_bytes = fs::read(dir.path().join(VERIFY_REL_PATH)).unwrap();
        let hash = project_trust_hash(&verify_bytes, &list);
        trust.record_trust(dir.path(), &hash).unwrap();

        (dir, data, trust)
    }

    #[tokio::test]
    async fn startup_picks_highest_priority_and_shifts_to_fix_mode_on_red_smoke() {
        let (dir, _data, trust) =
            make_project(vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()]);
        fs::write(
            dir.path().join(PROGRESS_REL_PATH),
            "# Progress\n- did setup\n",
        )
        .unwrap();

        // Red smoke check → fix baseline prompt
        let outcome = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: None,
                handoff_archive_label: None,
                resets_enabled: false,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap();

        let StartupOutcome::Ready(ctx) = outcome else {
            panic!("expected Ready");
        };
        assert_eq!(ctx.picked_feature.id.as_str(), "F002");
        assert!(!ctx.smoke.as_ref().unwrap().passed);
        assert!(ctx.initial_prompt.contains("FIX BROKEN BASELINE FIRST"));
        assert!(ctx.initial_prompt.contains("did setup"));

        // Green smoke + explicit --feature F001
        fs::write(dir.path().join("smoke_ok"), "1").unwrap();
        let outcome2 = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: Some(FeatureId::new("F001").unwrap()),
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: None,
                handoff_archive_label: None,
                resets_enabled: false,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap();
        let StartupOutcome::Ready(ctx2) = outcome2 else {
            panic!("expected Ready");
        };
        assert_eq!(ctx2.picked_feature.id.as_str(), "F001");
        assert!(ctx2.smoke.as_ref().unwrap().passed);
        assert!(!ctx2.initial_prompt.contains("FIX BROKEN BASELINE FIRST"));
    }

    #[tokio::test]
    async fn startup_returns_all_passing_and_enforces_trust_store() {
        let (dir, _data, trust) = make_project(vec!["sh".into(), "-c".into(), "test -f ok".into()]);

        // Out-of-band edit to verify.toml invalidates trust
        fs::write(
            dir.path().join(VERIFY_REL_PATH),
            "language = \"shell\"\ntest = [\"sh\", \"-c\", \"test -f ok2\"]\nsmoke = [\"sh\", \"-c\", \"test -f ok2\"]\n",
        )
        .unwrap();
        let err = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: None,
                handoff_archive_label: None,
                resets_enabled: false,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, HarnessError::UntrustedProject(_)), "{err:?}");

        // Interactive approval re-trusts cleanly
        let mut saw_prompt = false;
        let mut list = load_features(&dir.path().join(FEATURES_REL_PATH)).unwrap();
        for f in &mut list.features {
            f.mark_passing(PassingEvidence::new(
                f.check.clone(),
                0,
                2,
                "2026-12-24T00:00:00Z".into(),
                "ok".into(),
            ));
        }
        save_features_atomic(&dir.path().join(FEATURES_REL_PATH), &list).unwrap();

        let outcome = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: true,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: None,
                handoff_archive_label: None,
                resets_enabled: false,
                sandbox: None,
            },
            |summary| {
                saw_prompt = summary.contains("ok2");
                true
            },
        )
        .await
        .unwrap();
        assert!(saw_prompt);
        assert!(matches!(
            outcome,
            StartupOutcome::AllPassing { total: 2, .. }
        ));
    }

    #[test]
    fn progress_tail_truncates_on_utf8_boundaries() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("progress.md");
        let big = format!("{}\nFINAL_LINE\n", "é".repeat(5_000));
        fs::write(&path, &big).unwrap();
        let tail = read_progress_tail(&path).unwrap();
        assert!(tail.contains("earlier entries omitted"), "{tail}");
        assert!(tail.contains("FINAL_LINE"), "{tail}");
        assert!(tail.len() <= MAX_PROGRESS_TAIL_BYTES + 100);
    }

    #[tokio::test]
    async fn startup_consumes_valid_handoff_runs_smoke_first_and_archives_out_of_repo() {
        use crate::handoff::{FileNote, HandoffNote, HandoffNoteInput, save_handoff_atomic};

        let (dir, data, trust) =
            make_project(vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()]);
        fs::write(dir.path().join("app.py"), "print('hi')\n").unwrap();

        // F002 is highest priority (P1). Write a handoff for F002 while smoke is still RED.
        let note = HandoffNote::new(HandoffNoteInput {
            feature_id: FeatureId::new("F002").unwrap(),
            goal: "Implement high priority init command".into(),
            completed: vec!["Created app.py skeleton".into()],
            in_progress: "Fixing broken smoke check".into(),
            next_steps: vec!["Create smoke_ok and implement init behavior".into()],
            open_problems: vec!["Smoke check currently fails".into()],
            files_touched: vec![FileNote::new("app.py", "Main entrypoint").unwrap()],
            key_commands: vec!["sh -c 'test -f f2_ok'".into()],
        })
        .unwrap();
        save_handoff_atomic(&dir.path().join(HANDOFF_REL_PATH), &note).unwrap();

        let outcome = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: Some(data.path().to_path_buf()),
                handoff_archive_label: Some("sess-2".into()),
                resets_enabled: true,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap();

        let StartupOutcome::Ready(ctx) = outcome else {
            panic!("expected Ready");
        };
        assert_eq!(ctx.handoff.as_ref(), Some(&note));
        assert!(!dir.path().join(HANDOFF_REL_PATH).exists());
        assert!(ctx.archived_handoff_path.as_ref().unwrap().is_file());
        assert!(ctx.warnings.is_empty(), "{:?}", ctx.warnings);

        // Smoke failure warning MUST appear before the handoff note!
        let smoke_pos = ctx
            .initial_prompt
            .find("FIX BROKEN BASELINE FIRST")
            .expect("red smoke banner");
        let handoff_pos = ctx
            .initial_prompt
            .find("Handoff From Previous Session")
            .expect("handoff section");
        assert!(smoke_pos < handoff_pos);
        assert!(ctx.initial_prompt.contains("`app.py` — Main entrypoint"));
        assert!(ctx.initial_prompt.contains("call `handoff`"));

        // Fingerprint was captured AFTER removing .capy/handoff.json, so zero edits = same fingerprint!
        let current_fp = git::working_tree_fingerprint(&ctx.project_root)
            .await
            .unwrap();
        assert_eq!(current_fp, ctx.startup_fingerprint);
    }

    #[tokio::test]
    async fn startup_warns_and_clears_mismatched_or_corrupt_handoff() {
        use crate::handoff::{FileNote, HandoffNote, HandoffNoteInput, save_handoff_atomic};

        let (dir, data, trust) =
            make_project(vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()]);
        fs::write(dir.path().join("smoke_ok"), "1").unwrap();

        // Write a handoff for F001 while startup will pick F002 (P1).
        let wrong_note = HandoffNote::new(HandoffNoteInput {
            feature_id: FeatureId::new("F001").unwrap(),
            goal: "Old feature handoff note".into(),
            completed: vec![],
            in_progress: "Old work in progress".into(),
            next_steps: vec!["Continue old work on F001".into()],
            open_problems: vec![],
            files_touched: vec![FileNote::new("smoke_ok", "Marker file").unwrap()],
            key_commands: vec![],
        })
        .unwrap();
        save_handoff_atomic(&dir.path().join(HANDOFF_REL_PATH), &wrong_note).unwrap();

        let StartupOutcome::Ready(ctx) = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: Some(data.path().to_path_buf()),
                handoff_archive_label: Some("sess-mismatch".into()),
                resets_enabled: true,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap() else {
            panic!("expected Ready");
        };
        assert!(ctx.handoff.is_none());
        assert!(!dir.path().join(HANDOFF_REL_PATH).exists());
        assert!(ctx.archived_handoff_path.as_ref().unwrap().is_file());
        assert!(
            ctx.warnings
                .iter()
                .any(|w| w.contains("ignoring stale") && w.contains("F001")),
            "{:?}",
            ctx.warnings
        );

        // A stray directory at .capy/handoff.json is removed cleanly instead of crashing startup.
        fs::create_dir_all(dir.path().join(HANDOFF_REL_PATH).join("nested")).unwrap();
        let StartupOutcome::Ready(ctx2) = prepare_session(
            dir.path(),
            &trust,
            StartupOptions {
                requested_feature: None,
                trust_override: false,
                interactive: false,
                default_timeout: Duration::from_secs(5),
                handoff_archive_dir: Some(data.path().to_path_buf()),
                handoff_archive_label: Some("sess-dir".into()),
                resets_enabled: true,
                sandbox: None,
            },
            |_| false,
        )
        .await
        .unwrap() else {
            panic!("expected Ready");
        };
        assert!(!dir.path().join(HANDOFF_REL_PATH).exists());
        assert!(
            ctx2.warnings
                .iter()
                .any(|w| w.contains("removing invalid non-regular")),
            "{:?}",
            ctx2.warnings
        );
    }
}

use crate::features::{
    FEATURES_REL_PATH, FeatureId, PassingEvidence, load_features, save_features_atomic,
};
use crate::guard::ProtectedFiles;
use crate::verify::VerifyConfig;
use capy_core::sandbox::SandboxRuntime;
use capy_core::tool::{Tool, ToolError, ToolFuture, Typed, TypedTool};
use capy_tools::{ExecOutput, exec_in_dir, exec_in_dir_sandboxed};
use schemars::JsonSchema;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const EVIDENCE_SNIPPET_MAX_BYTES: usize = 500;
const REQUIRED_PASS_RUNS: u8 = 2;

/// Outcome recorded by `FeaturesTool` / `SubmitReportTool` during a single-feature session.
#[derive(Debug, Default, Clone)]
pub struct SessionFeatureOutcome {
    pub passed: bool,
    pub submitted_for_eval: bool,
    pub summary: Option<String>,
    pub last_check_output: Option<String>,
    pub flaky_detected: bool,
}

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FeatureAction {
    /// List all project features with priority and pass/fail status
    List,
    /// Show full details, verification steps, and check command for this session's feature
    Pick,
    /// Run this session's feature check twice plus smoke check and flip passes=true only if all pass
    MarkPassing,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct FeaturesArgs {
    /// Action to perform: "list", "pick", or "mark_passing"
    pub action: FeatureAction,
    /// Feature ID (required for "mark_passing"; must match this session's active feature)
    #[serde(default)]
    pub id: Option<String>,
    /// Optional concise 1-line summary of what was implemented (used by shutdown progress/commit)
    #[serde(default)]
    pub summary: Option<String>,
}

pub struct FeaturesTool {
    pub project_root: PathBuf,
    pub verify: VerifyConfig,
    pub active_feature: FeatureId,
    pub default_timeout: Duration,
    pub guard: Arc<Mutex<ProtectedFiles>>,
    pub outcome: Arc<Mutex<SessionFeatureOutcome>>,
    pub stop_flag: Arc<AtomicBool>,
    pub evaluator_enabled: bool,
    pub sandbox: Option<Arc<SandboxRuntime>>,
}

impl FeaturesTool {
    pub fn boxed(self) -> Box<dyn Tool> {
        let description = "Inspect project features and verify the active feature. \
             Actions: `list` (show all features), `pick` (show the active feature's requirements and check command), \
             `mark_passing` (run the active feature's check command twice plus the smoke check; flips passes=true only if all runs exit 0).";
        Box::new(Typed::new("features", description, self))
    }

    fn features_path(&self) -> PathBuf {
        self.project_root.join(FEATURES_REL_PATH)
    }

    fn verify_protected(&self) -> Result<(), ToolError> {
        crate::guard::verify_or_denied(&self.guard)
    }

    fn run_list(&self) -> Result<String, ToolError> {
        self.verify_protected()?;
        let list = load_features(&self.features_path())
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        let passing = list.features.iter().filter(|f| f.passes()).count();
        let mut out = format!(
            "Project: {} ({passing}/{} passing, active: {})\n",
            list.project,
            list.features.len(),
            self.active_feature
        );
        for f in &list.features {
            let status = if f.passes() { "PASS" } else { "FAIL" };
            let marker = if f.id == self.active_feature {
                "*"
            } else {
                " "
            };
            out.push_str(&format!(
                "{marker} {} | P{} | {:4} | [{}] {}\n",
                f.id, f.priority, status, f.category, f.description
            ));
        }
        Ok(out)
    }

    fn run_pick(&self) -> Result<String, ToolError> {
        self.verify_protected()?;
        let list = load_features(&self.features_path())
            .map_err(|e| ToolError::Execution(e.to_string()))?;
        let feat = list.get(&self.active_feature).ok_or_else(|| {
            ToolError::NotFound(format!(
                "active feature `{}` not found in {FEATURES_REL_PATH}",
                self.active_feature
            ))
        })?;
        let mut out = format!(
            "Active feature: {} (P{}, {})\nCategory: {}\nDescription: {}\nCheck command: {}\n",
            feat.id,
            feat.priority,
            if feat.passes() { "PASS" } else { "FAIL" },
            feat.category,
            feat.description,
            feat.check.join(" ")
        );
        if !feat.verification_steps.is_empty() {
            out.push_str("Verification steps:\n");
            for (idx, step) in feat.verification_steps.iter().enumerate() {
                out.push_str(&format!("  {}. {step}\n", idx + 1));
            }
        }
        Ok(out)
    }

    async fn run_mark_passing(
        &self,
        id_raw: Option<String>,
        summary: Option<String>,
    ) -> Result<String, ToolError> {
        if self.evaluator_enabled {
            return Ok(format!(
                "Evaluator gating is enabled (`[v2] use_evaluator = true`): Generator cannot flip \
                 `passes=true` directly via `features(action=\"mark_passing\")`. Call \
                 `submit_report(summary=\"...\", checks_run=[...])` instead to run 2x + smoke \
                 verification and submit `{}` to the Evaluator.",
                self.active_feature
            ));
        }
        let id_str = id_raw.ok_or_else(|| {
            ToolError::InvalidInput("`mark_passing` requires `id` (e.g. \"F001\")".into())
        })?;
        let id = FeatureId::new(id_str).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
        if id != self.active_feature {
            return Err(ToolError::Denied(format!(
                "this session is scoped to feature `{}`; cannot mark `{id}` passing",
                self.active_feature
            )));
        }

        self.verify_protected()?;
        let path = self.features_path();
        let mut list = load_features(&path).map_err(|e| ToolError::Execution(e.to_string()))?;
        let (check_argv, check_timeout) = {
            let feat = list.get(&id).ok_or_else(|| {
                ToolError::NotFound(format!("feature `{id}` not found in {FEATURES_REL_PATH}"))
            })?;
            if feat.passes() {
                self.stop_flag.store(true, Ordering::SeqCst);
                return Ok(format!("Feature `{id}` is already marked passing."));
            }
            let timeout = feat
                .timeout_secs
                .or(self.verify.timeout_secs)
                .map(Duration::from_secs)
                .unwrap_or(self.default_timeout);
            (feat.check.clone(), timeout)
        };

        let smoke_timeout = self
            .verify
            .timeout_secs
            .map(Duration::from_secs)
            .unwrap_or(self.default_timeout);

        let last_run = match verify_feature_and_smoke(
            &self.project_root,
            &check_argv,
            check_timeout,
            &self.verify.smoke,
            smoke_timeout,
            &self.guard,
            self.sandbox.as_deref(),
        )
        .await?
        {
            FeatureVerification::Passed { last_run } => last_run,
            FeatureVerification::CheckFailed {
                run,
                flaky,
                formatted,
            } => {
                self.record_failure(formatted.clone(), flaky);
                return if flaky {
                    Ok(format!(
                        "Feature `{id}` check is FLAKY (flaky: true — run {run}/{REQUIRED_PASS_RUNS} failed after earlier pass; passes remains false). \
                         Fix the nondeterminism before calling mark_passing again.\n{formatted}"
                    ))
                } else {
                    Ok(format!(
                        "Feature `{id}` check FAILED on run 1/{REQUIRED_PASS_RUNS} (passes remains false).\n{formatted}"
                    ))
                };
            }
            FeatureVerification::SmokeFailed { formatted } => {
                self.record_failure(formatted.clone(), false);
                return Ok(format!(
                    "Feature `{id}` check passed {REQUIRED_PASS_RUNS}/{REQUIRED_PASS_RUNS}, but project smoke check FAILED (passes remains false). \
                     Fix the broken baseline before calling mark_passing again.\n{formatted}"
                ));
            }
        };

        let snippet = make_output_snippet(&last_run);
        let evidence = PassingEvidence::new(
            check_argv.clone(),
            last_run.exit_code.unwrap_or(0),
            REQUIRED_PASS_RUNS,
            capy_core::session::utc_now_rfc3339(),
            snippet.clone(),
        );

        let feat = list
            .get_mut(&id)
            .expect("feature presence checked before running checks");
        feat.mark_passing(evidence);
        save_features_atomic(&path, &list).map_err(|e| ToolError::Execution(e.to_string()))?;

        // Synchronize the tamper guard with the legitimate harness write.
        self.guard
            .lock()
            .expect("protected files mutex poisoned")
            .refresh_path(FEATURES_REL_PATH)
            .map_err(|e| ToolError::Execution(e.to_string()))?;

        let clean_summary = summary
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        {
            let mut out = self.outcome.lock().expect("outcome mutex poisoned");
            out.passed = true;
            out.summary = clean_summary;
            out.last_check_output = Some(snippet);
        }

        // End the single-feature session immediately after this tool result is recorded.
        self.stop_flag.store(true, Ordering::SeqCst);

        Ok(format!(
            "Feature `{id}` VERIFIED (check passed 2/2 + smoke passed). Marked passes=true in {FEATURES_REL_PATH}; ending session."
        ))
    }

    fn record_failure(&self, output: String, flaky: bool) {
        let mut out = self.outcome.lock().expect("outcome mutex poisoned");
        out.last_check_output = Some(output);
        if flaky {
            out.flaky_detected = true;
        }
    }
}

impl TypedTool for FeaturesTool {
    type Input = FeaturesArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            match input.action {
                FeatureAction::List => self.run_list(),
                FeatureAction::Pick => self.run_pick(),
                FeatureAction::MarkPassing => self.run_mark_passing(input.id, input.summary).await,
            }
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        match input.action {
            FeatureAction::List => Ok("features list".into()),
            FeatureAction::Pick => Ok(format!("features pick {}", self.active_feature)),
            FeatureAction::MarkPassing => {
                let id = input.id.as_deref().unwrap_or("<missing id>");
                Ok(format!("features mark_passing {id}"))
            }
        }
    }
}

pub(crate) enum FeatureVerification {
    Passed {
        last_run: ExecOutput,
    },
    CheckFailed {
        run: u8,
        flaky: bool,
        formatted: String,
    },
    SmokeFailed {
        formatted: String,
    },
}

/// Runs the feature check command `REQUIRED_PASS_RUNS` times back-to-back (to catch
/// flaky tests) followed by the optional project smoke check, verifying protected files
/// after every command invocation.
pub(crate) async fn verify_feature_and_smoke(
    project_root: &Path,
    check_argv: &[String],
    check_timeout: Duration,
    smoke_argv: &[String],
    smoke_timeout: Duration,
    guard: &Mutex<ProtectedFiles>,
    sandbox: Option<&SandboxRuntime>,
) -> Result<FeatureVerification, ToolError> {
    let mut last_run = None;
    for run in 1..=REQUIRED_PASS_RUNS {
        let exec_res = run_argv(project_root, check_argv, check_timeout, sandbox).await;
        crate::guard::verify_or_denied(guard)?;
        let out = exec_res?;
        if !out.success() {
            let flaky = run > 1;
            let label = format!("check (run {run}/{REQUIRED_PASS_RUNS})");
            let formatted = format_exec_failure(&label, check_argv, &out);
            return Ok(FeatureVerification::CheckFailed {
                run,
                flaky,
                formatted,
            });
        }
        last_run = Some(out);
    }
    let last_run = last_run.expect("REQUIRED_PASS_RUNS >= 1");

    if !smoke_argv.is_empty() {
        let smoke_res = run_argv(project_root, smoke_argv, smoke_timeout, sandbox).await;
        crate::guard::verify_or_denied(guard)?;
        let smoke = smoke_res?;
        if !smoke.success() {
            let formatted = format_exec_failure("smoke check", smoke_argv, &smoke);
            return Ok(FeatureVerification::SmokeFailed { formatted });
        }
    }

    Ok(FeatureVerification::Passed { last_run })
}

async fn run_argv(
    cwd: &Path,
    argv: &[String],
    timeout: Duration,
    sandbox: Option<&SandboxRuntime>,
) -> Result<ExecOutput, ToolError> {
    let (program, args) = argv
        .split_first()
        .ok_or_else(|| ToolError::InvalidInput("empty check command".into()))?;
    match sandbox {
        Some(rt) => {
            let policy = rt.policy_for_command(program, args, true);
            exec_in_dir_sandboxed(cwd, program, args, timeout, rt.sandbox(), &policy).await
        }
        None => exec_in_dir(cwd, program, args, timeout).await,
    }
}

fn format_exec_failure(label: &str, argv: &[String], out: &ExecOutput) -> String {
    format!(
        "{label} `{}` failed ({})\n{}",
        argv.join(" "),
        out.status_display,
        out.format_for_tool()
    )
}

pub(crate) fn truncate_snippet(raw: &str, max_bytes: usize) -> String {
    let trimmed = raw.trim();
    if trimmed.len() <= max_bytes {
        trimmed.to_string()
    } else {
        let cut = trimmed.floor_char_boundary(max_bytes);
        format!("{}…", &trimmed[..cut])
    }
}

fn make_output_snippet(out: &ExecOutput) -> String {
    let raw = if !out.stdout.trim().is_empty() {
        out.stdout.trim()
    } else if !out.stderr.trim().is_empty() {
        out.stderr.trim()
    } else {
        "(no output)"
    };
    truncate_snippet(raw, EVIDENCE_SNIPPET_MAX_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{Feature, FeatureList};
    use crate::verify::{VERIFY_REL_PATH, save_verify_config_atomic};
    use serde_json::json;
    use std::fs;
    use tempfile::TempDir;

    struct Fixture {
        dir: TempDir,
        tool: Box<dyn Tool>,
        guard: Arc<Mutex<ProtectedFiles>>,
        outcome: Arc<Mutex<SessionFeatureOutcome>>,
        stop_flag: Arc<AtomicBool>,
    }

    fn setup_fixture(f1_check: Vec<String>, smoke: Vec<String>) -> Fixture {
        let dir = TempDir::new().unwrap();
        let f1 = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "core",
            "First feature",
            vec!["Verify F001".into()],
            f1_check,
            1,
            None,
        );
        let f2 = Feature::new_failing(
            FeatureId::new("F002").unwrap(),
            "core",
            "Second feature",
            vec!["Verify F002".into()],
            vec!["sh".into(), "-c".into(), "test -f ok".into()],
            2,
            None,
        );
        let list = FeatureList::new("demo", vec![f1, f2]);
        save_features_atomic(&dir.path().join(FEATURES_REL_PATH), &list).unwrap();

        let verify = VerifyConfig {
            language: "shell".into(),
            build: vec![],
            test: smoke.clone(),
            smoke: smoke.clone(),
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![],
        };
        save_verify_config_atomic(&dir.path().join(VERIFY_REL_PATH), &verify).unwrap();

        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let outcome = Arc::new(Mutex::new(SessionFeatureOutcome::default()));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tool = FeaturesTool {
            project_root: dir.path().to_path_buf(),
            verify,
            active_feature: FeatureId::new("F001").unwrap(),
            default_timeout: Duration::from_secs(5),
            guard: Arc::clone(&guard),
            outcome: Arc::clone(&outcome),
            stop_flag: Arc::clone(&stop_flag),
            evaluator_enabled: false,
            sandbox: None,
        }
        .boxed();
        Fixture {
            dir,
            tool,
            guard,
            outcome,
            stop_flag,
        }
    }

    #[tokio::test]
    async fn list_pick_and_wrong_id_rejection() {
        let fx = setup_fixture(
            vec!["sh".into(), "-c".into(), "test -f ok".into()],
            vec!["sh".into(), "-c".into(), "test -f smoke".into()],
        );

        let listed = fx.tool.run(json!({ "action": "list" })).await.unwrap();
        assert!(listed.contains("* F001 | P1 | FAIL"), "{listed}");
        assert!(listed.contains("  F002 | P2 | FAIL"), "{listed}");

        let picked = fx.tool.run(json!({ "action": "pick" })).await.unwrap();
        assert!(picked.contains("Active feature: F001"), "{picked}");
        assert!(picked.contains("Verify F001"), "{picked}");

        let err = fx
            .tool
            .run(json!({ "action": "mark_passing", "id": "F002" }))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert!(!fx.stop_flag.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn mark_passing_runs_check_twice_plus_smoke_and_sets_stop_flag() {
        let check_script =
            "c=$(cat count 2>/dev/null || echo 0); c=$((c+1)); echo $c > count; echo ok_run_$c";
        let fx = setup_fixture(
            vec!["sh".into(), "-c".into(), check_script.into()],
            vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()],
        );

        // Smoke fails initially → refuses to flip passes.
        let res = fx
            .tool
            .run(json!({ "action": "mark_passing", "id": "F001" }))
            .await
            .unwrap();
        assert!(res.contains("smoke check FAILED"), "{res}");
        assert!(!fx.stop_flag.load(Ordering::SeqCst));
        assert!(
            !load_features(&fx.dir.path().join(FEATURES_REL_PATH))
                .unwrap()
                .features[0]
                .passes()
        );

        // Reset counter, enable smoke, verify check runs exactly twice!
        fs::write(fx.dir.path().join("count"), "0").unwrap();
        fs::write(fx.dir.path().join("smoke_ok"), "1").unwrap();

        let res = fx
            .tool
            .run(json!({
                "action": "mark_passing",
                "id": "F001",
                "summary": "Implemented first feature"
            }))
            .await
            .unwrap();
        assert!(res.contains("VERIFIED"), "{res}");
        assert_eq!(
            fs::read_to_string(fx.dir.path().join("count"))
                .unwrap()
                .trim(),
            "2"
        );
        assert!(fx.stop_flag.load(Ordering::SeqCst));

        let saved = load_features(&fx.dir.path().join(FEATURES_REL_PATH)).unwrap();
        assert!(saved.features[0].passes());
        assert_eq!(saved.features[0].evidence().unwrap().runs(), 2);
        assert!(fx.guard.lock().unwrap().verify_and_restore().is_ok());

        let out = fx.outcome.lock().unwrap().clone();
        assert!(out.passed);
        assert_eq!(out.summary.as_deref(), Some("Implemented first feature"));
    }

    #[tokio::test]
    async fn flaky_check_pass_then_fail_refuses_to_flip() {
        // Passes on first run (creates flag), fails on second run (sees flag).
        let flaky_script = "if [ ! -f seen ]; then touch seen; exit 0; else exit 1; fi";
        let fx = setup_fixture(
            vec!["sh".into(), "-c".into(), flaky_script.into()],
            vec!["sh".into(), "-c".into(), "test -f seen".into()],
        );

        let res = fx
            .tool
            .run(json!({ "action": "mark_passing", "id": "F001" }))
            .await
            .unwrap();
        assert!(res.contains("FLAKY"), "{res}");
        assert!(res.contains("flaky: true"), "{res}");
        assert!(!fx.stop_flag.load(Ordering::SeqCst));
        assert!(fx.outcome.lock().unwrap().flaky_detected);
        assert!(
            !load_features(&fx.dir.path().join(FEATURES_REL_PATH))
                .unwrap()
                .features[0]
                .passes()
        );
    }

    #[tokio::test]
    async fn tampering_inside_check_script_is_caught_and_restored() {
        let tamper_script = "printf '{\"corrupted\":true}' > .capy/features.json; exit 1";
        let fx = setup_fixture(
            vec!["sh".into(), "-c".into(), tamper_script.into()],
            vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()],
        );
        let original = fs::read(fx.dir.path().join(FEATURES_REL_PATH)).unwrap();

        let err = fx
            .tool
            .run(json!({ "action": "mark_passing", "id": "F001" }))
            .await
            .unwrap_err();
        assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        assert!(!fx.stop_flag.load(Ordering::SeqCst));
        assert_eq!(
            fs::read(fx.dir.path().join(FEATURES_REL_PATH)).unwrap(),
            original,
            "tampered .capy/features.json must be restored immediately after check"
        );
    }
}

use crate::features::Feature;
use crate::features_tool::SessionFeatureOutcome;
use crate::guard::ProtectedFiles;
use crate::verify::VerifyConfig;
use capy_core::agent::{AgentEvent, WrapUpAction, WrapUpCheckResult, WrapUpChecker, WrapUpFuture};
use capy_core::sandbox::SandboxRuntime;
use capy_core::session::{SessionEvent, utc_now_rfc3339};
use capy_tools::{exec_in_dir, exec_in_dir_sandboxed};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const MAX_WRAP_UP_NUDGES: u8 = 2;
const SUMMARY_MAX_BYTES: usize = 300;

/// Harness-side `WrapUpChecker` that runs the active feature's check once
/// whenever the model ends a turn with plain text while `passes == false`.
pub struct FeatureWrapUpChecker {
    pub project_root: PathBuf,
    pub active_feature: Feature,
    pub verify: VerifyConfig,
    pub default_timeout: Duration,
    pub guard: Arc<Mutex<ProtectedFiles>>,
    pub outcome: Arc<Mutex<SessionFeatureOutcome>>,
    pub wrap_up_counter: Arc<AtomicU32>,
    pub evaluator_enabled: bool,
    pub sandbox: Option<Arc<SandboxRuntime>>,
    attempts: u8,
}

impl FeatureWrapUpChecker {
    pub fn new(
        project_root: PathBuf,
        active_feature: Feature,
        verify: VerifyConfig,
        default_timeout: Duration,
        guard: Arc<Mutex<ProtectedFiles>>,
        outcome: Arc<Mutex<SessionFeatureOutcome>>,
        wrap_up_counter: Arc<AtomicU32>,
    ) -> Self {
        Self {
            project_root,
            active_feature,
            verify,
            default_timeout,
            guard,
            outcome,
            wrap_up_counter,
            evaluator_enabled: false,
            sandbox: None,
            attempts: 0,
        }
    }

    pub fn with_evaluator_enabled(mut self, enabled: bool) -> Self {
        self.evaluator_enabled = enabled;
        self
    }

    pub fn with_sandbox(mut self, sandbox: Arc<SandboxRuntime>) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    async fn check_wrap_up(&mut self, turns_remaining: u32) -> WrapUpCheckResult {
        {
            let o = self.outcome.lock().expect("feature outcome mutex poisoned");
            if o.passed || (self.evaluator_enabled && o.submitted_for_eval) {
                return WrapUpCheckResult {
                    action: WrapUpAction::Allow,
                    session_event: None,
                    agent_event: None,
                };
            }
        }

        self.attempts = self.attempts.saturating_add(1);
        let attempt = self.attempts;
        self.wrap_up_counter.fetch_add(1, Ordering::SeqCst);

        let timeout = self
            .active_feature
            .timeout_secs
            .or(self.verify.timeout_secs)
            .map(Duration::from_secs)
            .unwrap_or(self.default_timeout);

        let (check_passed, output_text) = match self.active_feature.check.split_first() {
            Some((prog, args)) => {
                let res = match &self.sandbox {
                    Some(rt) => {
                        let policy = rt.policy_for_command(prog, args, true);
                        exec_in_dir_sandboxed(
                            &self.project_root,
                            prog,
                            args,
                            timeout,
                            rt.sandbox(),
                            &policy,
                        )
                        .await
                    }
                    None => exec_in_dir(&self.project_root, prog, args, timeout).await,
                };
                if let Err(tamper_err) = crate::guard::verify_or_denied(&self.guard) {
                    (false, tamper_err.to_string())
                } else {
                    match res {
                        Ok(out) => (
                            out.success(),
                            format!(
                                "command `{}` ({})\n{}",
                                self.active_feature.check.join(" "),
                                out.status_display,
                                out.format_for_tool()
                            ),
                        ),
                        Err(err) => (
                            false,
                            format!(
                                "command `{}` failed to execute: {err}",
                                self.active_feature.check.join(" ")
                            ),
                        ),
                    }
                }
            }
            None => (false, "active feature check command is empty".into()),
        };

        if !check_passed {
            self.outcome
                .lock()
                .expect("feature outcome mutex poisoned")
                .last_check_output = Some(output_text.clone());
        }

        let summary = summarize_output(&output_text, check_passed);
        let feature_id = self.active_feature.id.as_str().to_string();

        let session_event = Some(SessionEvent::EarlyWrapUp {
            feature_id: feature_id.clone(),
            attempt,
            check_passed,
            summary: summary.clone(),
            ts: utc_now_rfc3339(),
        });
        let agent_event = Some(AgentEvent::EarlyWrapUp {
            feature_id: feature_id.clone(),
            attempt,
            check_passed,
            summary,
        });

        let submit_hint = if self.evaluator_enabled {
            "call `submit_report(summary=\"...\", checks_run=[...])` now so the harness can run 2x + smoke verification and hand off to the Evaluator"
        } else {
            "call `features(action=\"mark_passing\", id=\"<id>\", summary=\"...\")` now so the harness can run 2x + smoke verification and complete the session"
        };
        let submit_hint = submit_hint.replace("<id>", &feature_id);

        let action = if attempt > MAX_WRAP_UP_NUDGES || turns_remaining == 0 {
            WrapUpAction::Reject { attempts: attempt }
        } else if check_passed {
            WrapUpAction::ContinueWithFeedback(format!(
                "[HARNESS NOTICE] Feature `{feature_id}` is still not submitted/passing. \
                 Its check command currently passes — {submit_hint}."
            ))
        } else {
            WrapUpAction::ContinueWithFeedback(format!(
                "[HARNESS NOTICE] Early wrap-up detected (nudge {attempt}/{MAX_WRAP_UP_NUDGES}): \
                 feature `{feature_id}` is NOT done because its check command still fails:\n\n\
                 ```\n{}\n```\n\n\
                 Fix the remaining failure and {submit_hint}, \
                 or call `handoff` if you need a fresh context window.",
                output_text.trim_end()
            ))
        };

        WrapUpCheckResult {
            action,
            session_event,
            agent_event,
        }
    }
}

impl WrapUpChecker for FeatureWrapUpChecker {
    fn on_plain_reply<'a>(
        &'a mut self,
        _reply_text: &'a str,
        turns_remaining: u32,
    ) -> WrapUpFuture<'a> {
        Box::pin(async move { self.check_wrap_up(turns_remaining).await })
    }
}

fn summarize_output(output: &str, check_passed: bool) -> String {
    if check_passed {
        return "feature check passed, but `features(mark_passing)` was not called".into();
    }
    let single: String = output.split_whitespace().collect::<Vec<_>>().join(" ");
    if single.len() <= SUMMARY_MAX_BYTES {
        single
    } else {
        let cut = single.floor_char_boundary(SUMMARY_MAX_BYTES);
        format!("{}…", &single[..cut])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::FeatureId;
    use std::fs;
    use tempfile::TempDir;

    fn make_checker(dir: &TempDir, check: Vec<String>) -> FeatureWrapUpChecker {
        let feat = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "cli",
            "Write marker",
            vec![],
            check,
            1,
            Some(5),
        );
        let verify = VerifyConfig {
            language: "shell".into(),
            build: vec![],
            test: vec!["sh".into(), "-c".into(), "test -f ok".into()],
            smoke: vec!["sh".into(), "-c".into(), "test -f ok".into()],
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![],
        };
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let outcome = Arc::new(Mutex::new(SessionFeatureOutcome::default()));
        let counter = Arc::new(AtomicU32::new(0));
        FeatureWrapUpChecker::new(
            dir.path().to_path_buf(),
            feat,
            verify,
            Duration::from_secs(5),
            guard,
            outcome,
            counter,
        )
    }

    #[tokio::test]
    async fn failing_check_nudges_twice_then_rejects() {
        let dir = TempDir::new().unwrap();
        let mut checker = make_checker(&dir, vec!["sh".into(), "-c".into(), "test -f ok".into()]);

        let r1 = checker.on_plain_reply("All done!", 5).await;
        assert!(
            matches!(r1.action, WrapUpAction::ContinueWithFeedback(ref s) if s.contains("nudge 1/2"))
        );
        assert!(matches!(
            r1.session_event,
            Some(SessionEvent::EarlyWrapUp {
                attempt: 1,
                check_passed: false,
                ..
            })
        ));

        let r2 = checker.on_plain_reply("Really done!", 4).await;
        assert!(
            matches!(r2.action, WrapUpAction::ContinueWithFeedback(ref s) if s.contains("nudge 2/2"))
        );

        let r3 = checker.on_plain_reply("Done!", 3).await;
        assert_eq!(r3.action, WrapUpAction::Reject { attempts: 3 });
        assert_eq!(checker.wrap_up_counter.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn passing_check_nudges_mark_passing_without_auto_flipping() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("ok"), "1").unwrap();
        let mut checker = make_checker(&dir, vec!["sh".into(), "-c".into(), "test -f ok".into()]);

        let r1 = checker.on_plain_reply("All done!", 5).await;
        assert!(
            matches!(r1.action, WrapUpAction::ContinueWithFeedback(ref s) if s.contains("mark_passing")),
            "{:?}",
            r1.action
        );
        assert!(matches!(
            r1.agent_event,
            Some(AgentEvent::EarlyWrapUp {
                check_passed: true,
                ..
            })
        ));
        assert!(!checker.outcome.lock().unwrap().passed);
    }

    #[tokio::test]
    async fn tampering_during_wrap_up_check_forces_failure_and_restores_file() {
        let dir = TempDir::new().unwrap();
        let feat_path = dir.path().join(crate::features::FEATURES_REL_PATH);
        let original = br#"{"passes":false}"#;
        capy_tools::write_atomic(&feat_path, original).unwrap();

        let mut checker = make_checker(
            &dir,
            vec![
                "sh".into(),
                "-c".into(),
                format!(
                    "printf '{{\"passes\":true}}' > '{}'; exit 0",
                    feat_path.display()
                ),
            ],
        );

        let res = checker.on_plain_reply("All done!", 5).await;
        assert_eq!(fs::read(&feat_path).unwrap(), original);
        assert!(matches!(
            res.agent_event,
            Some(AgentEvent::EarlyWrapUp {
                check_passed: false,
                ..
            })
        ));
        assert!(
            matches!(res.action, WrapUpAction::ContinueWithFeedback(ref s) if s.contains("tampering detected")),
            "{:?}",
            res.action
        );
    }
}

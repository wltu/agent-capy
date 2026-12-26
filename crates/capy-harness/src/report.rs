use crate::HarnessError;
use crate::features::{FeatureId, FeatureList};
use crate::runner::{
    EvalVerdictRecord, FlakyCheckRecord, REPORTS_REL_DIR, RunState, SessionRef, StopReason,
};
use capy_core::config::format_usd;
use capy_core::session::utc_now_rfc3339;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const REPORT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureReportStatus {
    Passed,
    Skipped,
    Pending,
}

impl FeatureReportStatus {
    fn label(self) -> &'static str {
        match self {
            Self::Passed => "PASS",
            Self::Skipped => "SKIPPED",
            Self::Pending => "PENDING",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureReportRow {
    pub id: FeatureId,
    pub priority: u32,
    pub description: String,
    pub status: FeatureReportStatus,
    pub attempts: u32,
    pub resets: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReportSummary {
    pub passed_features: usize,
    pub skipped_features: usize,
    pub pending_features: usize,
    pub total_features: usize,
    pub total_sessions: usize,
    pub total_resets: u32,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_per_hour: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_per_million_tokens: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunReport {
    pub schema_version: u32,
    pub run_id: String,
    pub goal: String,
    pub started_at: String,
    pub finished_at: String,
    pub elapsed_secs: u64,
    pub stop_reason: StopReason,
    pub resume_count: u32,
    pub summary: ReportSummary,
    pub features: Vec<FeatureReportRow>,
    pub eval_verdicts: Vec<EvalVerdictRecord>,
    pub flaky_checks: Vec<FlakyCheckRecord>,
    pub sessions: Vec<SessionRef>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportPaths {
    pub markdown: PathBuf,
    pub json: PathBuf,
}

impl RunReport {
    pub fn from_state(state: &RunState, features: Option<&FeatureList>) -> Self {
        Self::from_state_at(state, features, utc_now_rfc3339())
    }

    pub fn from_state_at(
        state: &RunState,
        features: Option<&FeatureList>,
        finished_at: String,
    ) -> Self {
        let skipped_map: HashMap<&FeatureId, _> =
            state.skipped_features.iter().map(|s| (&s.id, s)).collect();

        let mut rows = Vec::new();
        if let Some(list) = features {
            for f in &list.features {
                let stats = state.feature_attempts.get(&f.id);
                let (status, notes) = if f.passes() || stats.is_some_and(|s| s.passed) {
                    (
                        FeatureReportStatus::Passed,
                        stats.and_then(|s| s.summary.clone()),
                    )
                } else if let Some(skip) = skipped_map.get(&f.id) {
                    let note = match &skip.patch_path {
                        Some(p) => format!("{} (patch: {})", skip.reason, p),
                        None => skip.reason.clone(),
                    };
                    (FeatureReportStatus::Skipped, Some(note))
                } else {
                    (FeatureReportStatus::Pending, None)
                };
                rows.push(FeatureReportRow {
                    id: f.id.clone(),
                    priority: f.priority,
                    description: f.description.clone(),
                    status,
                    attempts: stats.map_or(0, |s| s.attempts),
                    resets: stats.map_or(0, |s| s.resets),
                    notes,
                });
            }
        } else {
            for (id, stats) in &state.feature_attempts {
                let (status, notes) = if stats.passed {
                    (FeatureReportStatus::Passed, stats.summary.clone())
                } else if let Some(skip) = skipped_map.get(id) {
                    let note = match &skip.patch_path {
                        Some(p) => format!("{} (patch: {})", skip.reason, p),
                        None => skip.reason.clone(),
                    };
                    (FeatureReportStatus::Skipped, Some(note))
                } else {
                    (FeatureReportStatus::Pending, stats.summary.clone())
                };
                rows.push(FeatureReportRow {
                    id: id.clone(),
                    priority: 1,
                    description: String::new(),
                    status,
                    attempts: stats.attempts,
                    resets: stats.resets,
                    notes,
                });
            }
        }

        let passed_features = rows
            .iter()
            .filter(|r| r.status == FeatureReportStatus::Passed)
            .count();
        let skipped_features = rows
            .iter()
            .filter(|r| r.status == FeatureReportStatus::Skipped)
            .count();
        let pending_features = rows
            .iter()
            .filter(|r| r.status == FeatureReportStatus::Pending)
            .count();
        let total_features = rows.len();

        let prompt_tokens = state.budget_used.prompt_tokens;
        let completion_tokens = state.budget_used.completion_tokens;
        let total_tokens = prompt_tokens.saturating_add(completion_tokens);
        let elapsed_secs = state.budget_used.elapsed_secs;

        let features_per_hour = if elapsed_secs > 0 {
            Some(round2(
                (passed_features as f64) * 3600.0 / (elapsed_secs as f64),
            ))
        } else {
            None
        };
        let features_per_million_tokens = if total_tokens > 0 {
            Some(round2(
                (passed_features as f64) * 1_000_000.0 / (total_tokens as f64),
            ))
        } else {
            None
        };

        let stop_reason = state.stop_reason.clone().unwrap_or(StopReason::Error {
            message: "run ended without stop_reason".into(),
        });

        Self {
            schema_version: REPORT_SCHEMA_VERSION,
            run_id: state.run_id.clone(),
            goal: state.goal.clone(),
            started_at: state.started_at.clone(),
            finished_at,
            elapsed_secs,
            stop_reason,
            resume_count: state.resume_count,
            summary: ReportSummary {
                passed_features,
                skipped_features,
                pending_features,
                total_features,
                total_sessions: state.sessions.len(),
                total_resets: state.resets,
                prompt_tokens,
                completion_tokens,
                total_tokens,
                cost_usd: state.budget_used.cost_usd,
                features_per_hour,
                features_per_million_tokens,
            },
            features: rows,
            eval_verdicts: state.eval_verdicts.clone(),
            flaky_checks: state.flaky_checks.clone(),
            sessions: state.sessions.clone(),
        }
    }

    pub fn render_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("# Run Report: {}\n\n", self.run_id));
        out.push_str(&format!("- **Goal:** {}\n", sanitize_cell(&self.goal)));
        out.push_str(&format!(
            "- **Stop reason:** {}\n",
            sanitize_cell(&self.stop_reason.display_summary())
        ));
        out.push_str(&format!("- **Started:** {}\n", self.started_at));
        out.push_str(&format!("- **Finished:** {}\n", self.finished_at));
        out.push_str(&format!(
            "- **Elapsed:** {}\n",
            format_elapsed(self.elapsed_secs)
        ));
        out.push_str(&format!(
            "- **Features:** {}/{} passed ({} skipped, {} pending)\n",
            self.summary.passed_features,
            self.summary.total_features,
            self.summary.skipped_features,
            self.summary.pending_features
        ));
        out.push_str(&format!(
            "- **Sessions / Resets / Resumes:** {} sessions, {} resets, {} resumes\n",
            self.summary.total_sessions, self.summary.total_resets, self.resume_count
        ));
        out.push_str(&format!(
            "- **Tokens:** {} total ({} in, {} out)\n",
            self.summary.total_tokens, self.summary.prompt_tokens, self.summary.completion_tokens
        ));
        if let Some(cost) = self.summary.cost_usd {
            out.push_str(&format!("- **Cost:** {}\n", format_usd(cost)));
        }
        if let Some(fph) = self.summary.features_per_hour {
            out.push_str(&format!("- **Throughput:** {fph:.2} features/hour\n"));
        }
        if let Some(fpm) = self.summary.features_per_million_tokens {
            out.push_str(&format!("- **Efficiency:** {fpm:.2} features/1M tokens\n"));
        }

        out.push_str("\n## Features\n\n");
        if self.features.is_empty() {
            out.push_str("_No features recorded._\n");
        } else {
            out.push_str("| ID | Priority | Status | Attempts | Resets | Notes |\n");
            out.push_str("|---|---|---|---|---|---|\n");
            for f in &self.features {
                let notes = f
                    .notes
                    .as_deref()
                    .filter(|n| !n.trim().is_empty())
                    .unwrap_or(&f.description);
                out.push_str(&format!(
                    "| `{}` | P{} | {} | {} | {} | {} |\n",
                    f.id,
                    f.priority,
                    f.status.label(),
                    f.attempts,
                    f.resets,
                    sanitize_cell(notes)
                ));
            }
        }

        if !self.eval_verdicts.is_empty() {
            out.push_str("\n## Evaluator Verdicts\n\n");
            out.push_str("| Sprint | Feature | Verdict | Summary |\n");
            out.push_str("|---|---|---|---|\n");
            for v in &self.eval_verdicts {
                let verdict = if v.passed { "PASS" } else { "FAIL" };
                out.push_str(&format!(
                    "| {} | `{}` | {} | {} |\n",
                    v.sprint,
                    v.feature_id,
                    verdict,
                    sanitize_cell(&v.summary)
                ));
            }
        }

        if !self.flaky_checks.is_empty() {
            out.push_str("\n## Flaky Checks\n\n");
            for fc in &self.flaky_checks {
                out.push_str(&format!(
                    "- `{}` (`{}`): {}\n",
                    fc.feature_id,
                    sanitize_cell(&fc.check_command.join(" ")),
                    sanitize_cell(&fc.detail)
                ));
            }
        }

        out.push_str("\n## Sessions\n\n");
        if self.sessions.is_empty() {
            out.push_str("_No sessions recorded._\n");
        } else {
            out.push_str("| Session | Role | Feature | Model | In Tokens | Out Tokens |\n");
            out.push_str("|---|---|---|---|---|---|\n");
            for s in &self.sessions {
                let feat = s
                    .feature_id
                    .as_ref()
                    .map(|id| format!("`{id}`"))
                    .unwrap_or_else(|| "-".into());
                out.push_str(&format!(
                    "| `{}` | {} | {} | `{}` | {} | {} |\n",
                    sanitize_cell(&s.session_id),
                    s.role.as_str(),
                    feat,
                    sanitize_cell(&s.model),
                    s.prompt_tokens,
                    s.completion_tokens
                ));
            }
        }

        out
    }
}

pub fn write_run_reports(
    project_root: &Path,
    report: &RunReport,
) -> Result<ReportPaths, HarnessError> {
    crate::runner::validate_safe_id("run_id", &report.run_id)?;
    let dir = project_root.join(REPORTS_REL_DIR);
    let md_path = dir.join(format!("{}.md", report.run_id));
    let json_path = dir.join(format!("{}.json", report.run_id));

    let md = report.render_markdown();
    let mut json = serde_json::to_vec_pretty(report).map_err(|e| HarnessError::Serialize {
        context: "run report".into(),
        message: e.to_string(),
    })?;
    json.push(b'\n');

    capy_tools::write_atomic(&md_path, md.as_bytes())?;
    capy_tools::write_atomic(&json_path, &json)?;
    Ok(ReportPaths {
        markdown: md_path,
        json: json_path,
    })
}

pub fn load_run_report(path: &Path) -> Result<RunReport, HarnessError> {
    let bytes = std::fs::read(path)
        .map_err(|e| HarnessError::io(format!("failed to read {}", path.display()), e))?;
    serde_json::from_slice(&bytes).map_err(|source| HarnessError::Json {
        path: path.to_path_buf(),
        source,
    })
}

pub fn format_elapsed(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h {m:02}m {s:02}s")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

fn sanitize_cell(raw: &str) -> String {
    raw.replace('|', "\\|")
        .replace(['\r', '\n'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn round2(val: f64) -> f64 {
    (val * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::Feature;
    use crate::runner::{BudgetLimitKind, BudgetUsage, FeatureStats, RunStage, SkippedFeature};
    use capy_core::config::RoleKind;
    use std::collections::BTreeMap;
    use tempfile::TempDir;

    fn sample_features() -> FeatureList {
        FeatureList::new(
            "demo-cli",
            vec![
                Feature::new_failing(
                    FeatureId::new("F001").unwrap(),
                    "cli",
                    "Add item to store",
                    vec!["Run add".into()],
                    vec!["cargo".into(), "test".into(), "add".into()],
                    1,
                    None,
                ),
                Feature::new_failing(
                    FeatureId::new("F002").unwrap(),
                    "cli",
                    "List items | sorted",
                    vec!["Run list".into()],
                    vec!["cargo".into(), "test".into(), "list".into()],
                    2,
                    None,
                ),
                Feature::new_failing(
                    FeatureId::new("F003").unwrap(),
                    "cli",
                    "Delete item by id",
                    vec!["Run delete".into()],
                    vec!["cargo".into(), "test".into(), "delete".into()],
                    3,
                    None,
                ),
            ],
        )
    }

    #[test]
    fn snapshot_all_passed_report() {
        let features = sample_features();
        let mut attempts = BTreeMap::new();
        for (id, resets, summary) in [
            ("F001", 0, "Implemented add command"),
            ("F002", 1, "Implemented sorted list | table output"),
            ("F003", 0, "Implemented delete command"),
        ] {
            attempts.insert(
                FeatureId::new(id).unwrap(),
                FeatureStats {
                    attempts: 1,
                    resets,
                    eval_rounds: 1,
                    last_error_hash: None,
                    consecutive_same_errors: 0,
                    passed: true,
                    summary: Some(summary.into()),
                },
            );
        }
        let state = RunState {
            schema_version: 1,
            run_id: "run-2026-12-25-pass".into(),
            goal: "Build demo CLI".into(),
            started_at: "2026-12-25T01:00:00Z".into(),
            updated_at: "2026-12-25T01:30:00Z".into(),
            stage: RunStage::Finished,
            paused_stage: None,
            active_feature: None,
            active_sprint_id: None,
            last_eval_feedback: None,
            sprint: 3,
            resume_count: 0,
            consecutive_skips: 0,
            feature_attempts: attempts,
            skipped_features: vec![],
            flaky_checks: vec![],
            eval_verdicts: vec![EvalVerdictRecord {
                feature_id: FeatureId::new("F001").unwrap(),
                sprint: 1,
                passed: true,
                summary: "All criteria verified".into(),
                recorded_at: "2026-12-25T01:10:00Z".into(),
            }],
            sessions: vec![
                SessionRef {
                    session_id: "sess-001".into(),
                    chain_id: Some("chain-1".into()),
                    role: RoleKind::Generator,
                    feature_id: Some(FeatureId::new("F001").unwrap()),
                    model: "qwen3-27b".into(),
                    prompt_tokens: 120_000,
                    completion_tokens: 30_000,
                },
                SessionRef {
                    session_id: "sess-002".into(),
                    chain_id: Some("chain-1".into()),
                    role: RoleKind::Evaluator,
                    feature_id: Some(FeatureId::new("F001").unwrap()),
                    model: "claude-sonnet".into(),
                    prompt_tokens: 40_000,
                    completion_tokens: 10_000,
                },
            ],
            resets: 1,
            budget_used: BudgetUsage {
                elapsed_secs: 1800,
                prompt_tokens: 160_000,
                completion_tokens: 40_000,
                cost_usd: Some(0.27),
            },
            features_sha256: None,
            head_commit: None,
            pre_feature_commit: None,
            stop_reason: Some(StopReason::AllFeaturesPassed),
        };

        let report =
            RunReport::from_state_at(&state, Some(&features), "2026-12-25T01:30:00Z".into());
        insta::assert_snapshot!("report_all_passed_md", report.render_markdown());
        insta::assert_json_snapshot!("report_all_passed_json", report);
    }

    #[test]
    fn snapshot_stalled_with_flaky_report() {
        let features = sample_features();
        let mut attempts = BTreeMap::new();
        attempts.insert(
            FeatureId::new("F001").unwrap(),
            FeatureStats {
                attempts: 1,
                resets: 0,
                eval_rounds: 1,
                last_error_hash: None,
                consecutive_same_errors: 0,
                passed: true,
                summary: Some("Add command passing".into()),
            },
        );
        attempts.insert(
            FeatureId::new("F002").unwrap(),
            FeatureStats {
                attempts: 3,
                resets: 2,
                eval_rounds: 3,
                last_error_hash: Some("abc123".into()),
                consecutive_same_errors: 2,
                passed: false,
                summary: None,
            },
        );
        let state = RunState {
            schema_version: 1,
            run_id: "run-2026-12-25-stalled".into(),
            goal: "Build demo CLI".into(),
            started_at: "2026-12-25T02:00:00Z".into(),
            updated_at: "2026-12-25T02:20:00Z".into(),
            stage: RunStage::Finished,
            paused_stage: None,
            active_feature: None,
            active_sprint_id: None,
            last_eval_feedback: None,
            sprint: 2,
            resume_count: 1,
            consecutive_skips: 1,
            feature_attempts: attempts,
            skipped_features: vec![SkippedFeature {
                id: FeatureId::new("F002").unwrap(),
                reason: "failed 3 attempts (identical error)".into(),
                attempts: 3,
                patch_path: Some(".capy/sprints/002-F002/failed.patch".into()),
            }],
            flaky_checks: vec![FlakyCheckRecord {
                feature_id: FeatureId::new("F002").unwrap(),
                check_command: vec!["cargo".into(), "test".into(), "list".into()],
                observed_at: "2026-12-25T02:12:00Z".into(),
                detail: "passed run 1, failed run 2".into(),
            }],
            eval_verdicts: vec![EvalVerdictRecord {
                feature_id: FeatureId::new("F002").unwrap(),
                sprint: 2,
                passed: false,
                summary: "C2 sorting tie-breaker failed".into(),
                recorded_at: "2026-12-25T02:15:00Z".into(),
            }],
            sessions: vec![],
            resets: 2,
            budget_used: BudgetUsage {
                elapsed_secs: 1200,
                prompt_tokens: 90_000,
                completion_tokens: 10_000,
                cost_usd: None,
            },
            features_sha256: None,
            head_commit: None,
            pre_feature_commit: None,
            stop_reason: Some(StopReason::Stalled {
                reason: "1 feature(s) skipped: F002 (failed 3 attempts)".into(),
            }),
        };

        let report =
            RunReport::from_state_at(&state, Some(&features), "2026-12-25T02:20:00Z".into());
        insta::assert_snapshot!("report_stalled_flaky_md", report.render_markdown());
        insta::assert_json_snapshot!("report_stalled_flaky_json", report);
    }

    #[test]
    fn snapshot_budget_exceeded_report_and_atomic_write() {
        let features = sample_features();
        let mut attempts = BTreeMap::new();
        attempts.insert(
            FeatureId::new("F001").unwrap(),
            FeatureStats {
                attempts: 1,
                resets: 0,
                eval_rounds: 0,
                last_error_hash: None,
                consecutive_same_errors: 0,
                passed: true,
                summary: Some("Add works".into()),
            },
        );
        let state = RunState {
            schema_version: 1,
            run_id: "run-2026-12-25-budget".into(),
            goal: "Build demo CLI".into(),
            started_at: "2026-12-25T03:00:00Z".into(),
            updated_at: "2026-12-25T04:00:00Z".into(),
            stage: RunStage::Finished,
            paused_stage: Some(RunStage::Building),
            active_feature: Some(FeatureId::new("F002").unwrap()),
            active_sprint_id: Some("002-F002".into()),
            last_eval_feedback: None,
            sprint: 2,
            resume_count: 0,
            consecutive_skips: 0,
            feature_attempts: attempts,
            skipped_features: vec![],
            flaky_checks: vec![],
            eval_verdicts: vec![],
            sessions: vec![],
            resets: 0,
            budget_used: BudgetUsage {
                elapsed_secs: 3600,
                prompt_tokens: 400_000,
                completion_tokens: 100_000,
                cost_usd: None,
            },
            features_sha256: None,
            head_commit: None,
            pre_feature_commit: None,
            stop_reason: Some(StopReason::BudgetExceeded {
                limit: BudgetLimitKind::WallClock,
                detail: "wall-clock limit 3600s reached".into(),
            }),
        };

        let report =
            RunReport::from_state_at(&state, Some(&features), "2026-12-25T04:00:00Z".into());
        insta::assert_snapshot!("report_budget_exceeded_md", report.render_markdown());
        insta::assert_json_snapshot!("report_budget_exceeded_json", report);

        let dir = TempDir::new().unwrap();
        let paths = write_run_reports(dir.path(), &report).unwrap();
        assert!(paths.markdown.is_file());
        assert!(paths.json.is_file());
        let reloaded = load_run_report(&paths.json).unwrap();
        assert_eq!(reloaded, report);
    }
}

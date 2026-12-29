use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Minimum trials per task before flagging model-stochasticity flakiness.
pub const MIN_RUNS_FOR_FLAKY_VARIANCE: u32 = 4;
/// Bernoulli variance threshold `p * (1 - p) >= 0.16` (strictly `0.2 < p < 0.8`).
pub const FLAKY_PASS_RATE_LOW: f64 = 0.2;
pub const FLAKY_PASS_RATE_HIGH: f64 = 0.8;

/// Concrete deterministic failure buckets extracted from eval trials and transcripts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureBucket {
    MalformedToolCall,
    EditFailedLoop,
    WrongFileOrNoEdit,
    MaxTurnsExhausted,
    Timeout,
    CompileError,
    TestAssertionFailed,
    SandboxOrPolicyDenied,
    Other,
}

impl FailureBucket {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MalformedToolCall => "malformed_tool_call",
            Self::EditFailedLoop => "edit_failed_loop",
            Self::WrongFileOrNoEdit => "wrong_file_or_no_edit",
            Self::MaxTurnsExhausted => "max_turns_exhausted",
            Self::Timeout => "timeout",
            Self::CompileError => "compile_error",
            Self::TestAssertionFailed => "test_assertion_failed",
            Self::SandboxOrPolicyDenied => "sandbox_or_policy_denied",
            Self::Other => "other",
        }
    }
}

/// Lightweight per-trial diagnostic record used for offline taxonomy and flaky detection.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrialDiagnostic {
    pub task: String,
    pub run: u32,
    pub passed: bool,
    pub timed_out: bool,
    pub status: Option<String>,
    pub malformed_total: u64,
    pub edit_failures: u32,
    pub same_file_edit_failures: u32,
    pub policy_denials: u32,
    pub modified_files: Vec<String>,
    pub forbid_edits: bool,
    pub failure_reason: Option<String>,
    pub check_stderr_tail: Option<String>,
    pub check_flaky: bool,
    pub transcript_path: Option<String>,
}

/// Deterministic classification of a single failed trial.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureClassification {
    pub task: String,
    pub run: u32,
    pub bucket: FailureBucket,
    pub detail: String,
}

/// Reason a task was flagged as flaky.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlakyCause {
    /// Re-running the check command twice on the same final tree flipped pass/fail.
    NondeterministicCheck,
    /// Pass rate across `n >= 4` runs fell strictly inside `(0.2, 0.8)` (`p(1-p) >= 0.16`).
    ModelStochasticity,
}

impl FlakyCause {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NondeterministicCheck => "nondeterministic_check",
            Self::ModelStochasticity => "model_stochasticity",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlakyTaskReport {
    pub task: String,
    pub passed: u32,
    pub total: u32,
    pub pass_rate: f64,
    pub bernoulli_variance: f64,
    pub cause: FlakyCause,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FailureBucketSummary {
    pub bucket: FailureBucket,
    pub count: usize,
    pub pct_of_failures: f64,
    pub citations: Vec<(String, u32)>,
    pub sample_detail: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnalyzeReport {
    pub total_trials: usize,
    pub passed_trials: usize,
    pub failed_trials: usize,
    pub flaky_tasks: Vec<FlakyTaskReport>,
    pub buckets: Vec<FailureBucketSummary>,
    pub classified_failures: Vec<FailureClassification>,
}

/// Classifies a single failed trial into one concrete failure bucket using deterministic rules.
pub fn classify_failure(d: &TrialDiagnostic) -> Option<FailureClassification> {
    if d.passed {
        return None;
    }

    let reason = d.failure_reason.as_deref().unwrap_or("");
    let reason_low = reason.to_ascii_lowercase();
    let stderr_low = d
        .check_stderr_tail
        .as_deref()
        .unwrap_or("")
        .to_ascii_lowercase();
    let combined = format!("{reason_low}\n{stderr_low}");

    let (bucket, detail) = if d.timed_out || reason_low.contains("timed out") {
        (
            FailureBucket::Timeout,
            non_empty_or(reason, "trial or check timed out"),
        )
    } else if (d.policy_denials > 0 && d.modified_files.is_empty())
        || reason_low.contains("policy")
        || reason_low.contains("sandbox")
        || reason_low.contains("permission denied")
    {
        (
            FailureBucket::SandboxOrPolicyDenied,
            if d.policy_denials > 0 {
                format!(
                    "{} policy/sandbox denial(s); {}",
                    d.policy_denials,
                    non_empty_or(reason, "blocked by policy/sandbox")
                )
            } else {
                non_empty_or(reason, "blocked by policy/sandbox")
            },
        )
    } else if d.same_file_edit_failures >= 2 || d.edit_failures >= 3 {
        (
            FailureBucket::EditFailedLoop,
            format!(
                "{} edit_file failure(s) ({} repeated on same file); {}",
                d.edit_failures,
                d.same_file_edit_failures,
                non_empty_or(reason, "edit loop")
            ),
        )
    } else if d.malformed_total > 0 {
        (
            FailureBucket::MalformedToolCall,
            format!(
                "{} malformed tool call(s); {}",
                d.malformed_total,
                non_empty_or(reason, "malformed tool call")
            ),
        )
    } else if d.status.as_deref() == Some("max_turns")
        || reason_low.contains("max_turns")
        || reason_low.contains("max turns")
    {
        (
            FailureBucket::MaxTurnsExhausted,
            non_empty_or(reason, "exhausted max_turns budget"),
        )
    } else if reason_low.contains("forbid_edits")
        || (!d.forbid_edits && d.modified_files.is_empty() && reason_low.contains("check exited"))
    {
        (
            FailureBucket::WrongFileOrNoEdit,
            if reason_low.contains("forbid_edits") {
                non_empty_or(reason, "forbid_edits violated")
            } else {
                format!(
                    "no workspace files modified; {}",
                    non_empty_or(reason, "check failed")
                )
            },
        )
    } else if looks_like_compile_error(&combined) {
        (
            FailureBucket::CompileError,
            non_empty_or(reason, "compilation or syntax error"),
        )
    } else if looks_like_test_assertion(&combined) {
        (
            FailureBucket::TestAssertionFailed,
            non_empty_or(reason, "test assertion failed"),
        )
    } else {
        (
            FailureBucket::Other,
            non_empty_or(reason, "unclassified failure"),
        )
    };

    Some(FailureClassification {
        task: d.task.clone(),
        run: d.run,
        bucket,
        detail,
    })
}

fn non_empty_or(s: &str, fallback: &str) -> String {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn looks_like_compile_error(text_low: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "error[e",
        "could not compile",
        "aborting due to",
        "syntaxerror",
        "indentationerror",
        "importerror",
        "modulenotfounderror",
        "nameerror",
        "unresolved import",
        "cannot find value",
        "cannot find type",
        "mismatched types",
        "expected `;`",
    ];
    PATTERNS.iter().any(|p| text_low.contains(p))
}

fn looks_like_test_assertion(text_low: &str) -> bool {
    const PATTERNS: &[&str] = &[
        "assertion",
        "assert_eq",
        "assert_ne",
        "test result: failed",
        "failed (failures=",
        "failed (errors=",
        "assertionerror",
        "check exited",
        "answer missing required text",
    ];
    PATTERNS.iter().any(|p| text_low.contains(p))
}

/// Detects flaky tasks and builds a ranked Pareto failure taxonomy across all trials.
pub fn analyze_trials(trials: &[TrialDiagnostic]) -> AnalyzeReport {
    let total_trials = trials.len();
    let passed_trials = trials.iter().filter(|t| t.passed).count();
    let failed_trials = total_trials - passed_trials;

    // 1. Group trials by task for flaky detection.
    let mut by_task: BTreeMap<&str, Vec<&TrialDiagnostic>> = BTreeMap::new();
    for t in trials {
        by_task.entry(t.task.as_str()).or_default().push(t);
    }
    let mut flaky_tasks = Vec::new();
    for (task, group) in by_task {
        let total = group.len() as u32;
        let passed = group.iter().filter(|t| t.passed).count() as u32;
        let p = if total == 0 {
            0.0
        } else {
            f64::from(passed) / f64::from(total)
        };
        let var = p * (1.0 - p);
        let any_check_flaky = group.iter().any(|t| t.check_flaky);
        if any_check_flaky {
            flaky_tasks.push(FlakyTaskReport {
                task: task.to_string(),
                passed,
                total,
                pass_rate: p,
                bernoulli_variance: var,
                cause: FlakyCause::NondeterministicCheck,
            });
        } else if total >= MIN_RUNS_FOR_FLAKY_VARIANCE
            && var >= (FLAKY_PASS_RATE_LOW * FLAKY_PASS_RATE_HIGH) - 1e-12
        {
            flaky_tasks.push(FlakyTaskReport {
                task: task.to_string(),
                passed,
                total,
                pass_rate: p,
                bernoulli_variance: var,
                cause: FlakyCause::ModelStochasticity,
            });
        }
    }
    flaky_tasks.sort_by(|a, b| {
        b.bernoulli_variance
            .total_cmp(&a.bernoulli_variance)
            .then_with(|| a.task.cmp(&b.task))
    });

    // 2. Classify every failed trial and build ranked Pareto buckets.
    let mut classified_failures = Vec::with_capacity(failed_trials);
    let mut grouped: BTreeMap<FailureBucket, Vec<&FailureClassification>> = BTreeMap::new();
    for t in trials {
        if let Some(c) = classify_failure(t) {
            classified_failures.push(c);
        }
    }
    for c in &classified_failures {
        grouped.entry(c.bucket).or_default().push(c);
    }

    let mut buckets: Vec<FailureBucketSummary> = grouped
        .into_iter()
        .map(|(bucket, items)| {
            let count = items.len();
            let pct_of_failures = if failed_trials == 0 {
                0.0
            } else {
                (count as f64) * 100.0 / (failed_trials as f64)
            };
            let citations = items.iter().map(|c| (c.task.clone(), c.run)).collect();
            let sample_detail = items.first().map(|c| c.detail.clone()).unwrap_or_default();
            FailureBucketSummary {
                bucket,
                count,
                pct_of_failures,
                citations,
                sample_detail,
            }
        })
        .collect();
    buckets.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.bucket.cmp(&b.bucket)));

    AnalyzeReport {
        total_trials,
        passed_trials,
        failed_trials,
        flaky_tasks,
        buckets,
        classified_failures,
    }
}

/// Formats an `AnalyzeReport` as a readable diagnostic report with a ranked Pareto table.
pub fn format_analyze_report(report: &AnalyzeReport) -> String {
    let mut out = String::new();
    let pass_pct = if report.total_trials == 0 {
        0.0
    } else {
        (report.passed_trials as f64) * 100.0 / (report.total_trials as f64)
    };
    out.push_str(&format!(
        "Eval Analysis: {}/{} passed ({:.1}%), {} failed\n",
        report.passed_trials, report.total_trials, pass_pct, report.failed_trials
    ));

    out.push_str("\nFlaky tasks:\n");
    if report.flaky_tasks.is_empty() {
        out.push_str("  none\n");
    } else {
        out.push_str(&format!(
            "  {:<24} {:<12} {:<10} {}\n",
            "Task", "Pass Rate", "Var p(1-p)", "Cause"
        ));
        out.push_str(&format!("  {}\n", "-".repeat(72)));
        for f in &report.flaky_tasks {
            out.push_str(&format!(
                "  {:<24} {:<12} {:<10.3} {}\n",
                f.task,
                format!("{}/{} ({:.0}%)", f.passed, f.total, f.pass_rate * 100.0),
                f.bernoulli_variance,
                f.cause.as_str()
            ));
        }
    }

    out.push_str("\nFailure taxonomy (ranked Pareto):\n");
    if report.buckets.is_empty() {
        out.push_str("  no failures recorded\n");
    } else {
        out.push_str(&format!(
            "  {:<26} {:<8} {:<8} {}\n",
            "Bucket", "Count", "Share", "Evidence"
        ));
        out.push_str(&format!("  {}\n", "-".repeat(86)));
        for b in &report.buckets {
            let cites: Vec<String> = b
                .citations
                .iter()
                .take(5)
                .map(|(task, run)| format!("{task}#run{run}"))
                .collect();
            let more = if b.citations.len() > 5 {
                format!(" (+{} more)", b.citations.len() - 5)
            } else {
                String::new()
            };
            out.push_str(&format!(
                "  {:<26} {:<8} {:<8} {}{}\n",
                b.bucket.as_str(),
                b.count,
                format!("{:.1}%", b.pct_of_failures),
                cites.join(", "),
                more
            ));
        }
    }
    out
}

/// Input excerpt for optional `--llm-cluster` root-cause clustering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmFailureExcerpt {
    pub task: String,
    pub run: u32,
    pub bucket: String,
    pub failure_reason: String,
    pub stderr_excerpt: String,
    pub transcript_excerpt: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmClusterEvidence {
    pub task: String,
    pub run: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LlmFailureCluster {
    pub theme: String,
    pub summary: String,
    pub evidence: Vec<LlmClusterEvidence>,
}

/// Builds a concise prompt asking a judge model to cluster failed trials into root-cause themes
/// with explicit `(task, run)` citations.
pub fn build_llm_cluster_prompt(excerpts: &[LlmFailureExcerpt]) -> String {
    let serialized = serde_json::to_string_pretty(excerpts).unwrap_or_else(|_| "[]".into());
    format!(
        "You are an eval scientist analyzing failed coding-agent trials.\n\
         Group the failures below into 1 to 5 recurring root-cause themes beyond surface error messages.\n\
         Every theme MUST cite exact (task, run) pairs from the input.\n\
         Respond with ONLY valid JSON matching this schema:\n\
         {{\"clusters\":[{{\"theme\":\"short name\",\"summary\":\"1-2 sentence root cause\",\"evidence\":[{{\"task\":\"...\",\"run\":1}}]}}]}}\n\n\
         Failed trials:\n{serialized}\n"
    )
}

#[derive(Deserialize)]
struct LlmClustersEnvelope {
    clusters: Vec<LlmFailureCluster>,
}

/// Parses the judge model's JSON response (tolerating fenced ```json blocks) and verifies
/// that at least one cluster is returned and every cluster cites `(task, run)` evidence.
pub fn parse_llm_clusters(raw: &str) -> Result<Vec<LlmFailureCluster>, String> {
    let trimmed = strip_json_fence(raw.trim());
    let env: LlmClustersEnvelope =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid cluster JSON: {e}"))?;
    if env.clusters.is_empty() {
        return Err("cluster list must not be empty".into());
    }
    for c in &env.clusters {
        if c.theme.trim().is_empty() {
            return Err("cluster theme must not be empty".into());
        }
        if c.evidence.is_empty() {
            return Err(format!(
                "cluster `{}` must cite at least one (task, run) evidence item",
                c.theme
            ));
        }
    }
    Ok(env.clusters)
}

pub fn strip_json_fence(raw: &str) -> &str {
    let s = raw.trim();
    if let Some(after_open) = s.strip_prefix("```")
        && let Some(inner) = strip_fence_body(after_open)
    {
        return inner;
    }
    if let Some(open_idx) = s.find("```")
        && let Some(inner) = strip_fence_body(&s[open_idx + 3..])
    {
        return inner;
    }
    s
}

fn strip_fence_body(after_open: &str) -> Option<&str> {
    let after_header = match after_open.find('\n') {
        Some(nl) => &after_open[nl + 1..],
        None => after_open,
    };
    let close_idx = after_header.rfind("```")?;
    Some(after_header[..close_idx].trim())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn failed_trial(task: &str, run: u32) -> TrialDiagnostic {
        TrialDiagnostic {
            task: task.into(),
            run,
            passed: false,
            modified_files: vec!["src/lib.rs".into()],
            ..TrialDiagnostic::default()
        }
    }

    #[test]
    fn classifies_all_deterministic_failure_buckets() {
        let mut t_timeout = failed_trial("a", 1);
        t_timeout.timed_out = true;
        t_timeout.failure_reason = Some("trial timed out after 300s".into());
        assert_eq!(
            classify_failure(&t_timeout).unwrap().bucket,
            FailureBucket::Timeout
        );

        let mut t_policy = failed_trial("b", 1);
        t_policy.policy_denials = 2;
        t_policy.modified_files.clear();
        t_policy.failure_reason = Some("write_file denied by policy".into());
        assert_eq!(
            classify_failure(&t_policy).unwrap().bucket,
            FailureBucket::SandboxOrPolicyDenied
        );

        let mut t_edit = failed_trial("c", 1);
        t_edit.edit_failures = 3;
        t_edit.same_file_edit_failures = 3;
        t_edit.status = Some("max_turns".into());
        assert_eq!(
            classify_failure(&t_edit).unwrap().bucket,
            FailureBucket::EditFailedLoop
        );

        let mut t_mal = failed_trial("d", 1);
        t_mal.malformed_total = 2;
        assert_eq!(
            classify_failure(&t_mal).unwrap().bucket,
            FailureBucket::MalformedToolCall
        );

        let mut t_turns = failed_trial("e", 1);
        t_turns.status = Some("max_turns".into());
        t_turns.failure_reason = Some("exit Some(3): max_turns reached".into());
        assert_eq!(
            classify_failure(&t_turns).unwrap().bucket,
            FailureBucket::MaxTurnsExhausted
        );

        let mut t_no_edit = failed_trial("f", 1);
        t_no_edit.modified_files.clear();
        t_no_edit.failure_reason = Some("check exited Some(101): test failed".into());
        assert_eq!(
            classify_failure(&t_no_edit).unwrap().bucket,
            FailureBucket::WrongFileOrNoEdit
        );

        let mut t_compile = failed_trial("g", 1);
        t_compile.failure_reason =
            Some("check exited Some(101): error[E0308]: mismatched types".into());
        assert_eq!(
            classify_failure(&t_compile).unwrap().bucket,
            FailureBucket::CompileError
        );

        let mut t_assert = failed_trial("h", 1);
        t_assert.failure_reason = Some("check exited Some(101): test result: FAILED".into());
        assert_eq!(
            classify_failure(&t_assert).unwrap().bucket,
            FailureBucket::TestAssertionFailed
        );
    }

    #[test]
    fn detects_model_stochasticity_and_nondeterministic_checks() {
        let mut trials = Vec::new();
        // Task "flaky-model": 2/5 passed => p=0.4, var=0.24 => ModelStochasticity
        for run in 1..=5 {
            trials.push(TrialDiagnostic {
                task: "flaky-model".into(),
                run,
                passed: run <= 2,
                modified_files: vec!["a.rs".into()],
                failure_reason: (run > 2)
                    .then(|| "check exited Some(101): test result: FAILED".into()),
                ..TrialDiagnostic::default()
            });
        }
        // Task "stable-pass": 5/5 passed => not flaky
        for run in 1..=5 {
            trials.push(TrialDiagnostic {
                task: "stable-pass".into(),
                run,
                passed: true,
                ..TrialDiagnostic::default()
            });
        }
        // Task "flaky-check": check_flaky=true even with 2 runs => NondeterministicCheck
        trials.push(TrialDiagnostic {
            task: "flaky-check".into(),
            run: 1,
            passed: false,
            check_flaky: true,
            modified_files: vec!["b.py".into()],
            failure_reason: Some("check exited Some(1): AssertionError".into()),
            ..TrialDiagnostic::default()
        });

        let report = analyze_trials(&trials);
        assert_eq!(report.total_trials, 11);
        assert_eq!(report.passed_trials, 7);
        assert_eq!(report.failed_trials, 4);
        assert_eq!(report.flaky_tasks.len(), 2);
        assert!(
            report
                .flaky_tasks
                .iter()
                .any(|f| { f.task == "flaky-model" && f.cause == FlakyCause::ModelStochasticity })
        );
        assert!(
            report.flaky_tasks.iter().any(|f| {
                f.task == "flaky-check" && f.cause == FlakyCause::NondeterministicCheck
            })
        );
        assert_eq!(report.buckets[0].bucket, FailureBucket::TestAssertionFailed);
        assert_eq!(report.buckets[0].count, 4);

        let rendered = format_analyze_report(&report);
        assert!(rendered.contains("flaky-model"), "{rendered}");
        assert!(rendered.contains("nondeterministic_check"), "{rendered}");
        assert!(rendered.contains("test_assertion_failed"), "{rendered}");
    }

    #[test]
    fn parses_fenced_llm_clusters_and_requires_evidence() {
        let ok_raw = "```json\n{\"clusters\":[{\"theme\":\"Off-by-one slicing\",\"summary\":\"Agent dropped the inclusive end index.\",\"evidence\":[{\"task\":\"pager\",\"run\":2}]}]}\n```";
        let clusters = parse_llm_clusters(ok_raw).unwrap();
        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].theme, "Off-by-one slicing");
        assert_eq!(clusters[0].evidence[0].task, "pager");

        let no_ev = r#"{"clusters":[{"theme":"Vague","summary":"No proof","evidence":[]}]}"#;
        assert!(parse_llm_clusters(no_ev).is_err());

        // Uppercase fence tag and surrounding prose should parse cleanly.
        let upper_raw = "Here is the analysis:\n```JSON\n{\"clusters\":[{\"theme\":\"Bounds\",\"summary\":\"Off by one.\",\"evidence\":[{\"task\":\"t1\",\"run\":1}]}]}\n```\nDone.";
        let parsed = parse_llm_clusters(upper_raw).unwrap();
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].theme, "Bounds");

        // Empty clusters list must be rejected.
        assert!(parse_llm_clusters(r#"{"clusters":[]}"#).is_err());
    }

    #[test]
    fn flags_one_of_five_and_four_of_five_at_variance_boundary() {
        let mut trials = Vec::new();
        for run in 1..=5 {
            trials.push(TrialDiagnostic {
                task: "one-of-five".into(),
                run,
                passed: run == 1,
                ..TrialDiagnostic::default()
            });
            trials.push(TrialDiagnostic {
                task: "four-of-five".into(),
                run,
                passed: run <= 4,
                ..TrialDiagnostic::default()
            });
        }
        let report = analyze_trials(&trials);
        let names: Vec<&str> = report.flaky_tasks.iter().map(|f| f.task.as_str()).collect();
        assert!(names.contains(&"one-of-five"), "{names:?}");
        assert!(names.contains(&"four-of-five"), "{names:?}");
    }
}

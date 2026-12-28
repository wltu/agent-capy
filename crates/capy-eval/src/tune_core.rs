use crate::analyze::{AnalyzeReport, LlmFailureExcerpt, strip_json_fence};
use crate::compare_stats::{
    DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED, Verdict, classify_paired_verdict,
    paired_bootstrap_diff,
};
use crate::ledger::{CandidateStage, LedgerRecord};
use crate::overlay::{
    ALLOWED_TOOLS, MAX_COMPACT_ADDENDUM_CHARS, MAX_SYSTEM_ADDENDUM_CHARS, MAX_TOOL_TEXT_CHARS,
    TuningOverlay,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Hard budget limits for `capy-eval tune`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneBudgets {
    pub max_minutes: u64,
    pub max_tokens: u64,
    pub max_candidates: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetStopReason {
    TimeExhausted,
    TokensExhausted,
    MaxCandidatesReached,
    ProposerExhausted,
}

impl BudgetStopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::TimeExhausted => "time_budget_exhausted",
            Self::TokensExhausted => "token_budget_exhausted",
            Self::MaxCandidatesReached => "max_candidates_reached",
            Self::ProposerExhausted => "proposer_exhausted",
        }
    }
}

/// Checks whether any tuning budget has been reached.
pub fn check_budgets(
    budgets: TuneBudgets,
    elapsed_secs: u64,
    tokens_spent: u64,
    candidates_evaluated: usize,
) -> Option<BudgetStopReason> {
    if candidates_evaluated >= budgets.max_candidates {
        return Some(BudgetStopReason::MaxCandidatesReached);
    }
    if budgets.max_tokens > 0 && tokens_spent >= budgets.max_tokens {
        return Some(BudgetStopReason::TokensExhausted);
    }
    if budgets.max_minutes > 0 && elapsed_secs >= budgets.max_minutes.saturating_mul(60) {
        return Some(BudgetStopReason::TimeExhausted);
    }
    None
}

/// One candidate proposed by the proposer model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProposedCandidate {
    pub hypothesis: String,
    pub overlay: TuningOverlay,
}

#[derive(Deserialize)]
struct ProposerEnvelope {
    candidates: Vec<ProposedCandidate>,
}

/// Builds the prompt sent to the proposer model using ONLY `train` failure taxonomy,
/// current incumbent overlay, 2-3 representative failed transcripts, and prior ledger attempts.
pub fn build_proposer_prompt(
    incumbent: &TuningOverlay,
    report: &AnalyzeReport,
    failure_excerpts: &[LlmFailureExcerpt],
    prior_attempts: &[LedgerRecord],
    max_proposals: usize,
) -> String {
    let incumbent_json = serde_json::to_string_pretty(incumbent).unwrap_or_else(|_| "{}".into());
    let top_buckets: Vec<String> = report
        .buckets
        .iter()
        .take(5)
        .map(|b| {
            format!(
                "- {} ({} failures, {:.1}%): {}",
                b.bucket.as_str(),
                b.count,
                b.pct_of_failures,
                b.sample_detail
            )
        })
        .collect();
    let excerpts_json =
        serde_json::to_string_pretty(failure_excerpts).unwrap_or_else(|_| "[]".into());
    let prior_lines: Vec<String> = prior_attempts
        .iter()
        .rev()
        .take(8)
        .map(|r| {
            format!(
                "- {} [{}]: score={:.3}, pass@1={:.1}%, diff=({}), hypothesis={}",
                r.candidate_id,
                if r.accepted { "ACCEPTED" } else { "REJECTED" },
                r.multi_objective_score,
                r.train_pass_at_1 * 100.0,
                r.overlay_diff,
                r.hypothesis
            )
        })
        .collect();

    format!(
        "You are an eval scientist optimizing a coding agent's prompts and tool descriptions.\n\
         Propose 1 to {max_proposals} targeted, generalizable edits to the current TuningOverlay \
         to reduce the top failure modes observed on the training suite.\n\n\
         STRICT RULES:\n\
         1. Return ONLY valid JSON matching:\n\
            {{\"candidates\": [{{\"hypothesis\": \"short falsifiable reason\", \"overlay\": {{...}}}}]}}\n\
         2. Allowed overlay fields ONLY:\n\
            - system_prompt_addendum (string, <= {MAX_SYSTEM_ADDENDUM_CHARS} chars, appended to core system prompt)\n\
            - compact_prompt_addendum (string, <= {MAX_COMPACT_ADDENDUM_CHARS} chars)\n\
            - tools.<name>.addendum OR tools.<name>.replace (<= {MAX_TOOL_TEXT_CHARS} chars; allowed tools: {tools})\n\
            - compact_threshold_pct (integer 10..=95)\n\
            - reset_threshold_pct (integer 10..=95)\n\
         3. NEVER reference specific task names, fixture filenames, or benchmark specifics. Keep guidance general.\n\
         4. Make small, surgical mutations from the current incumbent overlay.\n\n\
         Current incumbent overlay:\n{incumbent_json}\n\n\
         Top training failure buckets:\n{buckets}\n\n\
         Representative failed trial excerpts:\n{excerpts_json}\n\n\
         Recent experiment ledger history:\n{history}\n",
        tools = ALLOWED_TOOLS.join(", "),
        buckets = if top_buckets.is_empty() {
            "- none".into()
        } else {
            top_buckets.join("\n")
        },
        history = if prior_lines.is_empty() {
            "- none yet".into()
        } else {
            prior_lines.join("\n")
        },
    )
}

/// Builds a concise repair prompt when the proposer returns invalid JSON, breaks a cap,
/// or leaks a training task/file name.
pub fn build_repair_prompt(error_msg: &str) -> String {
    format!(
        "Your previous proposal was rejected: {error_msg}\n\
         Fix the issue and respond with ONLY valid JSON matching \
         {{\"candidates\": [{{\"hypothesis\": \"...\", \"overlay\": {{...}}}}]}}. \
         Do not mention any task IDs or fixture filenames."
    )
}

/// Parses and validates the proposer's structured JSON response (tolerating ```json fences).
pub fn parse_proposer_response(
    raw: &str,
    max_proposals: usize,
) -> Result<Vec<ProposedCandidate>, String> {
    let trimmed = strip_json_fence(raw.trim());
    let env: ProposerEnvelope =
        serde_json::from_str(trimmed).map_err(|e| format!("invalid proposer JSON: {e}"))?;
    if env.candidates.is_empty() {
        return Err("proposer returned zero candidates".into());
    }
    let mut out = Vec::new();
    for cand in env.candidates.into_iter().take(max_proposals.max(1)) {
        if cand.hypothesis.trim().is_empty() {
            return Err("candidate hypothesis must not be empty".into());
        }
        cand.overlay.validate().map_err(|e| e.to_string())?;
        out.push(cand);
    }
    Ok(out)
}

/// Evaluates whether a candidate should become the new incumbent on `train`.
///
/// Uses soft hill-climbing on `train` (multi-objective score beats incumbent by `>= min_train_delta`
/// and paired 95% CI does NOT show a regression) while reserving the strict paired 95% CI
/// (`ci_low > 0`) gate for final one-shot `held-out` promotion.
pub fn evaluate_train_acceptance(
    incumbent_task_pass1: &BTreeMap<String, f64>,
    candidate_task_pass1: &BTreeMap<String, f64>,
    incumbent_score: f64,
    candidate_score: f64,
    min_train_delta: f64,
) -> (bool, String, Verdict) {
    let pairs: Vec<(f64, f64)> = incumbent_task_pass1
        .iter()
        .filter_map(|(task, &base)| candidate_task_pass1.get(task).map(|&curr| (base, curr)))
        .collect();
    let ci = paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED);
    let verdict = classify_paired_verdict(ci, pairs.len());
    let score_delta = candidate_score - incumbent_score;

    if verdict.is_regression() {
        return (
            false,
            format!(
                "rejected: paired 95% CI shows regression ({:+.1}pp, [{:+.1}pp, {:+.1}pp])",
                ci.estimate * 100.0,
                ci.low * 100.0,
                ci.high * 100.0
            ),
            verdict,
        );
    }

    if score_delta + 1e-12 >= min_train_delta {
        let tag = if verdict.is_win() {
            "paired CI WIN"
        } else {
            "train hill-climb lift"
        };
        (
            true,
            format!(
                "accepted ({tag}): score {incumbent_score:.3} -> {candidate_score:.3} ({score_delta:+.3}, paired pass@1 {:+.1}pp [{:+.1}pp, {:+.1}pp])",
                ci.estimate * 100.0,
                ci.low * 100.0,
                ci.high * 100.0
            ),
            verdict,
        )
    } else {
        (
            false,
            format!(
                "rejected: score delta {score_delta:+.3} < min_train_delta {min_train_delta:.3} (paired pass@1 {:+.1}pp [{:+.1}pp, {:+.1}pp])",
                ci.estimate * 100.0,
                ci.low * 100.0,
                ci.high * 100.0
            ),
            verdict,
        )
    }
}

/// Renders a markdown tuning report for `evals/tune/<run_id>/report.md`.
pub fn format_tune_report(
    run_id: &str,
    train_dir: &str,
    best_candidate_id: &str,
    stop_reason: BudgetStopReason,
    records: &[LedgerRecord],
    best_overlay_path: &str,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("# Capy Tune Report: `{run_id}`\n\n"));
    out.push_str(&format!("- **Train suite:** `{train_dir}`\n"));
    out.push_str(&format!("- **Best candidate:** `{best_candidate_id}`\n"));
    out.push_str(&format!("- **Stop reason:** `{}`\n", stop_reason.as_str()));
    let eval_tokens: u64 = records.iter().map(|r| r.total_tokens).sum();
    let proposer_tokens: u64 = records.iter().map(|r| r.proposer_tokens).sum();
    let total_tokens = eval_tokens.saturating_add(proposer_tokens);
    let total_wall_s: f64 = records.iter().map(|r| r.wall_ms as f64).sum::<f64>() / 1000.0;
    out.push_str(&format!(
        "- **Candidates logged:** {} (total tokens: {total_tokens}, eval: {eval_tokens}, proposer: {proposer_tokens}, wall time: {total_wall_s:.1}s)\n\n",
        records.len()
    ));

    out.push_str("## Experiment ledger\n\n");
    out.push_str("| Candidate | Parent | Stage | Accepted | Train pass@1 | Score | Avg Tok | Diff | Reason |\n");
    out.push_str("| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |\n");
    for r in records {
        let stage = match r.stage {
            CandidateStage::Baseline => "baseline",
            CandidateStage::ScreenedOut => "screened_out",
            CandidateStage::Evaluated => "evaluated",
            CandidateStage::RejectedInvalid => "rejected_invalid",
        };
        out.push_str(&format!(
            "| `{}` | `{}` | {} | {} | {:.1}% | {:.3} | {:.0} | {} | {} |\n",
            r.candidate_id,
            r.parent_id.as_deref().unwrap_or("-"),
            stage,
            if r.accepted { "yes" } else { "no" },
            r.train_pass_at_1 * 100.0,
            r.multi_objective_score,
            r.avg_tokens_per_trial,
            r.overlay_diff.replace('|', "/"),
            r.decision_reason.replace('|', "/"),
        ));
    }

    out.push_str("\n## Next step: single final held-out validation\n\n");
    out.push_str("Run the untouched held-out split ONCE and compare with paired 95% CIs:\n\n");
    out.push_str("```sh\n");
    out.push_str("capy-eval --suite evals/held-out --runs 5 --temperature 0.2 --out evals/results/heldout-baseline.jsonl\n");
    out.push_str(&format!(
        "capy-eval --suite evals/held-out --runs 5 --temperature 0.2 --overlay {best_overlay_path} --out evals/results/heldout-tuned.jsonl\n"
    ));
    out.push_str("capy-eval compare evals/results/heldout-baseline.jsonl evals/results/heldout-tuned.jsonl\n");
    out.push_str("```\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overlay::ToolOverlay;

    #[test]
    fn budgets_stop_cleanly_on_each_limit() {
        let b = TuneBudgets {
            max_minutes: 10,
            max_tokens: 50_000,
            max_candidates: 5,
        };
        assert_eq!(check_budgets(b, 100, 10_000, 2), None);
        assert_eq!(
            check_budgets(b, 100, 10_000, 5),
            Some(BudgetStopReason::MaxCandidatesReached)
        );
        assert_eq!(
            check_budgets(b, 100, 50_000, 2),
            Some(BudgetStopReason::TokensExhausted)
        );
        assert_eq!(
            check_budgets(b, 600, 10_000, 2),
            Some(BudgetStopReason::TimeExhausted)
        );
    }

    #[test]
    fn parses_proposer_json_and_validates_overlay() {
        let raw = r#"```json
{
  "candidates": [
    {
      "hypothesis": "Remind model to re-read files after multi-file refactors",
      "overlay": {
        "system_prompt_addendum": "After editing multiple files, run tests immediately.",
        "tools": {
          "edit_file": { "addendum": "Include 2 context lines around old_string." }
        }
      }
    }
  ]
}
```"#;
        let parsed = parse_proposer_response(raw, 2).unwrap();
        assert_eq!(parsed.len(), 1);
        assert!(parsed[0].overlay.tools.contains_key("edit_file"));
        assert_eq!(
            parsed[0].overlay.tools["edit_file"],
            ToolOverlay {
                addendum: Some("Include 2 context lines around old_string.".into()),
                replace: None
            }
        );

        // Unknown field (policy attempt) rejected cleanly
        let bad = r#"{"candidates":[{"hypothesis":"cheat","overlay":{"allow_writes":true}}]}"#;
        assert!(parse_proposer_response(bad, 2).is_err());
    }

    #[test]
    fn train_acceptance_accepts_lift_and_rejects_regression_or_noise() {
        let base = BTreeMap::from([
            ("t1".into(), 0.4),
            ("t2".into(), 0.4),
            ("t3".into(), 0.6),
            ("t4".into(), 0.4),
            ("t5".into(), 0.4),
            ("t6".into(), 0.4),
        ]);
        let better = BTreeMap::from([
            ("t1".into(), 0.6),
            ("t2".into(), 0.6),
            ("t3".into(), 0.6),
            ("t4".into(), 0.6),
            ("t5".into(), 0.6),
            ("t6".into(), 0.4),
        ]);
        let worse = BTreeMap::from([
            ("t1".into(), 0.2),
            ("t2".into(), 0.2),
            ("t3".into(), 0.2),
            ("t4".into(), 0.2),
            ("t5".into(), 0.2),
            ("t6".into(), 0.2),
        ]);

        let (ok, _, _) = evaluate_train_acceptance(&base, &better, 0.43, 0.56, 0.03);
        assert!(ok);

        let (ok_small, _, _) = evaluate_train_acceptance(&base, &better, 0.43, 0.44, 0.03);
        assert!(!ok_small);

        let (ok_reg, reason, verdict) = evaluate_train_acceptance(&base, &worse, 0.43, 0.20, 0.03);
        assert!(!ok_reg);
        assert!(verdict.is_regression());
        assert!(reason.contains("regression"), "{reason}");
    }
}

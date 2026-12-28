use super::{EvalHeader, EvalRecord, EvalSummary, TaskSummary};
use anyhow::{Context, Result, bail};
use capy_eval::compare_stats::{
    CompareMetric, ConfidenceInterval, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED,
    Verdict, classify_paired_verdict, cluster_bootstrap_mean, paired_bootstrap_diff, wilson_ci,
};
use capy_eval::stats::{all_at_k, pass_at_k};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct LoadedEvalRun {
    pub path: PathBuf,
    pub header: EvalHeader,
    pub summary: EvalSummary,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TaskDeltaStatus {
    Common {
        baseline: Box<TaskSummary>,
        current: Box<TaskSummary>,
        baseline_wilson: ConfidenceInterval,
        current_wilson: ConfidenceInterval,
        pass_rate_delta: f64,
        malformed_rate_delta: f64,
        regressed: bool,
    },
    New(TaskSummary),
    Removed(TaskSummary),
}

#[derive(Debug, Clone, PartialEq)]
pub struct TaskComparison {
    pub task: String,
    pub status: TaskDeltaStatus,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EvalComparison {
    pub baseline_label: String,
    pub current_label: String,
    pub baseline_model: String,
    pub current_model: String,
    pub baseline_runs: u32,
    pub current_runs: u32,
    pub tasks: Vec<TaskComparison>,
    pub baseline_pass_rate: f64,
    pub current_pass_rate: f64,
    pub baseline_malformed_rate: f64,
    pub current_malformed_rate: f64,
    pub baseline_strategy: Option<String>,
    pub current_strategy: Option<String>,
    pub baseline_codeintel_mode: Option<String>,
    pub current_codeintel_mode: Option<String>,
    pub baseline_resets: u64,
    pub current_resets: u64,
    pub baseline_reorient_pct: f64,
    pub current_reorient_pct: f64,
    pub baseline_early_wrap_ups: u64,
    pub current_early_wrap_ups: u64,
    pub baseline_features_passed: u64,
    pub current_features_passed: u64,
    pub baseline_features_total: u64,
    pub current_features_total: u64,
    pub baseline_features_per_hour: Option<f64>,
    pub current_features_per_hour: Option<f64>,
    pub baseline_features_per_million_tokens: Option<f64>,
    pub current_features_per_million_tokens: Option<f64>,
    pub shared_tasks: usize,
    pub metric_name: String,
    pub baseline_metric_ci: ConfidenceInterval,
    pub current_metric_ci: ConfidenceInterval,
    pub paired_verdict: Verdict,
    pub paired_pass_at_k: Option<(u32, ConfidenceInterval)>,
    pub paired_all_at_k: Option<(u32, ConfidenceInterval)>,
    pub paired_tokens_delta: Option<ConfidenceInterval>,
    pub paired_wall_ms_delta: Option<ConfidenceInterval>,
    pub regressions: Vec<String>,
}

pub fn load_eval_run(path: &Path) -> Result<LoadedEvalRun> {
    load_eval_run_with_trials(path).map(|(run, _)| run)
}

pub fn load_eval_run_with_trials(path: &Path) -> Result<(LoadedEvalRun, Vec<super::EvalTrial>)> {
    let file = fs::File::open(path)
        .with_context(|| format!("failed to open eval file {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut header: Option<EvalHeader> = None;
    let mut trials = Vec::new();
    let mut summary: Option<EvalSummary> = None;

    for (idx, line_res) in reader.lines().enumerate() {
        let line =
            line_res.with_context(|| format!("failed reading {}:{}", path.display(), idx + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rec: EvalRecord = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "invalid eval JSONL record at {}:{}",
                path.display(),
                idx + 1
            )
        })?;
        match rec {
            EvalRecord::Header(h) => header = Some(h),
            EvalRecord::Trial(t) => trials.push(t),
            EvalRecord::Summary(s) => summary = Some(s),
        }
    }

    let header = header.ok_or_else(|| {
        anyhow::anyhow!("eval file {} is missing a header record", path.display())
    })?;
    let mut summary = match summary {
        Some(s) => s,
        None => {
            if trials.is_empty() {
                bail!(
                    "eval file {} has neither trials nor summary",
                    path.display()
                );
            }
            let ks = if header.k_values.is_empty() {
                capy_eval::stats::default_k_values(header.runs_per_task)
            } else {
                header.k_values.clone()
            };
            super::summarize_trials_with_k(&trials, header.response_format, &ks)
        }
    };
    backfill_pass_metrics(&header, &mut summary);

    Ok((
        LoadedEvalRun {
            path: path.to_path_buf(),
            header,
            summary,
        },
        trials,
    ))
}

fn backfill_pass_metrics(header: &EvalHeader, summary: &mut EvalSummary) {
    let ks = if !header.k_values.is_empty() {
        header.k_values.clone()
    } else {
        let max_n = summary
            .tasks
            .iter()
            .map(|t| t.total)
            .max()
            .unwrap_or(header.runs_per_task);
        capy_eval::stats::default_k_values(max_n)
    };
    if ks.is_empty() {
        return;
    }
    let mut task_nc = Vec::with_capacity(summary.tasks.len());
    for task in &mut summary.tasks {
        task_nc.push((task.total, task.passed));
        if task.pass_at_k.is_empty() || task.all_at_k.is_empty() {
            let m = capy_eval::stats::compute_task_pass_metrics(task.total, task.passed, &ks);
            if task.pass_at_k.is_empty() {
                task.pass_at_k = m.pass_at_k;
            }
            if task.all_at_k.is_empty() {
                task.all_at_k = m.all_at_k;
            }
        }
    }
    if summary.pass_at_k.is_empty() || summary.all_at_k.is_empty() {
        let m = capy_eval::stats::macro_average_pass_metrics(&task_nc, &ks);
        if summary.pass_at_k.is_empty() {
            summary.pass_at_k = m.pass_at_k;
        }
        if summary.all_at_k.is_empty() {
            summary.all_at_k = m.all_at_k;
        }
    }
}

/// Finds the newest prior `.jsonl` eval file in `results_dir`, strictly excluding `exclude`.
pub fn find_previous_run(results_dir: &Path, exclude: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(results_dir).ok()?;
    let exclude_canon = fs::canonicalize(exclude).unwrap_or_else(|_| exclude.to_path_buf());

    let mut candidates: Vec<(String, PathBuf)> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "jsonl"))
        .filter(|p| {
            let canon = fs::canonicalize(p).unwrap_or_else(|_| p.clone());
            canon != exclude_canon
        })
        .filter_map(|p| {
            let name = p.file_name()?.to_string_lossy().to_string();
            Some((name, p))
        })
        .collect();

    // Filenames begin with UTC timestamp YYYYMMDD-HHMMSS, so descending lexical order is newest first.
    candidates.sort_by(|a, b| b.0.cmp(&a.0));
    candidates.into_iter().next().map(|(_, p)| p)
}

pub fn safe_pct(numerator: u64, denominator: u64) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        (numerator as f64) * 100.0 / (denominator as f64)
    }
}

pub fn compare_runs(baseline: &LoadedEvalRun, current: &LoadedEvalRun) -> EvalComparison {
    compare_runs_with_metric(baseline, current, CompareMetric::PassAt1)
}

fn task_score_for_metric(
    task: &TaskSummary,
    metric: CompareMetric,
    resolved_k: u32,
) -> Option<f64> {
    if task.total == 0 {
        return None;
    }
    match metric {
        CompareMetric::PassAt1 => Some(f64::from(task.passed) / f64::from(task.total)),
        CompareMetric::PassAtK(k_opt) => {
            let k = k_opt.unwrap_or(resolved_k);
            task.pass_at_k
                .get(&k)
                .copied()
                .or_else(|| pass_at_k(task.total, task.passed, k).ok())
        }
        CompareMetric::AllAtK(k_opt) => {
            let k = k_opt.unwrap_or(resolved_k);
            task.all_at_k
                .get(&k)
                .copied()
                .or_else(|| all_at_k(task.total, task.passed, k).ok())
        }
    }
}

pub fn compare_runs_with_metric(
    baseline: &LoadedEvalRun,
    current: &LoadedEvalRun,
    metric: CompareMetric,
) -> EvalComparison {
    let base_map: BTreeMap<&str, &TaskSummary> = baseline
        .summary
        .tasks
        .iter()
        .map(|t| (t.task.as_str(), t))
        .collect();
    let curr_map: BTreeMap<&str, &TaskSummary> = current
        .summary
        .tasks
        .iter()
        .map(|t| (t.task.as_str(), t))
        .collect();

    let all_names: BTreeSet<&str> = base_map
        .keys()
        .copied()
        .chain(curr_map.keys().copied())
        .collect();

    let mut tasks = Vec::with_capacity(all_names.len());
    let mut regressions = Vec::new();
    let mut common_pairs: Vec<(&TaskSummary, &TaskSummary)> = Vec::new();

    for name in all_names {
        match (base_map.get(name), curr_map.get(name)) {
            (Some(b), Some(c)) => {
                common_pairs.push((*b, *c));
                let pass_delta = c.pass_rate - b.pass_rate;
                let b_mal = safe_pct(b.malformed.total(), b.total_tool_calls);
                let c_mal = safe_pct(c.malformed.total(), c.total_tool_calls);
                let mal_delta = c_mal - b_mal;
                let regressed = pass_delta < -1e-9;
                if regressed {
                    regressions.push(format!(
                        "{name}: pass rate dropped {:.1}% -> {:.1}% ({:+.1}%)",
                        b.pass_rate, c.pass_rate, pass_delta
                    ));
                }
                tasks.push(TaskComparison {
                    task: name.to_string(),
                    status: TaskDeltaStatus::Common {
                        baseline: Box::new((*b).clone()),
                        current: Box::new((*c).clone()),
                        baseline_wilson: wilson_ci(b.passed, b.total),
                        current_wilson: wilson_ci(c.passed, c.total),
                        pass_rate_delta: pass_delta,
                        malformed_rate_delta: mal_delta,
                        regressed,
                    },
                });
            }
            (None, Some(c)) => {
                tasks.push(TaskComparison {
                    task: name.to_string(),
                    status: TaskDeltaStatus::New((*c).clone()),
                });
            }
            (Some(b), None) => {
                tasks.push(TaskComparison {
                    task: name.to_string(),
                    status: TaskDeltaStatus::Removed((*b).clone()),
                });
            }
            (None, None) => unreachable!(),
        }
    }

    let common_max_k = common_pairs
        .iter()
        .map(|(b, c)| b.total.min(c.total))
        .min()
        .unwrap_or(1)
        .max(1);
    let resolved_k = match metric {
        CompareMetric::PassAt1 => 1,
        CompareMetric::PassAtK(Some(k)) | CompareMetric::AllAtK(Some(k)) => k,
        CompareMetric::PassAtK(None) | CompareMetric::AllAtK(None) => common_max_k,
    };

    let primary_pairs: Vec<(f64, f64)> = common_pairs
        .iter()
        .filter_map(|(b, c)| {
            let bs = task_score_for_metric(b, metric, resolved_k)?;
            let cs = task_score_for_metric(c, metric, resolved_k)?;
            Some((bs, cs))
        })
        .collect();
    let base_vals: Vec<f64> = primary_pairs.iter().map(|(b, _)| *b).collect();
    let curr_vals: Vec<f64> = primary_pairs.iter().map(|(_, c)| *c).collect();
    let baseline_metric_ci = cluster_bootstrap_mean(
        &base_vals,
        DEFAULT_BOOTSTRAP_ITERATIONS,
        DEFAULT_BOOTSTRAP_SEED,
    );
    let current_metric_ci = cluster_bootstrap_mean(
        &curr_vals,
        DEFAULT_BOOTSTRAP_ITERATIONS,
        DEFAULT_BOOTSTRAP_SEED,
    );
    let paired_ci = paired_bootstrap_diff(
        &primary_pairs,
        DEFAULT_BOOTSTRAP_ITERATIONS,
        DEFAULT_BOOTSTRAP_SEED,
    );
    let paired_verdict = if !common_pairs.is_empty() && primary_pairs.is_empty() {
        Verdict::Inconclusive {
            delta: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            min_detectable_hint: format!(
                "0/{} shared task(s) have >= {resolved_k} trials in both runs for {}",
                common_pairs.len(),
                metric.display_name(Some(resolved_k))
            ),
        }
    } else {
        classify_paired_verdict(paired_ci, primary_pairs.len())
    };

    let paired_pass_at_k = (common_max_k > 1).then(|| {
        let pairs: Vec<(f64, f64)> = common_pairs
            .iter()
            .filter_map(|(b, c)| {
                Some((
                    pass_at_k(b.total, b.passed, common_max_k).ok()?,
                    pass_at_k(c.total, c.passed, common_max_k).ok()?,
                ))
            })
            .collect();
        (
            common_max_k,
            paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED),
        )
    });
    let paired_all_at_k = (common_max_k > 1).then(|| {
        let pairs: Vec<(f64, f64)> = common_pairs
            .iter()
            .filter_map(|(b, c)| {
                Some((
                    all_at_k(b.total, b.passed, common_max_k).ok()?,
                    all_at_k(c.total, c.passed, common_max_k).ok()?,
                ))
            })
            .collect();
        (
            common_max_k,
            paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED),
        )
    });
    let paired_tokens_delta = (!common_pairs.is_empty()).then(|| {
        let pairs: Vec<(f64, f64)> = common_pairs
            .iter()
            .map(|(b, c)| (b.avg_tokens, c.avg_tokens))
            .collect();
        paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED)
    });
    let paired_wall_ms_delta = (!common_pairs.is_empty()).then(|| {
        let pairs: Vec<(f64, f64)> = common_pairs
            .iter()
            .map(|(b, c)| (b.avg_wall_ms, c.avg_wall_ms))
            .collect();
        paired_bootstrap_diff(&pairs, DEFAULT_BOOTSTRAP_ITERATIONS, DEFAULT_BOOTSTRAP_SEED)
    });

    let overall_pass_delta = current.summary.overall_pass_rate - baseline.summary.overall_pass_rate;
    if overall_pass_delta < -1e-9 {
        regressions.push(format!(
            "overall pass rate dropped {:.1}% -> {:.1}% ({:+.1}%)",
            baseline.summary.overall_pass_rate,
            current.summary.overall_pass_rate,
            overall_pass_delta
        ));
    }

    let base_mal = baseline.summary.malformed_rate;
    let curr_mal = current.summary.malformed_rate;
    let mal_delta = curr_mal - base_mal;
    if (base_mal == 0.0 && curr_mal > 0.0) || mal_delta > 1.0 {
        regressions.push(format!(
            "malformed tool-call rate rose {:.1}% -> {:.1}% ({:+.1}%)",
            base_mal, curr_mal, mal_delta
        ));
    }

    let baseline_label = baseline
        .path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| baseline.path.display().to_string());
    let current_label = current
        .path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| current.path.display().to_string());

    EvalComparison {
        baseline_label,
        current_label,
        baseline_model: format!("{}/{}", baseline.header.provider, baseline.header.model),
        current_model: format!("{}/{}", current.header.provider, current.header.model),
        baseline_runs: baseline.header.runs_per_task,
        current_runs: current.header.runs_per_task,
        tasks,
        baseline_pass_rate: baseline.summary.overall_pass_rate,
        current_pass_rate: current.summary.overall_pass_rate,
        baseline_malformed_rate: base_mal,
        current_malformed_rate: curr_mal,
        baseline_strategy: baseline.header.context_strategy.clone(),
        current_strategy: current.header.context_strategy.clone(),
        baseline_codeintel_mode: baseline.header.codeintel_mode.clone(),
        current_codeintel_mode: current.header.codeintel_mode.clone(),
        baseline_resets: baseline.summary.total_resets,
        current_resets: current.summary.total_resets,
        baseline_reorient_pct: baseline.summary.avg_reorientation_pct,
        current_reorient_pct: current.summary.avg_reorientation_pct,
        baseline_early_wrap_ups: baseline.summary.total_early_wrap_ups,
        current_early_wrap_ups: current.summary.total_early_wrap_ups,
        baseline_features_passed: baseline.summary.total_features_passed,
        current_features_passed: current.summary.total_features_passed,
        baseline_features_total: baseline.summary.total_features_total,
        current_features_total: current.summary.total_features_total,
        baseline_features_per_hour: baseline.summary.avg_features_per_hour,
        current_features_per_hour: current.summary.avg_features_per_hour,
        baseline_features_per_million_tokens: baseline.summary.avg_features_per_million_tokens,
        current_features_per_million_tokens: current.summary.avg_features_per_million_tokens,
        shared_tasks: primary_pairs.len(),
        metric_name: metric.display_name(Some(resolved_k)),
        baseline_metric_ci,
        current_metric_ci,
        paired_verdict,
        paired_pass_at_k,
        paired_all_at_k,
        paired_tokens_delta,
        paired_wall_ms_delta,
        regressions,
    }
}

pub fn format_comparison(cmp: &EvalComparison) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Comparison: {} -> {}\n",
        cmp.baseline_label, cmp.current_label
    ));
    if cmp.baseline_model != cmp.current_model || cmp.baseline_runs != cmp.current_runs {
        out.push_str(&format!(
            "Note: baseline={} (runs={}) vs current={} (runs={})\n",
            cmp.baseline_model, cmp.baseline_runs, cmp.current_model, cmp.current_runs
        ));
    }
    if cmp.baseline_codeintel_mode.is_some() || cmp.current_codeintel_mode.is_some() {
        out.push_str(&format!(
            "CodeIntel: {} -> {}\n",
            cmp.baseline_codeintel_mode.as_deref().unwrap_or("default"),
            cmp.current_codeintel_mode.as_deref().unwrap_or("default"),
        ));
    }
    out.push('\n');
    out.push_str(&format!(
        "{:<22} {:<38} {:<16} {:<16} {:<14} {}\n",
        "Task", "Pass Rate (Wilson 95% CI)", "Avg Turns", "Avg Tokens", "Avg Time", "Status"
    ));
    out.push_str(&"-".repeat(118));
    out.push('\n');

    for row in &cmp.tasks {
        match &row.status {
            TaskDeltaStatus::Common {
                baseline,
                current,
                baseline_wilson,
                current_wilson,
                pass_rate_delta,
                regressed,
                ..
            } => {
                let pass_str = format!(
                    "{:.0}% [{:.0},{:.0}] -> {:.0}% [{:.0},{:.0}] ({:+.0}%)",
                    baseline.pass_rate,
                    baseline_wilson.low * 100.0,
                    baseline_wilson.high * 100.0,
                    current.pass_rate,
                    current_wilson.low * 100.0,
                    current_wilson.high * 100.0,
                    pass_rate_delta
                );
                let turns_str = format!("{:.1} -> {:.1}", baseline.avg_turns, current.avg_turns);
                let tokens_str = format!("{:.0} -> {:.0}", baseline.avg_tokens, current.avg_tokens);
                let time_str = format!(
                    "{:.1}s -> {:.1}s",
                    baseline.avg_wall_ms / 1000.0,
                    current.avg_wall_ms / 1000.0
                );
                let tag = if *regressed {
                    "REGRESSION"
                } else if *pass_rate_delta > 1e-9 {
                    "improved"
                } else {
                    "unchanged"
                };
                out.push_str(&format!(
                    "{:<22} {:<38} {:<16} {:<16} {:<14} {}\n",
                    row.task, pass_str, turns_str, tokens_str, time_str, tag
                ));
            }
            TaskDeltaStatus::New(curr) => {
                let pass_str = format!("new ({:.0}%)", curr.pass_rate);
                out.push_str(&format!(
                    "{:<22} {:<38} {:<16} {:<16} {:<14} new\n",
                    row.task,
                    pass_str,
                    format!("{:.1}", curr.avg_turns),
                    format!("{:.0}", curr.avg_tokens),
                    format!("{:.1}s", curr.avg_wall_ms / 1000.0),
                ));
            }
            TaskDeltaStatus::Removed(base) => {
                let pass_str = format!("removed (was {:.0}%)", base.pass_rate);
                out.push_str(&format!(
                    "{:<22} {:<38} {:<16} {:<16} {:<14} removed\n",
                    row.task, pass_str, "-", "-", "-"
                ));
            }
        }
    }

    out.push_str(&"-".repeat(118));
    out.push('\n');
    let overall_delta = cmp.current_pass_rate - cmp.baseline_pass_rate;
    let mal_delta = cmp.current_malformed_rate - cmp.baseline_malformed_rate;
    out.push_str(&format!(
        "Overall pass rate: {:.1}% -> {:.1}% ({:+.1}%)\n",
        cmp.baseline_pass_rate, cmp.current_pass_rate, overall_delta
    ));
    out.push_str(&format!(
        "Paired {:<11} {:.1}% [{:.1}%, {:.1}%] -> {:.1}% [{:.1}%, {:.1}%] ({} shared tasks)\n",
        format!("{}:", cmp.metric_name),
        cmp.baseline_metric_ci.estimate * 100.0,
        cmp.baseline_metric_ci.low * 100.0,
        cmp.baseline_metric_ci.high * 100.0,
        cmp.current_metric_ci.estimate * 100.0,
        cmp.current_metric_ci.low * 100.0,
        cmp.current_metric_ci.high * 100.0,
        cmp.shared_tasks,
    ));
    let (v_low, v_high) = cmp.paired_verdict.ci();
    out.push_str(&format!(
        "Paired delta:      {:+.1}pp  95% CI [{:+.1}pp, {:+.1}pp]  (cluster bootstrap B={DEFAULT_BOOTSTRAP_ITERATIONS}, seed={DEFAULT_BOOTSTRAP_SEED})\n",
        cmp.paired_verdict.delta() * 100.0,
        v_low * 100.0,
        v_high * 100.0,
    ));
    match &cmp.paired_verdict {
        Verdict::Win { .. } => {
            out.push_str("Verdict:           WIN (paired 95% CI strictly > 0)\n");
        }
        Verdict::Regression { .. } => {
            out.push_str("Verdict:           REGRESSION (paired 95% CI strictly < 0)\n");
        }
        Verdict::Inconclusive {
            min_detectable_hint,
            ..
        } => {
            out.push_str(&format!(
                "Verdict:           INCONCLUSIVE ({min_detectable_hint})\n"
            ));
        }
    }
    if let Some((k, ci)) = cmp.paired_pass_at_k {
        out.push_str(&format!(
            "Paired pass@{k}:     {:+.1}pp  95% CI [{:+.1}pp, {:+.1}pp]\n",
            ci.estimate * 100.0,
            ci.low * 100.0,
            ci.high * 100.0,
        ));
    }
    if let Some((k, ci)) = cmp.paired_all_at_k {
        out.push_str(&format!(
            "Paired all@{k}:      {:+.1}pp  95% CI [{:+.1}pp, {:+.1}pp]\n",
            ci.estimate * 100.0,
            ci.low * 100.0,
            ci.high * 100.0,
        ));
    }
    if let Some(ci) = cmp.paired_tokens_delta {
        out.push_str(&format!(
            "Paired tokens:     {:+.0}  95% CI [{:+.0}, {:+.0}]\n",
            ci.estimate, ci.low, ci.high,
        ));
    }
    if let Some(ci) = cmp.paired_wall_ms_delta {
        out.push_str(&format!(
            "Paired latency:    {:+.2}s  95% CI [{:+.2}s, {:+.2}s]\n",
            ci.estimate / 1000.0,
            ci.low / 1000.0,
            ci.high / 1000.0,
        ));
    }
    out.push_str(&format!(
        "Malformed rate:    {:.1}% -> {:.1}% ({:+.1}%)\n",
        cmp.baseline_malformed_rate, cmp.current_malformed_rate, mal_delta
    ));
    if cmp.baseline_strategy.is_some()
        || cmp.current_strategy.is_some()
        || cmp.baseline_resets > 0
        || cmp.current_resets > 0
        || cmp.baseline_early_wrap_ups > 0
        || cmp.current_early_wrap_ups > 0
    {
        let b_strat = cmp.baseline_strategy.as_deref().unwrap_or("default");
        let c_strat = cmp.current_strategy.as_deref().unwrap_or("default");
        out.push_str(&format!(
            "Context strategy:  {b_strat} -> {c_strat} (resets: {} -> {}, reorient: {:.1}% -> {:.1}%, early wrap-ups: {} -> {})\n",
            cmp.baseline_resets,
            cmp.current_resets,
            cmp.baseline_reorient_pct,
            cmp.current_reorient_pct,
            cmp.baseline_early_wrap_ups,
            cmp.current_early_wrap_ups
        ));
    }

    if cmp.baseline_features_total > 0 || cmp.current_features_total > 0 {
        let fmt_opt = |v: Option<f64>| v.map(|n| format!("{n:.2}")).unwrap_or_else(|| "n/a".into());
        out.push_str(&format!(
            "Long-run metrics:  {}/{} -> {}/{} features (features/hr: {} -> {}, features/1M tok: {} -> {})\n",
            cmp.baseline_features_passed,
            cmp.baseline_features_total,
            cmp.current_features_passed,
            cmp.current_features_total,
            fmt_opt(cmp.baseline_features_per_hour),
            fmt_opt(cmp.current_features_per_hour),
            fmt_opt(cmp.baseline_features_per_million_tokens),
            fmt_opt(cmp.current_features_per_million_tokens),
        ));
    }

    if cmp.regressions.is_empty() {
        out.push_str("Regressions:       none\n");
    } else {
        out.push_str("\nREGRESSIONS:\n");
        for reg in &cmp.regressions {
            out.push_str(&format!("  - {reg}\n"));
        }
    }
    out
}

/// Formats a ready-to-paste markdown row matching `plan/next-gen/3a. Go no-go data.md`:
/// `| Date | Model | Ollama engine | response_format | Tool calls | Malformed | Rate | Pass rate | Top category | Notes |`
pub fn format_go_no_go_row(header: &EvalHeader, summary: &EvalSummary) -> String {
    let date = header
        .timestamp
        .split('T')
        .next()
        .unwrap_or(&header.timestamp);
    let engine = if header.provider == "ollama" {
        "ollama"
    } else {
        "-"
    };
    let rf = if summary.response_format { "on" } else { "off" };
    let malformed_total = summary.malformed.total();
    let top_cat = summary.malformed.top_category().unwrap_or("none");
    let notes = format!(
        "provider={}, runs={}, temp={}",
        header.provider, header.runs_per_task, header.temperature
    );
    format!(
        "| {date} | {} | {engine} | {rf} | {} | {malformed_total} | {:.1}% | {:.1}% ({}/{}) | {top_cat} | {notes} |",
        header.model,
        summary.total_tool_calls,
        summary.malformed_rate,
        summary.overall_pass_rate,
        summary.overall_passed,
        summary.overall_total,
    )
}

#[cfg(test)]
mod tests {
    use super::super::MalformedCounts;
    use super::*;

    fn sample_header(model: &str, runs: u32) -> EvalHeader {
        EvalHeader {
            schema_version: 1,
            timestamp: "2026-12-22T10:00:00Z".into(),
            provider: "ollama".into(),
            model: model.into(),
            endpoint: "http://localhost:11434/v1".into(),
            temperature: 0.0,
            runs_per_task: runs,
            suite: "evals/suite".into(),
            response_format: false,
            context_strategy: None,
            context_window: None,
            use_evaluator: None,
            use_sprint_contracts: None,
            evaluator_model: None,
            attempts: None,
            codeintel_mode: None,
            k_values: Vec::new(),
            overlay: None,
        }
    }

    fn task_sum(
        task: &str,
        passed: u32,
        total: u32,
        avg_turns: f64,
        avg_tokens: f64,
        avg_wall_ms: f64,
        malformed: (u64, MalformedCounts),
    ) -> TaskSummary {
        TaskSummary {
            task: task.into(),
            passed,
            total,
            pass_rate: safe_pct(u64::from(passed), u64::from(total)),
            avg_turns,
            avg_tokens,
            avg_wall_ms,
            total_tool_calls: malformed.0,
            malformed: malformed.1,
            avg_resets: 0.0,
            avg_reorientation_pct: 0.0,
            total_early_wrap_ups: 0,
            total_features_passed: 0,
            total_features_total: 0,
            avg_features_per_hour: None,
            avg_features_per_million_tokens: None,
            pass_at_k: BTreeMap::new(),
            all_at_k: BTreeMap::new(),
        }
    }

    #[test]
    fn safe_pct_never_produces_nan_on_zero_denominator() {
        let rate = safe_pct(0, 0);
        assert!(rate.is_finite());
        assert_eq!(rate, 0.0);
    }

    #[test]
    fn snapshot_comparison_report_and_go_no_go_row() {
        let base_tasks = vec![
            task_sum(
                "add-feature",
                2,
                3,
                4.0,
                1200.0,
                3500.0,
                (10, MalformedCounts::default()),
            ),
            task_sum(
                "old-task",
                3,
                3,
                2.0,
                800.0,
                1500.0,
                (6, MalformedCounts::default()),
            ),
            task_sum(
                "tally-bug",
                3,
                3,
                3.0,
                950.0,
                2100.0,
                (9, MalformedCounts::default()),
            ),
        ];
        let curr_tasks = vec![
            task_sum(
                "add-feature",
                3,
                3,
                3.5,
                1100.0,
                3100.0,
                (9, MalformedCounts::default()),
            ),
            task_sum(
                "py-off-by-one",
                3,
                3,
                2.5,
                700.0,
                1200.0,
                (6, MalformedCounts::default()),
            ),
            task_sum(
                "tally-bug",
                2,
                3,
                4.5,
                1300.0,
                2900.0,
                (
                    10,
                    MalformedCounts {
                        bad_json: 1,
                        ..MalformedCounts::default()
                    },
                ),
            ),
        ];

        let baseline = LoadedEvalRun {
            path: PathBuf::from("evals/results/20261221-100000-ollama-qwen3.8.jsonl"),
            header: sample_header("qwen3.8-27b", 3),
            summary: EvalSummary {
                tasks: base_tasks,
                overall_passed: 8,
                overall_total: 9,
                overall_pass_rate: safe_pct(8, 9),
                total_tool_calls: 25,
                malformed: MalformedCounts::default(),
                malformed_rate: 0.0,
                response_format: false,
                total_wall_ms: 21_300,
                total_cost_usd: None,
                total_resets: 0,
                avg_reorientation_pct: 0.0,
                total_early_wrap_ups: 0,
                total_features_passed: 0,
                total_features_total: 0,
                avg_features_per_hour: None,
                avg_features_per_million_tokens: None,
                pass_at_k: BTreeMap::new(),
                all_at_k: BTreeMap::new(),
            },
        };
        let current = LoadedEvalRun {
            path: PathBuf::from("evals/results/20261222-100000-ollama-qwen3.8.jsonl"),
            header: sample_header("qwen3.8-27b", 3),
            summary: EvalSummary {
                tasks: curr_tasks,
                overall_passed: 8,
                overall_total: 9,
                overall_pass_rate: safe_pct(8, 9),
                total_tool_calls: 25,
                malformed: MalformedCounts {
                    bad_json: 1,
                    ..MalformedCounts::default()
                },
                malformed_rate: safe_pct(1, 25),
                response_format: false,
                total_wall_ms: 21_600,
                total_cost_usd: None,
                total_resets: 0,
                avg_reorientation_pct: 0.0,
                total_early_wrap_ups: 0,
                total_features_passed: 0,
                total_features_total: 0,
                avg_features_per_hour: None,
                avg_features_per_million_tokens: None,
                pass_at_k: BTreeMap::new(),
                all_at_k: BTreeMap::new(),
            },
        };

        let cmp = compare_runs(&baseline, &current);
        assert_eq!(cmp.regressions.len(), 2);
        let report = format_comparison(&cmp);
        insta::assert_snapshot!("eval_comparison_report", report);

        let row = format_go_no_go_row(&current.header, &current.summary);
        insta::assert_snapshot!("eval_go_no_go_row", row);
    }

    #[test]
    fn find_previous_run_skips_current_file_and_picks_newest_earlier() {
        let dir = tempfile::TempDir::new().unwrap();
        let f1 = dir.path().join("20261220-100000-ollama-a.jsonl");
        let f2 = dir.path().join("20261221-100000-ollama-a.jsonl");
        let f3 = dir.path().join("20261222-100000-ollama-a.jsonl");
        fs::write(&f1, "").unwrap();
        fs::write(&f2, "").unwrap();
        fs::write(&f3, "").unwrap();

        let prev = find_previous_run(dir.path(), &f3).unwrap();
        assert_eq!(prev.file_name(), f2.file_name());
        assert!(find_previous_run(dir.path(), &f1).is_some());
    }

    #[test]
    fn compare_runs_declares_win_regression_and_inconclusive_by_paired_ci() {
        let make_run = |name: &str, scores: &[(&str, u32, u32)]| -> LoadedEvalRun {
            let tasks: Vec<TaskSummary> = scores
                .iter()
                .map(|&(t, p, n)| {
                    task_sum(
                        t,
                        p,
                        n,
                        3.0,
                        1000.0,
                        2000.0,
                        (5, MalformedCounts::default()),
                    )
                })
                .collect();
            let overall_passed: u32 = scores.iter().map(|s| s.1).sum();
            let overall_total: u32 = scores.iter().map(|s| s.2).sum();
            LoadedEvalRun {
                path: PathBuf::from(name),
                header: sample_header("qwen3.8-27b", 5),
                summary: EvalSummary {
                    tasks,
                    overall_passed,
                    overall_total,
                    overall_pass_rate: safe_pct(
                        u64::from(overall_passed),
                        u64::from(overall_total),
                    ),
                    total_tool_calls: 50,
                    malformed: MalformedCounts::default(),
                    malformed_rate: 0.0,
                    response_format: false,
                    total_wall_ms: 10_000,
                    total_cost_usd: None,
                    total_resets: 0,
                    avg_reorientation_pct: 0.0,
                    total_early_wrap_ups: 0,
                    total_features_passed: 0,
                    total_features_total: 0,
                    avg_features_per_hour: None,
                    avg_features_per_million_tokens: None,
                    pass_at_k: BTreeMap::new(),
                    all_at_k: BTreeMap::new(),
                },
            }
        };

        let base_scores: Vec<(&str, u32, u32)> = vec![
            ("t01", 2, 5),
            ("t02", 2, 5),
            ("t03", 3, 5),
            ("t04", 1, 5),
            ("t05", 2, 5),
            ("t06", 2, 5),
            ("t07", 3, 5),
            ("t08", 1, 5),
            ("t09", 2, 5),
            ("t10", 2, 5),
            ("t11", 2, 5),
            ("t12", 2, 5),
        ];
        let win_scores: Vec<(&str, u32, u32)> = vec![
            ("t01", 4, 5),
            ("t02", 4, 5),
            ("t03", 5, 5),
            ("t04", 3, 5),
            ("t05", 4, 5),
            ("t06", 4, 5),
            ("t07", 5, 5),
            ("t08", 3, 5),
            ("t09", 4, 5),
            ("t10", 4, 5),
            ("t11", 4, 5),
            ("t12", 4, 5),
        ];

        let base = make_run("base.jsonl", &base_scores);
        let winner = make_run("win.jsonl", &win_scores);

        let cmp_win = compare_runs(&base, &winner);
        assert!(
            cmp_win.paired_verdict.is_win(),
            "{:?}",
            cmp_win.paired_verdict
        );
        assert!(cmp_win.paired_pass_at_k.is_some());
        assert!(cmp_win.paired_all_at_k.is_some());

        let cmp_reg = compare_runs(&winner, &base);
        assert!(
            cmp_reg.paired_verdict.is_regression(),
            "{:?}",
            cmp_reg.paired_verdict
        );

        let cmp_same = compare_runs(&base, &base);
        assert!(
            cmp_same.paired_verdict.is_inconclusive(),
            "{:?}",
            cmp_same.paired_verdict
        );

        // Selectable --metric all@3 declares a Win (10/12 tasks improved on all@3),
        // while all@5 stays Inconclusive when only 2/12 tasks reached 5/5.
        let cmp_all3 = compare_runs_with_metric(&base, &winner, CompareMetric::AllAtK(Some(3)));
        assert_eq!(cmp_all3.metric_name, "all@3");
        assert!(
            cmp_all3.paired_verdict.is_win(),
            "{:?}",
            cmp_all3.paired_verdict
        );

        let cmp_all5 = compare_runs_with_metric(&base, &winner, CompareMetric::AllAtK(Some(5)));
        assert_eq!(cmp_all5.metric_name, "all@5");
        assert!(
            cmp_all5.paired_verdict.is_inconclusive(),
            "{:?}",
            cmp_all5.paired_verdict
        );

        // Explicit --metric pass@5 against a 3-run baseline reports insufficient trials clearly.
        let base3_scores: Vec<(&str, u32, u32)> = base_scores
            .iter()
            .map(|&(t, p, _)| (t, p.min(3), 3))
            .collect();
        let base3 = make_run("base3.jsonl", &base3_scores);
        let cmp_insufficient =
            compare_runs_with_metric(&base3, &winner, CompareMetric::PassAtK(Some(5)));
        match &cmp_insufficient.paired_verdict {
            Verdict::Inconclusive {
                min_detectable_hint,
                ..
            } => assert!(
                min_detectable_hint.contains("have >= 5 trials"),
                "{min_detectable_hint}"
            ),
            other => panic!("expected Inconclusive, got {other:?}"),
        }
    }

    #[test]
    fn load_eval_run_backfills_legacy_pass_and_all_metrics() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("legacy.jsonl");
        let header = EvalRecord::Header(sample_header("qwen3.8-27b", 3));
        let summary = EvalRecord::Summary(EvalSummary {
            tasks: vec![
                task_sum(
                    "t1",
                    2,
                    3,
                    3.0,
                    1000.0,
                    2000.0,
                    (5, MalformedCounts::default()),
                ),
                task_sum(
                    "t2",
                    3,
                    3,
                    2.0,
                    800.0,
                    1500.0,
                    (4, MalformedCounts::default()),
                ),
            ],
            overall_passed: 5,
            overall_total: 6,
            overall_pass_rate: safe_pct(5, 6),
            total_tool_calls: 9,
            malformed: MalformedCounts::default(),
            malformed_rate: 0.0,
            response_format: false,
            total_wall_ms: 3500,
            total_cost_usd: None,
            total_resets: 0,
            avg_reorientation_pct: 0.0,
            total_early_wrap_ups: 0,
            total_features_passed: 0,
            total_features_total: 0,
            avg_features_per_hour: None,
            avg_features_per_million_tokens: None,
            pass_at_k: BTreeMap::new(),
            all_at_k: BTreeMap::new(),
        });
        let body = format!(
            "{}\n{}\n",
            serde_json::to_string(&header).unwrap(),
            serde_json::to_string(&summary).unwrap()
        );
        fs::write(&path, body).unwrap();

        let loaded = load_eval_run(&path).unwrap();
        assert!(loaded.summary.pass_at_k.contains_key(&1));
        assert!(loaded.summary.pass_at_k.contains_key(&3));
        assert!(loaded.summary.all_at_k.contains_key(&3));
        assert!(loaded.summary.tasks[0].pass_at_k.contains_key(&3));
        assert!(loaded.summary.tasks[1].all_at_k.contains_key(&3));
    }
}

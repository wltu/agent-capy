use super::{
    EVAL_SCHEMA_VERSION, EvalHeader, EvalRecord, EvalTrial, LoadedTask, TrialRunner,
    build_llm_failure_excerpts, execute_trials_batch, load_suite, resolve_capy_exe,
    summarize_trials_with_k, transcripts_dir_for_results, write_record,
};
use crate::exit::{self, UsageError};
use crate::{CliProvider, parse_temperature};
use anyhow::{Context, Result};
use capy_core::config::{self, AppConfig, PartialConfig};
use capy_core::message::Message;
use capy_core::provider::{ChatOptions, Provider};
use capy_eval::analyze::analyze_trials;
use capy_eval::ledger::{
    CandidateStage, LedgerRecord, append_ledger_record, load_ledger, multi_objective_score,
};
use capy_eval::overlay::TuningOverlay;
use capy_eval::split::{collect_train_leak_tokens, verify_split};
use capy_eval::stats::default_k_values;
use capy_eval::tune_core::{
    BudgetStopReason, ProposedCandidate, TuneBudgets, build_proposer_prompt, build_repair_prompt,
    check_budgets, evaluate_train_acceptance, format_tune_report, parse_proposer_response,
};
use clap::Args;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::future::Future;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;

const MAX_PROPOSER_REPAIR_RETRIES: usize = 2;
const MAX_CONSECUTIVE_INVALID_ROUNDS: usize = 3;
const SCREEN_DROP_MARGIN: f64 = 0.05;

fn parse_non_negative_finite(raw: &str) -> std::result::Result<f64, String> {
    let v: f64 = raw
        .parse()
        .map_err(|_| format!("invalid floating-point value `{raw}`"))?;
    if !v.is_finite() || v < 0.0 {
        return Err(format!("value `{raw}` must be a finite number >= 0.0"));
    }
    Ok(v)
}

#[derive(Args, Debug, Clone)]
pub struct TuneArgs {
    /// Training suite directory (verified disjoint from held-out/)
    #[arg(long, default_value = "evals/train")]
    pub train: PathBuf,

    /// Split manifest path enforcing zero overlap with held-out/
    #[arg(long, default_value = "evals/split.toml")]
    pub manifest: PathBuf,

    /// Path to the `capy` binary to evaluate
    #[arg(long)]
    pub capy_bin: Option<PathBuf>,

    /// Optional initial TuningOverlay TOML (defaults to empty baseline overlay)
    #[arg(long, value_name = "PATH")]
    pub overlay: Option<PathBuf>,

    /// Full confirmation trials per task on train/
    #[arg(long, default_value_t = 5, value_parser = clap::value_parser!(u32).range(1..))]
    pub runs: u32,

    /// Fast Stage-1 screening trials per task (set equal to --runs to disable 2-stage screening)
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..))]
    pub screen_runs: u32,

    /// Max concurrent eval trials
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub concurrency: u32,

    /// Sampling temperature for eval trials during tuning (defaults to 0.2)
    #[arg(long, default_value_t = 0.2, value_parser = parse_temperature)]
    pub temperature: f32,

    /// Per-trial subprocess timeout in seconds
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..))]
    pub trial_timeout: u64,

    /// Override max_turns for every train task
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub max_turns: Option<u32>,

    /// Wall-clock budget in minutes
    #[arg(long, default_value_t = 60, value_parser = clap::value_parser!(u64).range(1..))]
    pub budget_minutes: u64,

    /// Total token budget across eval trials + proposer calls
    #[arg(long, default_value_t = 2_000_000, value_parser = clap::value_parser!(u64).range(1..))]
    pub budget_tokens: u64,

    /// Maximum number of candidate overlays to test (excluding baseline)
    #[arg(long, default_value_t = 10, value_parser = clap::value_parser!(u32).range(1..))]
    pub max_candidates: u32,

    /// Number of candidate proposals requested per tuning iteration (1..=4)
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..=4))]
    pub candidates_per_round: u32,

    /// Minimum multi-objective score lift required to accept a new train incumbent
    #[arg(long, default_value_t = 0.03, value_parser = parse_non_negative_finite)]
    pub min_train_delta: f64,

    /// Multi-objective penalty weight applied per 1.0x token bloat above 1.25x baseline
    #[arg(long, default_value_t = 0.10, value_parser = parse_non_negative_finite)]
    pub token_penalty: f64,

    /// Model provider override for the evaluated coding agent
    #[arg(long, value_enum)]
    pub provider: Option<CliProvider>,

    /// Provider endpoint override for the evaluated coding agent
    #[arg(short, long)]
    pub endpoint: Option<String>,

    /// Model name override for the evaluated coding agent
    #[arg(short, long)]
    pub model: Option<String>,

    /// Optional separate provider for the tuning proposer model (defaults to eval provider)
    #[arg(long, value_enum)]
    pub proposer_provider: Option<CliProvider>,

    /// Optional separate endpoint for the tuning proposer model
    #[arg(long)]
    pub proposer_endpoint: Option<String>,

    /// Optional separate model name for the tuning proposer model
    #[arg(long)]
    pub proposer_model: Option<String>,

    /// Path to user config TOML file
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Output directory for ledger.jsonl, best-overlay.toml, and report.md
    #[arg(long)]
    pub out_dir: Option<PathBuf>,

    /// Resume an existing tuning run directory containing ledger.jsonl
    #[arg(long, value_name = "RUN_DIR")]
    pub resume: Option<PathBuf>,
}

/// Abstract proposer interface so `run_tune_loop` is 100% testable offline with a mock proposer.
pub trait ProposalModel: Send + Sync {
    fn propose<'a>(
        &'a self,
        messages: &'a [Message],
    ) -> Pin<Box<dyn Future<Output = Result<(String, u64)>> + Send + 'a>>;
}

/// Abstract candidate evaluator interface so `run_tune_loop` is 100% testable with a mock runner.
pub trait CandidateEvaluator: Send + Sync {
    fn evaluate_runs<'a>(
        &'a self,
        candidate_id: &'a str,
        overlay: &'a TuningOverlay,
        run_start: u32,
        run_end: u32,
        out_jsonl: &'a Path,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<EvalTrial>>> + Send + 'a>>;
}

struct ProviderProposer {
    provider: Box<dyn Provider>,
}

impl ProposalModel for ProviderProposer {
    fn propose<'a>(
        &'a self,
        messages: &'a [Message],
    ) -> Pin<Box<dyn Future<Output = Result<(String, u64)>> + Send + 'a>> {
        Box::pin(async move {
            let reply = self
                .provider
                .chat_stream(
                    messages,
                    &[],
                    ChatOptions {
                        temperature: Some(0.3),
                        reasoning_effort: None,
                    },
                    None,
                )
                .await
                .map_err(|e| anyhow::anyhow!("proposer call failed: {e}"))?;
            let tokens = reply
                .usage
                .map(|(p, c)| u64::from(p) + u64::from(c))
                .unwrap_or(0);
            Ok((reply.text.unwrap_or_default(), tokens))
        })
    }
}

struct SubprocessEvaluator {
    tasks: Vec<LoadedTask>,
    exe: PathBuf,
    app_config: AppConfig,
    model: String,
    endpoint: String,
    temperature: f32,
    trial_timeout_secs: u64,
    max_turns_override: Option<u32>,
    concurrency: usize,
    overlay_dir: PathBuf,
}

impl CandidateEvaluator for SubprocessEvaluator {
    fn evaluate_runs<'a>(
        &'a self,
        candidate_id: &'a str,
        overlay: &'a TuningOverlay,
        run_start: u32,
        run_end: u32,
        out_jsonl: &'a Path,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<EvalTrial>>> + Send + 'a>> {
        Box::pin(async move {
            fs::create_dir_all(&self.overlay_dir)?;
            let overlay_file = if overlay.is_empty() {
                None
            } else {
                let p = self.overlay_dir.join(format!("{candidate_id}.toml"));
                fs::write(&p, overlay.to_toml_pretty()?)?;
                Some(p.canonicalize().unwrap_or(p))
            };
            let transcripts_dir = transcripts_dir_for_results(out_jsonl);
            let runner = Arc::new(TrialRunner {
                exe: self.exe.clone(),
                provider_kind: self.app_config.provider,
                endpoint: self.endpoint.clone(),
                model: self.model.clone(),
                temperature: self.temperature,
                trial_timeout_secs: self.trial_timeout_secs,
                app_config: self.app_config.clone(),
                context_strategy: None,
                context_window_override: None,
                attempts: 1,
                concurrency: None,
                model_concurrency: None,
                diversity: capy_harness::parallel::DiversityMode::Both,
                wait_all: false,
                shared_target: false,
                codeintel_mode: None,
                verify_checks: false,
                transcripts_dir: Some(transcripts_dir),
                overlay_path: overlay_file,
            });
            execute_trials_batch(
                runner,
                &self.tasks,
                run_start,
                run_end,
                self.max_turns_override,
                self.concurrency,
                |_| Ok(()),
            )
            .await
        })
    }
}

/// Core configuration passed into the testable `run_tune_loop`.
pub struct TuneLoopConfig {
    pub run_id: String,
    pub run_dir: PathBuf,
    pub train_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub repo_root: PathBuf,
    pub initial_overlay: TuningOverlay,
    pub full_runs: u32,
    pub screen_runs: u32,
    pub budgets: TuneBudgets,
    pub candidates_per_round: usize,
    pub min_train_delta: f64,
    pub token_penalty: f64,
    pub provider_name: String,
    pub model: String,
    pub endpoint: String,
    pub temperature: f32,
    pub resume: bool,
}

#[derive(Debug, Clone)]
pub struct TuneRunOutcome {
    pub run_dir: PathBuf,
    pub best_candidate_id: String,
    pub best_overlay: TuningOverlay,
    pub stop_reason: BudgetStopReason,
    pub total_tokens_spent: u64,
    pub ledger_len: usize,
}

pub async fn run_tune_command(args: TuneArgs, cwd: &Path) -> Result<u8> {
    if args.screen_runs > args.runs {
        return Err(UsageError::new(format!(
            "--screen-runs ({}) cannot exceed --runs ({})",
            args.screen_runs, args.runs
        ))
        .into());
    }

    let manifest_abs = resolve_path(cwd, &args.manifest);
    let train_abs = resolve_path(cwd, &args.train);

    // Hard split guard BEFORE any model call or task loading!
    verify_split(&manifest_abs, cwd, Some(&train_abs))
        .map_err(|e| UsageError::new(format!("refusing to tune: {e}")))?;

    let tasks = load_suite(&train_abs, None)?;

    let base_cfg = config::load(cwd, args.config.as_deref())?.config;
    let mut eval_cfg = base_cfg.clone();
    eval_cfg.apply_cli(PartialConfig {
        provider: args.provider.map(Into::into),
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        ..PartialConfig::default()
    });
    eval_cfg.validate()?;
    let _ = crate::build_provider(&eval_cfg, false)?;

    // When a distinct --proposer-provider is specified, start from pre-CLI `base_cfg`
    // so eval `--endpoint` / `--model` overrides never misroute proposer requests.
    let mut proposer_cfg = if args.proposer_provider.is_some() {
        base_cfg
    } else {
        eval_cfg.clone()
    };
    proposer_cfg.apply_cli(PartialConfig {
        provider: args.proposer_provider.map(Into::into),
        endpoint: args.proposer_endpoint.clone(),
        model: args.proposer_model.clone(),
        ..PartialConfig::default()
    });
    proposer_cfg.validate()?;
    let proposer_provider = crate::build_provider(&proposer_cfg, false)?;

    let initial_overlay = match &args.overlay {
        Some(p) => TuningOverlay::load(&resolve_path(cwd, p))
            .map_err(|e| UsageError::new(e.to_string()))?,
        None => TuningOverlay::default(),
    };

    let now = OffsetDateTime::now_utc();
    let (run_dir, run_id, resuming) = match &args.resume {
        Some(dir) => {
            let abs = resolve_path(cwd, dir);
            let id = abs
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "resumed".into());
            (abs, id, true)
        }
        None => {
            let ts = format!(
                "{:04}{:02}{:02}-{:02}{:02}{:02}",
                now.year(),
                u8::from(now.month()),
                now.day(),
                now.hour(),
                now.minute(),
                now.second()
            );
            let dir = match &args.out_dir {
                Some(p) => resolve_path(cwd, p),
                None => cwd.join("evals/tune").join(&ts),
            };
            (dir, ts, false)
        }
    };

    let provider_name = crate::provider_kind_name(eval_cfg.provider).to_string();
    let model = eval_cfg
        .resolved_model()
        .expect("validate ensures model is set")
        .to_string();
    let endpoint = eval_cfg.resolved_endpoint().to_string();
    let exe = resolve_capy_exe(args.capy_bin.as_deref(), cwd)?;

    let evaluator = SubprocessEvaluator {
        tasks,
        exe,
        app_config: eval_cfg,
        model: model.clone(),
        endpoint: endpoint.clone(),
        temperature: args.temperature,
        trial_timeout_secs: args.trial_timeout,
        max_turns_override: args.max_turns,
        concurrency: args.concurrency as usize,
        overlay_dir: run_dir.join("overlays"),
    };
    let proposer = ProviderProposer {
        provider: proposer_provider,
    };

    let cfg = TuneLoopConfig {
        run_id,
        run_dir,
        train_dir: train_abs,
        manifest_path: manifest_abs,
        repo_root: cwd.to_path_buf(),
        initial_overlay,
        full_runs: args.runs,
        screen_runs: args.screen_runs,
        budgets: TuneBudgets {
            max_minutes: args.budget_minutes,
            max_tokens: args.budget_tokens,
            max_candidates: args.max_candidates as usize,
        },
        candidates_per_round: args.candidates_per_round as usize,
        min_train_delta: args.min_train_delta,
        token_penalty: args.token_penalty,
        provider_name,
        model,
        endpoint,
        temperature: args.temperature,
        resume: resuming,
    };

    let outcome = run_tune_loop(&cfg, &proposer, &evaluator).await?;
    println!(
        "\nTune finished ({}): best={} | tokens={} | ledger={} entries",
        outcome.stop_reason.as_str(),
        outcome.best_candidate_id,
        outcome.total_tokens_spent,
        outcome.ledger_len
    );
    println!(
        "Best overlay: {}",
        outcome.run_dir.join("best-overlay.toml").display()
    );
    println!(
        "Report:       {}",
        outcome.run_dir.join("report.md").display()
    );
    Ok(exit::EXIT_OK)
}

pub async fn run_tune_loop(
    cfg: &TuneLoopConfig,
    proposer: &dyn ProposalModel,
    evaluator: &dyn CandidateEvaluator,
) -> Result<TuneRunOutcome> {
    // Re-enforce split guard inside the loop itself so library callers cannot bypass it.
    verify_split(&cfg.manifest_path, &cfg.repo_root, Some(&cfg.train_dir))
        .map_err(|e| UsageError::new(format!("split integrity check failed: {e}")))?;

    let forbidden_tokens = collect_train_leak_tokens(&cfg.train_dir)
        .map_err(|e| anyhow::anyhow!("failed collecting train leak tokens: {e}"))?;

    let ledger_path = cfg.run_dir.join("ledger.jsonl");
    if cfg.resume && !ledger_path.is_file() {
        return Err(UsageError::new(format!(
            "cannot resume tuning run: ledger not found at {}",
            ledger_path.display()
        ))
        .into());
    }
    if !cfg.resume && ledger_path.exists() {
        return Err(UsageError::new(format!(
            "output directory {} already contains ledger.jsonl; pass --resume to continue or pick a fresh --out-dir",
            cfg.run_dir.display()
        ))
        .into());
    }

    fs::create_dir_all(&cfg.run_dir)?;
    let candidates_dir = cfg.run_dir.join("candidates");
    fs::create_dir_all(&candidates_dir)?;
    let best_overlay_path = cfg.run_dir.join("best-overlay.toml");
    let report_path = cfg.run_dir.join("report.md");

    let started = Instant::now();
    let k_values = default_k_values(cfg.full_runs);

    let mut ledger_records: Vec<LedgerRecord> = if cfg.resume {
        load_ledger(&ledger_path)?
    } else {
        Vec::new()
    };

    let mut total_tokens_spent: u64 = ledger_records
        .iter()
        .map(|r| r.total_tokens.saturating_add(r.proposer_tokens))
        .sum();
    let mut incumbent_id: String;
    let mut incumbent_overlay: TuningOverlay;
    let mut incumbent_score: f64;
    let mut incumbent_trials: Vec<EvalTrial>;
    let mut incumbent_task_pass1: BTreeMap<String, f64>;
    let baseline_avg_tokens: f64;

    if let Some(base_rec) = ledger_records.first() {
        baseline_avg_tokens = base_rec.avg_tokens_per_trial;
        let best_rec = ledger_records
            .iter()
            .rev()
            .find(|r| r.accepted)
            .unwrap_or(base_rec);
        incumbent_id = best_rec.candidate_id.clone();
        incumbent_overlay = best_rec.overlay.clone();
        incumbent_score = best_rec.multi_objective_score;

        let inc_jsonl = candidates_dir.join(format!("{incumbent_id}.jsonl"));
        if !inc_jsonl.is_file() {
            anyhow::bail!(
                "missing incumbent trial log {} required to resume paired CI gating",
                inc_jsonl.display()
            );
        }
        let (_, loaded_trials) = super::compare::load_eval_run_with_trials(&inc_jsonl)?;
        incumbent_task_pass1 = task_pass1_map(&loaded_trials);
        incumbent_trials = loaded_trials;
    } else {
        let base_jsonl = candidates_dir.join("candidate-0.jsonl");
        let base_trials = evaluator
            .evaluate_runs(
                "candidate-0",
                &cfg.initial_overlay,
                1,
                cfg.full_runs,
                &base_jsonl,
            )
            .await?;
        write_candidate_jsonl(
            &base_jsonl,
            cfg,
            cfg.full_runs,
            &k_values,
            None,
            &base_trials,
        )?;

        let base_summary = summarize_trials_with_k(&base_trials, false, &k_values);
        let base_diag: Vec<_> = base_trials.iter().map(EvalTrial::to_diagnostic).collect();
        let base_analysis = analyze_trials(&base_diag);
        let base_tokens = sum_trial_tokens(&base_trials);
        let base_avg_tok = avg_trial_tokens(&base_trials);
        baseline_avg_tokens = base_avg_tok;
        total_tokens_spent = total_tokens_spent.saturating_add(base_tokens);

        let base_pass1 = base_summary
            .pass_at_k
            .get(&1)
            .copied()
            .unwrap_or(base_summary.overall_pass_rate / 100.0);
        let base_score = multi_objective_score(
            base_pass1,
            base_avg_tok,
            baseline_avg_tokens,
            cfg.token_penalty,
        );

        let rec = LedgerRecord {
            candidate_id: "candidate-0".into(),
            parent_id: None,
            iteration: 0,
            timestamp: now_rfc3339(),
            hypothesis: "baseline".into(),
            stage: CandidateStage::Baseline,
            accepted: true,
            decision_reason: "baseline incumbent".into(),
            overlay_diff: "baseline".into(),
            overlay: cfg.initial_overlay.clone(),
            train_pass_at_1: base_pass1,
            train_pass_at_k: base_summary.pass_at_k.clone(),
            train_all_at_k: base_summary.all_at_k.clone(),
            multi_objective_score: base_score,
            total_tokens: base_tokens,
            proposer_tokens: 0,
            avg_tokens_per_trial: base_avg_tok,
            wall_ms: base_summary.total_wall_ms,
            cost_usd: base_summary.total_cost_usd,
            failure_buckets: bucket_counts(&base_analysis),
        };
        append_ledger_record(&ledger_path, &rec)?;
        ledger_records.push(rec);

        incumbent_id = "candidate-0".into();
        incumbent_overlay = cfg.initial_overlay.clone();
        incumbent_score = base_score;
        incumbent_task_pass1 = task_pass1_map(&base_trials);
        incumbent_trials = base_trials;
        write_text_atomic(&best_overlay_path, &incumbent_overlay.to_toml_pretty()?)?;
    }

    let mut next_cand_num: usize = ledger_records.len();
    let mut candidates_evaluated: usize = ledger_records
        .iter()
        .filter(|r| !matches!(r.stage, CandidateStage::Baseline))
        .count();
    let mut iteration: u32 = ledger_records
        .iter()
        .map(|r| r.iteration)
        .max()
        .unwrap_or(0);
    let mut consecutive_invalid_rounds = 0usize;

    let stop_reason = loop {
        if let Some(reason) = check_budgets(
            cfg.budgets,
            started.elapsed().as_secs(),
            total_tokens_spent,
            candidates_evaluated,
        ) {
            break reason;
        }
        iteration += 1;

        let inc_diag: Vec<_> = incumbent_trials
            .iter()
            .map(EvalTrial::to_diagnostic)
            .collect();
        let inc_analysis = analyze_trials(&inc_diag);
        let excerpts = build_llm_failure_excerpts(&incumbent_trials, &inc_analysis, 3);

        let prop_ctx = ProposeRoundCtx {
            proposer,
            incumbent: &incumbent_overlay,
            analysis: &inc_analysis,
            excerpts: &excerpts,
            ledger: &ledger_records,
            max_proposals: cfg.candidates_per_round,
            forbidden_tokens: &forbidden_tokens,
            budgets: cfg.budgets,
            started,
        };
        let (proposed, mut pending_proposer_tokens) =
            match propose_valid_candidates(&prop_ctx, &mut total_tokens_spent).await {
                Ok(pair) => {
                    consecutive_invalid_rounds = 0;
                    pair
                }
                Err(ProposalFailure::Fatal(err)) => return Err(err),
                Err(ProposalFailure::BudgetExhausted {
                    reason,
                    tokens_used,
                }) => {
                    if tokens_used > 0 {
                        let cand_id = format!("candidate-{next_cand_num}");
                        let rec = LedgerRecord {
                            candidate_id: cand_id,
                            parent_id: Some(incumbent_id.clone()),
                            iteration,
                            timestamp: now_rfc3339(),
                            hypothesis: "proposer stopped on budget".into(),
                            stage: CandidateStage::RejectedInvalid,
                            accepted: false,
                            decision_reason: format!(
                                "stopped during proposer repair: {}",
                                reason.as_str()
                            ),
                            overlay_diff: "invalid".into(),
                            overlay: incumbent_overlay.clone(),
                            train_pass_at_1: 0.0,
                            train_pass_at_k: BTreeMap::new(),
                            train_all_at_k: BTreeMap::new(),
                            multi_objective_score: 0.0,
                            total_tokens: 0,
                            proposer_tokens: tokens_used,
                            avg_tokens_per_trial: 0.0,
                            wall_ms: 0,
                            cost_usd: None,
                            failure_buckets: BTreeMap::new(),
                        };
                        append_ledger_record(&ledger_path, &rec)?;
                        ledger_records.push(rec);
                    }
                    break reason;
                }
                Err(ProposalFailure::Validation {
                    reason: err_msg,
                    tokens_used,
                }) => {
                    consecutive_invalid_rounds += 1;
                    let cand_id = format!("candidate-{next_cand_num}");
                    next_cand_num += 1;
                    candidates_evaluated += 1;
                    let rec = LedgerRecord {
                        candidate_id: cand_id,
                        parent_id: Some(incumbent_id.clone()),
                        iteration,
                        timestamp: now_rfc3339(),
                        hypothesis: "proposer failed validation".into(),
                        stage: CandidateStage::RejectedInvalid,
                        accepted: false,
                        decision_reason: err_msg,
                        overlay_diff: "invalid".into(),
                        overlay: incumbent_overlay.clone(),
                        train_pass_at_1: 0.0,
                        train_pass_at_k: BTreeMap::new(),
                        train_all_at_k: BTreeMap::new(),
                        multi_objective_score: 0.0,
                        total_tokens: 0,
                        proposer_tokens: tokens_used,
                        avg_tokens_per_trial: 0.0,
                        wall_ms: 0,
                        cost_usd: None,
                        failure_buckets: BTreeMap::new(),
                    };
                    append_ledger_record(&ledger_path, &rec)?;
                    ledger_records.push(rec);
                    if consecutive_invalid_rounds >= MAX_CONSECUTIVE_INVALID_ROUNDS {
                        break BudgetStopReason::ProposerExhausted;
                    }
                    if let Some(reason) = check_budgets(
                        cfg.budgets,
                        started.elapsed().as_secs(),
                        total_tokens_spent,
                        candidates_evaluated,
                    ) {
                        break reason;
                    }
                    continue;
                }
            };

        // Snapshot round-start parent so sibling candidates in the same round always record
        // accurate parent lineage and diffs even if an earlier sibling is accepted.
        let round_parent_id = incumbent_id.clone();
        let round_parent_overlay = incumbent_overlay.clone();

        let mut stopped: Option<BudgetStopReason> = None;
        for cand in proposed {
            if let Some(reason) = check_budgets(
                cfg.budgets,
                started.elapsed().as_secs(),
                total_tokens_spent,
                candidates_evaluated,
            ) {
                stopped = Some(reason);
                break;
            }

            let cand_id = format!("candidate-{next_cand_num}");
            next_cand_num += 1;
            candidates_evaluated += 1;
            let record_proposer_tokens = std::mem::take(&mut pending_proposer_tokens);

            let cand_jsonl = candidates_dir.join(format!("{cand_id}.jsonl"));
            let diff_str = cand.overlay.diff_summary(&round_parent_overlay);

            // Stage 1: fast screening (if screen_runs < full_runs)
            let screen_runs = cfg.screen_runs.min(cfg.full_runs);
            let mut all_trials = evaluator
                .evaluate_runs(&cand_id, &cand.overlay, 1, screen_runs, &cand_jsonl)
                .await?;
            let screen_tokens = sum_trial_tokens(&all_trials);
            total_tokens_spent = total_tokens_spent.saturating_add(screen_tokens);

            if screen_runs < cfg.full_runs {
                let screen_ks = default_k_values(screen_runs);
                let screen_summary = summarize_trials_with_k(&all_trials, false, &screen_ks);
                let screen_pass1 = screen_summary
                    .pass_at_k
                    .get(&1)
                    .copied()
                    .unwrap_or(screen_summary.overall_pass_rate / 100.0);
                let screen_avg_tok = avg_trial_tokens(&all_trials);
                let screen_score = multi_objective_score(
                    screen_pass1,
                    screen_avg_tok,
                    baseline_avg_tokens,
                    cfg.token_penalty,
                );

                let post_stage1_budget = check_budgets(
                    TuneBudgets {
                        max_candidates: usize::MAX,
                        ..cfg.budgets
                    },
                    started.elapsed().as_secs(),
                    total_tokens_spent,
                    0,
                );

                if screen_score + SCREEN_DROP_MARGIN < incumbent_score
                    || post_stage1_budget.is_some()
                {
                    write_candidate_jsonl(
                        &cand_jsonl,
                        cfg,
                        screen_runs,
                        &screen_ks,
                        Some(&cand_id),
                        &all_trials,
                    )?;
                    let diag: Vec<_> = all_trials.iter().map(EvalTrial::to_diagnostic).collect();
                    let analysis = analyze_trials(&diag);
                    let decision_reason = if let Some(budget_reason) = post_stage1_budget {
                        format!(
                            "stopped before Stage 2 ({}): Stage 1 score {screen_score:.3} at {screen_runs} runs",
                            budget_reason.as_str()
                        )
                    } else {
                        format!(
                            "screened out at {screen_runs} runs: score {screen_score:.3} < incumbent {incumbent_score:.3} - {SCREEN_DROP_MARGIN:.2}"
                        )
                    };
                    let rec = LedgerRecord {
                        candidate_id: cand_id,
                        parent_id: Some(round_parent_id.clone()),
                        iteration,
                        timestamp: now_rfc3339(),
                        hypothesis: cand.hypothesis,
                        stage: CandidateStage::ScreenedOut,
                        accepted: false,
                        decision_reason,
                        overlay_diff: diff_str,
                        overlay: cand.overlay,
                        train_pass_at_1: screen_pass1,
                        train_pass_at_k: screen_summary.pass_at_k,
                        train_all_at_k: screen_summary.all_at_k,
                        multi_objective_score: screen_score,
                        total_tokens: screen_tokens,
                        proposer_tokens: record_proposer_tokens,
                        avg_tokens_per_trial: screen_avg_tok,
                        wall_ms: screen_summary.total_wall_ms,
                        cost_usd: screen_summary.total_cost_usd,
                        failure_buckets: bucket_counts(&analysis),
                    };
                    append_ledger_record(&ledger_path, &rec)?;
                    ledger_records.push(rec);
                    if let Some(budget_reason) = post_stage1_budget {
                        stopped = Some(budget_reason);
                        break;
                    }
                    continue;
                }

                // Stage 2: run remaining confirmation trials (reusing Stage 1 trials)
                let confirm_trials = evaluator
                    .evaluate_runs(
                        &cand_id,
                        &cand.overlay,
                        screen_runs + 1,
                        cfg.full_runs,
                        &cand_jsonl,
                    )
                    .await?;
                total_tokens_spent =
                    total_tokens_spent.saturating_add(sum_trial_tokens(&confirm_trials));
                all_trials.extend(confirm_trials);
            }

            write_candidate_jsonl(
                &cand_jsonl,
                cfg,
                cfg.full_runs,
                &k_values,
                Some(&cand_id),
                &all_trials,
            )?;

            let summary = summarize_trials_with_k(&all_trials, false, &k_values);
            let diag: Vec<_> = all_trials.iter().map(EvalTrial::to_diagnostic).collect();
            let analysis = analyze_trials(&diag);
            let cand_tokens = sum_trial_tokens(&all_trials);
            let cand_avg_tok = avg_trial_tokens(&all_trials);
            let cand_pass1 = summary
                .pass_at_k
                .get(&1)
                .copied()
                .unwrap_or(summary.overall_pass_rate / 100.0);
            let cand_score = multi_objective_score(
                cand_pass1,
                cand_avg_tok,
                baseline_avg_tokens,
                cfg.token_penalty,
            );
            let cand_task_pass1 = task_pass1_map(&all_trials);

            let (accepted, reason, _verdict) = evaluate_train_acceptance(
                &incumbent_task_pass1,
                &cand_task_pass1,
                incumbent_score,
                cand_score,
                cfg.min_train_delta,
            );

            let rec = LedgerRecord {
                candidate_id: cand_id.clone(),
                parent_id: Some(round_parent_id.clone()),
                iteration,
                timestamp: now_rfc3339(),
                hypothesis: cand.hypothesis,
                stage: CandidateStage::Evaluated,
                accepted,
                decision_reason: reason,
                overlay_diff: diff_str,
                overlay: cand.overlay.clone(),
                train_pass_at_1: cand_pass1,
                train_pass_at_k: summary.pass_at_k,
                train_all_at_k: summary.all_at_k,
                multi_objective_score: cand_score,
                total_tokens: cand_tokens,
                proposer_tokens: record_proposer_tokens,
                avg_tokens_per_trial: cand_avg_tok,
                wall_ms: summary.total_wall_ms,
                cost_usd: summary.total_cost_usd,
                failure_buckets: bucket_counts(&analysis),
            };
            append_ledger_record(&ledger_path, &rec)?;
            ledger_records.push(rec);

            if accepted {
                incumbent_id = cand_id;
                incumbent_overlay = cand.overlay;
                incumbent_score = cand_score;
                incumbent_task_pass1 = cand_task_pass1;
                incumbent_trials = all_trials;
                write_text_atomic(&best_overlay_path, &incumbent_overlay.to_toml_pretty()?)?;
            }
        }

        if let Some(reason) = stopped {
            if pending_proposer_tokens > 0 {
                let cand_id = format!("candidate-{next_cand_num}");
                let rec = LedgerRecord {
                    candidate_id: cand_id,
                    parent_id: Some(round_parent_id),
                    iteration,
                    timestamp: now_rfc3339(),
                    hypothesis: "proposer round stopped on budget".into(),
                    stage: CandidateStage::RejectedInvalid,
                    accepted: false,
                    decision_reason: format!(
                        "budget exhausted before evaluating proposed candidates ({})",
                        reason.as_str()
                    ),
                    overlay_diff: "skipped".into(),
                    overlay: incumbent_overlay.clone(),
                    train_pass_at_1: 0.0,
                    train_pass_at_k: BTreeMap::new(),
                    train_all_at_k: BTreeMap::new(),
                    multi_objective_score: 0.0,
                    total_tokens: 0,
                    proposer_tokens: pending_proposer_tokens,
                    avg_tokens_per_trial: 0.0,
                    wall_ms: 0,
                    cost_usd: None,
                    failure_buckets: BTreeMap::new(),
                };
                append_ledger_record(&ledger_path, &rec)?;
                ledger_records.push(rec);
            }
            break reason;
        }
    };

    if !best_overlay_path.is_file() {
        write_text_atomic(&best_overlay_path, &incumbent_overlay.to_toml_pretty()?)?;
    }
    let report = format_tune_report(
        &cfg.run_id,
        &cfg.train_dir.display().to_string(),
        &incumbent_id,
        stop_reason,
        &ledger_records,
        &best_overlay_path.display().to_string(),
    );
    write_text_atomic(&report_path, &report)?;

    Ok(TuneRunOutcome {
        run_dir: cfg.run_dir.clone(),
        best_candidate_id: incumbent_id,
        best_overlay: incumbent_overlay,
        stop_reason,
        total_tokens_spent,
        ledger_len: ledger_records.len(),
    })
}

struct ProposeRoundCtx<'a> {
    proposer: &'a dyn ProposalModel,
    incumbent: &'a TuningOverlay,
    analysis: &'a capy_eval::analyze::AnalyzeReport,
    excerpts: &'a [capy_eval::analyze::LlmFailureExcerpt],
    ledger: &'a [LedgerRecord],
    max_proposals: usize,
    forbidden_tokens: &'a [String],
    budgets: TuneBudgets,
    started: Instant,
}

enum ProposalFailure {
    Fatal(anyhow::Error),
    BudgetExhausted {
        reason: BudgetStopReason,
        tokens_used: u64,
    },
    Validation {
        reason: String,
        tokens_used: u64,
    },
}

async fn propose_valid_candidates(
    ctx: &ProposeRoundCtx<'_>,
    tokens_spent: &mut u64,
) -> std::result::Result<(Vec<ProposedCandidate>, u64), ProposalFailure> {
    let prompt = build_proposer_prompt(
        ctx.incumbent,
        ctx.analysis,
        ctx.excerpts,
        ctx.ledger,
        ctx.max_proposals,
    );
    let mut messages = vec![
        Message::System(
            "You propose concise, generalizable prompt/tool-description overlays as strict JSON."
                .into(),
        ),
        Message::User(prompt),
    ];

    let mut last_err = String::new();
    let mut round_tokens = 0u64;
    for attempt in 0..=MAX_PROPOSER_REPAIR_RETRIES {
        if attempt > 0
            && let Some(reason) = check_budgets(
                TuneBudgets {
                    max_candidates: usize::MAX,
                    ..ctx.budgets
                },
                ctx.started.elapsed().as_secs(),
                *tokens_spent,
                0,
            )
        {
            return Err(ProposalFailure::BudgetExhausted {
                reason,
                tokens_used: round_tokens,
            });
        }

        let (raw, used_tokens) = ctx
            .proposer
            .propose(&messages)
            .await
            .map_err(ProposalFailure::Fatal)?;
        *tokens_spent = tokens_spent.saturating_add(used_tokens);
        round_tokens = round_tokens.saturating_add(used_tokens);

        match parse_proposer_response(&raw, ctx.max_proposals) {
            Ok(candidates) => {
                let mut invalid_err: Option<String> = None;
                for c in &candidates {
                    if c.overlay == *ctx.incumbent {
                        invalid_err = Some(
                            "proposed overlay is identical to the current incumbent; propose a concrete change"
                                .into(),
                        );
                        break;
                    }
                    if let Err(e) = c.overlay.check_lexical_leak(ctx.forbidden_tokens) {
                        invalid_err = Some(e.to_string());
                        break;
                    }
                }
                if let Some(err) = invalid_err {
                    last_err = err;
                } else {
                    return Ok((candidates, round_tokens));
                }
            }
            Err(err) => {
                last_err = err;
            }
        }

        if attempt < MAX_PROPOSER_REPAIR_RETRIES {
            messages.push(Message::Assistant {
                text: Some(raw),
                tool_calls: Vec::new(),
            });
            messages.push(Message::User(build_repair_prompt(&last_err)));
        }
    }

    Err(ProposalFailure::Validation {
        reason: format!(
            "proposer failed after {} repair retries: {last_err}",
            MAX_PROPOSER_REPAIR_RETRIES
        ),
        tokens_used: round_tokens,
    })
}

fn write_text_atomic(path: &Path, content: &str) -> Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, content)
        .with_context(|| format!("failed to write temporary file {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("failed to atomically replace {}", path.display()))?;
    Ok(())
}

fn resolve_path(base: &Path, p: &Path) -> PathBuf {
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base.join(p)
    }
}

fn now_rfc3339() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "unknown".into())
}

fn sum_trial_tokens(trials: &[EvalTrial]) -> u64 {
    trials
        .iter()
        .map(|t| t.prompt_tokens + t.completion_tokens)
        .sum()
}

fn avg_trial_tokens(trials: &[EvalTrial]) -> f64 {
    if trials.is_empty() {
        0.0
    } else {
        sum_trial_tokens(trials) as f64 / trials.len() as f64
    }
}

fn task_pass1_map(trials: &[EvalTrial]) -> BTreeMap<String, f64> {
    let mut counts: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for t in trials {
        let entry = counts.entry(t.task.clone()).or_insert((0, 0));
        entry.0 += 1;
        if t.passed {
            entry.1 += 1;
        }
    }
    counts
        .into_iter()
        .map(|(k, (n, c))| (k, f64::from(c) / f64::from(n.max(1))))
        .collect()
}

fn bucket_counts(report: &capy_eval::analyze::AnalyzeReport) -> BTreeMap<String, usize> {
    report
        .buckets
        .iter()
        .map(|b| (b.bucket.as_str().to_string(), b.count))
        .collect()
}

fn write_candidate_jsonl(
    path: &Path,
    cfg: &TuneLoopConfig,
    runs_per_task: u32,
    k_values: &[u32],
    overlay_label: Option<&str>,
    trials: &[EvalTrial],
) -> Result<()> {
    let file = File::create(path)
        .with_context(|| format!("failed to create candidate results {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    let header = EvalHeader {
        schema_version: EVAL_SCHEMA_VERSION,
        timestamp: now_rfc3339(),
        provider: cfg.provider_name.clone(),
        model: cfg.model.clone(),
        endpoint: cfg.endpoint.clone(),
        temperature: cfg.temperature,
        runs_per_task,
        suite: cfg.train_dir.display().to_string(),
        response_format: false,
        context_strategy: None,
        context_window: None,
        use_evaluator: None,
        use_sprint_contracts: None,
        evaluator_model: None,
        attempts: None,
        codeintel_mode: None,
        k_values: k_values.to_vec(),
        overlay: overlay_label.map(str::to_string),
    };
    write_record(&mut writer, &EvalRecord::Header(header))?;
    for t in trials {
        write_record(&mut writer, &EvalRecord::Trial(t.clone()))?;
    }
    let summary = summarize_trials_with_k(trials, false, k_values);
    write_record(&mut writer, &EvalRecord::Summary(summary))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::MalformedCounts;
    use capy_eval::split::generate_manifest;
    use std::sync::Mutex;
    use tempfile::TempDir;

    struct ScriptedProposer {
        responses: Mutex<Vec<(String, u64)>>,
    }

    impl ProposalModel for ScriptedProposer {
        fn propose<'a>(
            &'a self,
            _messages: &'a [Message],
        ) -> Pin<Box<dyn Future<Output = Result<(String, u64)>> + Send + 'a>> {
            Box::pin(async move {
                let mut guard = self.responses.lock().unwrap();
                if guard.is_empty() {
                    Ok((
                        r#"{"candidates":[{"hypothesis":"noop","overlay":{"system_prompt_addendum":"Be thorough."}}]}"#
                            .into(),
                        50,
                    ))
                } else {
                    Ok(guard.remove(0))
                }
            })
        }
    }

    struct ScriptedEvaluator {
        tasks: Vec<String>,
        evaluated_overlays: Mutex<Vec<(String, Option<String>)>>,
    }

    impl CandidateEvaluator for ScriptedEvaluator {
        fn evaluate_runs<'a>(
            &'a self,
            candidate_id: &'a str,
            overlay: &'a TuningOverlay,
            run_start: u32,
            run_end: u32,
            _out_jsonl: &'a Path,
        ) -> Pin<Box<dyn Future<Output = Result<Vec<EvalTrial>>> + Send + 'a>> {
            Box::pin(async move {
                let addendum = overlay.system_prompt_addendum.clone();
                self.evaluated_overlays
                    .lock()
                    .unwrap()
                    .push((candidate_id.to_string(), addendum.clone()));

                // Map overlay text to deterministic pass counts per task:
                // baseline (None) -> 2/5 (40%)
                // "TERRIBLE" -> 0/5 (0% -> screened out at 2 runs!)
                // "REGRESS" -> 1/5 (50% at 2 runs, 20% at 5 runs -> rejected at full confirm!)
                // "IMPROVE" -> 4/5 (80% -> accepted!)
                let pass_limit = match addendum.as_deref() {
                    Some(s) if s.contains("IMPROVE") => 4,
                    Some(s) if s.contains("REGRESS") => 1,
                    Some(s) if s.contains("TERRIBLE") => 0,
                    _ => 2,
                };

                let mut trials = Vec::new();
                for task in &self.tasks {
                    for run in run_start..=run_end {
                        let passed = run <= pass_limit;
                        trials.push(EvalTrial {
                            task: task.clone(),
                            run,
                            passed,
                            exit_code: Some(0),
                            timed_out: false,
                            turns: 3,
                            prompt_tokens: 80,
                            completion_tokens: 20,
                            cost_usd: None,
                            wall_ms: 100,
                            tool_calls: 2,
                            malformed: MalformedCounts::default(),
                            failure_reason: (!passed)
                                .then(|| "check exited Some(101): test result: FAILED".into()),
                            resets: 0,
                            reorientation_turns: 0,
                            reorientation_tokens: 0,
                            early_wrap_ups: 0,
                            features_passed: None,
                            features_total: None,
                            features_per_hour: None,
                            features_per_million_tokens: None,
                            skipped_features: 0,
                            flaky_checks: 0,
                            stop_reason: None,
                            prefill_telemetry: None,
                            status: Some("ok".into()),
                            edit_failures: 0,
                            same_file_edit_failures: 0,
                            policy_denials: 0,
                            modified_files: vec!["src/lib.rs".into()],
                            check_stderr_tail: None,
                            check_flaky: false,
                            forbid_edits: false,
                            transcript_path: None,
                        });
                    }
                }
                Ok(trials)
            })
        }
    }

    fn setup_split_fixture(root: &Path) -> (PathBuf, PathBuf, PathBuf) {
        let train = root.join("evals/train");
        let held = root.join("evals/held-out");
        for i in 1..=6 {
            let td = train.join(format!("train-task-{i}"));
            fs::create_dir_all(td.join("repo/src")).unwrap();
            fs::write(
                td.join("task.toml"),
                format!("name = \"train-task-{i}\"\nprompt = \"fix {i}\"\n"),
            )
            .unwrap();
            fs::write(
                td.join("repo/src/special_train.rs"),
                format!("pub fn t{i}() -> i32 {{ {i} }}\n"),
            )
            .unwrap();

            let hd = held.join(format!("held-task-{i}"));
            fs::create_dir_all(hd.join("repo/src")).unwrap();
            fs::write(
                hd.join("task.toml"),
                format!("name = \"held-task-{i}\"\nprompt = \"fix held {i}\"\n"),
            )
            .unwrap();
            fs::write(
                hd.join("repo/src/lib.rs"),
                format!("pub fn h{i}() -> i32 {{ {} }}\n", i + 100),
            )
            .unwrap();
        }
        let manifest = generate_manifest(&train, &held, "evals/train", "evals/held-out").unwrap();
        let manifest_path = root.join("evals/split.toml");
        fs::write(&manifest_path, toml::to_string_pretty(&manifest).unwrap()).unwrap();
        (train, held, manifest_path)
    }

    #[tokio::test]
    async fn tune_loop_enforces_split_guard_leak_repair_budgets_and_rejects_regressions() {
        let dir = TempDir::new().unwrap();
        let (train_dir, held_dir, manifest_path) = setup_split_fixture(dir.path());
        let task_names: Vec<String> = (1..=6).map(|i| format!("train-task-{i}")).collect();

        // 1. Attempting to tune on held-out/ MUST fail immediately before any evaluation.
        let held_cfg = TuneLoopConfig {
            run_id: "bad-heldout".into(),
            run_dir: dir.path().join("tune-bad"),
            train_dir: held_dir.clone(),
            manifest_path: manifest_path.clone(),
            repo_root: dir.path().to_path_buf(),
            initial_overlay: TuningOverlay::default(),
            full_runs: 5,
            screen_runs: 2,
            budgets: TuneBudgets {
                max_minutes: 5,
                max_tokens: 100_000,
                max_candidates: 3,
            },
            candidates_per_round: 1,
            min_train_delta: 0.03,
            token_penalty: 0.1,
            provider_name: "mock".into(),
            model: "mock-model".into(),
            endpoint: "http://mock".into(),
            temperature: 0.2,
            resume: false,
        };
        let empty_prop = ScriptedProposer {
            responses: Mutex::new(Vec::new()),
        };
        let empty_eval = ScriptedEvaluator {
            tasks: task_names.clone(),
            evaluated_overlays: Mutex::new(Vec::new()),
        };
        let err = run_tune_loop(&held_cfg, &empty_prop, &empty_eval)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("overlaps"), "{err}");
        assert!(empty_eval.evaluated_overlays.lock().unwrap().is_empty());

        // 2. Real tuning run:
        //    - Proposer attempt 1 leaks `special_train.rs` -> rejected & repaired!
        //    - Proposer attempt 2 (repair) proposes 3 candidates:
        //      a) TERRIBLE (0/2 -> screened out at Stage 1!)
        //      b) REGRESS (1/2 screen -> 1/5 full -> rejected as regression!)
        //      c) IMPROVE (2/2 screen -> 4/5 full -> accepted!)
        //    - Budget `max_candidates = 3` stops the loop cleanly!
        let proposer = ScriptedProposer {
            responses: Mutex::new(vec![
                (
                    r#"{"candidates":[{"hypothesis":"leaky","overlay":{"system_prompt_addendum":"Fix special_train.rs carefully"}}]}"#
                        .into(),
                    40,
                ),
                (
                    r#"{"candidates":[
                        {"hypothesis":"terrible idea","overlay":{"system_prompt_addendum":"TERRIBLE prompt"}},
                        {"hypothesis":"regressing idea","overlay":{"system_prompt_addendum":"REGRESS prompt"}},
                        {"hypothesis":"verify edge cases","overlay":{"system_prompt_addendum":"IMPROVE prompt"}}
                    ]}"#
                    .into(),
                    60,
                ),
            ]),
        };
        let evaluator = ScriptedEvaluator {
            tasks: task_names.clone(),
            evaluated_overlays: Mutex::new(Vec::new()),
        };
        let run_dir = dir.path().join("tune-ok");
        let cfg = TuneLoopConfig {
            run_id: "test-run".into(),
            run_dir: run_dir.clone(),
            train_dir: train_dir.clone(),
            manifest_path: manifest_path.clone(),
            repo_root: dir.path().to_path_buf(),
            initial_overlay: TuningOverlay::default(),
            full_runs: 5,
            screen_runs: 2,
            budgets: TuneBudgets {
                max_minutes: 10,
                max_tokens: 1_000_000,
                max_candidates: 3,
            },
            candidates_per_round: 3,
            min_train_delta: 0.03,
            token_penalty: 0.1,
            provider_name: "mock".into(),
            model: "mock-model".into(),
            endpoint: "http://mock".into(),
            temperature: 0.2,
            resume: false,
        };

        let outcome = run_tune_loop(&cfg, &proposer, &evaluator).await.unwrap();
        assert_eq!(outcome.stop_reason, BudgetStopReason::MaxCandidatesReached);
        assert_eq!(outcome.best_candidate_id, "candidate-3");
        assert_eq!(
            outcome.best_overlay.system_prompt_addendum.as_deref(),
            Some("IMPROVE prompt")
        );
        assert_eq!(outcome.ledger_len, 4);

        let ledger = load_ledger(&run_dir.join("ledger.jsonl")).unwrap();
        assert_eq!(ledger[0].stage, CandidateStage::Baseline);
        assert!(ledger[0].accepted);
        assert_eq!(ledger[1].stage, CandidateStage::ScreenedOut);
        assert!(!ledger[1].accepted);
        assert_eq!(ledger[2].stage, CandidateStage::Evaluated);
        assert!(!ledger[2].accepted);
        assert!(
            ledger[2].decision_reason.contains("regression"),
            "{}",
            ledger[2].decision_reason
        );
        assert_eq!(ledger[3].stage, CandidateStage::Evaluated);
        assert!(ledger[3].accepted);

        // Best overlay & report written cleanly
        let saved_ov = TuningOverlay::load(&run_dir.join("best-overlay.toml")).unwrap();
        assert_eq!(saved_ov, outcome.best_overlay);
        let report_md = fs::read_to_string(run_dir.join("report.md")).unwrap();
        assert!(report_md.contains("candidate-3"), "{report_md}");
        assert!(report_md.contains("held-out"), "{report_md}");

        // 3. Resume with tight token budget stops immediately with TokensExhausted
        let resume_cfg = TuneLoopConfig {
            resume: true,
            budgets: TuneBudgets {
                max_minutes: 10,
                max_tokens: 1, // already exceeded by loaded ledger tokens
                max_candidates: 10,
            },
            ..cfg
        };
        let resumed = run_tune_loop(&resume_cfg, &proposer, &evaluator)
            .await
            .unwrap();
        assert_eq!(resumed.stop_reason, BudgetStopReason::TokensExhausted);
        assert_eq!(resumed.best_candidate_id, "candidate-3");
        // Verify proposer tokens were persisted and match live total_tokens_spent.
        let persisted_total: u64 = ledger
            .iter()
            .map(|r| r.total_tokens + r.proposer_tokens)
            .sum();
        assert_eq!(persisted_total, outcome.total_tokens_spent);
        assert!(ledger[1].proposer_tokens == 100);
        assert!(report_md.contains(&format!("total tokens: {persisted_total}")));
    }

    #[tokio::test]
    async fn tune_loop_preserves_round_lineage_checks_stage2_budget_and_resumes_work() {
        let dir = TempDir::new().unwrap();
        let (train_dir, _, manifest_path) = setup_split_fixture(dir.path());
        let task_names: Vec<String> = (1..=6).map(|i| format!("train-task-{i}")).collect();

        // Multi-candidate round: cand 1 (IMPROVE) is accepted BEFORE cand 2 (TERRIBLE) runs.
        // Cand 2 must still record parent_id = candidate-0 and diff against candidate-0!
        let proposer = ScriptedProposer {
            responses: Mutex::new(vec![(
                r#"{"candidates":[
                    {"hypothesis":"first wins","overlay":{"system_prompt_addendum":"IMPROVE first"}},
                    {"hypothesis":"second sibling","overlay":{"system_prompt_addendum":"TERRIBLE sibling"}}
                ]}"#
                .into(),
                80,
            )]),
        };
        let evaluator = ScriptedEvaluator {
            tasks: task_names.clone(),
            evaluated_overlays: Mutex::new(Vec::new()),
        };
        let run_dir = dir.path().join("tune-lineage");
        let cfg = TuneLoopConfig {
            run_id: "lineage".into(),
            run_dir: run_dir.clone(),
            train_dir: train_dir.clone(),
            manifest_path: manifest_path.clone(),
            repo_root: dir.path().to_path_buf(),
            initial_overlay: TuningOverlay::default(),
            full_runs: 5,
            screen_runs: 2,
            budgets: TuneBudgets {
                max_minutes: 10,
                max_tokens: 1_000_000,
                max_candidates: 2,
            },
            candidates_per_round: 2,
            min_train_delta: 0.03,
            token_penalty: 0.1,
            provider_name: "mock".into(),
            model: "mock-model".into(),
            endpoint: "http://mock".into(),
            temperature: 0.2,
            resume: false,
        };
        let out = run_tune_loop(&cfg, &proposer, &evaluator).await.unwrap();
        assert_eq!(out.best_candidate_id, "candidate-1");
        let ledger = load_ledger(&run_dir.join("ledger.jsonl")).unwrap();
        assert_eq!(ledger[1].parent_id.as_deref(), Some("candidate-0"));
        assert_eq!(ledger[2].parent_id.as_deref(), Some("candidate-0"));
        assert!(ledger[2].overlay_diff.contains("system_prompt_addendum"));

        // Re-running without --resume on an existing ledger directory must fail fast.
        let overwrite_err = run_tune_loop(&cfg, &proposer, &evaluator)
            .await
            .unwrap_err();
        assert!(
            overwrite_err
                .to_string()
                .contains("already contains ledger.jsonl")
        );

        // Resuming a nonexistent directory must fail fast.
        let missing_resume = TuneLoopConfig {
            run_dir: dir.path().join("does-not-exist"),
            resume: true,
            ..cfg
        };
        assert!(
            run_tune_loop(&missing_resume, &proposer, &evaluator)
                .await
                .is_err()
        );

        // Resuming with higher max_candidates actually runs a subsequent candidate.
        let resume_proposer = ScriptedProposer {
            responses: Mutex::new(vec![(
                r#"{"candidates":[{"hypothesis":"follow-up","overlay":{"system_prompt_addendum":"TERRIBLE followup"}}]}"#
                    .into(),
                30,
            )]),
        };
        let resume_run_cfg = TuneLoopConfig {
            run_id: "lineage".into(),
            run_dir: run_dir.clone(),
            train_dir: train_dir.clone(),
            manifest_path: manifest_path.clone(),
            repo_root: dir.path().to_path_buf(),
            initial_overlay: TuningOverlay::default(),
            full_runs: 5,
            screen_runs: 2,
            budgets: TuneBudgets {
                max_minutes: 10,
                max_tokens: 1_000_000,
                max_candidates: 3,
            },
            candidates_per_round: 1,
            min_train_delta: 0.03,
            token_penalty: 0.1,
            provider_name: "mock".into(),
            model: "mock-model".into(),
            endpoint: "http://mock".into(),
            temperature: 0.2,
            resume: true,
        };
        let resumed = run_tune_loop(&resume_run_cfg, &resume_proposer, &evaluator)
            .await
            .unwrap();
        assert_eq!(resumed.ledger_len, 4);
        assert_eq!(resumed.stop_reason, BudgetStopReason::MaxCandidatesReached);

        // Missing incumbent JSONL on resume must fail fast instead of disabling CI gating.
        fs::remove_file(run_dir.join("candidates/candidate-1.jsonl")).unwrap();
        let missing_inc_err = run_tune_loop(&resume_run_cfg, &resume_proposer, &evaluator)
            .await
            .unwrap_err();
        assert!(
            missing_inc_err
                .to_string()
                .contains("missing incumbent trial log")
        );

        // Stage 1 exhausting token budget stops BEFORE Stage 2 launches.
        // Baseline = 6 tasks * 5 runs * 100 tok = 3000 tok; Stage 1 = 6 * 2 * 100 = 1200 tok (total 4250 > 4000).
        let stage1_eval = ScriptedEvaluator {
            tasks: task_names,
            evaluated_overlays: Mutex::new(Vec::new()),
        };
        let stage1_prop = ScriptedProposer {
            responses: Mutex::new(vec![(
                r#"{"candidates":[{"hypothesis":"would pass screen","overlay":{"system_prompt_addendum":"IMPROVE capped"}}]}"#
                    .into(),
                50,
            )]),
        };
        let stage1_cfg = TuneLoopConfig {
            run_id: "stage1-cap".into(),
            run_dir: dir.path().join("tune-stage1-cap"),
            train_dir,
            manifest_path,
            repo_root: dir.path().to_path_buf(),
            initial_overlay: TuningOverlay::default(),
            full_runs: 5,
            screen_runs: 2,
            budgets: TuneBudgets {
                max_minutes: 10,
                max_tokens: 4_000,
                max_candidates: 5,
            },
            candidates_per_round: 1,
            min_train_delta: 0.03,
            token_penalty: 0.1,
            provider_name: "mock".into(),
            model: "mock-model".into(),
            endpoint: "http://mock".into(),
            temperature: 0.2,
            resume: false,
        };
        let capped = run_tune_loop(&stage1_cfg, &stage1_prop, &stage1_eval)
            .await
            .unwrap();
        assert_eq!(capped.stop_reason, BudgetStopReason::TokensExhausted);
        // Only baseline (1 call) + candidate-1 Stage 1 (1 call) should have run — zero Stage 2 call!
        assert_eq!(stage1_eval.evaluated_overlays.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn tune_loop_propagates_fatal_proposer_errors_and_stops_on_exhaustion() {
        struct FailingProposer;
        impl ProposalModel for FailingProposer {
            fn propose<'a>(&'a self, _messages: &'a [Message]) -> ProposalFuture<'a> {
                Box::pin(async { Err(anyhow::anyhow!("HTTP 401 unauthorized")) })
            }
        }

        let dir = TempDir::new().unwrap();
        let (train_dir, _, manifest_path) = setup_split_fixture(dir.path());
        let task_names: Vec<String> = (1..=6).map(|i| format!("train-task-{i}")).collect();
        let evaluator = ScriptedEvaluator {
            tasks: task_names,
            evaluated_overlays: Mutex::new(Vec::new()),
        };

        let fatal_cfg = TuneLoopConfig {
            run_id: "fatal".into(),
            run_dir: dir.path().join("tune-fatal"),
            train_dir: train_dir.clone(),
            manifest_path: manifest_path.clone(),
            repo_root: dir.path().to_path_buf(),
            initial_overlay: TuningOverlay::default(),
            full_runs: 5,
            screen_runs: 2,
            budgets: TuneBudgets {
                max_minutes: 10,
                max_tokens: 1_000_000,
                max_candidates: 5,
            },
            candidates_per_round: 1,
            min_train_delta: 0.03,
            token_penalty: 0.1,
            provider_name: "mock".into(),
            model: "mock-model".into(),
            endpoint: "http://mock".into(),
            temperature: 0.2,
            resume: false,
        };
        let err = run_tune_loop(&fatal_cfg, &FailingProposer, &evaluator)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("401"), "{err}");

        // Repeated no-op overlays (equal to incumbent) fail validation and trigger ProposerExhausted.
        let noop_proposer = ScriptedProposer {
            responses: Mutex::new(vec![
                (
                    r#"{"candidates":[{"hypothesis":"noop","overlay":{}}]}"#.into(),
                    10
                );
                12
            ]),
        };
        let exhaust_cfg = TuneLoopConfig {
            run_dir: dir.path().join("tune-exhaust"),
            ..fatal_cfg
        };
        let exhausted = run_tune_loop(&exhaust_cfg, &noop_proposer, &evaluator)
            .await
            .unwrap();
        assert_eq!(exhausted.stop_reason, BudgetStopReason::ProposerExhausted);

        // Numeric flag parser rejects NaN, Inf, and negatives.
        assert!(parse_non_negative_finite("0.03").is_ok());
        assert!(parse_non_negative_finite("0").is_ok());
        assert!(parse_non_negative_finite("-0.1").is_err());
        assert!(parse_non_negative_finite("NaN").is_err());
        assert!(parse_non_negative_finite("inf").is_err());
    }
}

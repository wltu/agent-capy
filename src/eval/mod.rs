pub mod compare;
pub mod tune;

use crate::exit::{self, UsageError};
use crate::headless::{JsonResult, StreamJsonEvent};
use crate::{CliCodeIntelMode, CliContextStrategy, CliProvider, parse_temperature};
use anyhow::{Context, Result, bail};
use capy_core::agent::MalformedKind;
use capy_core::config::{self, AppConfig, ModelPrice, PartialConfig, ProviderKind};
use capy_core::message::Message;
use capy_core::provider::ChatOptions;
use clap::{Parser, Subcommand};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tempfile::TempDir;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::task::JoinSet;

pub const EVAL_SCHEMA_VERSION: u32 = 1;
const CHECK_CMD_TIMEOUT_SECS: u64 = 60;

/// capy-eval: run cheat-proof eval suites or compare saved eval runs
#[derive(Parser, Debug, Clone)]
#[command(
    name = "capy-eval",
    author,
    version,
    args_conflicts_with_subcommands = true
)]
pub struct EvalArgs {
    #[command(subcommand)]
    pub subcommand: Option<EvalSubcommand>,

    /// Path to the `capy` binary to test (defaults to sibling `capy` or `CAPY_BIN`)
    #[arg(long)]
    pub capy_bin: Option<PathBuf>,

    /// Directory containing task subdirectories (each with task.toml + repo/)
    #[arg(long, default_value = "evals/suite")]
    pub suite: PathBuf,

    /// Run only the named task from the suite
    #[arg(long)]
    pub task: Option<String>,

    /// Number of sequential trials per task
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u32).range(1..))]
    pub runs: u32,

    /// Maximum number of eval trials to run concurrently (default 1 = sequential)
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub trial_concurrency: u32,

    /// Comma-separated k values for unbiased pass@k and all@k (defaults to {1,3,5,runs} <= runs)
    #[arg(long, value_name = "K1,K2,...", value_parser = capy_eval::stats::parse_k_values)]
    pub k: Option<Vec<u32>>,

    /// Model provider override (ollama, anthropic, openai, gemini)
    #[arg(long, value_enum)]
    pub provider: Option<CliProvider>,

    /// Provider API base URL override
    #[arg(short, long)]
    pub endpoint: Option<String>,

    /// Model name override
    #[arg(short, long)]
    pub model: Option<String>,

    /// Sampling temperature for eval trials (0.0..=2.0)
    #[arg(long, default_value_t = 0.0, value_parser = parse_temperature)]
    pub temperature: f32,

    /// Override max_turns for every task (defaults to task.toml's max_turns)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub max_turns: Option<u32>,

    /// Per-trial subprocess timeout in seconds
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..))]
    pub trial_timeout: u64,

    /// Minimum required overall pass rate percentage (0.0..=100.0); exits 1 if missed
    #[arg(long, value_parser = parse_threshold)]
    pub threshold: Option<f64>,

    /// JSONL output file path (defaults to evals/results/<timestamp>-<provider>-<model>.jsonl)
    #[arg(long)]
    pub out: Option<PathBuf>,

    /// Explicit baseline JSONL file to compare results against
    #[arg(long)]
    pub baseline: Option<PathBuf>,

    /// Path to a user config TOML file (replaces ~/.config/capy/config.toml)
    #[arg(long)]
    pub config: Option<PathBuf>,

    /// Path to a TuningOverlay TOML file forwarded to every eval trial
    #[arg(long, value_name = "PATH")]
    pub overlay: Option<PathBuf>,

    /// Context strategy override for project-memory eval fixtures: compact or reset
    #[arg(long, value_enum)]
    pub context_strategy: Option<CliContextStrategy>,

    /// Context window override in tokens for eval trials (overrides task.toml and user config)
    #[arg(long, value_parser = clap::value_parser!(u32).range(1024..))]
    pub context_window: Option<u32>,

    /// Disable the Evaluator role during project-mode eval trials (for ablation evals)
    #[arg(long)]
    pub no_evaluator: bool,

    /// Disable sprint contract negotiation during project-mode eval trials
    #[arg(long)]
    pub no_contracts: bool,

    /// Disable the Planner role during eval trials
    #[arg(long)]
    pub no_planner: bool,

    /// Override the Evaluator role model during project-mode eval trials
    #[arg(long, value_name = "MODEL")]
    pub evaluator_model: Option<String>,

    /// Number of parallel attempts per trial passed to `capy -p --attempts N`
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    pub attempts: u32,

    /// Maximum concurrent active worktrees when `--attempts > 1`
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub concurrency: Option<u32>,

    /// Maximum concurrent in-flight model requests when `--attempts > 1`
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub model_concurrency: Option<u32>,

    /// Diversity strategy for `--attempts > 1`: both, temp, prompt, or none
    #[arg(long, default_value = "both", value_parser = capy_harness::parallel::DiversityMode::parse)]
    pub diversity: capy_harness::parallel::DiversityMode,

    /// Wait for all attempts instead of early-cancelling on first passing check
    #[arg(long)]
    pub wait_all: bool,

    /// Share Cargo `CARGO_TARGET_DIR` across worktrees when `--attempts > 1`
    #[arg(long)]
    pub shared_target: bool,

    /// Code intelligence ablation mode: off, treesitter (repo map + AST tools), or full (+ LSP)
    #[arg(long, value_enum)]
    pub codeintel: Option<CliCodeIntelMode>,

    /// Re-run check_command twice on the same final workspace tree to flag nondeterministic checks
    #[arg(long)]
    pub verify_checks: bool,

    /// Disable saving per-trial stream-json transcript files alongside the results JSONL
    #[arg(long)]
    pub no_transcripts: bool,
}

#[derive(Subcommand, Debug, Clone)]
pub enum EvalSubcommand {
    /// Compare two saved eval JSONL files offline (no model needed)
    Compare {
        /// Baseline eval JSONL file
        baseline: PathBuf,
        /// Current eval JSONL file
        current: PathBuf,
        /// Primary metric for the paired verdict (pass@1, pass@k, pass@<N>, all@k, all@<N>)
        #[arg(long, default_value = "pass@1", value_parser = capy_eval::compare_stats::CompareMetric::parse)]
        metric: capy_eval::compare_stats::CompareMetric,
    },
    /// Analyze flaky tasks and failure taxonomy from a saved eval JSONL file
    Analyze {
        /// Saved eval JSONL file to analyze
        results: PathBuf,
        /// Also ask a judge model to cluster failed transcripts into root-cause themes
        #[arg(long)]
        llm_cluster: bool,
        /// Model provider override for --llm-cluster
        #[arg(long, value_enum)]
        provider: Option<CliProvider>,
        /// Provider API base URL override for --llm-cluster
        #[arg(short, long)]
        endpoint: Option<String>,
        /// Model name override for --llm-cluster
        #[arg(short, long)]
        model: Option<String>,
        /// Path to user config TOML file (for --llm-cluster)
        #[arg(long)]
        config: Option<PathBuf>,
    },
    /// Verify (or generate with --write) the train/held-out split manifest and content hashes
    SplitVerify {
        /// Split manifest path
        #[arg(long, default_value = "evals/split.toml")]
        manifest: PathBuf,
        /// Training suite directory (used when --write is set or checked against manifest)
        #[arg(long, default_value = "evals/train")]
        train: PathBuf,
        /// Held-out suite directory (used when --write is set)
        #[arg(long, default_value = "evals/held-out")]
        held_out: PathBuf,
        /// Generate or refresh the manifest from train/ and held-out/ after checking disjointness
        #[arg(long)]
        write: bool,
    },
    /// Run a budgeted self-tuning loop on train/ (strictly isolated from held-out/)
    Tune(Box<tune::TuneArgs>),
}

fn parse_threshold(raw: &str) -> Result<f64, String> {
    let val: f64 = raw
        .parse()
        .map_err(|_| format!("invalid threshold `{raw}` (expected 0.0..=100.0)"))?;
    if !val.is_finite() || !(0.0..=100.0).contains(&val) {
        return Err(format!(
            "threshold must be between 0.0 and 100.0, got {val}"
        ));
    }
    Ok(val)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckFile {
    pub src: String,
    pub dst: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskMode {
    Single,
    Project,
    LongRun,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskManifest {
    pub name: String,
    #[serde(default)]
    pub mode: Option<TaskMode>,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    pub allow_writes: bool,
    #[serde(default)]
    pub allow_run: Vec<Vec<String>>,
    #[serde(default = "default_task_max_turns")]
    pub max_turns: u32,
    #[serde(default)]
    pub forbid_edits: bool,
    #[serde(default)]
    pub check_files: Vec<CheckFile>,
    #[serde(default)]
    pub check_command: Option<Vec<String>>,
    #[serde(default)]
    pub answer_must_contain: Vec<String>,
    #[serde(default)]
    pub context_window: Option<u32>,
    #[serde(default)]
    pub max_resets: Option<u32>,
    #[serde(default)]
    pub max_duration: Option<String>,
    #[serde(default)]
    pub max_feature_duration: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<u64>,
    /// Public verification command passed as `--check` when running `capy-eval --attempts > 1`.
    #[serde(default)]
    pub parallel_check: Option<String>,
}

fn default_task_max_turns() -> u32 {
    15
}

#[derive(Debug, Clone)]
pub struct LoadedTask {
    pub dir: PathBuf,
    pub manifest: TaskManifest,
    pub is_project_mode: bool,
    pub mode: TaskMode,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MalformedCounts {
    pub bad_json: u64,
    pub unknown_tool: u64,
    pub schema_mismatch: u64,
    pub faked_call: u64,
    pub truncated: u64,
}

impl MalformedCounts {
    pub fn total(&self) -> u64 {
        self.bad_json + self.unknown_tool + self.schema_mismatch + self.faked_call + self.truncated
    }

    pub fn add_assign(&mut self, other: &Self) {
        self.bad_json += other.bad_json;
        self.unknown_tool += other.unknown_tool;
        self.schema_mismatch += other.schema_mismatch;
        self.faked_call += other.faked_call;
        self.truncated += other.truncated;
    }

    pub fn top_category(&self) -> Option<&'static str> {
        let pairs = [
            ("bad_json", self.bad_json),
            ("unknown_tool", self.unknown_tool),
            ("schema_mismatch", self.schema_mismatch),
            ("faked_call", self.faked_call),
            ("truncated", self.truncated),
        ];
        pairs
            .into_iter()
            .filter(|(_, c)| *c > 0)
            .max_by_key(|(_, c)| *c)
            .map(|(name, _)| name)
    }
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn is_zero_u64(v: &u64) -> bool {
    *v == 0
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

fn is_false(v: &bool) -> bool {
    !*v
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalHeader {
    pub schema_version: u32,
    pub timestamp: String,
    pub provider: String,
    pub model: String,
    pub endpoint: String,
    pub temperature: f32,
    pub runs_per_task: u32,
    pub suite: String,
    pub response_format: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_strategy: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_evaluator: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub use_sprint_contracts: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evaluator_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attempts: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub codeintel_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub k_values: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalTrial {
    pub task: String,
    pub run: u32,
    pub passed: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub turns: u32,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: Option<f64>,
    pub wall_ms: u64,
    pub tool_calls: u64,
    pub malformed: MalformedCounts,
    pub failure_reason: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub resets: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reorientation_turns: u32,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub reorientation_tokens: u64,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub early_wrap_ups: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_passed: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_total: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_per_hour: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_per_million_tokens: Option<f64>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub skipped_features: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub flaky_checks: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_telemetry: Option<capy_harness::parallel::PrefillTelemetry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub edit_failures: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub same_file_edit_failures: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub policy_denials: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modified_files: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub check_stderr_tail: Option<String>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub check_flaky: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    pub forbid_edits: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transcript_path: Option<String>,
}

impl EvalTrial {
    pub fn to_diagnostic(&self) -> capy_eval::analyze::TrialDiagnostic {
        capy_eval::analyze::TrialDiagnostic {
            task: self.task.clone(),
            run: self.run,
            passed: self.passed,
            timed_out: self.timed_out,
            status: self.status.clone(),
            malformed_total: self.malformed.total(),
            edit_failures: self.edit_failures,
            same_file_edit_failures: self.same_file_edit_failures,
            policy_denials: self.policy_denials,
            modified_files: self.modified_files.clone(),
            forbid_edits: self.forbid_edits
                || self
                    .failure_reason
                    .as_deref()
                    .is_some_and(|r| r.contains("forbid_edits")),
            failure_reason: self.failure_reason.clone(),
            check_stderr_tail: self.check_stderr_tail.clone(),
            check_flaky: self.check_flaky,
            transcript_path: self.transcript_path.clone(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskSummary {
    pub task: String,
    pub passed: u32,
    pub total: u32,
    pub pass_rate: f64,
    pub avg_turns: f64,
    pub avg_tokens: f64,
    pub avg_wall_ms: f64,
    pub total_tool_calls: u64,
    pub malformed: MalformedCounts,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub avg_resets: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub avg_reorientation_pct: f64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_early_wrap_ups: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_features_passed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_features_total: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_features_per_hour: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_features_per_million_tokens: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "capy_eval::stats::u32_map_serde"
    )]
    pub pass_at_k: BTreeMap<u32, f64>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "capy_eval::stats::u32_map_serde"
    )]
    pub all_at_k: BTreeMap<u32, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSummary {
    pub tasks: Vec<TaskSummary>,
    pub overall_passed: u32,
    pub overall_total: u32,
    pub overall_pass_rate: f64,
    pub total_tool_calls: u64,
    pub malformed: MalformedCounts,
    pub malformed_rate: f64,
    pub response_format: bool,
    pub total_wall_ms: u64,
    pub total_cost_usd: Option<f64>,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_resets: u64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub avg_reorientation_pct: f64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_early_wrap_ups: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_features_passed: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub total_features_total: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_features_per_hour: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_features_per_million_tokens: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "capy_eval::stats::u32_map_serde"
    )]
    pub pass_at_k: BTreeMap<u32, f64>,
    #[serde(
        default,
        skip_serializing_if = "BTreeMap::is_empty",
        with = "capy_eval::stats::u32_map_serde"
    )]
    pub all_at_k: BTreeMap<u32, f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum EvalRecord {
    Header(EvalHeader),
    Trial(EvalTrial),
    Summary(EvalSummary),
}

pub async fn run_command(args: EvalArgs, cwd: &Path) -> Result<u8> {
    match args.subcommand {
        Some(EvalSubcommand::Compare {
            baseline,
            current,
            metric,
        }) => {
            let base_run = compare::load_eval_run(&baseline)?;
            let curr_run = compare::load_eval_run(&current)?;
            let cmp = compare::compare_runs_with_metric(&base_run, &curr_run, metric);
            print!("{}", compare::format_comparison(&cmp));
            println!(
                "\n3a. Go/no-go row:\n{}",
                compare::format_go_no_go_row(&curr_run.header, &curr_run.summary)
            );
            return Ok(exit::EXIT_OK);
        }
        Some(EvalSubcommand::Analyze {
            results,
            llm_cluster,
            provider,
            endpoint,
            model,
            config: config_path,
        }) => {
            return run_analyze_command(
                &results,
                llm_cluster,
                provider,
                endpoint,
                model,
                config_path.as_deref(),
                cwd,
            )
            .await;
        }
        Some(EvalSubcommand::SplitVerify {
            manifest,
            train,
            held_out,
            write,
        }) => {
            if write {
                let train_abs = if train.is_absolute() {
                    train.clone()
                } else {
                    cwd.join(&train)
                };
                let held_abs = if held_out.is_absolute() {
                    held_out.clone()
                } else {
                    cwd.join(&held_out)
                };
                let generated = capy_eval::split::generate_manifest(
                    &train_abs,
                    &held_abs,
                    &train.to_string_lossy(),
                    &held_out.to_string_lossy(),
                )?;
                let rendered = toml::to_string_pretty(&generated)?;
                let manifest_abs = if manifest.is_absolute() {
                    manifest.clone()
                } else {
                    cwd.join(&manifest)
                };
                if let Some(parent) = manifest_abs.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&manifest_abs, rendered).with_context(|| {
                    format!("failed to write split manifest {}", manifest_abs.display())
                })?;
                println!(
                    "Wrote split manifest {} ({} train, {} held-out; 0 overlaps).",
                    manifest.display(),
                    generated.train.len(),
                    generated.held_out.len()
                );
                return Ok(exit::EXIT_OK);
            }
            let manifest_abs = if manifest.is_absolute() {
                manifest.clone()
            } else {
                cwd.join(&manifest)
            };
            let verified = capy_eval::split::verify_split(&manifest_abs, cwd, Some(&train))?;
            println!(
                "Split verified: {} train, {} held-out (0 overlaps, all hashes match {}).",
                verified.train_count,
                verified.held_out_count,
                manifest.display()
            );
            return Ok(exit::EXIT_OK);
        }
        Some(EvalSubcommand::Tune(tune_args)) => {
            return tune::run_tune_command(*tune_args, cwd).await;
        }
        None => {}
    }

    let tasks = load_suite(&args.suite, args.task.as_deref())?;

    let loaded_cfg = config::load(cwd, args.config.as_deref())?;
    let mut app_config = loaded_cfg.config;
    let v2_layer = (args.no_evaluator || args.no_contracts || args.no_planner).then_some(
        config::PartialV2Config {
            use_planner: args.no_planner.then_some(false),
            use_evaluator: args.no_evaluator.then_some(false),
            use_sprint_contracts: args.no_contracts.then_some(false),
            ..config::PartialV2Config::default()
        },
    );
    let roles_layer = args.evaluator_model.as_ref().map(|m| config::RolesConfig {
        evaluator: config::RoleConfig {
            model: Some(m.clone()),
            ..config::RoleConfig::default()
        },
        ..config::RolesConfig::default()
    });
    app_config.apply_cli(PartialConfig {
        provider: args.provider.map(Into::into),
        endpoint: args.endpoint.clone(),
        model: args.model.clone(),
        v2: v2_layer,
        roles: roles_layer,
        ..PartialConfig::default()
    });
    app_config.validate()?;
    // Fail fast (exit 2) on missing API keys or disabled features before creating output files.
    let _ = crate::build_provider(&app_config, false)?;

    let provider_kind = app_config.provider;
    let provider_name = crate::provider_kind_name(provider_kind).to_string();
    let model = app_config
        .resolved_model()
        .expect("validate ensures model is set")
        .to_string();
    let endpoint = app_config.resolved_endpoint().to_string();

    let now = OffsetDateTime::now_utc();
    let timestamp = now.format(&Rfc3339).unwrap_or_else(|_| "unknown".into());
    let out_path = match &args.out {
        Some(p) => p.clone(),
        None => default_output_path(&now, &provider_name, &model),
    };
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create results directory {}", parent.display()))?;
    }

    let k_values = match &args.k {
        Some(ks) => {
            if let Some(&bad_k) = ks.iter().find(|&&k| k > args.runs) {
                return Err(UsageError::new(format!(
                    "--k value {bad_k} exceeds --runs {}",
                    args.runs
                ))
                .into());
            }
            ks.clone()
        }
        None => capy_eval::stats::default_k_values(args.runs),
    };
    if args.runs > 1 && args.temperature == 0.0 {
        eprintln!(
            "note: running {} trials/task at --temperature 0.0; greedy decoding has low variance (pass@k/all@k are most informative with temperature > 0)",
            args.runs
        );
    }

    let resolved_overlay = match &args.overlay {
        Some(p) => {
            let abs = if p.is_absolute() {
                p.clone()
            } else {
                cwd.join(p)
            };
            capy_eval::overlay::TuningOverlay::load(&abs)
                .map_err(|e| UsageError::new(e.to_string()))?;
            Some(abs.canonicalize().unwrap_or(abs))
        }
        None => None,
    };

    let strategy_label = args.context_strategy.map(|s| match s {
        CliContextStrategy::Compact => "compact".to_string(),
        CliContextStrategy::Reset => "reset".to_string(),
    });
    let codeintel_label = args.codeintel.map(|m| match m {
        CliCodeIntelMode::Off => "off".to_string(),
        CliCodeIntelMode::Treesitter => "treesitter".to_string(),
        CliCodeIntelMode::Full => "full".to_string(),
    });
    let eval_role_model = app_config
        .v2
        .use_evaluator
        .then(|| app_config.resolve_role(config::RoleKind::Evaluator).model);
    let header = EvalHeader {
        schema_version: EVAL_SCHEMA_VERSION,
        timestamp,
        provider: provider_name.clone(),
        model: model.clone(),
        endpoint: endpoint.clone(),
        temperature: args.temperature,
        runs_per_task: args.runs,
        suite: args.suite.display().to_string(),
        response_format: false,
        context_strategy: strategy_label,
        context_window: args.context_window,
        use_evaluator: Some(app_config.v2.use_evaluator),
        use_sprint_contracts: Some(app_config.v2.use_sprint_contracts),
        evaluator_model: eval_role_model,
        attempts: (args.attempts > 1 && tasks.iter().any(|t| t.mode == TaskMode::Single))
            .then_some(args.attempts),
        codeintel_mode: codeintel_label,
        k_values: k_values.clone(),
        overlay: args.overlay.as_ref().map(|p| p.display().to_string()),
    };

    let out_file = File::create(&out_path)
        .with_context(|| format!("failed to create eval output {}", out_path.display()))?;
    let mut writer = BufWriter::new(out_file);
    write_record(&mut writer, &EvalRecord::Header(header.clone()))?;

    let transcripts_dir = (!args.no_transcripts).then(|| transcripts_dir_for_results(&out_path));
    let exe = resolve_capy_exe(args.capy_bin.as_deref(), cwd)?;
    let runner = Arc::new(TrialRunner {
        exe,
        provider_kind,
        endpoint: endpoint.clone(),
        model: model.clone(),
        temperature: args.temperature,
        trial_timeout_secs: args.trial_timeout,
        app_config: app_config.clone(),
        context_strategy: args.context_strategy,
        context_window_override: args.context_window,
        attempts: args.attempts,
        concurrency: args.concurrency,
        model_concurrency: args.model_concurrency,
        diversity: args.diversity,
        wait_all: args.wait_all,
        shared_target: args.shared_target,
        codeintel_mode: args.codeintel,
        verify_checks: args.verify_checks,
        transcripts_dir,
        overlay_path: resolved_overlay,
    });
    let trials = execute_trials_batch(
        runner,
        &tasks,
        1,
        args.runs,
        args.max_turns,
        args.trial_concurrency as usize,
        |trial| write_record(&mut writer, &EvalRecord::Trial(trial.clone())),
    )
    .await?;

    let summary = summarize_trials_with_k(&trials, false, &k_values);
    write_record(&mut writer, &EvalRecord::Summary(summary.clone()))?;
    drop(writer);

    print!("{}", format_run_report(&header, &summary, &out_path));
    if let Some(attempts) = header.attempts
        && let Some(agg) = aggregate_prefill_telemetry(&trials)
    {
        let date = header.timestamp.get(..10).unwrap_or("2026-12-27");
        let row = agg.format_go_nogo_row(
            date,
            &header.model,
            &header.provider,
            attempts as usize,
            &format!(
                "capy-eval suite={}, pass={:.1}% ({}/{})",
                header.suite,
                summary.overall_pass_rate,
                summary.overall_passed,
                summary.overall_total
            ),
        );
        println!("\nParallel attempts prefill telemetry (3a. Go no-go data.md):");
        println!("{row}");
    }

    let baseline_path = args.baseline.clone().or_else(|| {
        out_path
            .parent()
            .and_then(|dir| compare::find_previous_run(dir, &out_path))
    });
    if let Some(base_path) = baseline_path {
        match compare::load_eval_run(&base_path) {
            Ok(base_run) => {
                let current_run = compare::LoadedEvalRun {
                    path: out_path.clone(),
                    header: header.clone(),
                    summary: summary.clone(),
                };
                let cmp = compare::compare_runs(&base_run, &current_run);
                println!("\n{}", compare::format_comparison(&cmp));
            }
            Err(err) => {
                eprintln!(
                    "warning: could not load baseline {}: {err:#}",
                    base_path.display()
                );
            }
        }
    }

    if let Some(threshold) = args.threshold
        && summary.overall_pass_rate + 1e-9 < threshold
    {
        eprintln!(
            "Eval failed threshold: {:.1}% < {:.1}%",
            summary.overall_pass_rate, threshold
        );
        return Ok(exit::EXIT_ERROR);
    }

    Ok(exit::EXIT_OK)
}

async fn run_analyze_command(
    results_path: &Path,
    llm_cluster: bool,
    provider: Option<CliProvider>,
    endpoint: Option<String>,
    model: Option<String>,
    config_path: Option<&Path>,
    cwd: &Path,
) -> Result<u8> {
    let (_run, trials) = compare::load_eval_run_with_trials(results_path)?;
    let diagnostics: Vec<capy_eval::analyze::TrialDiagnostic> =
        trials.iter().map(EvalTrial::to_diagnostic).collect();
    let report = capy_eval::analyze::analyze_trials(&diagnostics);
    print!("{}", capy_eval::analyze::format_analyze_report(&report));

    if llm_cluster && !report.classified_failures.is_empty() {
        let mut app_config = config::load(cwd, config_path)?.config;
        app_config.apply_cli(PartialConfig {
            provider: provider.map(Into::into),
            endpoint,
            model,
            ..PartialConfig::default()
        });
        app_config.validate()?;
        let prov = crate::build_provider(&app_config, false)?;

        let excerpts = build_llm_failure_excerpts(&trials, &report, 12);
        let prompt = capy_eval::analyze::build_llm_cluster_prompt(&excerpts);
        let messages = vec![
            Message::System(
                "You analyze coding-agent evaluation failures and output concise JSON clusters."
                    .into(),
            ),
            Message::User(prompt),
        ];
        let reply = prov
            .chat_stream(
                &messages,
                &[],
                ChatOptions {
                    temperature: Some(0.0),
                    ..ChatOptions::default()
                },
                None,
            )
            .await
            .map_err(|e| anyhow::anyhow!("LLM clustering call failed: {e}"))?;
        let raw = reply.text.unwrap_or_default();
        let clusters = capy_eval::analyze::parse_llm_clusters(&raw)
            .map_err(|e| anyhow::anyhow!("failed to parse LLM clusters: {e}"))?;

        println!(
            "\nLLM root-cause clusters ({}/{}):",
            prov.name(),
            prov.model()
        );
        for (idx, c) in clusters.iter().enumerate() {
            let ev: Vec<String> = c
                .evidence
                .iter()
                .map(|e| format!("{}#run{}", e.task, e.run))
                .collect();
            println!(
                "  {}. {} — {}\n     evidence: {}",
                idx + 1,
                c.theme,
                c.summary,
                ev.join(", ")
            );
        }
    }

    Ok(exit::EXIT_OK)
}

pub fn build_llm_failure_excerpts(
    trials: &[EvalTrial],
    report: &capy_eval::analyze::AnalyzeReport,
    max_items: usize,
) -> Vec<capy_eval::analyze::LlmFailureExcerpt> {
    let mut trial_map: HashMap<(&str, u32), &EvalTrial> = HashMap::new();
    for t in trials {
        trial_map.insert((t.task.as_str(), t.run), t);
    }
    report
        .classified_failures
        .iter()
        .take(max_items)
        .map(|cf| {
            let trial = trial_map.get(&(cf.task.as_str(), cf.run)).copied();
            let transcript_excerpt = trial
                .and_then(|t| t.transcript_path.as_deref())
                .and_then(|p| fs::read_to_string(p).ok())
                .map(|raw| summarize_transcript_excerpt(&raw, 1_200))
                .unwrap_or_default();
            capy_eval::analyze::LlmFailureExcerpt {
                task: cf.task.clone(),
                run: cf.run,
                bucket: cf.bucket.as_str().to_string(),
                failure_reason: trial
                    .and_then(|t| t.failure_reason.clone())
                    .unwrap_or_else(|| cf.detail.clone()),
                stderr_excerpt: trial
                    .and_then(|t| t.check_stderr_tail.clone())
                    .map(|s| tail_chars(&s, 500))
                    .unwrap_or_default(),
                transcript_excerpt,
            }
        })
        .collect()
}

pub fn summarize_transcript_excerpt(ndjson: &str, max_chars: usize) -> String {
    let mut lines = Vec::new();
    for raw in ndjson.lines() {
        let Ok(ev) = serde_json::from_str::<StreamJsonEvent>(raw.trim()) else {
            continue;
        };
        match ev {
            StreamJsonEvent::ToolCallStarted { name, .. } => {
                lines.push(format!("call:{name}"));
            }
            StreamJsonEvent::ToolResult {
                name,
                content,
                is_error,
                ..
            } if is_error => {
                lines.push(format!("err:{name}: {}", tail_chars(&content, 160)));
            }
            StreamJsonEvent::Result(res) => {
                if let Some(err) = res.error {
                    lines.push(format!("result_err: {}", tail_chars(&err, 200)));
                } else if let Some(ans) = res.answer {
                    lines.push(format!("answer: {}", tail_chars(&ans, 200)));
                }
            }
            _ => {}
        }
    }
    tail_chars(&lines.join("\n"), max_chars)
}

pub(crate) fn resolve_capy_exe(explicit: Option<&Path>, cwd: &Path) -> Result<PathBuf> {
    let resolve_candidate = |p: PathBuf| -> PathBuf {
        if !p.is_absolute() && p.components().count() > 1 {
            let joined = cwd.join(&p);
            joined.canonicalize().unwrap_or(joined)
        } else {
            p
        }
    };
    if let Some(p) = explicit {
        return Ok(resolve_candidate(p.to_path_buf()));
    }
    if let Ok(env_path) = std::env::var("CAPY_BIN")
        && !env_path.trim().is_empty()
    {
        return Ok(resolve_candidate(PathBuf::from(env_path)));
    }
    let bin_name = format!("capy{}", std::env::consts::EXE_SUFFIX);
    if let Ok(curr) = std::env::current_exe()
        && let Some(dir) = curr.parent()
    {
        let sibling = dir.join(&bin_name);
        if sibling.is_file() {
            return Ok(sibling);
        }
    }
    Ok(PathBuf::from(bin_name))
}

fn default_output_path(now: &OffsetDateTime, provider: &str, model: &str) -> PathBuf {
    let ts = format!(
        "{:04}{:02}{:02}-{:02}{:02}{:02}",
        now.year(),
        u8::from(now.month()),
        now.day(),
        now.hour(),
        now.minute(),
        now.second(),
    );
    let safe_model: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect();
    PathBuf::from(format!("evals/results/{ts}-{provider}-{safe_model}.jsonl"))
}

pub(crate) fn write_record(writer: &mut BufWriter<File>, rec: &EvalRecord) -> Result<()> {
    serde_json::to_writer(&mut *writer, rec)?;
    writeln!(writer)?;
    writer.flush()?;
    Ok(())
}

pub(crate) async fn execute_trials_batch<F>(
    runner: Arc<TrialRunner>,
    tasks: &[LoadedTask],
    run_start: u32,
    run_end: u32,
    max_turns_override: Option<u32>,
    concurrency: usize,
    mut on_trial: F,
) -> Result<Vec<EvalTrial>>
where
    F: FnMut(&EvalTrial) -> Result<()>,
{
    if run_start > run_end || tasks.is_empty() {
        return Ok(Vec::new());
    }
    let runs_in_batch = (run_end - run_start + 1) as usize;
    let total_trials = tasks.len() * runs_in_batch;

    if concurrency <= 1 {
        let mut trials = Vec::with_capacity(total_trials);
        let mut trial_idx = 0usize;
        for task in tasks {
            for run_num in run_start..=run_end {
                trial_idx += 1;
                eprint!(
                    "[{trial_idx}/{total_trials}] {} (run {run_num}/{run_end}) ... ",
                    task.manifest.name
                );
                let _ = std::io::stderr().flush();
                let trial = runner
                    .run_single_trial(
                        task,
                        run_num,
                        max_turns_override.unwrap_or(task.manifest.max_turns),
                    )
                    .await?;
                let status_label = if trial.passed { "PASS" } else { "FAIL" };
                eprintln!(
                    "{status_label} ({} turns, {:.1}s){}",
                    trial.turns,
                    trial.wall_ms as f64 / 1000.0,
                    trial
                        .failure_reason
                        .as_deref()
                        .map(|r| format!(" — {r}"))
                        .unwrap_or_default()
                );
                on_trial(&trial)?;
                trials.push(trial);
            }
        }
        return Ok(trials);
    }

    let mut set: JoinSet<Result<(usize, EvalTrial)>> = JoinSet::new();
    let mut indexed = Vec::with_capacity(total_trials);
    let mut order = 0usize;
    let mut done = 0usize;

    for task in tasks {
        for run_num in run_start..=run_end {
            if set.len() >= concurrency
                && let Some(joined) = set.join_next().await
            {
                let (slot, trial) = joined.context("eval trial worker panicked")??;
                done += 1;
                print_completed_trial(done, total_trials, run_end, &trial);
                on_trial(&trial)?;
                indexed.push((slot, trial));
            }
            let runner_clone = Arc::clone(&runner);
            let task_clone = task.clone();
            let max_turns = max_turns_override.unwrap_or(task.manifest.max_turns);
            let slot = order;
            order += 1;
            set.spawn(async move {
                let trial = runner_clone
                    .run_single_trial(&task_clone, run_num, max_turns)
                    .await?;
                Ok((slot, trial))
            });
        }
    }

    while let Some(joined) = set.join_next().await {
        let (slot, trial) = joined.context("eval trial worker panicked")??;
        done += 1;
        print_completed_trial(done, total_trials, run_end, &trial);
        on_trial(&trial)?;
        indexed.push((slot, trial));
    }
    indexed.sort_by_key(|(slot, _)| *slot);
    Ok(indexed.into_iter().map(|(_, t)| t).collect())
}

fn print_completed_trial(done: usize, total_trials: usize, run_end: u32, trial: &EvalTrial) {
    let status_label = if trial.passed { "PASS" } else { "FAIL" };
    eprintln!(
        "[{done}/{total_trials}] {} (run {}/{run_end}) ... {status_label} ({} turns, {:.1}s){}",
        trial.task,
        trial.run,
        trial.turns,
        trial.wall_ms as f64 / 1000.0,
        trial
            .failure_reason
            .as_deref()
            .map(|r| format!(" — {r}"))
            .unwrap_or_default()
    );
}

pub fn load_suite(suite_dir: &Path, filter_task: Option<&str>) -> Result<Vec<LoadedTask>> {
    if !suite_dir.is_dir() {
        return Err(UsageError::new(format!(
            "eval suite directory not found: {}",
            suite_dir.display()
        ))
        .into());
    }

    let mut tasks = Vec::new();
    for entry in fs::read_dir(suite_dir)
        .with_context(|| format!("failed to read suite directory {}", suite_dir.display()))?
    {
        let entry = entry?;
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let manifest_path = dir.join("task.toml");
        if !manifest_path.is_file() {
            continue;
        }
        let raw = fs::read_to_string(&manifest_path)
            .with_context(|| format!("failed to read {}", manifest_path.display()))?;
        let manifest: TaskManifest = toml::from_str(&raw)
            .with_context(|| format!("invalid manifest {}", manifest_path.display()))?;
        let repo_dir = dir.join("repo");
        if !repo_dir.is_dir() {
            return Err(UsageError::new(format!(
                "eval task `{}` is missing repo/ directory at {}",
                manifest.name,
                dir.display()
            ))
            .into());
        }
        let features_path = repo_dir.join(capy_harness::features::FEATURES_REL_PATH);
        let has_features = features_path.is_file();
        let mode = match manifest.mode {
            Some(explicit) => explicit,
            None if has_features => {
                let count = capy_harness::features::load_features(&features_path)
                    .map(|l| l.features.len())
                    .unwrap_or(1);
                if count > 1 {
                    TaskMode::LongRun
                } else {
                    TaskMode::Project
                }
            }
            None => TaskMode::Single,
        };
        let is_project_mode = matches!(mode, TaskMode::Project | TaskMode::LongRun);
        if !is_project_mode && manifest.prompt.trim().is_empty() {
            return Err(UsageError::new(format!(
                "eval task `{}` must specify a non-empty `prompt` (or include repo/.capy/features.json for project mode)",
                manifest.name
            ))
            .into());
        }
        tasks.push(LoadedTask {
            dir,
            manifest,
            is_project_mode,
            mode,
        });
    }

    tasks.sort_by(|a, b| a.manifest.name.cmp(&b.manifest.name));

    if let Some(wanted) = filter_task {
        tasks.retain(|t| t.manifest.name == wanted);
        if tasks.is_empty() {
            return Err(UsageError::new(format!(
                "no task named `{wanted}` found in {}",
                suite_dir.display()
            ))
            .into());
        }
    } else if tasks.is_empty() {
        return Err(UsageError::new(format!(
            "no eval tasks (task.toml) found in {}",
            suite_dir.display()
        ))
        .into());
    }

    Ok(tasks)
}

#[derive(Serialize)]
struct TrialProviderSettings<'a> {
    endpoint: &'a str,
    model: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
}

#[derive(Serialize)]
struct TrialV2Config {
    use_planner: bool,
    use_evaluator: bool,
    use_sprint_contracts: bool,
}

#[derive(Serialize)]
struct TrialRoleEntry<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a str>,
}

#[derive(Serialize)]
struct TrialRolesConfig<'a> {
    evaluator: TrialRoleEntry<'a>,
}

#[derive(Serialize)]
struct TrialConfigFile<'a> {
    provider: &'a str,
    endpoint: &'a str,
    model: &'a str,
    max_turns: u32,
    timeout_secs: u64,
    show_reasoning: bool,
    context_window: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    reserve_output_tokens: Option<u32>,
    compact_threshold_pct: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    context_strategy: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_resets: Option<u32>,
    providers: BTreeMap<&'a str, TrialProviderSettings<'a>>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pricing: &'a BTreeMap<String, ModelPrice>,
    permissions: TrialPermissions<'a>,
    v2: TrialV2Config,
    codeintel: &'a capy_core::config::CodeIntelConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    roles: Option<TrialRolesConfig<'a>>,
}

#[derive(Serialize)]
struct TrialPermissions<'a> {
    allow_run: &'a [Vec<String>],
}

#[derive(Clone)]
pub(crate) struct TrialRunner {
    pub(crate) exe: PathBuf,
    pub(crate) provider_kind: ProviderKind,
    pub(crate) endpoint: String,
    pub(crate) model: String,
    pub(crate) temperature: f32,
    pub(crate) trial_timeout_secs: u64,
    pub(crate) app_config: AppConfig,
    pub(crate) context_strategy: Option<CliContextStrategy>,
    pub(crate) context_window_override: Option<u32>,
    pub(crate) attempts: u32,
    pub(crate) concurrency: Option<u32>,
    pub(crate) model_concurrency: Option<u32>,
    pub(crate) diversity: capy_harness::parallel::DiversityMode,
    pub(crate) wait_all: bool,
    pub(crate) shared_target: bool,
    pub(crate) codeintel_mode: Option<CliCodeIntelMode>,
    pub(crate) verify_checks: bool,
    pub(crate) transcripts_dir: Option<PathBuf>,
    pub(crate) overlay_path: Option<PathBuf>,
}

impl TrialRunner {
    fn effective_context_window(&self, task: &LoadedTask) -> u32 {
        self.context_window_override
            .or(task.manifest.context_window)
            .unwrap_or(self.app_config.context_window)
    }

    fn build_trial_config<'a>(
        &'a self,
        task: &'a LoadedTask,
        max_turns: u32,
    ) -> TrialConfigFile<'a> {
        let provider_name = crate::provider_kind_name(self.provider_kind);
        let mut providers = BTreeMap::new();
        providers.insert(
            provider_name,
            TrialProviderSettings {
                endpoint: &self.endpoint,
                model: &self.model,
                max_tokens: self.app_config.providers.get(self.provider_kind).max_tokens,
            },
        );
        let context_window = self.effective_context_window(task);
        let reserve_output_tokens = self
            .app_config
            .reserve_output_tokens
            .filter(|&r| context_window.saturating_sub(r) >= 256);
        let context_strategy = self.context_strategy.map(|strat| match strat {
            CliContextStrategy::Compact => "compact",
            CliContextStrategy::Reset => "reset",
        });
        let roles = self
            .app_config
            .roles
            .evaluator
            .model
            .as_deref()
            .map(|em| TrialRolesConfig {
                evaluator: TrialRoleEntry { model: Some(em) },
            });
        TrialConfigFile {
            provider: provider_name,
            endpoint: &self.endpoint,
            model: &self.model,
            max_turns,
            timeout_secs: self.app_config.timeout_secs,
            show_reasoning: false,
            context_window,
            reserve_output_tokens,
            compact_threshold_pct: self.app_config.compact_threshold_pct,
            context_strategy,
            max_resets: task.manifest.max_resets,
            providers,
            pricing: &self.app_config.pricing,
            permissions: TrialPermissions {
                allow_run: &task.manifest.allow_run,
            },
            v2: TrialV2Config {
                use_planner: self.app_config.v2.use_planner,
                use_evaluator: self.app_config.v2.use_evaluator,
                use_sprint_contracts: self.app_config.v2.use_sprint_contracts,
            },
            codeintel: &self.app_config.codeintel,
            roles,
        }
    }

    fn build_trial_command(
        &self,
        task: &LoadedTask,
        trial_cfg_path: &Path,
        work_dir: &Path,
        cfg_home: &Path,
        data_home: &Path,
    ) -> Command {
        let mut cmd = Command::new(&self.exe);
        cmd.kill_on_drop(true);
        #[cfg(unix)]
        cmd.process_group(0);
        cmd.arg("-p")
            .arg("--config")
            .arg(trial_cfg_path)
            .arg("--provider")
            .arg(crate::provider_kind_name(self.provider_kind))
            .arg("--endpoint")
            .arg(&self.endpoint)
            .arg("--model")
            .arg(&self.model);
        let use_parallel = self.attempts > 1 && task.mode == TaskMode::Single;
        if !use_parallel
            || self.temperature > 0.0
            || self.diversity == capy_harness::parallel::DiversityMode::None
        {
            cmd.arg("--temperature").arg(self.temperature.to_string());
        }
        if task.mode != TaskMode::LongRun {
            cmd.arg("--output-format").arg("stream-json");
        }
        if let Some(win) = self
            .context_window_override
            .or(task.manifest.context_window)
        {
            cmd.arg("--context-window").arg(win.to_string());
        }
        if let Some(mode) = self.codeintel_mode {
            let label = match mode {
                CliCodeIntelMode::Off => "off",
                CliCodeIntelMode::Treesitter => "treesitter",
                CliCodeIntelMode::Full => "full",
            };
            cmd.arg("--codeintel").arg(label);
        }
        if task.manifest.allow_writes {
            cmd.arg("--allow-writes");
        }
        if let Some(ov_path) = &self.overlay_path {
            cmd.arg("--overlay").arg(ov_path);
        }
        if use_parallel {
            cmd.arg("--attempts").arg(self.attempts.to_string());
            cmd.arg("--diversity").arg(self.diversity.as_str());
            if task.manifest.allow_writes && !task.manifest.forbid_edits {
                cmd.arg("--apply");
            }
            if let Some(c) = self.concurrency {
                cmd.arg("--concurrency").arg(c.to_string());
            }
            if let Some(mc) = self.model_concurrency {
                cmd.arg("--model-concurrency").arg(mc.to_string());
            }
            if self.wait_all {
                cmd.arg("--wait-all");
            }
            if self.shared_target {
                cmd.arg("--shared-target");
            }
            if let Some(check) = derive_public_parallel_check(&task.manifest) {
                cmd.arg("--check").arg(check);
            } else {
                cmd.arg("--model-judge");
            }
        }
        match task.mode {
            TaskMode::Single => {
                cmd.arg(&task.manifest.prompt);
            }
            TaskMode::Project => {
                cmd.arg("--trust").arg("/feature");
            }
            TaskMode::LongRun => {
                cmd.arg("--trust");
                let mut slash = String::from("/run");
                if let Some(md) = task.manifest.max_duration.as_deref() {
                    slash.push_str(&format!(" --max-duration {md}"));
                    if config::parse_duration_human(md)
                        .is_ok_and(|d| d.as_secs() > config::DEFAULT_RUN_MAX_DURATION_SECS)
                    {
                        slash.push_str(" --allow-long-run");
                    }
                }
                if let Some(mfd) = task.manifest.max_feature_duration.as_deref() {
                    slash.push_str(&format!(" --max-feature-duration {mfd}"));
                }
                if let Some(mt) = task.manifest.max_tokens {
                    slash.push_str(&format!(" --max-tokens {mt}"));
                }
                cmd.arg(slash);
            }
        }
        cmd.current_dir(work_dir)
            .env("XDG_CONFIG_HOME", cfg_home)
            .env("XDG_DATA_HOME", data_home)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        // Keep only the active provider's API key in the trial child's environment.
        for (kind, env_key) in [
            (ProviderKind::Anthropic, "ANTHROPIC_API_KEY"),
            (ProviderKind::OpenAi, "OPENAI_API_KEY"),
            (ProviderKind::Gemini, "GEMINI_API_KEY"),
        ] {
            if kind != self.provider_kind {
                cmd.env_remove(env_key);
            }
        }
        cmd
    }

    async fn run_single_trial(
        &self,
        task: &LoadedTask,
        run_num: u32,
        max_turns: u32,
    ) -> Result<EvalTrial> {
        let work_dir = TempDir::new().context("failed to create trial work TempDir")?;
        let xdg_dir = TempDir::new().context("failed to create trial XDG TempDir")?;
        let cfg_home = xdg_dir.path().join("config");
        let data_home = xdg_dir.path().join("data");
        fs::create_dir_all(&cfg_home)?;
        fs::create_dir_all(&data_home)?;

        copy_dir_clean(&task.dir.join("repo"), work_dir.path())?;
        if task.is_project_mode || self.attempts > 1 {
            init_trial_git_repo(work_dir.path()).await?;
        }
        let before_snapshot = snapshot_dir(work_dir.path())?;

        let trial_cfg_path = xdg_dir.path().join("trial-config.toml");
        let trial_cfg = self.build_trial_config(task, max_turns);
        fs::write(&trial_cfg_path, toml::to_string_pretty(&trial_cfg)?)?;

        let mut cmd = self.build_trial_command(
            task,
            &trial_cfg_path,
            work_dir.path(),
            &cfg_home,
            &data_home,
        );

        let started = Instant::now();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to spawn {}", self.exe.display()))?;
        let child_pid = child.id();
        let stdout_pipe = child.stdout.take().expect("piped stdout");
        let stderr_pipe = child.stderr.take().expect("piped stderr");

        let mut stdout_task = tokio::spawn(read_pipe_bounded(stdout_pipe, MAX_EVAL_PIPE_BYTES));
        let mut stderr_task = tokio::spawn(read_pipe_bounded(stderr_pipe, MAX_EVAL_PIPE_BYTES));

        let effective_timeout_secs = if task.mode == TaskMode::LongRun {
            let task_budget_secs = task
                .manifest
                .max_duration
                .as_deref()
                .and_then(|s| config::parse_duration_human(s).ok())
                .map(|d| d.as_secs().saturating_add(120))
                .unwrap_or(0);
            self.trial_timeout_secs.max(task_budget_secs)
        } else {
            self.trial_timeout_secs
        };

        let wait_res =
            tokio::time::timeout(Duration::from_secs(effective_timeout_secs), child.wait()).await;
        let (exit_code, timed_out) = match wait_res {
            Ok(Ok(status)) => (status.code(), false),
            Ok(Err(e)) => return Err(e.into()),
            Err(_) => {
                kill_process_group(child_pid);
                let _ = child.kill().await;
                let _ = child.wait().await;
                (None, true)
            }
        };
        let wall_ms = started.elapsed().as_millis() as u64;

        let stdout_bytes = finish_pipe_task(&mut stdout_task).await;
        let _stderr_bytes = finish_pipe_task(&mut stderr_task).await;
        let stdout_str = String::from_utf8_lossy(&stdout_bytes);

        let transcript_path = if let Some(dir) = &self.transcripts_dir
            && !stdout_str.is_empty()
        {
            fs::create_dir_all(dir)
                .with_context(|| format!("failed to create transcripts dir {}", dir.display()))?;
            let fname = format!(
                "{}-run{run_num}.jsonl",
                sanitize_filename(&task.manifest.name)
            );
            let path = dir.join(fname);
            fs::write(&path, stdout_str.as_bytes())
                .with_context(|| format!("failed to write transcript {}", path.display()))?;
            Some(path.display().to_string())
        } else {
            None
        };

        let mut metrics = parse_stream_json_metrics(&stdout_str);
        let long_run_report = (task.mode == TaskMode::LongRun)
            .then(|| load_latest_run_report(work_dir.path()))
            .flatten();

        // Grade trial after capy has exited.
        let mut failure_reason: Option<String> = None;
        if timed_out {
            failure_reason = Some(format!("trial timed out after {effective_timeout_secs}s"));
        } else if exit_code != Some(0) {
            let report_stop = long_run_report
                .as_ref()
                .map(|r| r.stop_reason.display_summary());
            let err_detail = metrics
                .final_result
                .as_ref()
                .and_then(|r| r.error.as_deref())
                .or(report_stop.as_deref())
                .unwrap_or("non-zero exit");
            failure_reason = Some(format!("exit {:?}: {err_detail}", exit_code));
        }

        // 1. Diff workspace BEFORE copying hidden check_files (tracks modified_files and forbid_edits).
        let after_snapshot = snapshot_dir(work_dir.path())?;
        let modified_files = diff_snapshot_paths(&before_snapshot, &after_snapshot);
        if failure_reason.is_none()
            && task.manifest.forbid_edits
            && before_snapshot != after_snapshot
        {
            failure_reason = Some("forbid_edits violated: workspace files were modified".into());
        }

        // 2. Inject hidden check files AFTER capy exits so the agent never sees or modifies them.
        if failure_reason.is_none() {
            inject_check_files(&task.dir, work_dir.path(), &task.manifest.check_files)?;
        }

        // 3. Run check_command if specified (optionally twice when --verify-checks is set).
        let mut check_stderr_tail: Option<String> = None;
        let mut check_flaky = false;
        if failure_reason.is_none()
            && let Some(check_argv) = &task.manifest.check_command
        {
            let first = run_check_command(
                work_dir.path(),
                check_argv,
                &cfg_home,
                &data_home,
                self.app_config.sandbox.enabled,
            )
            .await?;
            if let Some(msg) = first.failure_msg {
                failure_reason = Some(msg);
            }
            check_stderr_tail = first.stderr_tail;
            if self.verify_checks {
                let second = run_check_command(
                    work_dir.path(),
                    check_argv,
                    &cfg_home,
                    &data_home,
                    self.app_config.sandbox.enabled,
                )
                .await?;
                if first.passed != second.passed {
                    check_flaky = true;
                }
            }
        }

        // 4. Verify answer_must_contain if specified.
        if failure_reason.is_none() && !task.manifest.answer_must_contain.is_empty() {
            let answer = metrics
                .final_result
                .as_ref()
                .and_then(|r| r.answer.as_deref())
                .unwrap_or("");
            let missing: Vec<&str> = task
                .manifest
                .answer_must_contain
                .iter()
                .filter(|needle| !answer.contains(needle.as_str()))
                .map(String::as_str)
                .collect();
            if !missing.is_empty() {
                failure_reason = Some(format!(
                    "answer missing required text: {}",
                    missing.join(", ")
                ));
            }
        }

        let (
            mut turns,
            mut prompt_tokens,
            mut completion_tokens,
            mut cost_usd,
            mut resets,
            reorientation_turns,
            reorientation_tokens,
            early_wrap_ups,
        ) = match &metrics.final_result {
            Some(res) => (
                res.turns,
                res.usage.prompt_tokens,
                res.usage.completion_tokens,
                res.usage.cost_usd,
                res.resets,
                res.reorientation_turns,
                res.reorientation_tokens,
                res.early_wrap_ups,
            ),
            None => (
                metrics.streamed_turns,
                metrics.streamed_prompt_tokens,
                metrics.streamed_completion_tokens,
                metrics.streamed_cost_usd,
                0,
                0,
                0,
                0,
            ),
        };

        let mut features_passed = None;
        let mut features_total = None;
        let mut features_per_hour = None;
        let mut features_per_million_tokens = None;
        let mut skipped_features = 0u32;
        let mut flaky_checks = 0u32;
        let mut stop_reason = None;

        if let Some(report) = long_run_report {
            prompt_tokens = report.summary.prompt_tokens;
            completion_tokens = report.summary.completion_tokens;
            cost_usd = report.summary.cost_usd;
            resets = report.summary.total_resets;
            turns = report.summary.total_sessions as u32;
            let passed = report.summary.passed_features as u32;
            let total = report.summary.total_features as u32;
            features_passed = Some(passed);
            features_total = Some(total);
            let wall_secs = (wall_ms as f64 / 1000.0).max(report.elapsed_secs as f64);
            features_per_hour = if wall_secs > 0.0 {
                Some(((f64::from(passed) * 3600.0 / wall_secs) * 100.0).round() / 100.0)
            } else {
                report.summary.features_per_hour
            };
            features_per_million_tokens = report.summary.features_per_million_tokens;
            skipped_features = report.summary.skipped_features as u32;
            flaky_checks = report.flaky_checks.len() as u32;
            stop_reason = Some(report.stop_reason.display_summary());
        }

        let parallel_summary = metrics
            .final_result
            .as_ref()
            .and_then(|r| r.parallel.as_ref());
        if let Some(par) = parallel_summary {
            let parallel_tool_calls: u64 =
                par.attempts.iter().map(|a| u64::from(a.tool_calls)).sum();
            let parallel_malformed: u64 = par
                .attempts
                .iter()
                .map(|a| u64::from(a.malformed_tool_calls))
                .sum();
            if metrics.total_tool_calls == 0 && parallel_tool_calls > 0 {
                metrics.total_tool_calls = parallel_tool_calls;
            }
            if metrics.malformed.total() == 0 && parallel_malformed > 0 {
                metrics.malformed.schema_mismatch = parallel_malformed;
            }
        }
        let prefill_telemetry = parallel_summary.map(|p| p.telemetry.clone());
        let status = metrics.final_result.as_ref().map(|r| {
            match r.status {
                crate::headless::RunStatus::Ok => "ok",
                crate::headless::RunStatus::MaxTurns => "max_turns",
                crate::headless::RunStatus::Error => "error",
                crate::headless::RunStatus::Cancelled => "cancelled",
            }
            .to_string()
        });

        Ok(EvalTrial {
            task: task.manifest.name.clone(),
            run: run_num,
            passed: failure_reason.is_none(),
            exit_code,
            timed_out,
            turns,
            prompt_tokens,
            completion_tokens,
            cost_usd,
            wall_ms,
            tool_calls: metrics.total_tool_calls,
            malformed: metrics.malformed,
            failure_reason,
            resets,
            reorientation_turns,
            reorientation_tokens,
            early_wrap_ups,
            features_passed,
            features_total,
            features_per_hour,
            features_per_million_tokens,
            skipped_features,
            flaky_checks,
            stop_reason,
            prefill_telemetry,
            status,
            edit_failures: metrics.edit_failures,
            same_file_edit_failures: metrics.same_file_edit_failures,
            policy_denials: metrics.policy_denials,
            modified_files,
            check_stderr_tail,
            check_flaky,
            forbid_edits: task.manifest.forbid_edits,
            transcript_path,
        })
    }
}

fn derive_public_parallel_check(manifest: &TaskManifest) -> Option<String> {
    const BARE_INTERPRETERS: &[&str] = &[
        "python", "python3", "sh", "bash", "zsh", "node", "ruby", "perl",
    ];
    if let Some(ref explicit) = manifest.parallel_check {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    for rule in &manifest.allow_run {
        let clean: Vec<&str> = rule
            .iter()
            .map(String::as_str)
            .take_while(|tok| *tok != "*")
            .collect();
        if clean.is_empty() {
            continue;
        }
        if clean.len() == 1
            && BARE_INTERPRETERS
                .iter()
                .any(|interp| clean[0].eq_ignore_ascii_case(interp))
        {
            continue;
        }
        return Some(clean.join(" "));
    }
    None
}

fn aggregate_prefill_telemetry(
    trials: &[EvalTrial],
) -> Option<capy_harness::parallel::PrefillTelemetry> {
    let mut count = 0u64;
    let mut model_calls = 0u32;
    let mut total_prompt_tokens = 0u64;
    let mut shared_prefix_sum = 0u64;
    let mut total_prefill_ms = 0u64;
    let mut total_model_ms = 0u64;

    for t in trials {
        if let Some(ref tel) = t.prefill_telemetry {
            count += 1;
            model_calls = model_calls.saturating_add(tel.model_calls);
            total_prompt_tokens = total_prompt_tokens.saturating_add(tel.total_prompt_tokens);
            shared_prefix_sum = shared_prefix_sum.saturating_add(tel.shared_prefix_tokens);
            total_prefill_ms = total_prefill_ms.saturating_add(tel.total_prefill_ms);
            total_model_ms = total_model_ms.saturating_add(tel.total_model_ms);
        }
    }

    if count == 0 {
        return None;
    }
    let prefill_share_pct = if total_model_ms > 0 {
        (total_prefill_ms as f64 / total_model_ms as f64) * 100.0
    } else {
        0.0
    };
    Some(capy_harness::parallel::PrefillTelemetry {
        model_calls,
        total_prompt_tokens,
        shared_prefix_tokens: shared_prefix_sum / count,
        total_prefill_ms,
        total_model_ms,
        prefill_share_pct,
    })
}

fn load_latest_run_report(work_dir: &Path) -> Option<capy_harness::report::RunReport> {
    let dir = work_dir.join(capy_harness::runner::REPORTS_REL_DIR);
    let entries = fs::read_dir(&dir).ok()?;
    let mut json_paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "json"))
        .collect();
    json_paths.sort();
    let newest = json_paths.pop()?;
    capy_harness::report::load_run_report(&newest).ok()
}

async fn init_trial_git_repo(work_dir: &Path) -> Result<()> {
    for args in [
        &["init"][..],
        &["config", "user.name", "Capy Eval"],
        &["config", "user.email", "eval@capy.local"],
        &["add", "-A"],
        &["commit", "--no-gpg-sign", "--no-verify", "-m", "initial"],
    ] {
        let out = Command::new("git")
            .current_dir(work_dir)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .await
            .with_context(|| format!("failed to run git {args:?} in eval trial"))?;
        if !out.status.success() {
            anyhow::bail!(
                "git {args:?} failed in eval trial: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
    Ok(())
}

struct CheckCommandOutcome {
    passed: bool,
    failure_msg: Option<String>,
    stderr_tail: Option<String>,
}

async fn run_check_command(
    work_dir: &Path,
    argv: &[String],
    cfg_home: &Path,
    data_home: &Path,
    sandbox_enabled: bool,
) -> Result<CheckCommandOutcome> {
    let Some((prog, rest)) = argv.split_first() else {
        return Ok(CheckCommandOutcome {
            passed: false,
            failure_msg: Some("empty check_command".into()),
            stderr_tail: None,
        });
    };
    let timeout = Duration::from_secs(CHECK_CMD_TIMEOUT_SECS);
    let extra_env = vec![
        (
            "XDG_CONFIG_HOME".to_string(),
            cfg_home.to_string_lossy().into_owned(),
        ),
        (
            "XDG_DATA_HOME".to_string(),
            data_home.to_string_lossy().into_owned(),
        ),
    ];

    // Run untrusted model-authored code inside the trial workspace with all cloud API keys
    // and SSH_AUTH_SOCK stripped, process-group cleanup on timeout/cancellation, and OS
    // sandboxing (network off, writes confined to `work_dir` + trial XDG dirs) when enabled.
    let exec_res = {
        #[cfg(feature = "sandbox")]
        {
            if sandbox_enabled {
                let resolved_lang = match capy_harness::verify::detect_language(work_dir) {
                    capy_harness::verify::Detection::Detected(lang, _) => {
                        Some(lang.as_str().to_string())
                    }
                    capy_harness::verify::Detection::Ambiguous(_)
                    | capy_harness::verify::Detection::Unknown => None,
                };
                let check_sandbox_cfg = capy_core::config::SandboxConfig {
                    enabled: true,
                    network: false,
                    allowed_hosts: Vec::new(),
                    allow_network_for: Vec::new(),
                    extra_writable_paths: vec![
                        cfg_home.to_string_lossy().into_owned(),
                        data_home.to_string_lossy().into_owned(),
                    ],
                    ..capy_core::config::SandboxConfig::default()
                };
                match capy_sandbox::init_sandbox(
                    work_dir,
                    &check_sandbox_cfg,
                    resolved_lang.as_deref(),
                    None,
                ) {
                    Ok(rt) => {
                        let policy = rt.policy_for_command(prog, rest, false);
                        capy_tools::exec_in_dir_sandboxed_with_env(
                            work_dir,
                            prog,
                            rest,
                            &extra_env,
                            timeout,
                            rt.sandbox(),
                            &policy,
                        )
                        .await
                    }
                    Err(_) => {
                        capy_tools::exec_in_dir_with_env(work_dir, prog, rest, &extra_env, timeout)
                            .await
                    }
                }
            } else {
                capy_tools::exec_in_dir_with_env(work_dir, prog, rest, &extra_env, timeout).await
            }
        }
        #[cfg(not(feature = "sandbox"))]
        {
            let _ = sandbox_enabled;
            capy_tools::exec_in_dir_with_env(work_dir, prog, rest, &extra_env, timeout).await
        }
    };

    match exec_res {
        Ok(out) if out.success() => Ok(CheckCommandOutcome {
            passed: true,
            failure_msg: None,
            stderr_tail: None,
        }),
        Ok(out) => {
            let snippet = first_useful_line(&out.stderr)
                .or_else(|| first_useful_line(&out.stdout))
                .unwrap_or("check command failed");
            let combined = if out.stderr.trim().is_empty() {
                out.stdout.clone()
            } else if out.stdout.trim().is_empty() {
                out.stderr.clone()
            } else {
                format!("{}\n{}", out.stderr, out.stdout)
            };
            let tail = tail_chars(&combined, 1_500);
            Ok(CheckCommandOutcome {
                passed: false,
                failure_msg: Some(format!("check exited {:?}: {snippet}", out.exit_code)),
                stderr_tail: (!tail.is_empty()).then_some(tail),
            })
        }
        Err(capy_core::tool::ToolError::Timeout(_)) => Ok(CheckCommandOutcome {
            passed: false,
            failure_msg: Some(format!(
                "check command timed out after {CHECK_CMD_TIMEOUT_SECS}s"
            )),
            stderr_tail: None,
        }),
        Err(capy_core::tool::ToolError::TimeoutWithOutput { stdout, stderr, .. }) => {
            let combined = if stderr.trim().is_empty() {
                stdout
            } else if stdout.trim().is_empty() {
                stderr
            } else {
                format!("{stderr}\n{stdout}")
            };
            let tail = tail_chars(&combined, 1_500);
            Ok(CheckCommandOutcome {
                passed: false,
                failure_msg: Some(format!(
                    "check command timed out after {CHECK_CMD_TIMEOUT_SECS}s"
                )),
                stderr_tail: (!tail.is_empty()).then_some(tail),
            })
        }
        Err(e) => Err(anyhow::anyhow!("failed to run check command `{prog}`: {e}")),
    }
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_string();
    }
    trimmed.chars().skip(count - max_chars).collect()
}

pub fn sanitize_filename(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub fn transcripts_dir_for_results(out_path: &Path) -> PathBuf {
    let stem = out_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "eval".into());
    match out_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            parent.join(format!("{stem}.transcripts"))
        }
        _ => PathBuf::from(format!("{stem}.transcripts")),
    }
}

pub fn diff_snapshot_paths(
    before: &BTreeMap<PathBuf, SnapshotEntry>,
    after: &BTreeMap<PathBuf, SnapshotEntry>,
) -> Vec<String> {
    let mut changed = Vec::new();
    for (path, entry) in after {
        if matches!(entry, SnapshotEntry::Dir) {
            continue;
        }
        if before.get(path) != Some(entry) {
            changed.push(path.to_string_lossy().into_owned());
        }
    }
    for (path, entry) in before {
        if matches!(entry, SnapshotEntry::Dir) {
            continue;
        }
        if !after.contains_key(path) {
            changed.push(path.to_string_lossy().into_owned());
        }
    }
    changed.sort();
    changed.dedup();
    changed
}

const MAX_EVAL_PIPE_BYTES: usize = 16 * 1024 * 1024;

async fn read_pipe_bounded<R: tokio::io::AsyncRead + Unpin>(
    mut reader: R,
    limit: usize,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if out.len() < limit {
                    let take = n.min(limit - out.len());
                    out.extend_from_slice(&chunk[..take]);
                }
            }
        }
    }
    out
}

async fn finish_pipe_task(task: &mut tokio::task::JoinHandle<Vec<u8>>) -> Vec<u8> {
    match tokio::time::timeout(Duration::from_secs(2), &mut *task).await {
        Ok(Ok(bytes)) => bytes,
        _ => {
            task.abort();
            Vec::new()
        }
    }
}

fn kill_process_group(pid: Option<u32>) {
    #[cfg(unix)]
    if let Some(p) = pid
        && let Ok(pgid) = libc::pid_t::try_from(p)
    {
        // SAFETY: child was spawned with `process_group(0)` so `pgid == pid`.
        unsafe {
            libc::kill(-pgid, libc::SIGKILL);
        }
    }
    #[cfg(not(unix))]
    let _ = pid;
}

fn first_useful_line(text: &str) -> Option<&str> {
    text.lines()
        .map(str::trim)
        .find(|l| {
            !l.is_empty() && (l.contains("FAILED") || l.contains("error") || l.contains("FAIL"))
        })
        .or_else(|| text.lines().map(str::trim).find(|l| !l.is_empty()))
}

pub fn copy_dir_clean(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            "target" | ".git" | "__pycache__" | ".pytest_cache"
        ) {
            continue;
        }
        let ty = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        if ty.is_dir() {
            copy_dir_clean(&src_path, &dst_path)?;
        } else if ty.is_file() {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

pub fn inject_check_files(task_dir: &Path, work_dir: &Path, files: &[CheckFile]) -> Result<()> {
    let task_canon = task_dir
        .canonicalize()
        .with_context(|| format!("failed to resolve task dir {}", task_dir.display()))?;
    for cf in files {
        validate_relative_check_path("check_files.src", &cf.src)?;
        validate_relative_check_path("check_files.dst", &cf.dst)?;

        let src = task_dir.join(&cf.src);
        let src_canon = src
            .canonicalize()
            .with_context(|| format!("failed to resolve check file {}", src.display()))?;
        if !src_canon.starts_with(&task_canon) {
            bail!(
                "check_files.src `{}` escapes task directory {}",
                cf.src,
                task_dir.display()
            );
        }

        // Refuse any symlinked directory planted by the agent along the destination path,
        // and unlink a symlinked destination file before copying so host files cannot be overwritten.
        let mut cur = work_dir.to_path_buf();
        let rel_dst = Path::new(&cf.dst);
        let comps: Vec<_> = rel_dst.components().collect();
        for (idx, comp) in comps.iter().enumerate() {
            cur.push(comp.as_os_str());
            let is_last = idx + 1 == comps.len();
            match fs::symlink_metadata(&cur) {
                Ok(meta) if meta.file_type().is_symlink() => {
                    if is_last {
                        fs::remove_file(&cur).with_context(|| {
                            format!("failed to remove symlink at check dst {}", cur.display())
                        })?;
                    } else {
                        bail!(
                            "refusing to inject check file through symlinked directory {}",
                            cur.display()
                        );
                    }
                }
                Ok(meta) if !is_last && !meta.is_dir() => {
                    bail!(
                        "check_files.dst parent `{}` is not a directory",
                        cur.display()
                    );
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if !is_last {
                        fs::create_dir(&cur).with_context(|| {
                            format!("failed to create check dst dir {}", cur.display())
                        })?;
                    }
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("failed to stat check dst {}", cur.display()));
                }
            }
        }

        fs::copy(&src_canon, &cur).with_context(|| {
            format!(
                "failed to copy hidden check file {} -> {}",
                src_canon.display(),
                cur.display()
            )
        })?;
    }
    Ok(())
}

fn validate_relative_check_path(label: &str, raw: &str) -> Result<()> {
    let p = Path::new(raw);
    let mut saw_normal = false;
    for comp in p.components() {
        match comp {
            std::path::Component::Normal(_) => saw_normal = true,
            _ => bail!("{label} `{raw}` must be a clean relative path without `..` or root"),
        }
    }
    if !saw_normal {
        bail!("{label} must not be empty");
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
pub enum SnapshotEntry {
    File(Vec<u8>),
    Dir,
    Symlink(PathBuf),
}

pub fn snapshot_dir(root: &Path) -> Result<BTreeMap<PathBuf, SnapshotEntry>> {
    fn walk(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, SnapshotEntry>) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            let ty = entry.file_type()?;
            let rel = path.strip_prefix(base)?.to_path_buf();
            if ty.is_dir() {
                let name = entry.file_name();
                if name == ".git"
                    || name == "target"
                    || name == "__pycache__"
                    || name == ".pytest_cache"
                {
                    continue;
                }
                out.insert(rel, SnapshotEntry::Dir);
                walk(base, &path, out)?;
            } else if ty.is_symlink() {
                out.insert(rel, SnapshotEntry::Symlink(fs::read_link(&path)?));
            } else if ty.is_file() {
                out.insert(rel, SnapshotEntry::File(fs::read(&path)?));
            }
        }
        Ok(())
    }
    let mut map = BTreeMap::new();
    walk(root, root, &mut map)?;
    Ok(map)
}

#[derive(Debug, Default)]
pub struct StreamMetrics {
    pub total_tool_calls: u64,
    pub malformed: MalformedCounts,
    pub edit_failures: u32,
    pub same_file_edit_failures: u32,
    pub policy_denials: u32,
    pub streamed_turns: u32,
    pub streamed_prompt_tokens: u64,
    pub streamed_completion_tokens: u64,
    pub streamed_cost_usd: Option<f64>,
    pub final_result: Option<JsonResult>,
}

fn faked_call_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?s)(<tool_call>|"tool_calls"\s*:|\b(?:read_file|write_file|edit_file|glob|grep|run|bash|outline|find_definition|find_references)\s*\(\s*[\{"'])"#,
        )
        .expect("valid faked_call regex")
    })
}

pub fn has_faked_tool_call(text: &str) -> bool {
    faked_call_regex().is_match(text)
}

fn extract_json_path_field(raw_args: &str) -> Option<String> {
    let val: serde_json::Value = serde_json::from_str(raw_args).ok()?;
    val.get("path")?.as_str().map(str::to_string)
}

fn looks_like_policy_denial(content: &str) -> bool {
    let low = content.to_ascii_lowercase();
    low.contains("denied by policy")
        || low.contains("blocked by policy")
        || low.contains("not allowed by policy")
        || low.contains("permission denied")
        || low.contains("declined by user")
        || low.contains("requires interactive approval")
        || low.contains("denied by configuration")
        || low.contains("matches deny_run")
        || low.contains("matches deny_bash")
        || low.contains("sandbox")
}

pub fn parse_stream_json_metrics(ndjson: &str) -> StreamMetrics {
    let mut metrics = StreamMetrics::default();
    let mut turn_text = String::new();
    let mut turn_had_real_tool_call = false;
    let mut call_args: HashMap<String, String> = HashMap::new();
    let mut edit_failures_by_path: HashMap<String, u32> = HashMap::new();

    for line in ndjson.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<StreamJsonEvent>(trimmed) else {
            continue;
        };
        match ev {
            StreamJsonEvent::TextDelta { text } => {
                turn_text.push_str(&text);
            }
            StreamJsonEvent::ToolCallStarted { .. } => {
                turn_had_real_tool_call = true;
            }
            StreamJsonEvent::ToolCallArguments { id, arguments } => {
                call_args.insert(id, arguments);
            }
            StreamJsonEvent::ToolResult {
                id,
                name,
                content,
                is_error,
                malformed_kind,
            } => {
                let recorded_args = call_args.remove(&id);
                // `agent.rs` only emits `TurnDone` after the final text-only turn, so
                // reset per-turn text state once a tool result completes so faked calls
                // on Turn 2+ are not masked by Turn 1's real tool call.
                turn_text.clear();
                turn_had_real_tool_call = false;
                metrics.total_tool_calls += 1;
                if is_error {
                    if name == "edit_file" {
                        metrics.edit_failures += 1;
                        let target_path = recorded_args
                            .as_deref()
                            .and_then(extract_json_path_field)
                            .unwrap_or_else(|| "<unknown>".into());
                        let count = edit_failures_by_path.entry(target_path).or_insert(0);
                        *count += 1;
                        metrics.same_file_edit_failures =
                            metrics.same_file_edit_failures.max(*count);
                    }
                    if looks_like_policy_denial(&content) {
                        metrics.policy_denials += 1;
                    }
                }
                if let Some(kind) = malformed_kind {
                    match kind {
                        MalformedKind::BadJson => metrics.malformed.bad_json += 1,
                        MalformedKind::UnknownTool => metrics.malformed.unknown_tool += 1,
                        MalformedKind::SchemaMismatch => metrics.malformed.schema_mismatch += 1,
                        MalformedKind::Truncated => metrics.malformed.truncated += 1,
                    }
                }
            }
            StreamJsonEvent::TurnDone => {
                if !turn_had_real_tool_call && has_faked_tool_call(&turn_text) {
                    metrics.malformed.faked_call += 1;
                    metrics.total_tool_calls += 1;
                }
                turn_text.clear();
                turn_had_real_tool_call = false;
            }
            StreamJsonEvent::Result(res) => {
                if res.malformed_kind == Some(MalformedKind::Truncated) {
                    metrics.malformed.truncated += 1;
                    metrics.total_tool_calls += 1;
                }
                metrics.final_result = Some(*res);
            }
            StreamJsonEvent::Usage {
                prompt_tokens,
                completion_tokens,
                cost_usd,
                ..
            } => {
                metrics.streamed_turns = metrics.streamed_turns.saturating_add(1);
                metrics.streamed_prompt_tokens = metrics
                    .streamed_prompt_tokens
                    .saturating_add(u64::from(prompt_tokens));
                metrics.streamed_completion_tokens = metrics
                    .streamed_completion_tokens
                    .saturating_add(u64::from(completion_tokens));
                if let Some(c) = cost_usd {
                    *metrics.streamed_cost_usd.get_or_insert(0.0) += c;
                }
            }
            StreamJsonEvent::SessionStart { .. }
            | StreamJsonEvent::ReasoningDelta { .. }
            | StreamJsonEvent::ContextWarning { .. }
            | StreamJsonEvent::Compacted { .. }
            | StreamJsonEvent::ResetRequested { .. }
            | StreamJsonEvent::SessionReset { .. }
            | StreamJsonEvent::EarlyWrapUp { .. }
            | StreamJsonEvent::RolePhase { .. }
            | StreamJsonEvent::ParallelProgress(_) => {}
        }
    }

    metrics
}

pub fn summarize_trials(trials: &[EvalTrial], response_format: bool) -> EvalSummary {
    let mut counts: BTreeMap<&str, u32> = BTreeMap::new();
    for t in trials {
        *counts.entry(t.task.as_str()).or_insert(0) += 1;
    }
    let max_n = counts.values().copied().max().unwrap_or(0);
    let ks = capy_eval::stats::default_k_values(max_n);
    summarize_trials_with_k(trials, response_format, &ks)
}

pub fn summarize_trials_with_k(
    trials: &[EvalTrial],
    response_format: bool,
    k_values: &[u32],
) -> EvalSummary {
    let mut by_task: BTreeMap<&str, Vec<&EvalTrial>> = BTreeMap::new();
    for t in trials {
        by_task.entry(t.task.as_str()).or_default().push(t);
    }

    let mut tasks = Vec::with_capacity(by_task.len());
    let mut task_nc: Vec<(u32, u32)> = Vec::with_capacity(by_task.len());
    let mut overall_passed = 0u32;
    let mut overall_total = 0u32;
    let mut total_tool_calls = 0u64;
    let mut malformed = MalformedCounts::default();
    let mut total_wall_ms = 0u64;
    let mut total_cost_usd: Option<f64> = None;
    let mut total_resets = 0u64;
    let mut total_reorient_tokens = 0u64;
    let mut total_all_tokens = 0u64;
    let mut total_early_wrap_ups = 0u64;
    let mut total_features_passed = 0u64;
    let mut total_features_total = 0u64;
    let mut long_run_wall_ms = 0u64;
    let mut long_run_tokens = 0u64;

    for (task_name, group) in by_task {
        let total = group.len() as u32;
        let passed = group.iter().filter(|t| t.passed).count() as u32;
        let turns_sum: u64 = group.iter().map(|t| u64::from(t.turns)).sum();
        let tokens_sum: u64 = group
            .iter()
            .map(|t| t.prompt_tokens + t.completion_tokens)
            .sum();
        let wall_sum: u64 = group.iter().map(|t| t.wall_ms).sum();
        let task_calls: u64 = group.iter().map(|t| t.tool_calls).sum();
        let task_resets: u64 = group.iter().map(|t| u64::from(t.resets)).sum();
        let task_reorient_tokens: u64 = group.iter().map(|t| t.reorientation_tokens).sum();
        let task_early_wrap_ups: u64 = group.iter().map(|t| u64::from(t.early_wrap_ups)).sum();
        let task_feat_passed: u64 = group
            .iter()
            .filter_map(|t| t.features_passed.map(u64::from))
            .sum();
        let task_feat_total: u64 = group
            .iter()
            .filter_map(|t| t.features_total.map(u64::from))
            .sum();
        let mut task_mal = MalformedCounts::default();
        for t in &group {
            task_mal.add_assign(&t.malformed);
            if let Some(c) = t.cost_usd {
                total_cost_usd = Some(total_cost_usd.unwrap_or(0.0) + c);
            }
        }

        overall_passed += passed;
        overall_total += total;
        total_tool_calls += task_calls;
        malformed.add_assign(&task_mal);
        total_wall_ms += wall_sum;
        total_resets += task_resets;
        total_reorient_tokens += task_reorient_tokens;
        total_all_tokens += tokens_sum;
        total_early_wrap_ups += task_early_wrap_ups;
        if task_feat_total > 0 {
            total_features_passed += task_feat_passed;
            total_features_total += task_feat_total;
            long_run_wall_ms += wall_sum;
            long_run_tokens += tokens_sum;
        }

        let avg_features_per_hour = (task_feat_total > 0 && wall_sum > 0).then(|| {
            ((task_feat_passed as f64 * 3_600_000.0 / wall_sum as f64) * 100.0).round() / 100.0
        });
        let avg_features_per_million_tokens = (task_feat_total > 0 && tokens_sum > 0).then(|| {
            ((task_feat_passed as f64 * 1_000_000.0 / tokens_sum as f64) * 100.0).round() / 100.0
        });

        let denom = f64::from(total.max(1));
        let task_metrics = capy_eval::stats::compute_task_pass_metrics(total, passed, k_values);
        task_nc.push((total, passed));
        tasks.push(TaskSummary {
            task: task_name.to_string(),
            passed,
            total,
            pass_rate: compare::safe_pct(u64::from(passed), u64::from(total)),
            avg_turns: (turns_sum as f64) / denom,
            avg_tokens: (tokens_sum as f64) / denom,
            avg_wall_ms: (wall_sum as f64) / denom,
            total_tool_calls: task_calls,
            malformed: task_mal,
            avg_resets: (task_resets as f64) / denom,
            avg_reorientation_pct: compare::safe_pct(task_reorient_tokens, tokens_sum),
            total_early_wrap_ups: task_early_wrap_ups,
            total_features_passed: task_feat_passed,
            total_features_total: task_feat_total,
            avg_features_per_hour,
            avg_features_per_million_tokens,
            pass_at_k: task_metrics.pass_at_k,
            all_at_k: task_metrics.all_at_k,
        });
    }

    let suite_metrics = capy_eval::stats::macro_average_pass_metrics(&task_nc, k_values);

    let avg_features_per_hour = (total_features_total > 0 && long_run_wall_ms > 0).then(|| {
        ((total_features_passed as f64 * 3_600_000.0 / long_run_wall_ms as f64) * 100.0).round()
            / 100.0
    });
    let avg_features_per_million_tokens =
        (total_features_total > 0 && long_run_tokens > 0).then(|| {
            ((total_features_passed as f64 * 1_000_000.0 / long_run_tokens as f64) * 100.0).round()
                / 100.0
        });

    EvalSummary {
        tasks,
        overall_passed,
        overall_total,
        overall_pass_rate: compare::safe_pct(u64::from(overall_passed), u64::from(overall_total)),
        total_tool_calls,
        malformed,
        malformed_rate: compare::safe_pct(malformed.total(), total_tool_calls),
        response_format,
        total_wall_ms,
        total_cost_usd,
        total_resets,
        avg_reorientation_pct: compare::safe_pct(total_reorient_tokens, total_all_tokens),
        total_early_wrap_ups,
        total_features_passed,
        total_features_total,
        avg_features_per_hour,
        avg_features_per_million_tokens,
        pass_at_k: suite_metrics.pass_at_k,
        all_at_k: suite_metrics.all_at_k,
    }
}

fn format_k_map(prefix: &str, map: &BTreeMap<u32, f64>) -> String {
    map.iter()
        .map(|(k, v)| format!("{prefix}@{k}={:.1}%", v * 100.0))
        .collect::<Vec<_>>()
        .join("  ")
}

pub fn format_run_report(header: &EvalHeader, summary: &EvalSummary, out_path: &Path) -> String {
    let mut out = String::new();
    let strategy_suffix = header
        .context_strategy
        .as_deref()
        .map(|s| format!(", strategy={s}"))
        .unwrap_or_default();
    let codeintel_suffix = header
        .codeintel_mode
        .as_deref()
        .map(|s| format!(", codeintel={s}"))
        .unwrap_or_default();
    out.push_str(&format!(
        "\nEval summary: {}/{} (runs={}, temp={}, response_format={}{strategy_suffix}{codeintel_suffix})\n\n",
        header.provider,
        header.model,
        header.runs_per_task,
        header.temperature,
        if summary.response_format { "on" } else { "off" }
    ));
    let extra_ks: Vec<u32> = summary
        .pass_at_k
        .keys()
        .copied()
        .filter(|&k| k > 1)
        .collect();
    if extra_ks.is_empty() {
        out.push_str(&format!(
            "{:<22} {:<14} {:<10} {:<12} {:<10} {}\n",
            "Task", "Pass Rate", "Avg Turns", "Avg Tokens", "Avg Time", "Malformed"
        ));
        out.push_str(&"-".repeat(86));
        out.push('\n');
    } else {
        out.push_str(&format!(
            "{:<22} {:<14} {:<26} {:<10} {:<12} {:<10} {}\n",
            "Task",
            "Pass Rate",
            "Unbiased pass@k / all@k",
            "Avg Turns",
            "Avg Tokens",
            "Avg Time",
            "Malformed"
        ));
        out.push_str(&"-".repeat(114));
        out.push('\n');
    }

    for t in &summary.tasks {
        let pass = format!("{}/{} ({:.0}%)", t.passed, t.total, t.pass_rate);
        let mal_rate = compare::safe_pct(t.malformed.total(), t.total_tool_calls);
        let mal = if t.malformed.total() == 0 {
            "0".to_string()
        } else {
            format!(
                "{}/{} ({:.1}%, {})",
                t.malformed.total(),
                t.total_tool_calls,
                mal_rate,
                t.malformed.top_category().unwrap_or("-")
            )
        };
        if extra_ks.is_empty() {
            out.push_str(&format!(
                "{:<22} {:<14} {:<10.1} {:<12.0} {:<10} {}\n",
                t.task,
                pass,
                t.avg_turns,
                t.avg_tokens,
                format!("{:.1}s", t.avg_wall_ms / 1000.0),
                mal
            ));
        } else {
            let k_top = *extra_ks.last().unwrap();
            let pk_str = t
                .pass_at_k
                .get(&k_top)
                .map(|v| format!("p@{k_top}={:.0}%", v * 100.0))
                .unwrap_or_else(|| "-".into());
            let ak_str = t
                .all_at_k
                .get(&k_top)
                .map(|v| format!("a@{k_top}={:.0}%", v * 100.0))
                .unwrap_or_else(|| "-".into());
            out.push_str(&format!(
                "{:<22} {:<14} {:<26} {:<10.1} {:<12.0} {:<10} {}\n",
                t.task,
                pass,
                format!("{pk_str} {ak_str}"),
                t.avg_turns,
                t.avg_tokens,
                format!("{:.1}s", t.avg_wall_ms / 1000.0),
                mal
            ));
        }
    }

    out.push_str(&"-".repeat(if extra_ks.is_empty() { 86 } else { 114 }));
    out.push('\n');
    out.push_str(&format!(
        "Overall:   {}/{} ({:.1}%)\n",
        summary.overall_passed, summary.overall_total, summary.overall_pass_rate
    ));
    if !summary.pass_at_k.is_empty() {
        out.push_str(&format!(
            "Pass@k:    {} (macro-avg)\n",
            format_k_map("pass", &summary.pass_at_k)
        ));
    }
    if !summary.all_at_k.is_empty() {
        out.push_str(&format!(
            "All@k:     {} (macro-avg)\n",
            format_k_map("all", &summary.all_at_k)
        ));
    }
    out.push_str(&format!(
        "Malformed: {}/{} ({:.1}%) [bad_json={}, unknown_tool={}, schema_mismatch={}, faked_call={}, truncated={}]\n",
        summary.malformed.total(),
        summary.total_tool_calls,
        summary.malformed_rate,
        summary.malformed.bad_json,
        summary.malformed.unknown_tool,
        summary.malformed.schema_mismatch,
        summary.malformed.faked_call,
        summary.malformed.truncated,
    ));
    if header.context_strategy.is_some()
        || summary.total_resets > 0
        || summary.total_early_wrap_ups > 0
    {
        out.push_str(&format!(
            "Resets:    {} (reorientation: {:.1}% of tokens, early wrap-ups: {})\n",
            summary.total_resets, summary.avg_reorientation_pct, summary.total_early_wrap_ups
        ));
    }
    if summary.total_features_total > 0 {
        let fph = summary
            .avg_features_per_hour
            .map(|v| format!("{v:.2} features/hr"))
            .unwrap_or_else(|| "n/a".into());
        let fpm = summary
            .avg_features_per_million_tokens
            .map(|v| format!("{v:.2} features/1M tok"))
            .unwrap_or_else(|| "n/a".into());
        out.push_str(&format!(
            "Long-run:  {}/{} features verified ({fph}, {fpm})\n",
            summary.total_features_passed, summary.total_features_total
        ));
    }
    if let Some(cost) = summary.total_cost_usd {
        out.push_str(&format!(
            "Cost:      {}\n",
            capy_core::config::format_usd(cost)
        ));
    }
    out.push_str(&format!("Results:   {}\n", out_path.display()));
    out.push_str(&format!(
        "\n3a. Go/no-go row:\n{}\n",
        compare::format_go_no_go_row(header, summary)
    ));
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::{OUTPUT_SCHEMA_VERSION, RunStatus, UsageRecord};

    #[test]
    fn parses_all_five_malformed_categories_from_stream_json() {
        let events = [
            StreamJsonEvent::ToolCallStarted {
                id: "c1".into(),
                name: "read_file".into(),
            },
            StreamJsonEvent::ToolResult {
                id: "c1".into(),
                name: "read_file".into(),
                content: "error: bad json".into(),
                is_error: true,
                malformed_kind: Some(MalformedKind::BadJson),
            },
            StreamJsonEvent::ToolResult {
                id: "c2".into(),
                name: "ghost".into(),
                content: "error: unknown tool".into(),
                is_error: true,
                malformed_kind: Some(MalformedKind::UnknownTool),
            },
            StreamJsonEvent::ToolResult {
                id: "c3".into(),
                name: "read_file".into(),
                content: "error: missing field".into(),
                is_error: true,
                malformed_kind: Some(MalformedKind::SchemaMismatch),
            },
            // Turn 2 (no TurnDone after Turn 1 — matches real agent.rs): faked tool call in text
            StreamJsonEvent::TextDelta {
                text: r#"Let me inspect it: read_file({"path": "Cargo.toml"})"#.into(),
            },
            StreamJsonEvent::TurnDone,
            // Truncated mid-tool-call stream error
            StreamJsonEvent::Result(Box::new(JsonResult {
                schema_version: OUTPUT_SCHEMA_VERSION,
                status: RunStatus::Error,
                session_id: None,
                provider: "ollama".into(),
                model: "fake".into(),
                answer: None,
                turns: 2,
                tool_calls: Vec::new(),
                usage: UsageRecord::default(),
                error: Some("stream dropped".into()),
                malformed_kind: Some(MalformedKind::Truncated),
                chain_id: None,
                resets: 0,
                reorientation_turns: 0,
                reorientation_tokens: 0,
                early_wrap_ups: 0,
                evaluator_enabled: None,
                evaluator_model: None,
                eval_rounds: 0,
                parallel: None,
            })),
        ];

        let ndjson: String = events
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect::<Vec<_>>()
            .join("\n");

        let m = parse_stream_json_metrics(&ndjson);
        assert_eq!(m.total_tool_calls, 5);
        assert_eq!(m.malformed.bad_json, 1);
        assert_eq!(m.malformed.unknown_tool, 1);
        assert_eq!(m.malformed.schema_mismatch, 1);
        assert_eq!(m.malformed.faked_call, 1);
        assert_eq!(m.malformed.truncated, 1);
        assert_eq!(m.malformed.total(), 5);
    }

    #[test]
    fn normal_prose_is_not_flagged_as_faked_tool_call() {
        assert!(!has_faked_tool_call(
            "I used read_file to inspect src/lib.rs and found the bug."
        ));
        assert!(has_faked_tool_call(
            "<tool_call>{\"name\":\"read_file\"}</tool_call>"
        ));
        assert!(has_faked_tool_call(r#"edit_file({"path":"a.rs"})"#));
    }

    #[test]
    fn snapshot_dir_detects_modified_added_and_deleted_files() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("a.txt"), "one").unwrap();
        let before = snapshot_dir(dir.path()).unwrap();

        assert_eq!(before, snapshot_dir(dir.path()).unwrap());

        fs::write(dir.path().join("a.txt"), "two").unwrap();
        assert_ne!(before, snapshot_dir(dir.path()).unwrap());

        fs::write(dir.path().join("a.txt"), "one").unwrap();
        fs::write(dir.path().join("b.txt"), "extra").unwrap();
        assert_ne!(before, snapshot_dir(dir.path()).unwrap());
    }

    #[test]
    fn inject_check_files_copies_hidden_files_only_when_invoked() {
        let task_dir = TempDir::new().unwrap();
        let work_dir = TempDir::new().unwrap();
        fs::create_dir_all(task_dir.path().join("repo")).unwrap();
        fs::create_dir_all(task_dir.path().join("check")).unwrap();
        fs::write(task_dir.path().join("repo/lib.rs"), "pub fn x() {}").unwrap();
        fs::write(
            task_dir.path().join("check/eval_check.rs"),
            "#[test] fn t() {}",
        )
        .unwrap();

        copy_dir_clean(&task_dir.path().join("repo"), work_dir.path()).unwrap();
        assert!(!work_dir.path().join("tests/eval_check.rs").exists());

        inject_check_files(
            task_dir.path(),
            work_dir.path(),
            &[CheckFile {
                src: "check/eval_check.rs".into(),
                dst: "tests/eval_check.rs".into(),
            }],
        )
        .unwrap();
        assert!(work_dir.path().join("tests/eval_check.rs").exists());
    }

    #[test]
    fn trial_config_preserves_cloud_endpoint_and_user_limits() {
        let mut app_cfg = AppConfig {
            provider: ProviderKind::Anthropic,
            timeout_secs: 45,
            context_window: 65_536,
            reserve_output_tokens: Some(8_192),
            compact_threshold_pct: 75,
            ..AppConfig::default()
        };
        app_cfg.providers.anthropic.endpoint = Some("http://127.0.0.1:9999/v1".into());
        app_cfg.providers.anthropic.model = Some("claude-sonnet-4-6".into());
        app_cfg.providers.anthropic.max_tokens = Some(6_000);

        let task = LoadedTask {
            dir: PathBuf::from("evals/suite/tally-bug"),
            is_project_mode: false,
            mode: TaskMode::Single,
            manifest: TaskManifest {
                name: "tally-bug".into(),
                mode: None,
                prompt: "fix it".into(),
                allow_writes: true,
                allow_run: vec![vec!["cargo".into(), "test".into()]],
                max_turns: 10,
                forbid_edits: false,
                check_files: Vec::new(),
                check_command: None,
                answer_must_contain: Vec::new(),
                context_window: None,
                max_resets: None,
                max_duration: None,
                max_feature_duration: None,
                max_tokens: None,
                parallel_check: None,
            },
        };
        let runner = TrialRunner {
            exe: PathBuf::from("/tmp/capy"),
            provider_kind: ProviderKind::Anthropic,
            endpoint: "http://127.0.0.1:9999/v1".into(),
            model: "claude-sonnet-4-6".into(),
            temperature: 0.0,
            trial_timeout_secs: 60,
            app_config: app_cfg.clone(),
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
            transcripts_dir: None,
            overlay_path: None,
        };

        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("trial.toml");
        let rendered = toml::to_string_pretty(&runner.build_trial_config(&task, 10)).unwrap();
        fs::write(&cfg_path, &rendered).unwrap();

        let loaded = config::load(dir.path(), Some(&cfg_path)).unwrap().config;
        assert_eq!(loaded.provider, ProviderKind::Anthropic);
        assert_eq!(loaded.resolved_endpoint(), "http://127.0.0.1:9999/v1");
        assert_eq!(loaded.resolved_model(), Some("claude-sonnet-4-6"));
        assert_eq!(loaded.resolved_max_tokens(), 6_000);
        assert_eq!(loaded.timeout_secs, 45);
        assert_eq!(loaded.context_window, 65_536);
        assert_eq!(loaded.reserve_output_tokens, Some(8_192));
        assert_eq!(loaded.compact_threshold_pct, 75);

        let cmd = runner.build_trial_command(&task, &cfg_path, dir.path(), dir.path(), dir.path());
        let args: Vec<String> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.windows(2).any(|w| w == ["--provider", "anthropic"]));
        assert!(
            args.windows(2)
                .any(|w| w == ["--endpoint", "http://127.0.0.1:9999/v1"])
        );
        assert!(
            args.windows(2)
                .any(|w| w == ["--model", "claude-sonnet-4-6"])
        );
    }

    #[test]
    fn snapshot_dir_detects_empty_dirs_and_symlinks() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("file.txt"), "hello").unwrap();
        let before = snapshot_dir(dir.path()).unwrap();

        fs::create_dir(dir.path().join("empty_dir")).unwrap();
        let after_dir = snapshot_dir(dir.path()).unwrap();
        assert_ne!(before, after_dir);

        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("file.txt", dir.path().join("link.txt")).unwrap();
            let after_link = snapshot_dir(dir.path()).unwrap();
            assert_ne!(after_dir, after_link);
        }
    }

    #[test]
    fn loads_project_mode_resets_suite_and_builds_strategy_command() {
        let tasks = load_suite(Path::new("evals/resets"), None).unwrap();
        assert_eq!(tasks.len(), 1);
        let task = &tasks[0];
        assert_eq!(task.manifest.name, "multi-module-cli");
        assert!(task.is_project_mode);
        assert_eq!(task.manifest.context_window, Some(16384));
        assert_eq!(task.manifest.max_resets, Some(5));

        let app_cfg = AppConfig::default();
        let runner = TrialRunner {
            exe: PathBuf::from("/tmp/capy"),
            provider_kind: ProviderKind::Ollama,
            endpoint: "http://127.0.0.1:11434/v1".into(),
            model: "qwen3:8b".into(),
            temperature: 0.0,
            trial_timeout_secs: 300,
            app_config: app_cfg.clone(),
            context_strategy: Some(CliContextStrategy::Reset),
            context_window_override: None,
            attempts: 1,
            concurrency: None,
            model_concurrency: None,
            diversity: capy_harness::parallel::DiversityMode::Both,
            wait_all: false,
            shared_target: false,
            codeintel_mode: Some(CliCodeIntelMode::Treesitter),
            verify_checks: false,
            transcripts_dir: None,
            overlay_path: None,
        };
        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("trial.toml");
        let rendered = toml::to_string_pretty(&runner.build_trial_config(task, 15)).unwrap();
        fs::write(&cfg_path, &rendered).unwrap();
        let loaded = config::load(dir.path(), Some(&cfg_path)).unwrap().config;
        assert_eq!(
            loaded.context_strategy,
            Some(capy_core::context::ContextStrategy::Reset)
        );
        assert_eq!(loaded.max_resets, 5);

        let cmd = runner.build_trial_command(task, &cfg_path, dir.path(), dir.path(), dir.path());
        let args: Vec<String> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.contains(&"-p".to_string()), "{args:?}");
        assert!(args.contains(&"--trust".to_string()), "{args:?}");
        assert!(args.contains(&"/feature".to_string()), "{args:?}");
        assert!(
            args.windows(2).any(|w| w == ["--context-window", "16384"]),
            "{args:?}"
        );
        assert!(
            args.windows(2).any(|w| w == ["--codeintel", "treesitter"]),
            "{args:?}"
        );
    }

    #[test]
    fn loads_legacy_v1_eval_jsonl_without_phase8_fields() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("v1.jsonl");
        fs::write(
            &path,
            concat!(
                r#"{"type":"header","schema_version":1,"timestamp":"2026-12-22T00:00:00Z","provider":"ollama","model":"m","endpoint":"http://localhost:11434/v1","temperature":0.0,"runs_per_task":1,"suite":"evals/suite","response_format":false}"#,
                "\n",
                r#"{"type":"trial","task":"t1","run":1,"passed":true,"exit_code":0,"timed_out":false,"turns":2,"prompt_tokens":100,"completion_tokens":20,"cost_usd":null,"wall_ms":500,"tool_calls":1,"malformed":{"bad_json":0,"unknown_tool":0,"schema_mismatch":0,"faked_call":0,"truncated":0},"failure_reason":null}"#,
                "\n"
            ),
        )
        .unwrap();
        let loaded = compare::load_eval_run(&path).unwrap();
        assert_eq!(loaded.header.context_strategy, None);
        assert_eq!(loaded.summary.total_resets, 0);
        assert_eq!(loaded.summary.total_early_wrap_ups, 0);
        assert_eq!(loaded.summary.total_features_total, 0);
    }

    #[test]
    fn loads_long_run_suite_and_builds_capy_run_command() {
        let tasks = load_suite(Path::new("evals/long_runs"), None).unwrap();
        assert_eq!(tasks.len(), 1);
        let task = &tasks[0];
        assert_eq!(task.manifest.name, "task-tracker-cli");
        assert_eq!(task.mode, TaskMode::LongRun);
        assert!(task.is_project_mode);

        let app_cfg = AppConfig::default();
        let runner = TrialRunner {
            exe: PathBuf::from("/tmp/capy"),
            provider_kind: ProviderKind::Ollama,
            endpoint: "http://127.0.0.1:11434/v1".into(),
            model: "qwen3:8b".into(),
            temperature: 0.0,
            trial_timeout_secs: 300,
            app_config: app_cfg.clone(),
            context_strategy: Some(CliContextStrategy::Reset),
            context_window_override: None,
            attempts: 1,
            concurrency: None,
            model_concurrency: None,
            diversity: capy_harness::parallel::DiversityMode::Both,
            wait_all: false,
            shared_target: false,
            codeintel_mode: None,
            verify_checks: false,
            transcripts_dir: None,
            overlay_path: None,
        };
        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("trial.toml");
        let cmd = runner.build_trial_command(task, &cfg_path, dir.path(), dir.path(), dir.path());
        let args: Vec<String> = cmd
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(args.contains(&"-p".to_string()), "{args:?}");
        assert!(args.contains(&"--trust".to_string()), "{args:?}");
        assert!(args.contains(&"--allow-writes".to_string()), "{args:?}");
        let slash = args.last().expect("slash /run prompt");
        assert!(slash.starts_with("/run"), "{args:?}");
        assert!(slash.contains("--max-duration 45m"), "{slash}");
        assert!(!slash.contains("--allow-long-run"), "{slash}");

        // Long-run tasks with max_duration > 1h automatically pass --allow-long-run.
        let mut long_task = task.clone();
        long_task.manifest.max_duration = Some("2h".into());
        let cmd2 =
            runner.build_trial_command(&long_task, &cfg_path, dir.path(), dir.path(), dir.path());
        let args2: Vec<String> = cmd2
            .as_std()
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        let slash2 = args2.last().expect("slash /run prompt");
        assert!(slash2.contains("--allow-long-run"), "{slash2}");
    }

    #[test]
    fn inject_check_files_rejects_traversal_absolute_paths_and_symlinks() {
        let task = TempDir::new().unwrap();
        let work = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        fs::create_dir_all(task.path().join("check")).unwrap();
        fs::write(task.path().join("check/ok.rs"), "fn ok() {}\n").unwrap();
        let host_file = outside.path().join("victim.txt");
        fs::write(&host_file, "HOST_ORIGINAL\n").unwrap();

        // 1. Path traversal in src/dst rejected.
        assert!(
            inject_check_files(
                task.path(),
                work.path(),
                &[CheckFile {
                    src: "../escape".into(),
                    dst: "tests/ok.rs".into(),
                }],
            )
            .is_err()
        );
        assert!(
            inject_check_files(
                task.path(),
                work.path(),
                &[CheckFile {
                    src: "check/ok.rs".into(),
                    dst: "/tmp/pwn.rs".into(),
                }],
            )
            .is_err()
        );

        // 2. Agent-planted symlinked directory or file under work_dir cannot overwrite host files.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.path(), work.path().join("tests")).unwrap();
            assert!(
                inject_check_files(
                    task.path(),
                    work.path(),
                    &[CheckFile {
                        src: "check/ok.rs".into(),
                        dst: "tests/victim.txt".into(),
                    }],
                )
                .is_err()
            );
            assert_eq!(fs::read_to_string(&host_file).unwrap(), "HOST_ORIGINAL\n");

            fs::remove_file(work.path().join("tests")).unwrap();
            fs::create_dir_all(work.path().join("tests")).unwrap();
            std::os::unix::fs::symlink(&host_file, work.path().join("tests/victim.txt")).unwrap();
            inject_check_files(
                task.path(),
                work.path(),
                &[CheckFile {
                    src: "check/ok.rs".into(),
                    dst: "tests/victim.txt".into(),
                }],
            )
            .unwrap();
            assert_eq!(
                fs::read_to_string(&host_file).unwrap(),
                "HOST_ORIGINAL\n",
                "replacing symlinked dst must not overwrite host target"
            );
            assert_eq!(
                fs::read_to_string(work.path().join("tests/victim.txt")).unwrap(),
                "fn ok() {}\n"
            );
        }
    }

    #[test]
    fn resolve_capy_exe_resolves_relative_paths_against_caller_cwd() {
        let dir = TempDir::new().unwrap();
        let bin_dir = dir.path().join("target/debug");
        fs::create_dir_all(&bin_dir).unwrap();
        let fake_bin = bin_dir.join("capy");
        fs::write(&fake_bin, "").unwrap();

        let resolved =
            resolve_capy_exe(Some(Path::new("./target/debug/capy")), dir.path()).unwrap();
        assert!(resolved.is_absolute(), "{}", resolved.display());
        assert_eq!(resolved, fake_bin.canonicalize().unwrap());

        // Bare command name stays bare so PATH lookup still works.
        let bare = resolve_capy_exe(Some(Path::new("capy")), dir.path()).unwrap();
        assert_eq!(bare, PathBuf::from("capy"));
    }

    #[test]
    fn derive_public_parallel_check_skips_bare_interpreters() {
        let mut m: TaskManifest = toml::from_str(
            r#"
name = "t"
prompt = "p"
allow_run = [["python3", "*"], ["pytest", "*"]]
"#,
        )
        .unwrap();
        assert_eq!(derive_public_parallel_check(&m).as_deref(), Some("pytest"));

        m.allow_run = vec![vec!["python3".into(), "*".into()]];
        assert_eq!(derive_public_parallel_check(&m), None);
    }

    #[test]
    fn snapshot_dir_ignores_dot_git_directory() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("src.txt"), "hello").unwrap();
        fs::create_dir_all(dir.path().join(".git/worktrees/a0")).unwrap();
        fs::write(dir.path().join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();

        let snap = snapshot_dir(dir.path()).unwrap();
        assert!(snap.contains_key(Path::new("src.txt")));
        assert!(!snap.keys().any(|k| k.starts_with(".git")));
    }

    #[test]
    fn summarize_and_report_include_unbiased_pass_and_all_at_k() {
        let mut trials = Vec::new();
        // Task A: 2/5 passed -> pass@1=0.4, pass@3=0.9, pass@5=1.0, all@3=0.0, all@5=0.0
        for run in 1..=5 {
            trials.push(EvalTrial {
                task: "task-a".into(),
                run,
                passed: run <= 2,
                exit_code: Some(0),
                timed_out: false,
                turns: 3,
                prompt_tokens: 100,
                completion_tokens: 50,
                cost_usd: None,
                wall_ms: 1000,
                tool_calls: 2,
                malformed: MalformedCounts::default(),
                failure_reason: (run > 2).then(|| "check failed".into()),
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
        // Task B: 5/5 passed -> all 1.0
        for run in 1..=5 {
            trials.push(EvalTrial {
                task: "task-b".into(),
                run,
                passed: true,
                exit_code: Some(0),
                timed_out: false,
                turns: 2,
                prompt_tokens: 80,
                completion_tokens: 40,
                cost_usd: None,
                wall_ms: 800,
                tool_calls: 1,
                malformed: MalformedCounts::default(),
                failure_reason: None,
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

        let ks = capy_eval::stats::default_k_values(5);
        assert_eq!(ks, vec![1, 3, 5]);
        let summary = summarize_trials_with_k(&trials, false, &ks);
        assert!((summary.pass_at_k[&1] - 0.7).abs() < 1e-12);
        assert!((summary.pass_at_k[&3] - 0.95).abs() < 1e-12);
        assert!((summary.pass_at_k[&5] - 1.0).abs() < 1e-12);
        assert!((summary.all_at_k[&3] - 0.5).abs() < 1e-12);
        assert!((summary.all_at_k[&5] - 0.5).abs() < 1e-12);

        let header = EvalHeader {
            schema_version: EVAL_SCHEMA_VERSION,
            timestamp: "2026-12-28T00:00:00Z".into(),
            provider: "ollama".into(),
            model: "qwen3.8-27b".into(),
            endpoint: "http://localhost:11434/v1".into(),
            temperature: 0.2,
            runs_per_task: 5,
            suite: "evals/suite".into(),
            response_format: false,
            context_strategy: None,
            context_window: None,
            use_evaluator: None,
            use_sprint_contracts: None,
            evaluator_model: None,
            attempts: None,
            codeintel_mode: None,
            k_values: ks,
            overlay: None,
        };
        let report = format_run_report(&header, &summary, Path::new("evals/results/run.jsonl"));
        assert!(report.contains("pass@1=70.0%"), "{report}");
        assert!(report.contains("pass@3=95.0%"), "{report}");
        assert!(report.contains("pass@5=100.0%"), "{report}");
        assert!(report.contains("all@3=50.0%"), "{report}");
        assert!(report.contains("all@5=50.0%"), "{report}");
    }

    #[test]
    fn stream_metrics_tracks_edit_loops_and_policy_denials() {
        let events = [
            StreamJsonEvent::ToolCallStarted {
                id: "e1".into(),
                name: "edit_file".into(),
            },
            StreamJsonEvent::ToolCallArguments {
                id: "e1".into(),
                arguments: r#"{"path":"src/lib.rs","old_string":"a","new_string":"b"}"#.into(),
            },
            StreamJsonEvent::ToolResult {
                id: "e1".into(),
                name: "edit_file".into(),
                content: "error: old_string not found".into(),
                is_error: true,
                malformed_kind: None,
            },
            StreamJsonEvent::ToolCallStarted {
                id: "e2".into(),
                name: "edit_file".into(),
            },
            StreamJsonEvent::ToolCallArguments {
                id: "e2".into(),
                arguments: r#"{"path":"src/lib.rs","old_string":"c","new_string":"d"}"#.into(),
            },
            StreamJsonEvent::ToolResult {
                id: "e2".into(),
                name: "edit_file".into(),
                content: "error: old_string matched 2 times".into(),
                is_error: true,
                malformed_kind: None,
            },
            StreamJsonEvent::ToolCallStarted {
                id: "p1".into(),
                name: "write_file".into(),
            },
            StreamJsonEvent::ToolResult {
                id: "p1".into(),
                name: "write_file".into(),
                content: "error: write_file denied by policy".into(),
                is_error: true,
                malformed_kind: None,
            },
        ];
        let ndjson = events
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        let m = parse_stream_json_metrics(&ndjson);
        assert_eq!(m.edit_failures, 2);
        assert_eq!(m.same_file_edit_failures, 2);
        assert_eq!(m.policy_denials, 1);

        let excerpt = summarize_transcript_excerpt(&ndjson, 500);
        assert!(excerpt.contains("err:edit_file"), "{excerpt}");
        assert!(excerpt.contains("err:write_file"), "{excerpt}");
    }

    #[test]
    fn stream_metrics_tracks_usage_and_turns_without_final_result() {
        let events = [
            StreamJsonEvent::Usage {
                prompt_tokens: 1200,
                completion_tokens: 250,
                cached_tokens: None,
                cost_usd: Some(0.001),
                decode_tok_s: Some(12.5),
            },
            StreamJsonEvent::ToolResult {
                id: "b1".into(),
                name: "bash".into(),
                content: "headless mode: `bash` requires interactive approval".into(),
                is_error: true,
                malformed_kind: None,
            },
            StreamJsonEvent::Usage {
                prompt_tokens: 1800,
                completion_tokens: 400,
                cached_tokens: None,
                cost_usd: Some(0.002),
                decode_tok_s: Some(11.0),
            },
        ];
        let ndjson = events
            .iter()
            .map(|e| serde_json::to_string(e).unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        let m = parse_stream_json_metrics(&ndjson);
        assert!(m.final_result.is_none());
        assert_eq!(m.streamed_turns, 2);
        assert_eq!(m.streamed_prompt_tokens, 3000);
        assert_eq!(m.streamed_completion_tokens, 650);
        assert!((m.streamed_cost_usd.unwrap() - 0.003).abs() < 1e-9);
        assert_eq!(m.policy_denials, 1);
    }

    #[test]
    fn diff_snapshot_paths_and_transcripts_dir_work() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("keep.rs"), "1").unwrap();
        fs::write(dir.path().join("edit.rs"), "old").unwrap();
        let before = snapshot_dir(dir.path()).unwrap();

        fs::write(dir.path().join("edit.rs"), "new").unwrap();
        fs::write(dir.path().join("added.rs"), "hi").unwrap();
        let after = snapshot_dir(dir.path()).unwrap();

        let changed = diff_snapshot_paths(&before, &after);
        assert_eq!(changed, vec!["added.rs".to_string(), "edit.rs".to_string()]);

        assert_eq!(
            transcripts_dir_for_results(Path::new("evals/results/run1.jsonl")),
            PathBuf::from("evals/results/run1.transcripts")
        );
    }

    #[test]
    fn committed_train_and_held_out_splits_load_and_verify_disjoint() {
        let train = load_suite(Path::new("evals/train"), None).unwrap();
        let held = load_suite(Path::new("evals/held-out"), None).unwrap();
        assert_eq!(train.len(), 10);
        assert_eq!(held.len(), 10);

        let v = capy_eval::split::verify_split(
            Path::new("evals/split.toml"),
            Path::new("."),
            Some(Path::new("evals/train")),
        )
        .unwrap();
        assert_eq!(v.train_count, 10);
        assert_eq!(v.held_out_count, 10);

        // Passing held-out as --train must be hard-refused.
        assert!(
            capy_eval::split::verify_split(
                Path::new("evals/split.toml"),
                Path::new("."),
                Some(Path::new("evals/held-out")),
            )
            .is_err()
        );
    }
}

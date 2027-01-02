//! Parallel attempts orchestrator: runs `N` isolated agent attempts across detached
//! `git worktree`s with split worktree/GPU concurrency semaphores, cooperative early
//! cancellation, deterministic + optional model judging, and TTFT/prefill telemetry.

use crate::HarnessError;
use crate::judge::{
    AttemptStatus, AttemptSummary, CheckResult, JudgeVerdict, format_comparison_table,
    judge_attempts, rank_deterministic,
};
use crate::worktree::{BuildEnvOverrides, WorktreeDiff, WorktreePool};
use capy_core::agent::{
    self, AgentError, AgentEvent, ApprovalDecision, Config as AgentConfig, Runtime as AgentRuntime,
    TurnOutcome, TurnState,
};
use capy_core::config::ModelPrice;
use capy_core::context::{ContextManager, estimate_messages_tokens};
use capy_core::message::Message;
use capy_core::policy::Policy;
use capy_core::provider::{
    ChatFuture, ChatOptions, Provider, ProviderError, RequestTiming, StreamEvent,
};
use capy_core::sandbox::SandboxRuntime;
use capy_core::session::{self, SessionEvent, SessionWriter};
use capy_core::tool::{Registry, ToolSpec};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;

const TEMP_LADDER: &[f32] = &[0.3, 0.5, 0.7, 0.85];

const STRATEGY_HINTS: &[&str] = &[
    "Approach hint: Prefer the smallest, most surgical local fix that directly resolves the issue with minimal changes.",
    "Approach hint: Investigate the root cause thoroughly and refactor cleanly if the underlying abstraction is flawed.",
    "Approach hint: Start by writing or running a focused reproduction/test for the edge cases before editing the implementation.",
    "Approach hint: Check subtle edge cases, error paths, and invariants carefully before finalizing your changes.",
];

/// How attempts `1..N` are diversified relative to baseline attempt `0`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiversityMode {
    /// Temperature ladder + distinct `seed` + distinct high-level approach hints (default).
    #[default]
    Both,
    /// Temperature ladder + distinct `seed` only.
    Temp,
    /// Distinct high-level approach hints only (fixed temperature).
    Prompt,
    /// Identical settings across all attempts.
    None,
}

impl DiversityMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "both" => Ok(Self::Both),
            "temp" | "temperature" => Ok(Self::Temp),
            "prompt" | "hints" => Ok(Self::Prompt),
            "none" => Ok(Self::None),
            other => Err(format!(
                "invalid --diversity `{other}` (expected both, temp, prompt, or none)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Temp => "temp",
            Self::Prompt => "prompt",
            Self::None => "none",
        }
    }
}

/// Concrete sampling & prompting configuration for one attempt.
#[derive(Debug, Clone, PartialEq)]
pub struct AttemptProfile {
    pub attempt_id: usize,
    pub temperature: Option<f32>,
    pub seed: Option<u32>,
    pub strategy_hint: Option<&'static str>,
}

/// Builds per-attempt profiles.
///
/// Invariant: **attempt 0 is always the clean deterministic baseline** (`base_temperature`
/// or `0.0`, no seed override, no extra strategy hint) so `--attempts 4` is strictly a
/// superset of `--attempts 1`.
pub fn build_attempt_profiles(
    attempts: usize,
    mode: DiversityMode,
    base_temperature: Option<f32>,
) -> Vec<AttemptProfile> {
    (0..attempts)
        .map(|idx| {
            if idx == 0 || mode == DiversityMode::None {
                return AttemptProfile {
                    attempt_id: idx,
                    temperature: match mode {
                        DiversityMode::None => base_temperature,
                        _ => base_temperature.or(Some(0.0)),
                    },
                    seed: None,
                    strategy_hint: None,
                };
            }

            let offset = idx - 1;
            let use_temp = matches!(mode, DiversityMode::Both | DiversityMode::Temp);
            let use_prompt = matches!(mode, DiversityMode::Both | DiversityMode::Prompt);

            let temperature = if use_temp {
                match base_temperature {
                    Some(explicit) => Some(explicit),
                    None => Some(TEMP_LADDER[offset % TEMP_LADDER.len()]),
                }
            } else {
                base_temperature.or(Some(0.0))
            };
            let seed = if use_temp {
                Some(1000 + idx as u32)
            } else {
                None
            };
            let strategy_hint = if use_prompt {
                Some(STRATEGY_HINTS[offset % STRATEGY_HINTS.len()])
            } else {
                None
            };

            AttemptProfile {
                attempt_id: idx,
                temperature,
                seed,
                strategy_hint,
            }
        })
        .collect()
}

/// Check command executed inside each attempt's worktree & sandbox.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckCommand {
    /// Executed via `sh -c <command>`.
    Shell(String),
    /// Executed directly as `[program, args...]` without a shell (e.g. from `.capy/verify.toml`).
    Argv(Vec<String>),
}

impl CheckCommand {
    pub fn display(&self) -> String {
        match self {
            Self::Shell(s) => s.clone(),
            Self::Argv(v) => v.join(" "),
        }
    }

    fn program_and_args(&self) -> Result<(String, Vec<String>), HarnessError> {
        match self {
            Self::Shell(cmd) => {
                if cmd.trim().is_empty() {
                    return Err(HarnessError::Validation(
                        "check command must not be empty".into(),
                    ));
                }
                Ok(("sh".into(), vec!["-c".into(), cmd.clone()]))
            }
            Self::Argv(argv) => {
                let Some((prog, rest)) = argv.split_first() else {
                    return Err(HarnessError::Validation(
                        "check command argv must not be empty".into(),
                    ));
                };
                Ok((prog.clone(), rest.to_vec()))
            }
        }
    }
}

/// Aggregated TTFT / prefill & shared-prefix telemetry across a parallel run,
/// matching the columns of `plan/next-gen/3a. Go no-go data.md`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PrefillTelemetry {
    pub model_calls: u32,
    pub total_prompt_tokens: u64,
    pub shared_prefix_tokens: u64,
    pub total_prefill_ms: u64,
    pub total_model_ms: u64,
    pub prefill_share_pct: f64,
}

impl PrefillTelemetry {
    /// Formats a ready-to-paste markdown row for `plan/next-gen/3a. Go no-go data.md`.
    pub fn format_go_nogo_row(
        &self,
        date: &str,
        model: &str,
        engine: &str,
        attempts: usize,
        notes: &str,
    ) -> String {
        let prefill_s = format!("{:.2}s", self.total_prefill_ms as f64 / 1000.0);
        let total_s = format!("{:.2}s", self.total_model_ms as f64 / 1000.0);
        format!(
            "| {date} | {model} | {engine} | {attempts} | {} | {prefill_s} | {total_s} | {:.1}% | {notes} |",
            self.shared_prefix_tokens, self.prefill_share_pct
        )
    }
}

/// Progress states emitted live during parallel execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "stage", rename_all = "snake_case")]
pub enum AttemptStage {
    Queued,
    Starting,
    RunningTurn {
        turn: u32,
    },
    RunningCheck,
    Finished {
        status: AttemptStatus,
        check_passed: Option<bool>,
    },
    Cancelled,
}

/// Live progress event emitted by `run_parallel_attempts`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParallelProgressEvent {
    pub attempt_id: usize,
    pub stage: AttemptStage,
    pub turns: u32,
    pub total_tokens: u64,
    pub elapsed_ms: u64,
}

/// Configuration for a parallel-attempts run.
#[derive(Debug, Clone)]
pub struct ParallelConfig {
    pub project_dir: PathBuf,
    pub task: String,
    pub attempts: usize,
    /// Maximum concurrent active worktrees / CPU builds.
    pub concurrency: usize,
    /// Maximum concurrent in-flight model `chat_stream` requests (GPU semaphore).
    pub model_concurrency: usize,
    pub diversity: DiversityMode,
    pub base_temperature: Option<f32>,
    pub max_turns: u32,
    pub check: Option<CheckCommand>,
    pub check_timeout: Duration,
    pub stop_on_first_pass: bool,
    pub manual_without_check: bool,
    pub shared_target: bool,
    pub price: Option<ModelPrice>,
    /// Optional shared conversation prefix (e.g. from interactive `/parallel` TUI/REPL).
    pub seed_history: Vec<Message>,
}

/// Default active-worktree concurrency for a provider:
/// - `1` for local Ollama (single GPU) so each attempt keeps Ollama's KV cache warm across
///   turns and early-stopping on attempt 0 avoids 3-4x lockstep slowdown.
/// - `min(attempts, 4)` for cloud providers (or pass `--concurrency K` to override).
pub fn default_concurrency(provider_name: &str, attempts: usize) -> usize {
    if provider_name.eq_ignore_ascii_case("ollama") {
        1
    } else {
        attempts.clamp(1, 4)
    }
}

/// Default model-request semaphore limit (`1` for local Ollama GPU, `min(attempts, 4)` for cloud).
pub fn default_model_concurrency(provider_name: &str, attempts: usize) -> usize {
    if provider_name.eq_ignore_ascii_case("ollama") {
        1
    } else {
        attempts.clamp(1, 4)
    }
}

/// Per-attempt environment constructed by the caller's factory (keeps `capy-harness`
/// decoupled from `capy-providers` and `capy-sandbox`).
pub struct AttemptEnvironment {
    pub provider: Arc<dyn Provider>,
    pub registry: Registry,
    pub policy: Policy,
    pub context: ContextManager,
    pub system_prompt: String,
    pub sandbox: Option<Arc<SandboxRuntime>>,
    pub session: Option<SessionWriter>,
    pub session_id: Option<String>,
}

pub type AttemptEnvFuture =
    Pin<Box<dyn Future<Output = Result<AttemptEnvironment, HarnessError>> + Send>>;

/// Factory constructing an isolated `AttemptEnvironment` rooted at `worktree_path`.
pub trait AttemptEnvFactory: Send + Sync {
    fn build(
        &self,
        attempt_id: usize,
        worktree_path: PathBuf,
        build_env: BuildEnvOverrides,
    ) -> AttemptEnvFuture;
}

/// Complete outcome of a parallel-attempts run. All temporary worktrees are guaranteed
/// to be cleaned up before this struct is returned.
#[derive(Debug, Clone)]
pub struct ParallelRunOutcome {
    pub chain_id: Option<String>,
    pub materialized_dirty: bool,
    pub attempts: Vec<AttemptSummary>,
    pub verdict: JudgeVerdict,
    pub telemetry: PrefillTelemetry,
    pub total_elapsed_ms: u64,
    pub cancelled_by_user: bool,
}

impl ParallelRunOutcome {
    pub fn winner(&self) -> Option<&AttemptSummary> {
        let id = self.verdict.winner_attempt_id?;
        self.attempts.iter().find(|a| a.attempt_id == id)
    }

    pub fn comparison_table(&self) -> String {
        format_comparison_table(&self.attempts, self.verdict.winner_attempt_id)
    }
}

/// Wraps a `Provider` with:
/// - a shared model-request semaphore (`--model-concurrency`),
/// - per-attempt `seed` injection,
/// - fallback wall-clock TTFT/total timing measurement, and
/// - first-call message capture for shared-prefix calculation.
struct SemaphoreTimedProvider {
    inner: Arc<dyn Provider>,
    semaphore: Arc<Semaphore>,
    seed: Option<u32>,
    timings: Arc<Mutex<Vec<RequestTiming>>>,
    first_messages: Arc<Mutex<Option<Vec<Message>>>>,
}

impl Provider for SemaphoreTimedProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn model(&self) -> &str {
        self.inner.model()
    }

    fn endpoint_display(&self) -> &str {
        self.inner.endpoint_display()
    }

    fn chat_stream<'a>(
        &'a self,
        messages: &'a [Message],
        tools: &'a [ToolSpec],
        mut options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        if options.seed.is_none() {
            options.seed = self.seed;
        }
        {
            let mut slot = self
                .first_messages
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(messages.to_vec());
            }
        }
        let inner = Arc::clone(&self.inner);
        let sem = Arc::clone(&self.semaphore);
        let timings = Arc::clone(&self.timings);
        let est_prompt = estimate_messages_tokens(messages);

        Box::pin(async move {
            let _permit = sem
                .acquire_owned()
                .await
                .map_err(|_| ProviderError::StreamDropped {
                    progress: capy_core::provider::StreamProgress {
                        text_bytes: 0,
                        reasoning_bytes: 0,
                        tool_calls: 0,
                    },
                })?;

            let started = Instant::now();
            let first_ms = Arc::new(Mutex::new(None::<u64>));
            let first_ms_fwd = Arc::clone(&first_ms);

            let (reply_res, ()) = if let Some(outer_tx) = sink {
                let (inner_tx, mut inner_rx) = mpsc::channel::<StreamEvent>(64);
                let forward = async move {
                    while let Some(ev) = inner_rx.recv().await {
                        {
                            let mut slot = first_ms_fwd.lock().unwrap_or_else(|e| e.into_inner());
                            if slot.is_none() {
                                *slot = Some(started.elapsed().as_millis() as u64);
                            }
                        }
                        if outer_tx.send(ev).await.is_err() {
                            break;
                        }
                    }
                };
                tokio::join!(
                    inner.chat_stream(messages, tools, options, Some(inner_tx)),
                    forward,
                )
            } else {
                (inner.chat_stream(messages, tools, options, None).await, ())
            };

            let mut reply = reply_res?;
            let total_ms = started.elapsed().as_millis() as u64;
            let ttft_ms = first_ms
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or(total_ms);
            let prompt_tokens = reply.usage.map(|(p, _)| p).unwrap_or(est_prompt);

            let timing = reply.timing.unwrap_or(RequestTiming {
                prompt_tokens,
                ttft_ms,
                total_ms,
                decode_ms: None,
            });
            reply.timing = Some(timing);
            timings
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(timing);

            Ok(reply)
        })
    }

    fn dry_run_request(&self, messages: &[Message], tools: &[ToolSpec]) -> serde_json::Value {
        self.inner.dry_run_request(messages, tools)
    }
}

/// Runs `cfg.attempts` isolated attempts in detached git worktrees, judges them, cleans up
/// every worktree, and returns the full outcome including TTFT/prefill telemetry.
pub async fn run_parallel_attempts(
    cfg: ParallelConfig,
    factory: Arc<dyn AttemptEnvFactory>,
    model_judge: Option<Arc<dyn Provider>>,
    chain_id: Option<String>,
    root_cancel: CancellationToken,
    progress_tx: Option<mpsc::Sender<ParallelProgressEvent>>,
) -> Result<ParallelRunOutcome, HarnessError> {
    if cfg.attempts == 0 {
        return Err(HarnessError::Validation("attempts must be >= 1".into()));
    }
    let concurrency = cfg.concurrency.max(1);
    let model_concurrency = cfg.model_concurrency.max(1);

    let run_started = Instant::now();
    let pool = Arc::new(WorktreePool::prepare(&cfg.project_dir).await?);
    let build_env = BuildEnvOverrides::resolve(pool.repo_root(), cfg.shared_target);
    let profiles = build_attempt_profiles(cfg.attempts, cfg.diversity, cfg.base_temperature);

    let worktree_sem = Arc::new(Semaphore::new(concurrency));
    let model_sem = Arc::new(Semaphore::new(model_concurrency));
    let winner_cancel = root_cancel.child_token();

    let mut join_set: JoinSet<(AttemptSummary, Option<Vec<Message>>)> = JoinSet::new();
    let mut task_profiles: HashMap<tokio::task::Id, AttemptProfile> =
        HashMap::with_capacity(cfg.attempts);

    for profile in profiles {
        emit_progress(
            progress_tx.as_ref(),
            ParallelProgressEvent {
                attempt_id: profile.attempt_id,
                stage: AttemptStage::Queued,
                turns: 0,
                total_tokens: 0,
                elapsed_ms: 0,
            },
        )
        .await;

        let pool = Arc::clone(&pool);
        let factory = Arc::clone(&factory);
        let worktree_sem = Arc::clone(&worktree_sem);
        let model_sem = Arc::clone(&model_sem);
        let attempt_cancel = winner_cancel.child_token();
        let build_env = build_env.clone();
        let task = cfg.task.clone();
        let max_turns = cfg.max_turns;
        let check = cfg.check.clone();
        let check_timeout = cfg.check_timeout;
        let price = cfg.price;
        let seed_history = cfg.seed_history.clone();
        let progress_tx = progress_tx.clone();
        let profile_for_map = profile.clone();

        let handle = join_set.spawn(async move {
            run_single_attempt(SingleAttemptArgs {
                profile,
                pool,
                factory,
                worktree_sem,
                model_sem,
                cancel: attempt_cancel,
                build_env,
                task,
                max_turns,
                check,
                check_timeout,
                price,
                seed_history,
                progress_tx,
            })
            .await
        });
        task_profiles.insert(handle.id(), profile_for_map);
    }

    let mut summaries = Vec::with_capacity(cfg.attempts);
    let mut first_call_messages: Vec<Vec<Message>> = Vec::new();
    let mut early_winner_triggered = false;

    while let Some(joined) = join_set.join_next().await {
        match joined {
            Ok((summary, first_msgs)) => {
                if let Some(msgs) = first_msgs {
                    first_call_messages.push(msgs);
                }
                if cfg.stop_on_first_pass && !early_winner_triggered && summary.check_passed() {
                    early_winner_triggered = true;
                    winner_cancel.cancel();
                }
                summaries.push(summary);
            }
            Err(join_err) => {
                let profile = task_profiles
                    .remove(&join_err.id())
                    .unwrap_or(AttemptProfile {
                        attempt_id: summaries.len(),
                        temperature: None,
                        seed: None,
                        strategy_hint: None,
                    });
                summaries.push(empty_summary(
                    &profile,
                    AttemptStatus::Error,
                    format!("attempt task failed: {join_err}"),
                    run_started.elapsed().as_millis() as u64,
                ));
            }
        }
    }

    pool.cleanup_run_dir();
    summaries.sort_by_key(|a| a.attempt_id);

    let telemetry = compute_prefill_telemetry(&summaries, &first_call_messages);
    let verdict = if root_cancel.is_cancelled() {
        rank_deterministic(&summaries, cfg.check.is_some(), cfg.manual_without_check)
    } else {
        tokio::select! {
            biased;
            _ = root_cancel.cancelled() => rank_deterministic(
                &summaries,
                cfg.check.is_some(),
                cfg.manual_without_check,
            ),
            v = judge_attempts(
                &cfg.task,
                &summaries,
                cfg.check.is_some(),
                cfg.manual_without_check,
                model_judge.as_deref(),
            ) => v,
        }
    };

    Ok(ParallelRunOutcome {
        chain_id,
        materialized_dirty: pool.base().materialized_dirty,
        attempts: summaries,
        verdict,
        telemetry,
        total_elapsed_ms: run_started.elapsed().as_millis() as u64,
        cancelled_by_user: root_cancel.is_cancelled(),
    })
}

struct SingleAttemptArgs {
    profile: AttemptProfile,
    pool: Arc<WorktreePool>,
    factory: Arc<dyn AttemptEnvFactory>,
    worktree_sem: Arc<Semaphore>,
    model_sem: Arc<Semaphore>,
    cancel: CancellationToken,
    build_env: BuildEnvOverrides,
    task: String,
    max_turns: u32,
    check: Option<CheckCommand>,
    check_timeout: Duration,
    price: Option<ModelPrice>,
    seed_history: Vec<Message>,
    progress_tx: Option<mpsc::Sender<ParallelProgressEvent>>,
}

async fn run_single_attempt(args: SingleAttemptArgs) -> (AttemptSummary, Option<Vec<Message>>) {
    let attempt_id = args.profile.attempt_id;
    let started = Instant::now();

    // Wait for a worktree concurrency slot, respecting cancellation immediately.
    let _wt_permit = tokio::select! {
        biased;
        _ = args.cancel.cancelled() => {
            emit_progress(
                args.progress_tx.as_ref(),
                ParallelProgressEvent {
                    attempt_id,
                    stage: AttemptStage::Cancelled,
                    turns: 0,
                    total_tokens: 0,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                },
            ).await;
            return (
                empty_summary(
                    &args.profile,
                    AttemptStatus::Cancelled,
                    "cancelled".into(),
                    started.elapsed().as_millis() as u64,
                ),
                None,
            );
        }
        permit = args.worktree_sem.acquire_owned() => match permit {
            Ok(p) => p,
            Err(_) => {
                return (
                    empty_summary(
                        &args.profile,
                        AttemptStatus::Cancelled,
                        "cancelled".into(),
                        started.elapsed().as_millis() as u64,
                    ),
                    None,
                );
            }
        }
    };

    if args.cancel.is_cancelled() {
        return (
            empty_summary(
                &args.profile,
                AttemptStatus::Cancelled,
                "cancelled".into(),
                started.elapsed().as_millis() as u64,
            ),
            None,
        );
    }

    emit_progress(
        args.progress_tx.as_ref(),
        ParallelProgressEvent {
            attempt_id,
            stage: AttemptStage::Starting,
            turns: 0,
            total_tokens: 0,
            elapsed_ms: started.elapsed().as_millis() as u64,
        },
    )
    .await;

    let guard = match args.pool.create_attempt(attempt_id).await {
        Ok(g) => g,
        Err(err) => {
            return (
                empty_summary(
                    &args.profile,
                    AttemptStatus::Error,
                    format!("failed creating worktree: {err}"),
                    started.elapsed().as_millis() as u64,
                ),
                None,
            );
        }
    };

    let wt_path = guard.path().to_path_buf();
    let mut env = match args
        .factory
        .build(attempt_id, wt_path.clone(), args.build_env.clone())
        .await
    {
        Ok(env) => env,
        Err(err) => {
            let _ = guard.cleanup().await;
            return (
                empty_summary(
                    &args.profile,
                    AttemptStatus::Error,
                    format!("failed building attempt environment: {err}"),
                    started.elapsed().as_millis() as u64,
                ),
                None,
            );
        }
    };

    let timings_store = Arc::new(Mutex::new(Vec::new()));
    let first_msgs_store = Arc::new(Mutex::new(None));
    let timed_provider = SemaphoreTimedProvider {
        inner: Arc::clone(&env.provider),
        semaphore: Arc::clone(&args.model_sem),
        seed: args.profile.seed,
        timings: Arc::clone(&timings_store),
        first_messages: Arc::clone(&first_msgs_store),
    };

    // Assemble initial conversation history:
    // - Use the worktree-specific system prompt
    // - Preserve any seeded TUI/REPL history (excluding its original System prompt)
    // - Append the task (plus any attempt-specific diversity strategy hint)
    let mut history = Vec::new();
    history.push(Message::System(env.system_prompt));
    for msg in args.seed_history {
        if !matches!(msg, Message::System(_)) {
            history.push(msg);
        }
    }
    let user_prompt = match args.profile.strategy_hint {
        Some(hint) => format!("{}\n\n{hint}", args.task),
        None => args.task.clone(),
    };
    if let Some(writer) = env.session.as_mut() {
        writer.append_or_warn(&SessionEvent::UserMessage {
            text: user_prompt.clone(),
            ts: session::utc_now_rfc3339(),
        });
    }
    history.push(Message::User(user_prompt));

    let agent_cfg = AgentConfig {
        max_turns: args.max_turns,
        temperature: args.profile.temperature,
    };

    let (ev_tx, mut ev_rx) = mpsc::channel::<AgentEvent>(64);
    let progress_tx_clone = args.progress_tx.clone();
    let price = args.price;
    let cancel_for_agent = args.cancel.clone();

    let agent_fut = async {
        let rt = AgentRuntime {
            provider: &timed_provider,
            config: &agent_cfg,
            registry: &env.registry,
        };
        let state = TurnState {
            policy: &mut env.policy,
            history: &mut history,
            session: env.session.as_mut(),
            context: &mut env.context,
        };
        agent::run_cancellable(rt, state, ev_tx, cancel_for_agent.cancelled()).await
    };

    let collect_fut = async move {
        let mut answer = String::new();
        let mut saw_tool_since_text = false;
        let mut turns = 0u32;
        let mut tool_calls = 0u32;
        let mut malformed_tool_calls = 0u32;
        let mut prompt_tokens = 0u64;
        let mut completion_tokens = 0u64;
        let mut cost_usd: Option<f64> = None;

        while let Some(ev) = ev_rx.recv().await {
            match ev {
                AgentEvent::TextDelta(chunk) => {
                    if saw_tool_since_text
                        && !answer.is_empty()
                        && !answer.ends_with('\n')
                        && !chunk.starts_with('\n')
                    {
                        answer.push('\n');
                    }
                    saw_tool_since_text = false;
                    answer.push_str(&chunk);
                }
                AgentEvent::ToolCallStarted { .. } => {
                    saw_tool_since_text = true;
                }
                AgentEvent::ToolResult { malformed_kind, .. } => {
                    tool_calls = tool_calls.saturating_add(1);
                    if malformed_kind.is_some() {
                        malformed_tool_calls = malformed_tool_calls.saturating_add(1);
                    }
                    saw_tool_since_text = true;
                }
                AgentEvent::Usage {
                    prompt_tokens: p,
                    completion_tokens: c,
                    cost_usd: reported_cost,
                    ..
                } => {
                    turns += 1;
                    prompt_tokens += u64::from(p);
                    completion_tokens += u64::from(c);
                    let turn_cost = reported_cost
                        .or_else(|| price.map(|pr| pr.cost_usd(u64::from(p), u64::from(c))));
                    if let Some(delta) = turn_cost {
                        cost_usd = Some(cost_usd.unwrap_or(0.0) + delta);
                    }
                    emit_progress(
                        progress_tx_clone.as_ref(),
                        ParallelProgressEvent {
                            attempt_id,
                            stage: AttemptStage::RunningTurn { turn: turns },
                            turns,
                            total_tokens: prompt_tokens + completion_tokens,
                            elapsed_ms: started.elapsed().as_millis() as u64,
                        },
                    )
                    .await;
                }
                AgentEvent::ApprovalNeeded { respond, .. } => {
                    // Attempts run non-interactively inside sandboxed throwaway worktrees.
                    let _ = respond.send(ApprovalDecision::Decline);
                }
                _ => {}
            }
        }
        (
            answer,
            turns,
            tool_calls,
            malformed_tool_calls,
            prompt_tokens,
            completion_tokens,
            cost_usd,
        )
    };

    let (
        outcome,
        (
            answer,
            raw_turns,
            tool_calls,
            malformed_tool_calls,
            prompt_tokens,
            completion_tokens,
            cost_usd,
        ),
    ) = tokio::join!(agent_fut, collect_fut);

    let timings = timings_store
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let turns = if raw_turns == 0 {
        timings.len() as u32
    } else {
        raw_turns
    };

    let (mut status, mut error) = match outcome {
        TurnOutcome::Completed(Ok(())) => (AttemptStatus::Ok, None),
        TurnOutcome::Completed(Err(AgentError::MaxTurns(n))) => (
            AttemptStatus::MaxTurns,
            Some(format!("reached max_turns ({n})")),
        ),
        TurnOutcome::Completed(Err(e)) => (AttemptStatus::Error, Some(e.to_string())),
        TurnOutcome::Cancelled => (AttemptStatus::Cancelled, Some("cancelled".into())),
        TurnOutcome::ResetForced { reason } => (AttemptStatus::Error, Some(reason)),
        TurnOutcome::EarlyWrapUp { attempts } => (
            AttemptStatus::Error,
            Some(format!("early wrap-up ({attempts} attempts)")),
        ),
    };

    // Run verification check inside the attempt's worktree & sandbox (if configured and not cancelled).
    let mut check_result = if let Some(ref check_cmd) = args.check {
        if status == AttemptStatus::Cancelled || args.cancel.is_cancelled() {
            None
        } else {
            emit_progress(
                args.progress_tx.as_ref(),
                ParallelProgressEvent {
                    attempt_id,
                    stage: AttemptStage::RunningCheck,
                    turns,
                    total_tokens: prompt_tokens + completion_tokens,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                },
            )
            .await;

            match run_check_command(
                &wt_path,
                check_cmd,
                args.check_timeout,
                env.sandbox.as_deref(),
                &args.build_env,
                &args.cancel,
            )
            .await
            {
                Ok(res) => res,
                Err(err) => {
                    if error.is_none() {
                        error = Some(err.to_string());
                    }
                    Some(CheckResult {
                        command: check_cmd.display(),
                        passed: false,
                        exit_code: None,
                        output: err.to_string(),
                        duration_ms: 0,
                    })
                }
            }
        }
    } else {
        None
    };

    // Extract diff before cleaning up the worktree (skip diff work if cancelled early).
    let cancelled_without_pass = status == AttemptStatus::Cancelled
        || (args.cancel.is_cancelled() && !check_result.as_ref().is_some_and(|c| c.passed));
    let diff = if cancelled_without_pass {
        WorktreeDiff::default()
    } else {
        match guard.collect_diff().await {
            Ok(diff) => diff,
            Err(err) => {
                let msg = format!("failed collecting worktree diff: {err}");
                error = Some(match error {
                    Some(prev) => format!("{prev}; {msg}"),
                    None => msg,
                });
                status = AttemptStatus::Error;
                check_result = None;
                WorktreeDiff::default()
            }
        }
    };

    // Always clean up the worktree before returning so zero worktrees ever outlive the run.
    let _ = guard.cleanup().await;

    let elapsed_ms = started.elapsed().as_millis() as u64;
    let first_msgs = first_msgs_store
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();

    let final_status =
        if args.cancel.is_cancelled() && check_result.as_ref().is_none_or(|c| !c.passed) {
            AttemptStatus::Cancelled
        } else {
            status
        };

    emit_progress(
        args.progress_tx.as_ref(),
        ParallelProgressEvent {
            attempt_id,
            stage: if final_status == AttemptStatus::Cancelled {
                AttemptStage::Cancelled
            } else {
                AttemptStage::Finished {
                    status: final_status,
                    check_passed: check_result.as_ref().map(|c| c.passed),
                }
            },
            turns,
            total_tokens: prompt_tokens + completion_tokens,
            elapsed_ms,
        },
    )
    .await;

    let summary = AttemptSummary {
        attempt_id,
        session_id: env.session_id,
        status: final_status,
        temperature: args.profile.temperature,
        seed: args.profile.seed,
        strategy_hint: args.profile.strategy_hint.map(str::to_string),
        answer: (!answer.trim().is_empty()).then_some(answer),
        error,
        turns,
        tool_calls,
        malformed_tool_calls,
        prompt_tokens,
        completion_tokens,
        cost_usd,
        elapsed_ms,
        check: check_result,
        diff_added_lines: diff.added_lines,
        diff_removed_lines: diff.removed_lines,
        changed_files: diff.changed_files.clone(),
        timings,
        diff,
    };

    (summary, first_msgs)
}

async fn run_check_command(
    worktree_root: &Path,
    check: &CheckCommand,
    timeout: Duration,
    sandbox: Option<&SandboxRuntime>,
    build_env: &BuildEnvOverrides,
    cancel: &CancellationToken,
) -> Result<Option<CheckResult>, HarnessError> {
    let (program, args) = check.program_and_args()?;
    let sandbox_enforcing = sandbox.is_some_and(|rt| rt.is_enforcing());
    let env_pairs = build_env.env_pairs_for(sandbox_enforcing);
    let allow_network_rules = matches!(check, CheckCommand::Argv(_));

    let started = Instant::now();
    let exec_fut = async {
        match sandbox {
            Some(rt) => {
                let mut policy = rt.policy_for_command(&program, &args, allow_network_rules);
                if let Some(ref target) = build_env.cargo_target_dir
                    && !policy.writable_paths.contains(target)
                {
                    policy.writable_paths.push(target.clone());
                }
                capy_tools::exec_in_dir_sandboxed_with_env(
                    worktree_root,
                    &program,
                    &args,
                    &env_pairs,
                    timeout,
                    rt.sandbox(),
                    &policy,
                )
                .await
            }
            None => {
                capy_tools::exec_in_dir_with_env(
                    worktree_root,
                    &program,
                    &args,
                    &env_pairs,
                    timeout,
                )
                .await
            }
        }
    };

    let output = tokio::select! {
        biased;
        _ = cancel.cancelled() => {
            return Ok(None);
        }
        res = exec_fut => res?,
    };

    Ok(Some(CheckResult {
        command: check.display(),
        passed: output.success(),
        exit_code: output.exit_code,
        output: output.format_for_tool(),
        duration_ms: started.elapsed().as_millis() as u64,
    }))
}

fn compute_prefill_telemetry(
    attempts: &[AttemptSummary],
    first_call_messages: &[Vec<Message>],
) -> PrefillTelemetry {
    let mut model_calls = 0u32;
    let mut total_prompt_tokens = 0u64;
    let mut total_prefill_ms = 0u64;
    let mut total_model_ms = 0u64;

    for a in attempts {
        for t in &a.timings {
            model_calls = model_calls.saturating_add(1);
            total_prompt_tokens = total_prompt_tokens.saturating_add(u64::from(t.prompt_tokens));
            total_prefill_ms = total_prefill_ms.saturating_add(t.ttft_ms);
            total_model_ms = total_model_ms.saturating_add(t.total_ms);
        }
    }

    let shared_prefix_tokens = compute_shared_prefix_tokens(first_call_messages);
    let prefill_share_pct = if total_model_ms > 0 {
        (total_prefill_ms as f64 / total_model_ms as f64) * 100.0
    } else {
        0.0
    };

    PrefillTelemetry {
        model_calls,
        total_prompt_tokens,
        shared_prefix_tokens,
        total_prefill_ms,
        total_model_ms,
        prefill_share_pct,
    }
}

/// Estimates the longest common prompt prefix shared across attempts' initial model requests.
///
/// Even when the system prompt contains a per-worktree path or attempt 1..N append a diversity
/// hint at the end of the user prompt, we compare both exact message prefixes AND character-level
/// common prefix within the first diverging message so the estimate is accurate.
pub fn compute_shared_prefix_tokens(first_calls: &[Vec<Message>]) -> u64 {
    if first_calls.len() < 2 {
        return first_calls
            .first()
            .map(|m| u64::from(estimate_messages_tokens(m)))
            .unwrap_or(0);
    }

    let min_len = first_calls.iter().map(Vec::len).min().unwrap_or(0);
    let mut common_msgs = Vec::new();
    let mut extra_common_chars = 0usize;

    for idx in 0..min_len {
        let first = &first_calls[0][idx];
        if first_calls[1..].iter().all(|seq| &seq[idx] == first) {
            common_msgs.push(first.clone());
        } else {
            // Measure common leading text within the first diverging System/User message
            // (e.g. identical system prompt up to worktree path, or identical task before hint).
            if let Some(first_text) = message_text(first) {
                let mut prefix_len = first_text.len();
                for seq in &first_calls[1..] {
                    if let Some(other_text) = message_text(&seq[idx]) {
                        let shared = common_char_prefix_bytes(first_text, other_text);
                        prefix_len = prefix_len.min(shared);
                    } else {
                        prefix_len = 0;
                        break;
                    }
                }
                extra_common_chars = first_text[..prefix_len].chars().count();
            }
            break;
        }
    }

    let msg_tokens = u64::from(estimate_messages_tokens(&common_msgs));
    let extra_tokens = (extra_common_chars as u64).div_ceil(4);
    msg_tokens.saturating_add(extra_tokens)
}

fn message_text(msg: &Message) -> Option<&str> {
    match msg {
        Message::System(s) | Message::User(s) => Some(s.as_str()),
        _ => None,
    }
}

fn common_char_prefix_bytes(a: &str, b: &str) -> usize {
    let mut byte_len = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        byte_len += ca.len_utf8();
    }
    byte_len
}

fn empty_summary(
    profile: &AttemptProfile,
    status: AttemptStatus,
    err: String,
    elapsed_ms: u64,
) -> AttemptSummary {
    AttemptSummary {
        attempt_id: profile.attempt_id,
        session_id: None,
        status,
        temperature: profile.temperature,
        seed: profile.seed,
        strategy_hint: profile.strategy_hint.map(str::to_string),
        answer: None,
        error: Some(err),
        turns: 0,
        tool_calls: 0,
        malformed_tool_calls: 0,
        prompt_tokens: 0,
        completion_tokens: 0,
        cost_usd: None,
        elapsed_ms,
        check: None,
        diff_added_lines: 0,
        diff_removed_lines: 0,
        changed_files: Vec::new(),
        timings: Vec::new(),
        diff: WorktreeDiff::default(),
    }
}

async fn emit_progress(
    tx: Option<&mpsc::Sender<ParallelProgressEvent>>,
    ev: ParallelProgressEvent,
) {
    if let Some(tx) = tx {
        let _ = tx.send(ev).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_core::message::ToolCall;
    use capy_core::policy::Decision;
    use capy_core::provider::Reply;
    use capy_tools::{PathGuard, WriteFileTool};
    use std::fs;
    use std::process::Command as SyncCommand;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::TempDir;

    fn git_sync(root: &Path, args: &[&str]) -> String {
        let out = SyncCommand::new("git")
            .current_dir(root)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}: {:?}", args, out.stderr);
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    fn init_repo() -> TempDir {
        let dir = TempDir::new().unwrap();
        git_sync(dir.path(), &["init"]);
        git_sync(dir.path(), &["config", "user.name", "Test"]);
        git_sync(dir.path(), &["config", "user.email", "test@example.com"]);
        fs::write(dir.path().join("answer.txt"), "wrong\n").unwrap();
        git_sync(dir.path(), &["add", "."]);
        git_sync(dir.path(), &["commit", "-m", "init"]);
        dir
    }

    struct ScriptedAttemptProvider {
        turns: Mutex<std::collections::VecDeque<Reply>>,
        delay: Duration,
        in_flight: Option<Arc<AtomicUsize>>,
        max_in_flight: Option<Arc<AtomicUsize>>,
    }

    impl Provider for ScriptedAttemptProvider {
        fn name(&self) -> &str {
            "fake"
        }
        fn model(&self) -> &str {
            "fake-model"
        }
        fn endpoint_display(&self) -> &str {
            "memory://fake"
        }
        fn chat_stream<'a>(
            &'a self,
            _messages: &'a [Message],
            _tools: &'a [ToolSpec],
            _options: ChatOptions<'a>,
            sink: Option<mpsc::Sender<StreamEvent>>,
        ) -> ChatFuture<'a> {
            let reply = self
                .turns
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Reply {
                    reasoning: None,
                    text: Some("done".into()),
                    tool_calls: vec![],
                    usage: Some((100, 20)),
                    cached_tokens: None,
                    cost_usd: None,
                    timing: None,
                    truncated: false,
                });
            let delay = self.delay;
            let in_flight = self.in_flight.clone();
            let max_in_flight = self.max_in_flight.clone();
            Box::pin(async move {
                if let (Some(cur), Some(max)) = (&in_flight, &max_in_flight) {
                    let now = cur.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(now, Ordering::SeqCst);
                }
                if !delay.is_zero() {
                    tokio::time::sleep(delay).await;
                }
                if let Some(tx) = sink
                    && let Some(ref text) = reply.text
                {
                    let _ = tx.send(StreamEvent::Text(text.clone())).await;
                }
                if let Some(cur) = &in_flight {
                    cur.fetch_sub(1, Ordering::SeqCst);
                }
                Ok(reply)
            })
        }
        fn dry_run_request(&self, _: &[Message], _: &[ToolSpec]) -> serde_json::Value {
            serde_json::json!({})
        }
    }

    struct MapFactory {
        providers: Vec<Arc<dyn Provider>>,
    }

    impl AttemptEnvFactory for MapFactory {
        fn build(
            &self,
            attempt_id: usize,
            worktree_path: PathBuf,
            _build_env: BuildEnvOverrides,
        ) -> AttemptEnvFuture {
            let provider = Arc::clone(&self.providers[attempt_id]);
            Box::pin(async move {
                let guard = PathGuard::default_for(&worktree_path)?;
                let mut registry = Registry::new();
                registry.register(WriteFileTool::boxed_with_description(guard, "write file"));
                let policy = Policy::default().with_override("write_file", Decision::Allow);
                Ok(AttemptEnvironment {
                    provider,
                    registry,
                    policy,
                    context: ContextManager::default(),
                    system_prompt: "You are capy.".into(),
                    sandbox: None,
                    session: None,
                    session_id: Some(format!("sess-{attempt_id}")),
                })
            })
        }
    }

    fn write_reply(path: &str, content: &str, prompt_tokens: u32) -> Reply {
        Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![ToolCall {
                id: "c1".into(),
                name: "write_file".into(),
                arguments: serde_json::json!({"path": path, "content": content}).to_string(),
                opaque_metadata: None,
            }],
            usage: Some((prompt_tokens, 25)),
            cached_tokens: None,
            cost_usd: None,
            timing: Some(RequestTiming {
                prompt_tokens,
                ttft_ms: 40,
                total_ms: 100,
                decode_ms: None,
            }),
            truncated: false,
        }
    }

    #[test]
    fn default_concurrency_serializes_ollama_and_parallelizes_cloud() {
        assert_eq!(default_concurrency("ollama", 4), 1);
        assert_eq!(default_concurrency("Ollama", 4), 1);
        assert_eq!(default_concurrency("anthropic", 4), 4);
        assert_eq!(default_concurrency("openai", 2), 2);
        assert_eq!(default_concurrency("gemini", 8), 4);
    }

    #[test]
    fn shared_prefix_covers_full_system_prompt_and_task_before_diversity_hint() {
        let sys =
            "You are capy.\nWorking directory: .\n\n".to_string() + &"instruction ".repeat(80);
        let task = "Fix the parser bug with full edge-case handling across all modules.";
        let calls = vec![
            vec![Message::System(sys.clone()), Message::User(task.into())],
            vec![
                Message::System(sys.clone()),
                Message::User(format!("{task}\n\nApproach hint: minimal local fix.")),
            ],
            vec![
                Message::System(sys),
                Message::User(format!("{task}\n\nApproach hint: root-cause refactor.")),
            ],
        ];
        let shared = compute_shared_prefix_tokens(&calls);
        assert!(
            shared >= 200,
            "expected full shared system+task prefix (>= 200 tokens), got {shared}"
        );
    }

    #[test]
    fn attempt_0_is_always_clean_baseline_under_diversity_both() {
        let profiles = build_attempt_profiles(4, DiversityMode::Both, None);
        assert_eq!(profiles[0].temperature, Some(0.0));
        assert_eq!(profiles[0].seed, None);
        assert_eq!(profiles[0].strategy_hint, None);

        assert_eq!(profiles[1].temperature, Some(0.3));
        assert_eq!(profiles[1].seed, Some(1001));
        assert!(profiles[1].strategy_hint.is_some());

        assert_eq!(profiles[2].temperature, Some(0.5));
        assert_eq!(profiles[3].temperature, Some(0.7));
    }

    #[tokio::test]
    async fn sequential_runner_selects_smaller_passing_attempt_and_cleans_worktrees() {
        let repo = init_repo();
        let before = git_sync(repo.path(), &["worktree", "list"]);

        // Attempt 0: writes wrong value -> check fails
        // Attempt 1: writes right value + extra 4 lines -> check passes (larger diff)
        // Attempt 2: writes right value (1 line) -> check passes (smaller diff -> WINNER)
        let factory = Arc::new(MapFactory {
            providers: vec![
                Arc::new(ScriptedAttemptProvider {
                    turns: Mutex::new(
                        vec![
                            write_reply("answer.txt", "still wrong\n", 120),
                            Reply {
                                reasoning: None,
                                text: Some("attempted 0".into()),
                                tool_calls: vec![],
                                usage: Some((150, 10)),
                                cached_tokens: None,
                                cost_usd: None,
                                timing: None,
                                truncated: false,
                            },
                        ]
                        .into(),
                    ),
                    delay: Duration::ZERO,
                    in_flight: None,
                    max_in_flight: None,
                }),
                Arc::new(ScriptedAttemptProvider {
                    turns: Mutex::new(
                        vec![
                            write_reply("answer.txt", "ok\nline2\nline3\nline4\n", 120),
                            Reply {
                                reasoning: None,
                                text: Some("attempted 1".into()),
                                tool_calls: vec![],
                                usage: Some((150, 10)),
                                cached_tokens: None,
                                cost_usd: None,
                                timing: None,
                                truncated: false,
                            },
                        ]
                        .into(),
                    ),
                    delay: Duration::ZERO,
                    in_flight: None,
                    max_in_flight: None,
                }),
                Arc::new(ScriptedAttemptProvider {
                    turns: Mutex::new(
                        vec![
                            write_reply("answer.txt", "ok\n", 120),
                            Reply {
                                reasoning: None,
                                text: Some("attempted 2".into()),
                                tool_calls: vec![],
                                usage: Some((150, 10)),
                                cached_tokens: None,
                                cost_usd: None,
                                timing: None,
                                truncated: false,
                            },
                        ]
                        .into(),
                    ),
                    delay: Duration::ZERO,
                    in_flight: None,
                    max_in_flight: None,
                }),
            ],
        });

        let cfg = ParallelConfig {
            project_dir: repo.path().to_path_buf(),
            task: "Fix answer.txt so first line is ok".into(),
            attempts: 3,
            concurrency: 1,
            model_concurrency: 1,
            diversity: DiversityMode::Both,
            base_temperature: None,
            max_turns: 4,
            check: Some(CheckCommand::Shell(
                "head -n 1 answer.txt | grep -qx ok".into(),
            )),
            check_timeout: Duration::from_secs(10),
            stop_on_first_pass: false,
            manual_without_check: false,
            shared_target: false,
            price: None,
            seed_history: Vec::new(),
        };

        let out = run_parallel_attempts(
            cfg,
            factory,
            None,
            Some("chain-1".into()),
            CancellationToken::new(),
            None,
        )
        .await
        .unwrap();

        assert_eq!(out.verdict.winner_attempt_id, Some(2));
        assert!(!out.attempts[0].check_passed());
        assert!(out.attempts[1].check_passed());
        assert!(out.attempts[2].check_passed());
        assert!(out.attempts[2].total_diff_lines() < out.attempts[1].total_diff_lines());
        assert!(out.telemetry.model_calls >= 6);
        assert!(out.telemetry.shared_prefix_tokens > 0);
        assert_eq!(before, git_sync(repo.path(), &["worktree", "list"]));
    }

    #[tokio::test]
    async fn concurrent_runner_respects_model_semaphore_and_parallelizes_work() {
        let repo = init_repo();
        let in_flight = Arc::new(AtomicUsize::new(0));
        let max_in_flight = Arc::new(AtomicUsize::new(0));

        let make_prov = || -> Arc<dyn Provider> {
            Arc::new(ScriptedAttemptProvider {
                turns: Mutex::new(
                    vec![Reply {
                        reasoning: None,
                        text: Some("done".into()),
                        tool_calls: vec![],
                        usage: Some((50, 10)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    }]
                    .into(),
                ),
                delay: Duration::from_millis(80),
                in_flight: Some(Arc::clone(&in_flight)),
                max_in_flight: Some(Arc::clone(&max_in_flight)),
            })
        };

        // 4 attempts with concurrency=4, model_concurrency=2 -> max_in_flight must be <= 2
        // and total time should be ~2 waves (~160ms), clearly faster than 4 sequential (320ms).
        let factory = Arc::new(MapFactory {
            providers: (0..4).map(|_| make_prov()).collect(),
        });
        let cfg = ParallelConfig {
            project_dir: repo.path().to_path_buf(),
            task: "say done".into(),
            attempts: 4,
            concurrency: 4,
            model_concurrency: 2,
            diversity: DiversityMode::None,
            base_temperature: None,
            max_turns: 2,
            check: None,
            check_timeout: Duration::from_secs(5),
            stop_on_first_pass: false,
            manual_without_check: false,
            shared_target: false,
            price: None,
            seed_history: Vec::new(),
        };

        let out = run_parallel_attempts(cfg, factory, None, None, CancellationToken::new(), None)
            .await
            .unwrap();

        assert_eq!(out.attempts.len(), 4);
        assert_eq!(max_in_flight.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn early_cancellation_stops_slow_siblings_promptly_with_zero_leaked_worktrees() {
        let repo = init_repo();
        let before = git_sync(repo.path(), &["worktree", "list"]);

        // Attempt 0 finishes immediately and passes check; attempts 1..3 sleep 5 seconds!
        let mut providers: Vec<Arc<dyn Provider>> = vec![Arc::new(ScriptedAttemptProvider {
            turns: Mutex::new(
                vec![
                    write_reply("answer.txt", "ok\n", 80),
                    Reply {
                        reasoning: None,
                        text: Some("fast pass".into()),
                        tool_calls: vec![],
                        usage: Some((90, 10)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    },
                ]
                .into(),
            ),
            delay: Duration::ZERO,
            in_flight: None,
            max_in_flight: None,
        })];
        for _ in 1..4 {
            providers.push(Arc::new(ScriptedAttemptProvider {
                turns: Mutex::new(
                    vec![Reply {
                        reasoning: None,
                        text: Some("slow".into()),
                        tool_calls: vec![],
                        usage: Some((80, 10)),
                        cached_tokens: None,
                        cost_usd: None,
                        timing: None,
                        truncated: false,
                    }]
                    .into(),
                ),
                delay: Duration::from_secs(5),
                in_flight: None,
                max_in_flight: None,
            }));
        }

        let factory = Arc::new(MapFactory { providers });
        let cfg = ParallelConfig {
            project_dir: repo.path().to_path_buf(),
            task: "fix fast".into(),
            attempts: 4,
            concurrency: 4,
            model_concurrency: 4,
            diversity: DiversityMode::Both,
            base_temperature: None,
            max_turns: 4,
            check: Some(CheckCommand::Shell("grep -qx ok answer.txt".into())),
            check_timeout: Duration::from_secs(10),
            stop_on_first_pass: true,
            manual_without_check: false,
            shared_target: false,
            price: None,
            seed_history: Vec::new(),
        };

        let started = Instant::now();
        let out = run_parallel_attempts(cfg, factory, None, None, CancellationToken::new(), None)
            .await
            .unwrap();
        let elapsed = started.elapsed();

        assert_eq!(out.verdict.winner_attempt_id, Some(0));
        assert!(
            elapsed < Duration::from_secs(2),
            "early cancellation took too long: {elapsed:?}"
        );
        for slow in &out.attempts[1..] {
            assert_eq!(slow.status, AttemptStatus::Cancelled);
        }
        assert_eq!(before, git_sync(repo.path(), &["worktree", "list"]));
    }

    struct PanickingFactory {
        panic_attempt_id: usize,
        ok_provider: Arc<dyn Provider>,
    }

    impl AttemptEnvFactory for PanickingFactory {
        fn build(
            &self,
            attempt_id: usize,
            worktree_path: PathBuf,
            _build_env: BuildEnvOverrides,
        ) -> AttemptEnvFuture {
            let panic_id = self.panic_attempt_id;
            let provider = Arc::clone(&self.ok_provider);
            Box::pin(async move {
                if attempt_id == panic_id {
                    panic!("simulated panic in attempt {attempt_id}");
                }
                let _ = worktree_path;
                let registry = Registry::new();
                Ok(AttemptEnvironment {
                    provider,
                    registry,
                    policy: Policy::default(),
                    context: ContextManager::default(),
                    system_prompt: "You are capy.".into(),
                    sandbox: None,
                    session: None,
                    session_id: Some(format!("sess-{attempt_id}")),
                })
            })
        }
    }

    #[tokio::test]
    async fn panicked_attempt_preserves_real_attempt_id_without_collision() {
        let repo = init_repo();
        let ok_provider: Arc<dyn Provider> = Arc::new(ScriptedAttemptProvider {
            turns: Mutex::new(Vec::new().into()),
            delay: Duration::from_millis(50),
            in_flight: None,
            max_in_flight: None,
        });
        let factory = Arc::new(PanickingFactory {
            panic_attempt_id: 1,
            ok_provider,
        });
        let cfg = ParallelConfig {
            project_dir: repo.path().to_path_buf(),
            task: "say hi".into(),
            attempts: 3,
            concurrency: 3,
            model_concurrency: 3,
            diversity: DiversityMode::None,
            base_temperature: None,
            max_turns: 2,
            check: None,
            check_timeout: Duration::from_secs(5),
            stop_on_first_pass: false,
            manual_without_check: false,
            shared_target: false,
            price: None,
            seed_history: Vec::new(),
        };

        let out = run_parallel_attempts(cfg, factory, None, None, CancellationToken::new(), None)
            .await
            .unwrap();

        let ids: Vec<usize> = out.attempts.iter().map(|a| a.attempt_id).collect();
        assert_eq!(ids, vec![0, 1, 2]);
        assert_eq!(out.attempts[0].status, AttemptStatus::Ok);
        assert_eq!(out.attempts[1].status, AttemptStatus::Error);
        assert_eq!(out.attempts[2].status, AttemptStatus::Ok);
    }
}

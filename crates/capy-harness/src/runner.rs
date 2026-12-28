use crate::HarnessError;
use crate::features::{FEATURES_REL_PATH, Feature, FeatureId, load_features, sha256_hex};
use crate::git;
pub use crate::guard::RUN_STATE_REL_PATH;
use crate::report::{RunReport, write_run_reports};
use capy_core::config::{
    DEFAULT_FEATURE_MAX_DURATION_SECS, DEFAULT_MAX_CONSECUTIVE_SKIPS, DEFAULT_MAX_FEATURE_ATTEMPTS,
    DEFAULT_RUN_MAX_DURATION_SECS, MAX_ATTENDED_RUN_DURATION_SECS, RoleKind,
};
use capy_core::session::utc_now_rfc3339;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};
use tokio::sync::{Notify, mpsc};
use uuid::Uuid;

pub const REPORTS_REL_DIR: &str = ".capy/reports";
pub const RUN_SCHEMA_VERSION: u32 = 1;
const IDENTICAL_ERROR_STALL_THRESHOLD: u32 = 2;

pub type RunFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStage {
    Planning,
    Contracting,
    Building,
    Evaluating,
    Committing,
    Finished,
}

impl RunStage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Planning => "planning",
            Self::Contracting => "contracting",
            Self::Building => "building",
            Self::Evaluating => "evaluating",
            Self::Committing => "committing",
            Self::Finished => "finished",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BudgetLimitKind {
    WallClock,
    Tokens,
    CostUsd,
    FeatureWallClock,
    FeatureTokens,
}

impl BudgetLimitKind {
    pub fn is_per_feature(self) -> bool {
        matches!(self, Self::FeatureWallClock | Self::FeatureTokens)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StopReason {
    AllFeaturesPassed,
    BudgetExceeded {
        limit: BudgetLimitKind,
        detail: String,
    },
    UserCancelled,
    Stalled {
        reason: String,
    },
    PlanAborted,
    Error {
        message: String,
    },
}

impl StopReason {
    pub fn display_summary(&self) -> String {
        match self {
            Self::AllFeaturesPassed => "all features passed".into(),
            Self::BudgetExceeded { detail, .. } => format!("budget exceeded: {detail}"),
            Self::UserCancelled => "cancelled by user".into(),
            Self::Stalled { reason } => format!("stalled: {reason}"),
            Self::PlanAborted => "plan aborted by user".into(),
            Self::Error { message } => format!("error: {message}"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BudgetUsage {
    pub elapsed_secs: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_usd: Option<f64>,
}

impl BudgetUsage {
    pub fn total_tokens(&self) -> u64 {
        self.prompt_tokens.saturating_add(self.completion_tokens)
    }

    pub fn add_tokens(&mut self, prompt: u64, completion: u64, cost: Option<f64>) {
        self.prompt_tokens = self.prompt_tokens.saturating_add(prompt);
        self.completion_tokens = self.completion_tokens.saturating_add(completion);
        if let Some(c) = cost {
            self.cost_usd = Some(self.cost_usd.unwrap_or(0.0) + c);
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FeatureStats {
    pub attempts: u32,
    pub resets: u32,
    pub eval_rounds: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error_hash: Option<String>,
    pub consecutive_same_errors: u32,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SkippedFeature {
    pub id: FeatureId,
    pub reason: String,
    pub attempts: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlakyCheckRecord {
    pub feature_id: FeatureId,
    pub check_command: Vec<String>,
    pub observed_at: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalVerdictRecord {
    pub feature_id: FeatureId,
    pub sprint: u32,
    pub passed: bool,
    pub summary: String,
    pub recorded_at: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionRef {
    pub session_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<String>,
    pub role: RoleKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_id: Option<FeatureId>,
    pub model: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunState {
    pub schema_version: u32,
    pub run_id: String,
    pub goal: String,
    pub started_at: String,
    pub updated_at: String,
    pub stage: RunStage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused_stage: Option<RunStage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_feature: Option<FeatureId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_sprint_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_eval_feedback: Option<String>,
    pub sprint: u32,
    #[serde(default)]
    pub resume_count: u32,
    #[serde(default)]
    pub consecutive_skips: u32,
    pub feature_attempts: BTreeMap<FeatureId, FeatureStats>,
    pub skipped_features: Vec<SkippedFeature>,
    #[serde(default)]
    pub flaky_checks: Vec<FlakyCheckRecord>,
    #[serde(default)]
    pub eval_verdicts: Vec<EvalVerdictRecord>,
    pub sessions: Vec<SessionRef>,
    pub resets: u32,
    pub budget_used: BudgetUsage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub features_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pre_feature_commit: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_reason: Option<StopReason>,
}

impl RunState {
    pub fn new(goal: impl Into<String>) -> Self {
        let now = utc_now_rfc3339();
        let id = format!("run-{}", Uuid::now_v7().simple());
        Self {
            schema_version: RUN_SCHEMA_VERSION,
            run_id: id,
            goal: goal.into(),
            started_at: now.clone(),
            updated_at: now,
            stage: RunStage::Planning,
            paused_stage: None,
            active_feature: None,
            active_sprint_id: None,
            last_eval_feedback: None,
            sprint: 0,
            resume_count: 0,
            consecutive_skips: 0,
            feature_attempts: BTreeMap::new(),
            skipped_features: Vec::new(),
            flaky_checks: Vec::new(),
            eval_verdicts: Vec::new(),
            sessions: Vec::new(),
            resets: 0,
            budget_used: BudgetUsage::default(),
            features_sha256: None,
            head_commit: None,
            pre_feature_commit: None,
            stop_reason: None,
        }
    }

    fn skipped_id_set(&self) -> HashSet<FeatureId> {
        self.skipped_features.iter().map(|s| s.id.clone()).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RunEvent {
    RunStarted {
        run_id: String,
        goal: String,
        total_features: usize,
    },
    StageChanged {
        stage: RunStage,
    },
    FeaturePicked {
        id: FeatureId,
        description: String,
        attempt: u32,
    },
    RoleStarted {
        role: RoleKind,
        model: String,
        session_id: String,
    },
    ResetTriggered {
        count: u32,
        reason: String,
    },
    EvaluatorVerdict {
        feature_id: FeatureId,
        sprint: u32,
        passed: bool,
        summary: String,
    },
    FeaturePassed {
        id: FeatureId,
        passing_count: usize,
        total_count: usize,
    },
    FeatureSkipped {
        id: FeatureId,
        reason: String,
    },
    FlakyCheckDetected {
        feature_id: FeatureId,
        detail: String,
    },
    BudgetUpdated {
        elapsed_secs: u64,
        max_secs: u64,
        tokens_used: u64,
        max_tokens: Option<u64>,
        cost_usd: Option<f64>,
    },
    RunFinished {
        stop_reason: StopReason,
        report_path: Option<PathBuf>,
    },
}

/// Maximum wall-clock duration allowed for `--yolo` unattended runs (24 hours).
pub const MAX_YOLO_RUN_DURATION_SECS: u64 = 24 * 60 * 60;

/// Validates attended-run duration caps, `--yolo` isolation & budget gates, and priced USD cap checks.
pub fn validate_run_safety(
    max_duration: Duration,
    allow_long_run: bool,
    yolo: bool,
    has_explicit_budget: bool,
    capabilities: &capy_core::sandbox::IsolationCapabilities,
    max_cost_usd: Option<f64>,
    unpriced_models: &[String],
) -> Result<(), HarnessError> {
    if max_duration.is_zero() {
        return Err(HarnessError::Validation(
            "`--max-duration` must be greater than 0".into(),
        ));
    }
    let secs = max_duration.as_secs();
    if yolo {
        if !capabilities.supports_yolo() {
            let missing = capabilities.missing_for_yolo().join(", ");
            return Err(HarnessError::Validation(format!(
                "`--yolo` refused: verified strong isolation is not active (missing: {missing}); \
                 pass `--isolation microvm` (requires `--features microvm` + guest image) or run on Linux with CoW + NetNS + cgroups v2"
            )));
        }
        if !has_explicit_budget {
            return Err(HarnessError::Validation(
                "`--yolo` requires at least one explicit budget cap (`--max-duration`, `--max-tokens`, or `--max-cost-usd`)"
                    .into(),
            ));
        }
        if secs > MAX_YOLO_RUN_DURATION_SECS {
            return Err(HarnessError::Validation(format!(
                "`--max-duration` ({secs}s) exceeds the 24h `--yolo` ceiling"
            )));
        }
    } else {
        if secs > MAX_ATTENDED_RUN_DURATION_SECS {
            return Err(HarnessError::Validation(format!(
                "`--max-duration` ({secs}s) exceeds the 4h attended ceiling; pass `--yolo` with verified isolation (`--isolation microvm` or full Linux stack) for overnight runs up to 24h"
            )));
        }
        if secs > DEFAULT_RUN_MAX_DURATION_SECS && !allow_long_run {
            return Err(HarnessError::Validation(format!(
                "`--max-duration` ({secs}s) exceeds the 1h default; pass `--allow-long-run` explicitly for attended runs up to 4h"
            )));
        }
    }
    if let Some(cost) = max_cost_usd {
        if !cost.is_finite() || cost <= 0.0 {
            return Err(HarnessError::Validation(
                "`--max-cost-usd` must be a finite number greater than 0".into(),
            ));
        }
        if !unpriced_models.is_empty() {
            return Err(HarnessError::Validation(format!(
                "`--max-cost-usd` requires `[pricing]` entries for active model(s): {}",
                unpriced_models.join(", ")
            )));
        }
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub struct RunBudgets {
    pub max_duration: Duration,
    pub max_tokens: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub max_feature_duration: Duration,
    pub max_feature_tokens: Option<u64>,
    pub max_feature_attempts: u32,
    pub max_consecutive_skips: u32,
    pub use_evaluator: bool,
    pub use_sprint_contracts: bool,
}

impl Default for RunBudgets {
    fn default() -> Self {
        Self {
            max_duration: Duration::from_secs(DEFAULT_RUN_MAX_DURATION_SECS),
            max_tokens: None,
            max_cost_usd: None,
            max_feature_duration: Duration::from_secs(DEFAULT_FEATURE_MAX_DURATION_SECS),
            max_feature_tokens: None,
            max_feature_attempts: DEFAULT_MAX_FEATURE_ATTEMPTS,
            max_consecutive_skips: DEFAULT_MAX_CONSECUTIVE_SKIPS,
            use_evaluator: true,
            use_sprint_contracts: true,
        }
    }
}

/// Shared signal handle allowing `Ctrl-C`, `SIGTERM`, or mid-turn budget callbacks
/// to wake and interrupt `RunController` cleanly.
#[derive(Debug, Default)]
pub struct RunStopSignal {
    cancelled: AtomicBool,
    notify: Notify,
}

impl RunStopSignal {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn trigger(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    pub fn is_triggered(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    pub async fn notified(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_triggered() {
            return;
        }
        notified.await;
    }
}

#[derive(Debug, Default)]
struct LiveBudgetInner {
    window_tokens: u64,
    window_cost_usd: f64,
    feature_tokens: u64,
    in_feature: bool,
    pending_prompt_tokens: u64,
    pending_completion_tokens: u64,
    pending_cost_usd: Option<f64>,
    pending_sessions: Vec<SessionRef>,
    hit: Option<(BudgetLimitKind, String)>,
}

/// Thread-safe live token/cost tracker shared between `RunController` and `RunExecutor`
/// so mid-stage token/USD caps trigger immediately and in-flight usage survives interrupts.
#[derive(Debug)]
pub struct LiveBudget {
    budgets: RunBudgets,
    inner: Mutex<LiveBudgetInner>,
    notify: Notify,
}

impl LiveBudget {
    pub fn new(budgets: RunBudgets) -> Arc<Self> {
        Arc::new(Self {
            budgets,
            inner: Mutex::new(LiveBudgetInner::default()),
            notify: Notify::new(),
        })
    }

    pub fn begin_stage(&self, in_feature: bool) {
        let mut g = self.inner.lock().expect("live budget mutex poisoned");
        g.in_feature = in_feature;
        if !in_feature
            && g.hit
                .as_ref()
                .is_some_and(|(kind, _)| kind.is_per_feature())
        {
            g.hit = None;
        }
    }

    pub fn start_feature(&self) {
        let mut g = self.inner.lock().expect("live budget mutex poisoned");
        g.feature_tokens = 0;
        if g.hit
            .as_ref()
            .is_some_and(|(kind, _)| kind.is_per_feature())
        {
            g.hit = None;
        }
    }

    pub fn record_turn_usage(
        &self,
        prompt: u64,
        completion: u64,
        cost: Option<f64>,
    ) -> Option<(BudgetLimitKind, String)> {
        let total = prompt.saturating_add(completion);
        let triggered = {
            let mut g = self.inner.lock().expect("live budget mutex poisoned");
            g.window_tokens = g.window_tokens.saturating_add(total);
            if g.in_feature {
                g.feature_tokens = g.feature_tokens.saturating_add(total);
            }
            if let Some(c) = cost {
                g.window_cost_usd += c;
                g.pending_cost_usd = Some(g.pending_cost_usd.unwrap_or(0.0) + c);
            }
            g.pending_prompt_tokens = g.pending_prompt_tokens.saturating_add(prompt);
            g.pending_completion_tokens = g.pending_completion_tokens.saturating_add(completion);

            let hit = if let Some(max_tok) = self.budgets.max_tokens
                && g.window_tokens >= max_tok
            {
                Some((
                    BudgetLimitKind::Tokens,
                    format!("token limit {max_tok} reached ({} used)", g.window_tokens),
                ))
            } else if let Some(max_usd) = self.budgets.max_cost_usd
                && g.window_cost_usd >= max_usd
            {
                Some((
                    BudgetLimitKind::CostUsd,
                    format!(
                        "USD cost limit ${max_usd:.4} reached (${:.4} spent)",
                        g.window_cost_usd
                    ),
                ))
            } else if g.in_feature
                && let Some(max_ftok) = self.budgets.max_feature_tokens
                && g.feature_tokens >= max_ftok
            {
                Some((
                    BudgetLimitKind::FeatureTokens,
                    format!(
                        "per-feature token limit {max_ftok} reached ({} used)",
                        g.feature_tokens
                    ),
                ))
            } else {
                None
            };
            if let Some(ref h) = hit
                && g.hit.is_none()
            {
                g.hit = Some(h.clone());
            }
            hit
        };
        if triggered.is_some() {
            self.notify.notify_waiters();
        }
        triggered
    }

    pub fn record_session(&self, session: SessionRef) {
        self.inner
            .lock()
            .expect("live budget mutex poisoned")
            .pending_sessions
            .push(session);
    }

    pub fn drain_pending(&self) -> StageUsage {
        let mut g = self.inner.lock().expect("live budget mutex poisoned");
        let usage = StageUsage {
            prompt_tokens: g.pending_prompt_tokens,
            completion_tokens: g.pending_completion_tokens,
            cost_usd: g.pending_cost_usd,
            sessions: std::mem::take(&mut g.pending_sessions),
        };
        g.pending_prompt_tokens = 0;
        g.pending_completion_tokens = 0;
        g.pending_cost_usd = None;
        usage
    }

    pub fn budget_hit(&self) -> Option<(BudgetLimitKind, String)> {
        self.inner
            .lock()
            .expect("live budget mutex poisoned")
            .hit
            .clone()
    }

    pub async fn hit_notified(&self) -> (BudgetLimitKind, String) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(hit) = self.budget_hit() {
                return hit;
            }
            notified.await;
        }
    }
}

/// Tracks invocation-window budgets (reset on `--resume`) while updating lifetime totals on `RunState`.
#[derive(Debug)]
pub struct BudgetTracker {
    budgets: RunBudgets,
    window_start: Instant,
    prior_elapsed_secs: u64,
    window_tokens: u64,
    window_cost_usd: f64,
    feature_start: Instant,
    feature_tokens: u64,
}

impl BudgetTracker {
    pub fn new(budgets: RunBudgets, prior_elapsed_secs: u64) -> Self {
        let now = Instant::now();
        Self {
            budgets,
            window_start: now,
            prior_elapsed_secs,
            window_tokens: 0,
            window_cost_usd: 0.0,
            feature_start: now,
            feature_tokens: 0,
        }
    }

    pub fn start_feature(&mut self) {
        self.feature_start = Instant::now();
        self.feature_tokens = 0;
    }

    pub fn record_usage(&mut self, state: &mut RunState, usage: &StageUsage) {
        let total = usage.prompt_tokens.saturating_add(usage.completion_tokens);
        self.window_tokens = self.window_tokens.saturating_add(total);
        self.feature_tokens = self.feature_tokens.saturating_add(total);
        if let Some(cost) = usage.cost_usd {
            self.window_cost_usd += cost;
        }
        state
            .budget_used
            .add_tokens(usage.prompt_tokens, usage.completion_tokens, usage.cost_usd);
        self.sync_elapsed(state);
    }

    pub fn sync_elapsed(&self, state: &mut RunState) {
        state.budget_used.elapsed_secs = self
            .prior_elapsed_secs
            .saturating_add(self.window_start.elapsed().as_secs());
    }

    pub fn window_elapsed(&self) -> Duration {
        self.window_start.elapsed()
    }

    pub fn remaining_run_time(&self) -> Duration {
        self.budgets
            .max_duration
            .saturating_sub(self.window_start.elapsed())
    }

    pub fn remaining_feature_time(&self) -> Duration {
        self.budgets
            .max_feature_duration
            .saturating_sub(self.feature_start.elapsed())
    }

    pub fn check_run_budget(&self) -> Option<(BudgetLimitKind, String)> {
        if self.window_start.elapsed() >= self.budgets.max_duration {
            return Some((
                BudgetLimitKind::WallClock,
                format!(
                    "wall-clock limit {}s reached",
                    self.budgets.max_duration.as_secs()
                ),
            ));
        }
        if let Some(max_tok) = self.budgets.max_tokens
            && self.window_tokens >= max_tok
        {
            return Some((
                BudgetLimitKind::Tokens,
                format!(
                    "token limit {max_tok} reached ({} used)",
                    self.window_tokens
                ),
            ));
        }
        if let Some(max_usd) = self.budgets.max_cost_usd
            && self.window_cost_usd >= max_usd
        {
            return Some((
                BudgetLimitKind::CostUsd,
                format!(
                    "USD cost limit ${max_usd:.4} reached (${:.4} spent)",
                    self.window_cost_usd
                ),
            ));
        }
        None
    }

    pub fn check_feature_budget(&self) -> Option<(BudgetLimitKind, String)> {
        if self.feature_start.elapsed() >= self.budgets.max_feature_duration {
            return Some((
                BudgetLimitKind::FeatureWallClock,
                format!(
                    "per-feature time limit {}s reached",
                    self.budgets.max_feature_duration.as_secs()
                ),
            ));
        }
        if let Some(max_tok) = self.budgets.max_feature_tokens
            && self.feature_tokens >= max_tok
        {
            return Some((
                BudgetLimitKind::FeatureTokens,
                format!(
                    "per-feature token limit {max_tok} reached ({} used)",
                    self.feature_tokens
                ),
            ));
        }
        None
    }
}

pub fn save_run_state_atomic(project_root: &Path, state: &RunState) -> Result<(), HarnessError> {
    let path = project_root.join(RUN_STATE_REL_PATH);
    let mut bytes = serde_json::to_vec_pretty(state).map_err(|e| HarnessError::Serialize {
        context: "run state".into(),
        message: e.to_string(),
    })?;
    bytes.push(b'\n');
    capy_tools::write_atomic(&path, &bytes)?;
    Ok(())
}

/// Validates that an identifier used as a single filename or subdirectory name
/// (such as `run_id` or `sprint_id`) cannot escape its parent directory.
pub fn validate_safe_id(label: &str, id: &str) -> Result<(), HarnessError> {
    if id.is_empty()
        || id == "."
        || id == ".."
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(HarnessError::Validation(format!(
            "invalid {label} `{id}`: must contain only ASCII letters, digits, `-`, or `_`"
        )));
    }
    Ok(())
}

pub fn load_run_state(project_root: &Path) -> Result<Option<RunState>, HarnessError> {
    let path = project_root.join(RUN_STATE_REL_PATH);
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(HarnessError::io(
                format!("failed to read {}", path.display()),
                e,
            ));
        }
    };
    let state: RunState = serde_json::from_slice(&bytes).map_err(|source| HarnessError::Json {
        path: path.clone(),
        source,
    })?;
    if state.schema_version != RUN_SCHEMA_VERSION {
        return Err(HarnessError::Validation(format!(
            "unsupported {} schema_version {} (expected {RUN_SCHEMA_VERSION})",
            path.display(),
            state.schema_version
        )));
    }
    validate_safe_id("run_id", &state.run_id)?;
    if let Some(sid) = state.active_sprint_id.as_deref() {
        validate_safe_id("active_sprint_id", sid)?;
    }
    Ok(Some(state))
}

#[derive(Debug, Clone, Default)]
pub struct ResumeIntegrityReport {
    pub warnings: Vec<String>,
}

/// Validates `.capy/features.json` SHA-256 and git `HEAD` against persisted `RunState`.
pub async fn validate_resume_integrity(
    project_root: &Path,
    state: &mut RunState,
    force: bool,
) -> Result<ResumeIntegrityReport, HarnessError> {
    let mut warnings = Vec::new();
    let current_features_sha = compute_features_sha256(project_root)?;
    let current_head = git::head_commit(project_root).await?;

    let mut drifts = Vec::new();
    match (&state.features_sha256, &current_features_sha) {
        (Some(expected_sha), current) if current.as_deref() != Some(expected_sha.as_str()) => {
            drifts.push(format!(
                "{FEATURES_REL_PATH} changed externally since run state was saved"
            ));
        }
        (None, Some(_)) => {
            drifts.push(format!(
                "{RUN_STATE_REL_PATH} is missing `features_sha256` integrity hash"
            ));
        }
        _ => {}
    }
    match (&state.head_commit, &current_head) {
        (Some(expected_head), current) if current.as_deref() != Some(expected_head.as_str()) => {
            drifts.push(format!(
                "git HEAD changed externally (expected {}, found {})",
                expected_head,
                current.as_deref().unwrap_or("<none>")
            ));
        }
        (None, Some(_)) => {
            drifts.push(format!(
                "{RUN_STATE_REL_PATH} is missing `head_commit` integrity hash"
            ));
        }
        _ => {}
    }

    if !drifts.is_empty() {
        if force {
            for d in drifts {
                warnings.push(format!("--force-resume ignoring drift: {d}"));
            }
            state.features_sha256 = current_features_sha;
            state.head_commit = current_head;
        } else {
            return Err(HarnessError::Validation(format!(
                "cannot resume: {}; pass `--force-resume` to override",
                drifts.join("; ")
            )));
        }
    }

    Ok(ResumeIntegrityReport { warnings })
}

fn compute_features_sha256(project_root: &Path) -> Result<Option<String>, HarnessError> {
    let path = project_root.join(FEATURES_REL_PATH);
    match fs::read(&path) {
        Ok(bytes) => Ok(Some(sha256_hex(&bytes))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(HarnessError::io(
            format!("failed to read {}", path.display()),
            e,
        )),
    }
}

/// Normalizes volatile timings/whitespace from a check error and hashes via SHA-256
/// so identical repeated failures are caught even if test durations vary.
pub fn normalize_and_hash_error(raw: &str) -> String {
    static TIMING_RE: OnceLock<Regex> = OnceLock::new();
    static ROUND_RE: OnceLock<Regex> = OnceLock::new();
    let timing_re = TIMING_RE.get_or_init(|| {
        Regex::new(r"\b\d+(?:\.\d+)?\s*(?:ms|s|secs?|seconds?)\b").expect("valid timing regex")
    });
    let round_re =
        ROUND_RE.get_or_init(|| Regex::new(r"(?i)\bround\s+\d+\b").expect("valid round regex"));
    let stripped = timing_re.replace_all(raw, "<TIME>");
    let stripped = round_re.replace_all(&stripped, "Round <N>");
    let normalized = stripped
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    sha256_hex(normalized.as_bytes())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FeatureFailureAction {
    Retry,
    Skip { reason: String },
}

pub fn record_feature_failure(
    stats: &mut FeatureStats,
    error_output: Option<&str>,
    flaky_detected: bool,
    max_attempts: u32,
) -> FeatureFailureAction {
    stats.attempts = stats.attempts.saturating_add(1);

    if !flaky_detected && let Some(err) = error_output.filter(|s| !s.trim().is_empty()) {
        let hash = normalize_and_hash_error(err);
        if stats.last_error_hash.as_deref() == Some(hash.as_str()) {
            stats.consecutive_same_errors = stats.consecutive_same_errors.saturating_add(1);
        } else {
            stats.last_error_hash = Some(hash);
            stats.consecutive_same_errors = 1;
        }
        if stats.consecutive_same_errors >= IDENTICAL_ERROR_STALL_THRESHOLD {
            return FeatureFailureAction::Skip {
                reason: format!(
                    "repeated identical failing check error ({} times in a row)",
                    stats.consecutive_same_errors
                ),
            };
        }
    }

    if stats.attempts >= max_attempts {
        let suffix = if flaky_detected {
            " (flaky check observed)"
        } else {
            ""
        };
        return FeatureFailureAction::Skip {
            reason: format!(
                "exhausted {}/{} attempts{suffix}",
                stats.attempts, max_attempts
            ),
        };
    }

    FeatureFailureAction::Retry
}

#[derive(Debug, Clone, Default)]
pub struct StageUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cost_usd: Option<f64>,
    pub sessions: Vec<SessionRef>,
}

#[derive(Debug, Clone)]
pub enum PlanStageOutcome {
    Approved { usage: StageUsage },
    Aborted,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct ContractStageRequest {
    pub feature: Feature,
    pub sprint: u32,
    pub existing_sprint_id: Option<String>,
}

#[derive(Debug, Clone)]
pub enum ContractStageOutcome {
    Agreed {
        sprint_id: String,
        usage: StageUsage,
    },
    Failed {
        error: String,
        usage: StageUsage,
    },
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct BuildStageRequest {
    pub feature: Feature,
    pub sprint: u32,
    pub sprint_id: Option<String>,
    pub previous_feedback: Option<String>,
    pub eval_round: u32,
}

#[derive(Debug, Clone)]
pub enum BuildOutcomeKind {
    MarkedPassing {
        summary: Option<String>,
    },
    SubmittedForEval {
        sprint_id: String,
        summary: Option<String>,
    },
    Failed {
        error: String,
    },
    Cancelled,
    BudgetHit {
        kind: BudgetLimitKind,
        detail: String,
    },
}

#[derive(Debug, Clone)]
pub struct BuildStageOutcome {
    pub kind: BuildOutcomeKind,
    pub resets: u32,
    pub flaky_detected: bool,
    pub flaky_detail: Option<String>,
    pub usage: StageUsage,
}

#[derive(Debug, Clone)]
pub struct EvalStageRequest {
    pub feature: Feature,
    pub sprint: u32,
    pub sprint_id: String,
    pub eval_round: u32,
    pub base_commit: Option<String>,
}

#[derive(Debug, Clone)]
pub enum EvalOutcomeKind {
    Passed {
        summary: String,
    },
    Failed {
        feedback: String,
        summary: String,
    },
    Cancelled,
    BudgetHit {
        kind: BudgetLimitKind,
        detail: String,
    },
}

#[derive(Debug, Clone)]
pub struct EvalStageOutcome {
    pub kind: EvalOutcomeKind,
    pub flaky_detected: bool,
    pub flaky_detail: Option<String>,
    pub usage: StageUsage,
}

#[derive(Debug, Clone)]
pub struct CommitStageRequest {
    pub feature: Feature,
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct CommitStageOutcome {
    pub commit_hash: Option<String>,
}

/// Narrow execution boundary implemented by `ProjectRunExecutor` (and fake executors in tests).
pub trait RunExecutor: Send {
    fn plan<'a>(
        &'a mut self,
        goal: &'a str,
        force: bool,
        events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<PlanStageOutcome, HarnessError>>;

    fn contract<'a>(
        &'a mut self,
        req: ContractStageRequest,
        events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<ContractStageOutcome, HarnessError>>;

    fn build<'a>(
        &'a mut self,
        req: BuildStageRequest,
        events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<BuildStageOutcome, HarnessError>>;

    fn evaluate<'a>(
        &'a mut self,
        req: EvalStageRequest,
        events: &'a mpsc::Sender<RunEvent>,
    ) -> RunFuture<'a, Result<EvalStageOutcome, HarnessError>>;

    fn commit<'a>(
        &'a mut self,
        req: CommitStageRequest,
    ) -> RunFuture<'a, Result<CommitStageOutcome, HarnessError>>;

    fn save_wip<'a>(
        &'a mut self,
        feature: &'a Feature,
        reason: &'a str,
        budget_exceeded: bool,
    ) -> RunFuture<'a, Result<(), HarnessError>>;

    fn rollback_feature<'a>(
        &'a mut self,
        feature: &'a Feature,
        base_commit: Option<&'a str>,
        sprint_id: Option<&'a str>,
        reason: &'a str,
    ) -> RunFuture<'a, Result<Option<String>, HarnessError>>;

    fn synthesize_crash_handoff<'a>(
        &'a mut self,
        feature: &'a Feature,
    ) -> RunFuture<'a, Result<(), HarnessError>>;

    fn refresh_protected(&mut self) -> Result<(), HarnessError> {
        Ok(())
    }
}

pub struct RunController<E: RunExecutor> {
    project_root: PathBuf,
    budgets: RunBudgets,
    executor: E,
    events: mpsc::Sender<RunEvent>,
    stop_signal: Arc<RunStopSignal>,
    live_budget: Option<Arc<LiveBudget>>,
}

impl<E: RunExecutor> RunController<E> {
    pub fn new(
        project_root: impl Into<PathBuf>,
        budgets: RunBudgets,
        executor: E,
        events: mpsc::Sender<RunEvent>,
        stop_signal: Arc<RunStopSignal>,
    ) -> Self {
        Self {
            project_root: project_root.into(),
            budgets,
            executor,
            events,
            stop_signal,
            live_budget: None,
        }
    }

    pub fn with_live_budget(mut self, live_budget: Arc<LiveBudget>) -> Self {
        self.live_budget = Some(live_budget);
        self
    }

    pub async fn run_new(
        mut self,
        goal: String,
        force_replan: bool,
    ) -> Result<(RunState, Option<PathBuf>), HarnessError> {
        let mut state = RunState::new(goal);
        let features_exist = self.project_root.join(FEATURES_REL_PATH).is_file();
        if features_exist && !force_replan {
            let list = load_features(&self.project_root.join(FEATURES_REL_PATH))?;
            if state.goal.trim().is_empty() {
                state.goal = list.project.clone();
            }
            state.stage = RunStage::Building;
        } else {
            state.stage = RunStage::Planning;
        }
        self.persist(&mut state).await?;
        let mut tracker = BudgetTracker::new(self.budgets.clone(), 0);
        Box::pin(self.drive(state, &mut tracker, force_replan, false)).await
    }

    pub async fn resume(
        mut self,
        mut state: RunState,
        force_resume: bool,
    ) -> Result<(RunState, Option<PathBuf>), HarnessError> {
        validate_resume_integrity(&self.project_root, &mut state, force_resume).await?;

        if state.stage == RunStage::Finished {
            match &state.stop_reason {
                Some(StopReason::AllFeaturesPassed) => {
                    self.emit(RunEvent::RunFinished {
                        stop_reason: StopReason::AllFeaturesPassed,
                        report_path: None,
                    })
                    .await;
                    return Ok((state, None));
                }
                Some(StopReason::BudgetExceeded { .. } | StopReason::UserCancelled) => {
                    state.stage = state.paused_stage.take().unwrap_or(RunStage::Building);
                    state.stop_reason = None;
                }
                Some(other) if !force_resume => {
                    return Err(HarnessError::Validation(format!(
                        "cannot resume run `{}` stopped due to {}; pass `--force-resume` to retry",
                        state.run_id,
                        other.display_summary()
                    )));
                }
                _ => {
                    let was_stalled = matches!(state.stop_reason, Some(StopReason::Stalled { .. }));
                    state.stage = state.paused_stage.take().unwrap_or(RunStage::Building);
                    state.stop_reason = None;
                    if was_stalled && force_resume {
                        // Reset skip/stall counters so `--force-resume` actually retries
                        // previously stalled features instead of stalling immediately again.
                        state.skipped_features.clear();
                        state.consecutive_skips = 0;
                        state.active_feature = None;
                        state.active_sprint_id = None;
                        for stats in state.feature_attempts.values_mut() {
                            if !stats.passed {
                                stats.attempts = 0;
                                stats.consecutive_same_errors = 0;
                                stats.last_error_hash = None;
                            }
                        }
                    }
                }
            }
        }

        state.resume_count = state.resume_count.saturating_add(1);
        let resuming_build = state.stage == RunStage::Building && state.active_feature.is_some();
        let prior_elapsed = state.budget_used.elapsed_secs;
        self.persist(&mut state).await?;
        let mut tracker = BudgetTracker::new(self.budgets.clone(), prior_elapsed);
        Box::pin(self.drive(state, &mut tracker, false, resuming_build)).await
    }

    async fn drive(
        &mut self,
        mut state: RunState,
        tracker: &mut BudgetTracker,
        force_replan: bool,
        mut resuming_dirty_build: bool,
    ) -> Result<(RunState, Option<PathBuf>), HarnessError> {
        let stop_reason = match self
            .drive_loop(&mut state, tracker, force_replan, &mut resuming_dirty_build)
            .await
        {
            Ok(reason) => reason,
            Err(e) => StopReason::Error {
                message: e.to_string(),
            },
        };
        self.finish(state, tracker, stop_reason).await
    }

    async fn drive_loop(
        &mut self,
        state: &mut RunState,
        tracker: &mut BudgetTracker,
        force_replan: bool,
        resuming_dirty_build: &mut bool,
    ) -> Result<StopReason, HarnessError> {
        if state.stage == RunStage::Planning
            && let Some(stop) = self.step_planning(state, tracker, force_replan).await?
        {
            return Ok(stop);
        }

        let initial_features = load_features(&self.project_root.join(FEATURES_REL_PATH))?;
        self.emit(RunEvent::RunStarted {
            run_id: state.run_id.clone(),
            goal: state.goal.clone(),
            total_features: initial_features.features.len(),
        })
        .await;

        loop {
            if self.stop_signal.is_triggered() {
                self.pause_active_feature(state, "paused by user cancel", false)
                    .await?;
                return Ok(StopReason::UserCancelled);
            }
            if let Some((limit, detail)) = tracker.check_run_budget() {
                self.pause_active_feature(state, "paused at budget limit", true)
                    .await?;
                return Ok(StopReason::BudgetExceeded { limit, detail });
            }

            let features = load_features(&self.project_root.join(FEATURES_REL_PATH))?;

            if state.active_feature.is_none() {
                let skipped = state.skipped_id_set();
                let Some(next_feat) = features.pick_next_excluding(&skipped) else {
                    return Ok(if state.skipped_features.is_empty() {
                        StopReason::AllFeaturesPassed
                    } else {
                        StopReason::Stalled {
                            reason: build_stall_summary(state),
                        }
                    });
                };

                state.active_feature = Some(next_feat.id.clone());
                state.sprint = state.sprint.saturating_add(1);
                state.active_sprint_id = None;
                state.last_eval_feedback = None;
                state.pre_feature_commit = git::head_commit(&self.project_root).await?;
                tracker.start_feature();
                if let Some(lb) = &self.live_budget {
                    lb.start_feature();
                }

                let next_attempt = state
                    .feature_attempts
                    .get(&next_feat.id)
                    .map_or(1, |s| s.attempts.saturating_add(1));
                self.emit(RunEvent::FeaturePicked {
                    id: next_feat.id.clone(),
                    description: next_feat.description.clone(),
                    attempt: next_attempt,
                })
                .await;

                state.stage = if self.budgets.use_evaluator && self.budgets.use_sprint_contracts {
                    RunStage::Contracting
                } else {
                    RunStage::Building
                };
                self.persist(state).await?;
                self.emit(RunEvent::StageChanged { stage: state.stage })
                    .await;
            }

            let active_id = state.active_feature.clone().expect("active_feature set");
            let active_feat = features.get(&active_id).cloned().ok_or_else(|| {
                HarnessError::Validation(format!(
                    "active feature `{active_id}` missing from {FEATURES_REL_PATH}"
                ))
            })?;

            // If `mark_passing` or `grade_sprint` flipped `passes = true` on disk right
            // before a crash, Ctrl-C, or budget hit, advance straight to Committing on
            // resume so we never fail `prepare_session` and roll back completed work.
            if active_feat.passes() && state.stage != RunStage::Committing {
                state.stage = RunStage::Committing;
                self.persist(state).await?;
                self.emit(RunEvent::StageChanged {
                    stage: RunStage::Committing,
                })
                .await;
            }

            if let Some((_kind, detail)) = tracker.check_feature_budget() {
                if let Some(stop) = self
                    .skip_active_feature(state, &active_feat, &detail)
                    .await?
                {
                    return Ok(stop);
                }
                continue;
            }

            let step_stop = match state.stage {
                RunStage::Contracting => {
                    self.step_contracting(state, tracker, &active_feat).await?
                }
                RunStage::Building => {
                    self.step_building(state, tracker, &active_feat, resuming_dirty_build)
                        .await?
                }
                RunStage::Evaluating => self.step_evaluating(state, tracker, &active_feat).await?,
                RunStage::Committing => {
                    self.step_committing(state, &active_feat).await?;
                    None
                }
                RunStage::Planning | RunStage::Finished => {
                    state.active_feature = None;
                    None
                }
            };
            if let Some(stop) = step_stop {
                return Ok(stop);
            }
        }
    }

    async fn step_planning(
        &mut self,
        state: &mut RunState,
        tracker: &mut BudgetTracker,
        force_replan: bool,
    ) -> Result<Option<StopReason>, HarnessError> {
        let features_exist = self.project_root.join(FEATURES_REL_PATH).is_file();
        if !features_exist || force_replan {
            self.emit(RunEvent::StageChanged {
                stage: RunStage::Planning,
            })
            .await;
            let goal = state.goal.clone();
            let plan_res = run_bounded(
                &self.stop_signal,
                &self.budgets,
                tracker,
                self.live_budget.as_deref(),
                false,
                self.executor.plan(&goal, force_replan, &self.events),
            )
            .await;
            self.flush_live_usage(state, tracker).await;
            match plan_res {
                BoundedResult::Done(Ok(PlanStageOutcome::Approved { usage })) => {
                    self.record_stage_usage(state, tracker, usage).await;
                }
                BoundedResult::Done(Ok(PlanStageOutcome::Aborted)) => {
                    return Ok(Some(StopReason::PlanAborted));
                }
                BoundedResult::Done(Ok(PlanStageOutcome::Cancelled)) | BoundedResult::Cancelled => {
                    state.paused_stage = Some(RunStage::Planning);
                    return Ok(Some(StopReason::UserCancelled));
                }
                BoundedResult::BudgetHit(limit, detail) => {
                    state.paused_stage = Some(RunStage::Planning);
                    return Ok(Some(StopReason::BudgetExceeded { limit, detail }));
                }
                BoundedResult::Done(Err(e)) => {
                    return Ok(Some(StopReason::Error {
                        message: e.to_string(),
                    }));
                }
            }
        }
        state.stage = RunStage::Building;
        self.persist(state).await?;
        Ok(None)
    }

    async fn step_contracting(
        &mut self,
        state: &mut RunState,
        tracker: &mut BudgetTracker,
        active_feat: &Feature,
    ) -> Result<Option<StopReason>, HarnessError> {
        let req = ContractStageRequest {
            feature: active_feat.clone(),
            sprint: state.sprint,
            existing_sprint_id: state.active_sprint_id.clone(),
        };
        let res = run_bounded(
            &self.stop_signal,
            &self.budgets,
            tracker,
            self.live_budget.as_deref(),
            true,
            self.executor.contract(req, &self.events),
        )
        .await;
        self.flush_live_usage(state, tracker).await;
        match res {
            BoundedResult::Done(Ok(ContractStageOutcome::Agreed { sprint_id, usage })) => {
                self.record_stage_usage(state, tracker, usage).await;
                state.active_sprint_id = Some(sprint_id);
                state.stage = RunStage::Building;
                self.persist(state).await?;
                self.emit(RunEvent::StageChanged {
                    stage: RunStage::Building,
                })
                .await;
                Ok(None)
            }
            BoundedResult::Done(Ok(ContractStageOutcome::Failed { error, usage })) => {
                self.record_stage_usage(state, tracker, usage).await;
                self.handle_feature_failure(state, active_feat, Some(&error), false)
                    .await
            }
            BoundedResult::Done(Ok(ContractStageOutcome::Cancelled)) | BoundedResult::Cancelled => {
                self.pause_active_feature(state, "paused by user cancel", false)
                    .await?;
                Ok(Some(StopReason::UserCancelled))
            }
            BoundedResult::BudgetHit(kind, detail) => {
                self.handle_budget_hit(state, active_feat, kind, detail)
                    .await
            }
            BoundedResult::Done(Err(e)) => {
                self.handle_feature_failure(state, active_feat, Some(&e.to_string()), false)
                    .await
            }
        }
    }

    async fn step_building(
        &mut self,
        state: &mut RunState,
        tracker: &mut BudgetTracker,
        active_feat: &Feature,
        resuming_dirty_build: &mut bool,
    ) -> Result<Option<StopReason>, HarnessError> {
        if *resuming_dirty_build {
            *resuming_dirty_build = false;
            self.executor.synthesize_crash_handoff(active_feat).await?;
        }
        let eval_round = state
            .feature_attempts
            .get(&active_feat.id)
            .map_or(1, |s| s.eval_rounds.saturating_add(1));
        let req = BuildStageRequest {
            feature: active_feat.clone(),
            sprint: state.sprint,
            sprint_id: state.active_sprint_id.clone(),
            previous_feedback: state.last_eval_feedback.clone(),
            eval_round,
        };
        let res = run_bounded(
            &self.stop_signal,
            &self.budgets,
            tracker,
            self.live_budget.as_deref(),
            true,
            self.executor.build(req, &self.events),
        )
        .await;
        self.flush_live_usage(state, tracker).await;
        match res {
            BoundedResult::Done(Ok(outcome)) => {
                self.record_stage_usage(state, tracker, outcome.usage).await;
                state.resets = state.resets.saturating_add(outcome.resets);
                {
                    let stats = state
                        .feature_attempts
                        .entry(active_feat.id.clone())
                        .or_default();
                    stats.resets = stats.resets.saturating_add(outcome.resets);
                }
                if outcome.flaky_detected {
                    let detail = outcome
                        .flaky_detail
                        .unwrap_or_else(|| "flaky check during 2x verification".into());
                    self.record_flaky(state, active_feat, detail).await;
                }
                match outcome.kind {
                    BuildOutcomeKind::MarkedPassing { summary } => {
                        if let Some(s) = summary {
                            state
                                .feature_attempts
                                .entry(active_feat.id.clone())
                                .or_default()
                                .summary = Some(s);
                        }
                        state.stage = RunStage::Committing;
                        self.persist(state).await?;
                        self.emit(RunEvent::StageChanged {
                            stage: RunStage::Committing,
                        })
                        .await;
                        Ok(None)
                    }
                    BuildOutcomeKind::SubmittedForEval { sprint_id, summary } => {
                        state.active_sprint_id = Some(sprint_id);
                        if let Some(s) = summary {
                            state
                                .feature_attempts
                                .entry(active_feat.id.clone())
                                .or_default()
                                .summary = Some(s);
                        }
                        state.stage = RunStage::Evaluating;
                        self.persist(state).await?;
                        self.emit(RunEvent::StageChanged {
                            stage: RunStage::Evaluating,
                        })
                        .await;
                        Ok(None)
                    }
                    BuildOutcomeKind::Failed { error } => {
                        self.handle_feature_failure(
                            state,
                            active_feat,
                            Some(&error),
                            outcome.flaky_detected,
                        )
                        .await
                    }
                    BuildOutcomeKind::Cancelled => {
                        self.pause_active_feature(state, "paused by user cancel", false)
                            .await?;
                        Ok(Some(StopReason::UserCancelled))
                    }
                    BuildOutcomeKind::BudgetHit { kind, detail } => {
                        self.handle_budget_hit(state, active_feat, kind, detail)
                            .await
                    }
                }
            }
            BoundedResult::Cancelled => {
                self.pause_active_feature(state, "paused by user cancel", false)
                    .await?;
                Ok(Some(StopReason::UserCancelled))
            }
            BoundedResult::BudgetHit(kind, detail) => {
                self.handle_budget_hit(state, active_feat, kind, detail)
                    .await
            }
            BoundedResult::Done(Err(e)) => {
                self.handle_feature_failure(state, active_feat, Some(&e.to_string()), false)
                    .await
            }
        }
    }

    async fn step_evaluating(
        &mut self,
        state: &mut RunState,
        tracker: &mut BudgetTracker,
        active_feat: &Feature,
    ) -> Result<Option<StopReason>, HarnessError> {
        let sprint_id = state
            .active_sprint_id
            .clone()
            .unwrap_or_else(|| format!("{:03}-{}", state.sprint, active_feat.id));
        let eval_round = state
            .feature_attempts
            .get(&active_feat.id)
            .map_or(1, |s| s.eval_rounds.saturating_add(1));
        let req = EvalStageRequest {
            feature: active_feat.clone(),
            sprint: state.sprint,
            sprint_id,
            eval_round,
            base_commit: state.pre_feature_commit.clone(),
        };
        let res = run_bounded(
            &self.stop_signal,
            &self.budgets,
            tracker,
            self.live_budget.as_deref(),
            true,
            self.executor.evaluate(req, &self.events),
        )
        .await;
        self.flush_live_usage(state, tracker).await;
        match res {
            BoundedResult::Done(Ok(outcome)) => {
                self.record_stage_usage(state, tracker, outcome.usage).await;
                {
                    let stats = state
                        .feature_attempts
                        .entry(active_feat.id.clone())
                        .or_default();
                    stats.eval_rounds = stats.eval_rounds.saturating_add(1);
                }
                if outcome.flaky_detected {
                    let detail = outcome
                        .flaky_detail
                        .unwrap_or_else(|| "flaky check during evaluation".into());
                    self.record_flaky(state, active_feat, detail).await;
                }
                match outcome.kind {
                    EvalOutcomeKind::Passed { summary } => {
                        state.eval_verdicts.push(EvalVerdictRecord {
                            feature_id: active_feat.id.clone(),
                            sprint: state.sprint,
                            passed: true,
                            summary: summary.clone(),
                            recorded_at: utc_now_rfc3339(),
                        });
                        self.emit(RunEvent::EvaluatorVerdict {
                            feature_id: active_feat.id.clone(),
                            sprint: state.sprint,
                            passed: true,
                            summary: summary.clone(),
                        })
                        .await;
                        state
                            .feature_attempts
                            .entry(active_feat.id.clone())
                            .or_default()
                            .summary = Some(summary);
                        state.stage = RunStage::Committing;
                        self.persist(state).await?;
                        self.emit(RunEvent::StageChanged {
                            stage: RunStage::Committing,
                        })
                        .await;
                        Ok(None)
                    }
                    EvalOutcomeKind::Failed { feedback, summary } => {
                        state.eval_verdicts.push(EvalVerdictRecord {
                            feature_id: active_feat.id.clone(),
                            sprint: state.sprint,
                            passed: false,
                            summary: summary.clone(),
                            recorded_at: utc_now_rfc3339(),
                        });
                        self.emit(RunEvent::EvaluatorVerdict {
                            feature_id: active_feat.id.clone(),
                            sprint: state.sprint,
                            passed: false,
                            summary,
                        })
                        .await;
                        state.last_eval_feedback = Some(feedback.clone());
                        if let Some(stop) = self
                            .handle_feature_failure(
                                state,
                                active_feat,
                                Some(&feedback),
                                outcome.flaky_detected,
                            )
                            .await?
                        {
                            return Ok(Some(stop));
                        }
                        if state.active_feature.is_some() {
                            state.stage = RunStage::Building;
                            self.persist(state).await?;
                            self.emit(RunEvent::StageChanged {
                                stage: RunStage::Building,
                            })
                            .await;
                        }
                        Ok(None)
                    }
                    EvalOutcomeKind::Cancelled => {
                        self.pause_active_feature(state, "paused by user cancel", false)
                            .await?;
                        Ok(Some(StopReason::UserCancelled))
                    }
                    EvalOutcomeKind::BudgetHit { kind, detail } => {
                        self.handle_budget_hit(state, active_feat, kind, detail)
                            .await
                    }
                }
            }
            BoundedResult::Cancelled => {
                self.pause_active_feature(state, "paused by user cancel", false)
                    .await?;
                Ok(Some(StopReason::UserCancelled))
            }
            BoundedResult::BudgetHit(kind, detail) => {
                self.handle_budget_hit(state, active_feat, kind, detail)
                    .await
            }
            BoundedResult::Done(Err(e)) => {
                self.handle_feature_failure(state, active_feat, Some(&e.to_string()), false)
                    .await
            }
        }
    }

    async fn step_committing(
        &mut self,
        state: &mut RunState,
        active_feat: &Feature,
    ) -> Result<(), HarnessError> {
        let summary = state
            .feature_attempts
            .get(&active_feat.id)
            .and_then(|s| s.summary.clone());
        let _committed = self
            .executor
            .commit(CommitStageRequest {
                feature: active_feat.clone(),
                summary,
            })
            .await?;
        {
            let stats = state
                .feature_attempts
                .entry(active_feat.id.clone())
                .or_default();
            stats.attempts = stats.attempts.max(1);
            stats.passed = true;
        }
        state.consecutive_skips = 0;

        let updated = load_features(&self.project_root.join(FEATURES_REL_PATH))?;
        let (passing_count, total_count) = updated.counts();
        self.emit(RunEvent::FeaturePassed {
            id: active_feat.id.clone(),
            passing_count,
            total_count,
        })
        .await;

        state.active_feature = None;
        state.active_sprint_id = None;
        state.last_eval_feedback = None;
        state.pre_feature_commit = None;
        self.persist(state).await
    }

    async fn record_flaky(&mut self, state: &mut RunState, feature: &Feature, detail: String) {
        state.flaky_checks.push(FlakyCheckRecord {
            feature_id: feature.id.clone(),
            check_command: feature.check.clone(),
            observed_at: utc_now_rfc3339(),
            detail: detail.clone(),
        });
        self.emit(RunEvent::FlakyCheckDetected {
            feature_id: feature.id.clone(),
            detail,
        })
        .await;
    }

    async fn handle_budget_hit(
        &mut self,
        state: &mut RunState,
        active_feat: &Feature,
        kind: BudgetLimitKind,
        detail: String,
    ) -> Result<Option<StopReason>, HarnessError> {
        if kind.is_per_feature() {
            self.skip_active_feature(state, active_feat, &detail).await
        } else {
            self.pause_active_feature(state, "paused at budget limit", true)
                .await?;
            Ok(Some(StopReason::BudgetExceeded {
                limit: kind,
                detail,
            }))
        }
    }

    async fn handle_feature_failure(
        &mut self,
        state: &mut RunState,
        feature: &Feature,
        error_output: Option<&str>,
        flaky_detected: bool,
    ) -> Result<Option<StopReason>, HarnessError> {
        let stats = state
            .feature_attempts
            .entry(feature.id.clone())
            .or_default();
        let action = record_feature_failure(
            stats,
            error_output,
            flaky_detected,
            self.budgets.max_feature_attempts,
        );
        match action {
            FeatureFailureAction::Retry => {
                self.persist(state).await?;
                Ok(None)
            }
            FeatureFailureAction::Skip { reason } => {
                self.skip_active_feature(state, feature, &reason).await
            }
        }
    }

    async fn skip_active_feature(
        &mut self,
        state: &mut RunState,
        feature: &Feature,
        reason: &str,
    ) -> Result<Option<StopReason>, HarnessError> {
        let patch_path = self
            .executor
            .rollback_feature(
                feature,
                state.pre_feature_commit.as_deref(),
                state.active_sprint_id.as_deref(),
                reason,
            )
            .await?;
        let attempts = state
            .feature_attempts
            .get(&feature.id)
            .map_or(1, |s| s.attempts.max(1));
        state.skipped_features.push(SkippedFeature {
            id: feature.id.clone(),
            reason: reason.to_string(),
            attempts,
            patch_path,
        });
        state.consecutive_skips = state.consecutive_skips.saturating_add(1);
        state.active_feature = None;
        state.active_sprint_id = None;
        state.last_eval_feedback = None;
        state.pre_feature_commit = None;

        self.emit(RunEvent::FeatureSkipped {
            id: feature.id.clone(),
            reason: reason.to_string(),
        })
        .await;
        self.persist(state).await?;

        if state.consecutive_skips >= self.budgets.max_consecutive_skips {
            return Ok(Some(StopReason::Stalled {
                reason: build_stall_summary(state),
            }));
        }
        Ok(None)
    }

    async fn pause_active_feature(
        &mut self,
        state: &mut RunState,
        reason: &str,
        budget_exceeded: bool,
    ) -> Result<(), HarnessError> {
        state.paused_stage = Some(state.stage);
        if let Some(active_id) = state.active_feature.clone()
            && let Ok(features) = load_features(&self.project_root.join(FEATURES_REL_PATH))
            && let Some(feat) = features.get(&active_id)
        {
            self.executor
                .save_wip(feat, reason, budget_exceeded)
                .await?;
        }
        Ok(())
    }

    async fn finish(
        &mut self,
        mut state: RunState,
        tracker: &mut BudgetTracker,
        stop_reason: StopReason,
    ) -> Result<(RunState, Option<PathBuf>), HarnessError> {
        tracker.sync_elapsed(&mut state);
        state.stage = RunStage::Finished;
        state.stop_reason = Some(stop_reason.clone());
        self.persist(&mut state).await?;

        let features = load_features(&self.project_root.join(FEATURES_REL_PATH)).ok();
        let report = RunReport::from_state(&state, features.as_ref());
        let report_path = match write_run_reports(&self.project_root, &report) {
            Ok(paths) => {
                let _ = self.executor.refresh_protected();
                Some(paths.markdown)
            }
            Err(_) => None,
        };

        self.emit(RunEvent::StageChanged {
            stage: RunStage::Finished,
        })
        .await;
        self.emit(RunEvent::RunFinished {
            stop_reason,
            report_path: report_path.clone(),
        })
        .await;

        Ok((state, report_path))
    }

    async fn flush_live_usage(&mut self, state: &mut RunState, tracker: &mut BudgetTracker) {
        let Some(lb) = &self.live_budget else {
            return;
        };
        let usage = lb.drain_pending();
        if usage.prompt_tokens > 0
            || usage.completion_tokens > 0
            || usage.cost_usd.is_some()
            || !usage.sessions.is_empty()
        {
            self.record_stage_usage(state, tracker, usage).await;
        }
    }

    async fn record_stage_usage(
        &mut self,
        state: &mut RunState,
        tracker: &mut BudgetTracker,
        usage: StageUsage,
    ) {
        if usage.prompt_tokens == 0
            && usage.completion_tokens == 0
            && usage.cost_usd.is_none()
            && usage.sessions.is_empty()
        {
            tracker.sync_elapsed(state);
            return;
        }
        tracker.record_usage(state, &usage);
        state.sessions.extend(usage.sessions);
        self.emit(RunEvent::BudgetUpdated {
            elapsed_secs: state.budget_used.elapsed_secs,
            max_secs: self.budgets.max_duration.as_secs(),
            tokens_used: state.budget_used.total_tokens(),
            max_tokens: self.budgets.max_tokens,
            cost_usd: state.budget_used.cost_usd,
        })
        .await;
    }

    async fn persist(&mut self, state: &mut RunState) -> Result<(), HarnessError> {
        state.updated_at = utc_now_rfc3339();
        state.features_sha256 = compute_features_sha256(&self.project_root)?;
        state.head_commit = git::head_commit(&self.project_root).await?;
        save_run_state_atomic(&self.project_root, state)?;
        self.executor.refresh_protected()?;
        Ok(())
    }

    async fn emit(&self, event: RunEvent) {
        let _ = self.events.send(event).await;
    }
}

async fn run_bounded<T, F>(
    stop_signal: &RunStopSignal,
    budgets: &RunBudgets,
    tracker: &BudgetTracker,
    live_budget: Option<&LiveBudget>,
    in_feature: bool,
    fut: F,
) -> BoundedResult<T>
where
    F: Future<Output = T>,
{
    Box::pin(run_bounded_inner(
        stop_signal,
        budgets,
        tracker,
        live_budget,
        in_feature,
        fut,
    ))
    .await
}

async fn run_bounded_inner<T, F>(
    stop_signal: &RunStopSignal,
    budgets: &RunBudgets,
    tracker: &BudgetTracker,
    live_budget: Option<&LiveBudget>,
    in_feature: bool,
    fut: F,
) -> BoundedResult<T>
where
    F: Future<Output = T>,
{
    if stop_signal.is_triggered() {
        return BoundedResult::Cancelled;
    }
    if let Some((kind, detail)) = tracker.check_run_budget() {
        return BoundedResult::BudgetHit(kind, detail);
    }
    if in_feature && let Some((kind, detail)) = tracker.check_feature_budget() {
        return BoundedResult::BudgetHit(kind, detail);
    }
    if let Some(lb) = live_budget {
        lb.begin_stage(in_feature);
    }

    let run_rem = tracker.remaining_run_time();
    let (wait_dur, timeout_kind, timeout_detail) = if in_feature {
        let feat_rem = tracker.remaining_feature_time();
        if feat_rem < run_rem {
            (
                feat_rem,
                BudgetLimitKind::FeatureWallClock,
                format!(
                    "per-feature time limit {}s reached",
                    budgets.max_feature_duration.as_secs()
                ),
            )
        } else {
            (
                run_rem,
                BudgetLimitKind::WallClock,
                format!(
                    "wall-clock limit {}s reached",
                    budgets.max_duration.as_secs()
                ),
            )
        }
    } else {
        (
            run_rem,
            BudgetLimitKind::WallClock,
            format!(
                "wall-clock limit {}s reached",
                budgets.max_duration.as_secs()
            ),
        )
    };

    tokio::select! {
        biased;
        _ = stop_signal.notified() => BoundedResult::Cancelled,
        (kind, detail) = async {
            if let Some(lb) = live_budget {
                lb.hit_notified().await
            } else {
                std::future::pending().await
            }
        } => BoundedResult::BudgetHit(kind, detail),
        _ = tokio::time::sleep(wait_dur) => BoundedResult::BudgetHit(timeout_kind, timeout_detail),
        res = fut => BoundedResult::Done(res),
    }
}

enum BoundedResult<T> {
    Done(T),
    Cancelled,
    BudgetHit(BudgetLimitKind, String),
}

fn build_stall_summary(state: &RunState) -> String {
    let parts: Vec<String> = state
        .skipped_features
        .iter()
        .map(|s| format!("{} ({})", s.id, s.reason))
        .collect();
    format!(
        "{} feature(s) skipped: {}",
        state.skipped_features.len(),
        parts.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{FeatureList, PassingEvidence, save_features_atomic};
    use std::collections::VecDeque;
    use tempfile::TempDir;

    fn write_test_features(root: &Path, specs: &[(&str, u32)]) {
        let feats: Vec<Feature> = specs
            .iter()
            .map(|(id, prio)| {
                Feature::new_failing(
                    FeatureId::new(*id).unwrap(),
                    "cli",
                    format!("Feature {id}"),
                    vec![format!("Verify {id}")],
                    vec!["cargo".into(), "test".into(), (*id).into()],
                    *prio,
                    None,
                )
            })
            .collect();
        let list = FeatureList::new("test-proj", feats);
        save_features_atomic(&root.join(FEATURES_REL_PATH), &list).unwrap();
    }

    fn mark_feature_passed_on_disk(root: &Path, id: &FeatureId) {
        let path = root.join(FEATURES_REL_PATH);
        let mut list = load_features(&path).unwrap();
        let ev = PassingEvidence::new(
            vec!["cargo".into(), "test".into()],
            0,
            2,
            utc_now_rfc3339(),
            "ok".into(),
        );
        list.get_mut(id).unwrap().mark_passing(ev);
        save_features_atomic(&path, &list).unwrap();
    }

    struct FakeExecutor {
        root: PathBuf,
        plan_specs: Vec<(String, u32)>,
        plan_abort: bool,
        build_outcomes: VecDeque<BuildStageOutcome>,
        eval_outcomes: VecDeque<EvalStageOutcome>,
        build_delay: Duration,
        planned_calls: usize,
        contract_calls: usize,
        build_calls: Vec<FeatureId>,
        eval_calls: Vec<FeatureId>,
        commit_calls: Vec<FeatureId>,
        wip_calls: Vec<(FeatureId, String, bool)>,
        rollback_calls: Vec<FeatureId>,
        crash_handoff_calls: Vec<FeatureId>,
    }

    impl FakeExecutor {
        fn new(root: &Path) -> Self {
            Self {
                root: root.to_path_buf(),
                plan_specs: vec![],
                plan_abort: false,
                build_outcomes: VecDeque::new(),
                eval_outcomes: VecDeque::new(),
                build_delay: Duration::ZERO,
                planned_calls: 0,
                contract_calls: 0,
                build_calls: vec![],
                eval_calls: vec![],
                commit_calls: vec![],
                wip_calls: vec![],
                rollback_calls: vec![],
                crash_handoff_calls: vec![],
            }
        }
    }

    impl RunExecutor for FakeExecutor {
        fn plan<'a>(
            &'a mut self,
            _goal: &'a str,
            _force: bool,
            _events: &'a mpsc::Sender<RunEvent>,
        ) -> RunFuture<'a, Result<PlanStageOutcome, HarnessError>> {
            Box::pin(async move {
                self.planned_calls += 1;
                if self.plan_abort {
                    return Ok(PlanStageOutcome::Aborted);
                }
                let specs: Vec<(&str, u32)> = self
                    .plan_specs
                    .iter()
                    .map(|(id, p)| (id.as_str(), *p))
                    .collect();
                write_test_features(&self.root, &specs);
                Ok(PlanStageOutcome::Approved {
                    usage: StageUsage {
                        prompt_tokens: 100,
                        completion_tokens: 50,
                        cost_usd: Some(0.01),
                        sessions: vec![SessionRef {
                            session_id: "plan-1".into(),
                            chain_id: None,
                            role: RoleKind::Planner,
                            feature_id: None,
                            model: "test-model".into(),
                            prompt_tokens: 100,
                            completion_tokens: 50,
                        }],
                    },
                })
            })
        }

        fn contract<'a>(
            &'a mut self,
            req: ContractStageRequest,
            _events: &'a mpsc::Sender<RunEvent>,
        ) -> RunFuture<'a, Result<ContractStageOutcome, HarnessError>> {
            Box::pin(async move {
                self.contract_calls += 1;
                Ok(ContractStageOutcome::Agreed {
                    sprint_id: format!("{:03}-{}", req.sprint, req.feature.id),
                    usage: StageUsage::default(),
                })
            })
        }

        fn build<'a>(
            &'a mut self,
            req: BuildStageRequest,
            _events: &'a mpsc::Sender<RunEvent>,
        ) -> RunFuture<'a, Result<BuildStageOutcome, HarnessError>> {
            Box::pin(async move {
                self.build_calls.push(req.feature.id.clone());
                if !self.build_delay.is_zero() {
                    tokio::time::sleep(self.build_delay).await;
                }
                let out = self
                    .build_outcomes
                    .pop_front()
                    .unwrap_or(BuildStageOutcome {
                        kind: BuildOutcomeKind::MarkedPassing {
                            summary: Some(format!("Done {}", req.feature.id)),
                        },
                        resets: 0,
                        flaky_detected: false,
                        flaky_detail: None,
                        usage: StageUsage {
                            prompt_tokens: 200,
                            completion_tokens: 100,
                            cost_usd: Some(0.01),
                            sessions: vec![],
                        },
                    });
                if matches!(out.kind, BuildOutcomeKind::MarkedPassing { .. }) {
                    mark_feature_passed_on_disk(&self.root, &req.feature.id);
                }
                Ok(out)
            })
        }

        fn evaluate<'a>(
            &'a mut self,
            req: EvalStageRequest,
            _events: &'a mpsc::Sender<RunEvent>,
        ) -> RunFuture<'a, Result<EvalStageOutcome, HarnessError>> {
            Box::pin(async move {
                self.eval_calls.push(req.feature.id.clone());
                let out = self.eval_outcomes.pop_front().unwrap_or(EvalStageOutcome {
                    kind: EvalOutcomeKind::Passed {
                        summary: format!("Verified {}", req.feature.id),
                    },
                    flaky_detected: false,
                    flaky_detail: None,
                    usage: StageUsage {
                        prompt_tokens: 50,
                        completion_tokens: 25,
                        cost_usd: Some(0.005),
                        sessions: vec![],
                    },
                });
                if matches!(out.kind, EvalOutcomeKind::Passed { .. }) {
                    mark_feature_passed_on_disk(&self.root, &req.feature.id);
                }
                Ok(out)
            })
        }

        fn commit<'a>(
            &'a mut self,
            req: CommitStageRequest,
        ) -> RunFuture<'a, Result<CommitStageOutcome, HarnessError>> {
            Box::pin(async move {
                self.commit_calls.push(req.feature.id);
                Ok(CommitStageOutcome {
                    commit_hash: Some("deadbee".into()),
                })
            })
        }

        fn save_wip<'a>(
            &'a mut self,
            feature: &'a Feature,
            reason: &'a str,
            budget_exceeded: bool,
        ) -> RunFuture<'a, Result<(), HarnessError>> {
            Box::pin(async move {
                self.wip_calls
                    .push((feature.id.clone(), reason.to_string(), budget_exceeded));
                Ok(())
            })
        }

        fn rollback_feature<'a>(
            &'a mut self,
            feature: &'a Feature,
            _base_commit: Option<&'a str>,
            sprint_id: Option<&'a str>,
            _reason: &'a str,
        ) -> RunFuture<'a, Result<Option<String>, HarnessError>> {
            Box::pin(async move {
                self.rollback_calls.push(feature.id.clone());
                Ok(sprint_id.map(|s| format!(".capy/sprints/{s}/failed.patch")))
            })
        }

        fn synthesize_crash_handoff<'a>(
            &'a mut self,
            feature: &'a Feature,
        ) -> RunFuture<'a, Result<(), HarnessError>> {
            Box::pin(async move {
                self.crash_handoff_calls.push(feature.id.clone());
                Ok(())
            })
        }
    }

    #[test]
    fn safety_validator_enforces_duration_yolo_isolation_and_pricing() {
        use capy_core::sandbox::IsolationCapabilities;

        let none = IsolationCapabilities::default();
        let macos_cow = IsolationCapabilities {
            filesystem_sandbox: true,
            egress_enforced: true,
            cow_workspace: true,
            resource_limits_enforced: false,
            microvm: false,
        };
        let linux_full = IsolationCapabilities {
            resource_limits_enforced: true,
            ..macos_cow.clone()
        };
        let microvm = IsolationCapabilities {
            microvm: true,
            ..IsolationCapabilities::default()
        };

        // Attended runs: 1h default, up to 4h with --allow-long-run.
        assert!(
            validate_run_safety(
                Duration::from_secs(3600),
                false,
                false,
                false,
                &none,
                None,
                &[]
            )
            .is_ok()
        );
        assert!(
            validate_run_safety(
                Duration::from_secs(3601),
                false,
                false,
                false,
                &none,
                None,
                &[]
            )
            .unwrap_err()
            .to_string()
            .contains("--allow-long-run")
        );
        assert!(
            validate_run_safety(
                Duration::from_secs(7200),
                true,
                false,
                false,
                &none,
                None,
                &[]
            )
            .is_ok()
        );
        assert!(
            validate_run_safety(
                Duration::from_secs(14401),
                true,
                false,
                false,
                &none,
                None,
                &[]
            )
            .unwrap_err()
            .to_string()
            .contains("--yolo")
        );

        // --yolo refused on degraded isolation or native macOS without MicroVM.
        assert!(
            validate_run_safety(
                Duration::from_secs(600),
                false,
                true,
                true,
                &none,
                None,
                &[]
            )
            .unwrap_err()
            .to_string()
            .contains("verified strong isolation")
        );
        assert!(
            validate_run_safety(
                Duration::from_secs(600),
                false,
                true,
                true,
                &macos_cow,
                None,
                &[]
            )
            .unwrap_err()
            .to_string()
            .contains("cgroups v2 or MicroVM")
        );

        // --yolo requires at least one explicit budget flag.
        assert!(
            validate_run_safety(
                Duration::from_secs(3600),
                false,
                true,
                false,
                &microvm,
                None,
                &[]
            )
            .unwrap_err()
            .to_string()
            .contains("explicit budget")
        );

        // --yolo succeeds up to 24h with verified MicroVM or full Linux stack + explicit budget.
        assert!(
            validate_run_safety(
                Duration::from_secs(8 * 3600),
                false,
                true,
                true,
                &linux_full,
                None,
                &[]
            )
            .is_ok()
        );
        assert!(
            validate_run_safety(
                Duration::from_secs(MAX_YOLO_RUN_DURATION_SECS),
                false,
                true,
                true,
                &microvm,
                None,
                &[]
            )
            .is_ok()
        );
        assert!(
            validate_run_safety(
                Duration::from_secs(MAX_YOLO_RUN_DURATION_SECS + 1),
                false,
                true,
                true,
                &microvm,
                None,
                &[]
            )
            .unwrap_err()
            .to_string()
            .contains("24h")
        );

        // Pricing validation still enforced.
        assert!(
            validate_run_safety(
                Duration::from_secs(600),
                false,
                false,
                false,
                &none,
                Some(1.0),
                &["qwen3:27b".into()]
            )
            .unwrap_err()
            .to_string()
            .contains("[pricing]")
        );
        assert!(
            validate_run_safety(
                Duration::from_secs(600),
                false,
                false,
                false,
                &none,
                Some(1.0),
                &[]
            )
            .is_ok()
        );
    }

    #[test]
    fn normalize_error_hash_ignores_volatile_timings() {
        let a = "test add ... FAILED\nfinished in 0.42s\n";
        let b = "  test add ... FAILED  \n\nfinished in 3.19s";
        assert_eq!(normalize_and_hash_error(a), normalize_and_hash_error(b));
        assert_ne!(
            normalize_and_hash_error(a),
            normalize_and_hash_error("different failure")
        );
    }

    #[tokio::test]
    async fn multi_feature_priority_order_with_plan_and_reports() {
        let dir = TempDir::new().unwrap();
        let mut fake = FakeExecutor::new(dir.path());
        fake.plan_specs = vec![("F001".into(), 2), ("F002".into(), 1), ("F003".into(), 3)];
        let (tx, mut rx) = mpsc::channel(128);
        let budgets = RunBudgets {
            use_evaluator: false,
            use_sprint_contracts: false,
            ..RunBudgets::default()
        };
        let ctrl = RunController::new(dir.path(), budgets, fake, tx, RunStopSignal::new());
        let (state, report_path) = ctrl.run_new("Build a CLI".into(), false).await.unwrap();

        assert_eq!(state.stop_reason, Some(StopReason::AllFeaturesPassed));
        assert!(report_path.unwrap().is_file());

        let mut picked = Vec::new();
        let mut passed = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                RunEvent::FeaturePicked { id, .. } => picked.push(id.as_str().to_string()),
                RunEvent::FeaturePassed {
                    id,
                    passing_count,
                    total_count,
                } => passed.push((id.as_str().to_string(), passing_count, total_count)),
                _ => {}
            }
        }
        assert_eq!(picked, vec!["F002", "F001", "F003"]);
        assert_eq!(
            passed,
            vec![
                ("F002".into(), 1, 3),
                ("F001".into(), 2, 3),
                ("F003".into(), 3, 3)
            ]
        );
    }

    #[tokio::test]
    async fn resume_at_evaluating_skips_rebuilding_and_finishes() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1), ("F002", 2)]);

        let mut persisted = RunState::new("Resume test");
        persisted.stage = RunStage::Evaluating;
        persisted.active_feature = Some(FeatureId::new("F001").unwrap());
        persisted.active_sprint_id = Some("001-F001".into());
        persisted.sprint = 1;
        persisted.features_sha256 = compute_features_sha256(dir.path()).unwrap();
        save_run_state_atomic(dir.path(), &persisted).unwrap();

        let loaded = load_run_state(dir.path()).unwrap().unwrap();
        let mut fake = FakeExecutor::new(dir.path());
        fake.build_outcomes.push_back(BuildStageOutcome {
            kind: BuildOutcomeKind::SubmittedForEval {
                sprint_id: "002-F002".into(),
                summary: Some("F002 built".into()),
            },
            resets: 0,
            flaky_detected: false,
            flaky_detail: None,
            usage: StageUsage::default(),
        });

        let (tx, _rx) = mpsc::channel(128);
        let ctrl = RunController::new(
            dir.path(),
            RunBudgets::default(),
            fake,
            tx,
            RunStopSignal::new(),
        );
        let (final_state, _) = ctrl.resume(loaded, false).await.unwrap();
        assert_eq!(final_state.stop_reason, Some(StopReason::AllFeaturesPassed));
        assert_eq!(final_state.resume_count, 1);
        assert_eq!(final_state.eval_verdicts.len(), 2);
    }

    #[tokio::test]
    async fn wall_clock_and_token_budgets_pause_cleanly_and_resume() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1), ("F002", 2)]);

        // 1. Token budget stops after F001 uses 300 tokens (limit = 250)
        let fake = FakeExecutor::new(dir.path());
        let (tx, _rx) = mpsc::channel(128);
        let budgets = RunBudgets {
            max_tokens: Some(250),
            use_evaluator: false,
            use_sprint_contracts: false,
            ..RunBudgets::default()
        };
        let ctrl = RunController::new(dir.path(), budgets, fake, tx, RunStopSignal::new());
        let (stopped, _) = ctrl.run_new("Token test".into(), false).await.unwrap();
        assert!(matches!(
            stopped.stop_reason,
            Some(StopReason::BudgetExceeded {
                limit: BudgetLimitKind::Tokens,
                ..
            })
        ));

        // 2. Resuming grants a fresh budget window and finishes F002!
        let loaded = load_run_state(dir.path()).unwrap().unwrap();
        let fake2 = FakeExecutor::new(dir.path());
        let (tx2, _rx2) = mpsc::channel(128);
        let budgets2 = RunBudgets {
            max_tokens: Some(500),
            use_evaluator: false,
            use_sprint_contracts: false,
            ..RunBudgets::default()
        };
        let ctrl2 = RunController::new(dir.path(), budgets2, fake2, tx2, RunStopSignal::new());
        let (done, _) = ctrl2.resume(loaded, false).await.unwrap();
        assert_eq!(done.stop_reason, Some(StopReason::AllFeaturesPassed));
        assert_eq!(done.budget_used.total_tokens(), 600);
    }

    #[tokio::test]
    async fn wall_clock_timeout_and_cancel_save_wip() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1)]);

        let mut fake = FakeExecutor::new(dir.path());
        fake.build_delay = Duration::from_secs(5);
        let (tx, _rx) = mpsc::channel(64);
        let budgets = RunBudgets {
            max_duration: Duration::from_millis(80),
            max_feature_duration: Duration::from_secs(10),
            use_evaluator: false,
            use_sprint_contracts: false,
            ..RunBudgets::default()
        };
        let ctrl = RunController::new(dir.path(), budgets, fake, tx, RunStopSignal::new());
        let (state, report) = ctrl.run_new("Timeout test".into(), false).await.unwrap();
        assert!(matches!(
            state.stop_reason,
            Some(StopReason::BudgetExceeded {
                limit: BudgetLimitKind::WallClock,
                ..
            })
        ));
        assert_eq!(state.paused_stage, Some(RunStage::Building));
        assert!(report.unwrap().is_file());
    }

    #[tokio::test]
    async fn stall_skips_broken_feature_rolls_back_and_passes_next_feature() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1), ("F002", 2)]);

        let mut fake = FakeExecutor::new(dir.path());
        // F001 fails 3 distinct attempts -> skipped & rolled back; F002 passes
        for i in 1..=3 {
            fake.build_outcomes.push_back(BuildStageOutcome {
                kind: BuildOutcomeKind::Failed {
                    error: format!("distinct error #{i}"),
                },
                resets: 0,
                flaky_detected: false,
                flaky_detail: None,
                usage: StageUsage::default(),
            });
        }
        fake.build_outcomes.push_back(BuildStageOutcome {
            kind: BuildOutcomeKind::MarkedPassing {
                summary: Some("F002 passed".into()),
            },
            resets: 0,
            flaky_detected: false,
            flaky_detail: None,
            usage: StageUsage::default(),
        });

        let (tx, mut rx) = mpsc::channel(128);
        let budgets = RunBudgets {
            use_evaluator: false,
            use_sprint_contracts: false,
            ..RunBudgets::default()
        };
        let ctrl = RunController::new(dir.path(), budgets, fake, tx, RunStopSignal::new());
        let (state, _) = ctrl.run_new("Stall test".into(), false).await.unwrap();

        assert_eq!(state.skipped_features.len(), 1);
        assert_eq!(state.skipped_features[0].id.as_str(), "F001");
        assert!(state.feature_attempts[&FeatureId::new("F002").unwrap()].passed);
        assert!(matches!(
            state.stop_reason,
            Some(StopReason::Stalled { .. })
        ));

        let mut saw_skip = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, RunEvent::FeatureSkipped { ref id, .. } if id.as_str() == "F001") {
                saw_skip = true;
            }
        }
        assert!(saw_skip);
    }

    #[tokio::test]
    async fn flaky_check_is_recorded_without_identical_error_early_stall() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1)]);

        let mut fake = FakeExecutor::new(dir.path());
        // 2 flaky failures with identical text must NOT early-stall on attempt 2; attempt 3 passes!
        for _ in 0..2 {
            fake.build_outcomes.push_back(BuildStageOutcome {
                kind: BuildOutcomeKind::Failed {
                    error: "flaky failure".into(),
                },
                resets: 0,
                flaky_detected: true,
                flaky_detail: Some("passed run 1, failed run 2".into()),
                usage: StageUsage::default(),
            });
        }
        fake.build_outcomes.push_back(BuildStageOutcome {
            kind: BuildOutcomeKind::MarkedPassing {
                summary: Some("F001 passed on attempt 3".into()),
            },
            resets: 0,
            flaky_detected: false,
            flaky_detail: None,
            usage: StageUsage::default(),
        });

        let (tx, mut rx) = mpsc::channel(64);
        let budgets = RunBudgets {
            use_evaluator: false,
            use_sprint_contracts: false,
            ..RunBudgets::default()
        };
        let ctrl = RunController::new(dir.path(), budgets, fake, tx, RunStopSignal::new());
        let (state, _) = ctrl.run_new("Flaky test".into(), false).await.unwrap();

        assert_eq!(state.stop_reason, Some(StopReason::AllFeaturesPassed));
        assert_eq!(state.flaky_checks.len(), 2);

        let mut flaky_events = 0;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, RunEvent::FlakyCheckDetected { .. }) {
                flaky_events += 1;
            }
        }
        assert_eq!(flaky_events, 2);
    }

    #[tokio::test]
    async fn resume_matrix_planning_building_committing_and_drift_guard() {
        // 1. Crash during Building synthesizes crash handoff and finishes cleanly.
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1)]);
        let mut building_state = RunState::new("Crash in build");
        building_state.stage = RunStage::Building;
        building_state.active_feature = Some(FeatureId::new("F001").unwrap());
        building_state.sprint = 1;
        building_state.features_sha256 = compute_features_sha256(dir.path()).unwrap();
        save_run_state_atomic(dir.path(), &building_state).unwrap();

        // External edit to features.json triggers integrity refusal unless force_resume = true.
        let features_path = dir.path().join(FEATURES_REL_PATH);
        let orig = fs::read(&features_path).unwrap();
        fs::write(
            &features_path,
            format!("{}\n", String::from_utf8_lossy(&orig)),
        )
        .unwrap();
        let loaded = load_run_state(dir.path()).unwrap().unwrap();
        let (tx_bad, _rx_bad) = mpsc::channel(16);
        let err = RunController::new(
            dir.path(),
            RunBudgets {
                use_evaluator: false,
                use_sprint_contracts: false,
                ..RunBudgets::default()
            },
            FakeExecutor::new(dir.path()),
            tx_bad,
            RunStopSignal::new(),
        )
        .resume(loaded.clone(), false)
        .await
        .unwrap_err();
        assert!(err.to_string().contains("--force-resume"), "{err}");

        // With force_resume = true, it resumes cleanly at Building and finishes.
        let (tx_ok, _rx_ok) = mpsc::channel(64);
        let (done, _) = RunController::new(
            dir.path(),
            RunBudgets {
                use_evaluator: false,
                use_sprint_contracts: false,
                ..RunBudgets::default()
            },
            FakeExecutor::new(dir.path()),
            tx_ok,
            RunStopSignal::new(),
        )
        .resume(loaded, true)
        .await
        .unwrap();
        assert_eq!(done.stop_reason, Some(StopReason::AllFeaturesPassed));

        // 2. Crash during Planning resumes planning and builds the feature.
        let plan_dir = TempDir::new().unwrap();
        let mut plan_state = RunState::new("Crash in plan");
        plan_state.stage = RunStage::Planning;
        save_run_state_atomic(plan_dir.path(), &plan_state).unwrap();
        let mut fake = FakeExecutor::new(plan_dir.path());
        fake.plan_specs = vec![("F001".into(), 1)];
        let (tx_p, _rx_p) = mpsc::channel(64);
        let (plan_done, _) = RunController::new(
            plan_dir.path(),
            RunBudgets {
                use_evaluator: false,
                use_sprint_contracts: false,
                ..RunBudgets::default()
            },
            fake,
            tx_p,
            RunStopSignal::new(),
        )
        .resume(plan_state, false)
        .await
        .unwrap();
        assert_eq!(plan_done.stop_reason, Some(StopReason::AllFeaturesPassed));

        // 3. Crash during Committing completes commit without rebuilding.
        let comm_dir = TempDir::new().unwrap();
        write_test_features(comm_dir.path(), &[("F001", 1)]);
        mark_feature_passed_on_disk(comm_dir.path(), &FeatureId::new("F001").unwrap());
        let mut comm_state = RunState::new("Crash in commit");
        comm_state.stage = RunStage::Committing;
        comm_state.active_feature = Some(FeatureId::new("F001").unwrap());
        comm_state.features_sha256 = compute_features_sha256(comm_dir.path()).unwrap();
        save_run_state_atomic(comm_dir.path(), &comm_state).unwrap();
        let (tx_c, _rx_c) = mpsc::channel(64);
        let (comm_done, _) = RunController::new(
            comm_dir.path(),
            RunBudgets {
                use_evaluator: false,
                use_sprint_contracts: false,
                ..RunBudgets::default()
            },
            FakeExecutor::new(comm_dir.path()),
            tx_c,
            RunStopSignal::new(),
        )
        .resume(comm_state, false)
        .await
        .unwrap();
        assert_eq!(comm_done.stop_reason, Some(StopReason::AllFeaturesPassed));
    }

    #[tokio::test]
    async fn identical_error_early_stalls_and_cost_and_cancel_stop_cleanly() {
        // 1. Identical error triggers skip on attempt 2 (before max_attempts = 3).
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1)]);
        let mut fake = FakeExecutor::new(dir.path());
        for sec in ["0.12s", "0.89s"] {
            fake.build_outcomes.push_back(BuildStageOutcome {
                kind: BuildOutcomeKind::Failed {
                    error: format!("assertion failed at line 42\nfinished in {sec}"),
                },
                resets: 0,
                flaky_detected: false,
                flaky_detail: None,
                usage: StageUsage::default(),
            });
        }
        let (tx, _rx) = mpsc::channel(64);
        let (stalled, _) = RunController::new(
            dir.path(),
            RunBudgets {
                use_evaluator: false,
                use_sprint_contracts: false,
                ..RunBudgets::default()
            },
            fake,
            tx,
            RunStopSignal::new(),
        )
        .run_new("Identical error".into(), false)
        .await
        .unwrap();
        assert_eq!(stalled.skipped_features.len(), 1);
        assert_eq!(stalled.skipped_features[0].attempts, 2);
        assert!(stalled.skipped_features[0].reason.contains("identical"));

        // 2. USD cost budget stops cleanly.
        let dir2 = TempDir::new().unwrap();
        write_test_features(dir2.path(), &[("F001", 1), ("F002", 2)]);
        let (tx2, _rx2) = mpsc::channel(64);
        let (cost_stop, _) = RunController::new(
            dir2.path(),
            RunBudgets {
                max_cost_usd: Some(0.005),
                use_evaluator: false,
                use_sprint_contracts: false,
                ..RunBudgets::default()
            },
            FakeExecutor::new(dir2.path()),
            tx2,
            RunStopSignal::new(),
        )
        .run_new("Cost stop".into(), false)
        .await
        .unwrap();
        assert!(matches!(
            cost_stop.stop_reason,
            Some(StopReason::BudgetExceeded {
                limit: BudgetLimitKind::CostUsd,
                ..
            })
        ));

        // 3. StopSignal stops cleanly with UserCancelled.
        let dir3 = TempDir::new().unwrap();
        write_test_features(dir3.path(), &[("F001", 1)]);
        let sig = RunStopSignal::new();
        let sig_trigger = Arc::clone(&sig);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            sig_trigger.trigger();
        });
        let mut fake3 = FakeExecutor::new(dir3.path());
        fake3.build_delay = Duration::from_secs(5);
        let (tx3, _rx3) = mpsc::channel(64);
        let (cancelled, _) = RunController::new(
            dir3.path(),
            RunBudgets {
                use_evaluator: false,
                use_sprint_contracts: false,
                ..RunBudgets::default()
            },
            fake3,
            tx3,
            sig,
        )
        .run_new("Cancel stop".into(), false)
        .await
        .unwrap();
        assert_eq!(cancelled.stop_reason, Some(StopReason::UserCancelled));
        assert_eq!(cancelled.paused_stage, Some(RunStage::Building));
    }

    #[tokio::test]
    async fn live_budget_interrupts_mid_stage_and_preserves_usage() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1), ("F002", 2)]);
        let budgets = RunBudgets {
            max_cost_usd: Some(0.05),
            use_evaluator: false,
            use_sprint_contracts: false,
            ..RunBudgets::default()
        };
        let live = LiveBudget::new(budgets.clone());
        let live_trigger = Arc::clone(&live);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(30)).await;
            let hit = live_trigger.record_turn_usage(500, 200, Some(0.06));
            assert!(matches!(hit, Some((BudgetLimitKind::CostUsd, _))));
        });

        let mut fake = FakeExecutor::new(dir.path());
        fake.build_delay = Duration::from_secs(5);
        let (tx, _rx) = mpsc::channel(64);
        let (stopped, _) = RunController::new(dir.path(), budgets, fake, tx, RunStopSignal::new())
            .with_live_budget(live)
            .run_new("Live budget stop".into(), false)
            .await
            .unwrap();

        assert!(matches!(
            stopped.stop_reason,
            Some(StopReason::BudgetExceeded {
                limit: BudgetLimitKind::CostUsd,
                ..
            })
        ));
        assert_eq!(stopped.budget_used.prompt_tokens, 500);
        assert_eq!(stopped.budget_used.completion_tokens, 200);
        assert_eq!(stopped.budget_used.cost_usd, Some(0.06));
    }

    #[tokio::test]
    async fn path_traversal_ids_and_missing_resume_hashes_are_rejected() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1)]);

        // Path traversal in run_id rejected on load_run_state and write_run_reports.
        let mut bad_run = RunState::new("evil");
        bad_run.run_id = "../../../tmp/pwned".into();
        save_run_state_atomic(dir.path(), &bad_run).unwrap();
        let err = load_run_state(dir.path()).unwrap_err();
        assert!(err.to_string().contains("invalid run_id"), "{err}");

        let rep = RunReport::from_state(&bad_run, None);
        assert!(write_run_reports(dir.path(), &rep).is_err());

        // Path traversal in active_sprint_id rejected on load_run_state and SprintPaths::open.
        let mut bad_sprint = RunState::new("evil");
        bad_sprint.active_sprint_id = Some("../../outside".into());
        save_run_state_atomic(dir.path(), &bad_sprint).unwrap();
        let err2 = load_run_state(dir.path()).unwrap_err();
        assert!(
            err2.to_string().contains("invalid active_sprint_id"),
            "{err2}"
        );
        assert!(validate_safe_id("sprint_id", "../escape").is_err());

        // Missing features_sha256 in run.json is rejected unless --force-resume is set.
        let mut missing_hash = RunState::new("missing-hash");
        missing_hash.features_sha256 = None;
        let err3 = validate_resume_integrity(dir.path(), &mut missing_hash, false)
            .await
            .unwrap_err();
        assert!(
            err3.to_string().contains("missing `features_sha256`"),
            "{err3}"
        );
        let ok = validate_resume_integrity(dir.path(), &mut missing_hash, true)
            .await
            .unwrap();
        assert!(!ok.warnings.is_empty());
    }

    #[test]
    fn identical_evaluator_rejections_across_rounds_hash_equally() {
        let r1 = "# Evaluator Feedback: 001-F001 (Round 1 — FAIL)\n\n## Summary\nMissing error handling\n";
        let r2 = "# Evaluator Feedback: 001-F001 (Round 2 — FAIL)\n\n## Summary\nMissing error handling\n";
        assert_eq!(normalize_and_hash_error(r1), normalize_and_hash_error(r2));
    }

    #[tokio::test]
    async fn resume_advances_already_passing_feature_to_committing_without_rollback() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1)]);
        let fid = FeatureId::new("F001").unwrap();
        // Flip F001 to passes=true on disk (as mark_passing/grade_sprint does before Committing).
        mark_feature_passed_on_disk(dir.path(), &fid);

        let mut persisted = RunState::new("Crash right after pass");
        persisted.stage = RunStage::Building;
        persisted.active_feature = Some(fid);
        persisted.features_sha256 = compute_features_sha256(dir.path()).unwrap();
        save_run_state_atomic(dir.path(), &persisted).unwrap();

        let loaded = load_run_state(dir.path()).unwrap().unwrap();
        let fake = FakeExecutor::new(dir.path());
        let (tx, _rx) = mpsc::channel(64);
        let ctrl = RunController::new(
            dir.path(),
            RunBudgets::default(),
            fake,
            tx,
            RunStopSignal::new(),
        );
        let (final_state, _) = ctrl.resume(loaded, false).await.unwrap();
        assert_eq!(final_state.stop_reason, Some(StopReason::AllFeaturesPassed));
        assert!(final_state.skipped_features.is_empty());
    }

    #[tokio::test]
    async fn force_resume_from_stalled_clears_skipped_features_and_retries() {
        let dir = TempDir::new().unwrap();
        write_test_features(dir.path(), &[("F001", 1)]);

        let fid = FeatureId::new("F001").unwrap();
        let mut persisted = RunState::new("Stalled retry");
        persisted.stage = RunStage::Finished;
        persisted.paused_stage = Some(RunStage::Building);
        persisted.stop_reason = Some(StopReason::Stalled {
            reason: "all features skipped".into(),
        });
        persisted.consecutive_skips = 1;
        persisted.skipped_features.push(SkippedFeature {
            id: fid.clone(),
            reason: "failed earlier".into(),
            attempts: 3,
            patch_path: None,
        });
        persisted.feature_attempts.insert(
            fid,
            FeatureStats {
                attempts: 3,
                consecutive_same_errors: 2,
                last_error_hash: Some("deadbeef".into()),
                ..FeatureStats::default()
            },
        );
        persisted.features_sha256 = compute_features_sha256(dir.path()).unwrap();
        save_run_state_atomic(dir.path(), &persisted).unwrap();

        let loaded = load_run_state(dir.path()).unwrap().unwrap();
        let mut fake = FakeExecutor::new(dir.path());
        fake.build_outcomes.push_back(BuildStageOutcome {
            kind: BuildOutcomeKind::MarkedPassing {
                summary: Some("fixed on retry".into()),
            },
            resets: 0,
            flaky_detected: false,
            flaky_detail: None,
            usage: StageUsage::default(),
        });

        let (tx, _rx) = mpsc::channel(64);
        let ctrl = RunController::new(
            dir.path(),
            RunBudgets::default(),
            fake,
            tx,
            RunStopSignal::new(),
        );
        let (final_state, _) = ctrl.resume(loaded, true).await.unwrap();
        assert_eq!(final_state.stop_reason, Some(StopReason::AllFeaturesPassed));
        assert!(final_state.skipped_features.is_empty());
    }
}

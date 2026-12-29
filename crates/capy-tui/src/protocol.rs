use crate::setup::{SetupDiscoveredModel, SetupSnapshot};
use capy_core::catalog::ModelCatalog;
use capy_core::config::{AppConfig, ModelPrice, ProviderKind, ThemeColorsConfig, ThemeName};
use capy_core::credentials::Credentials;
use capy_harness::runner::{RunBudgets, RunEvent};
use std::fmt;
use tokio::sync::oneshot;

#[derive(Debug, Clone)]
pub enum UiMode {
    Repl,
    Run { goal: String, budgets: RunBudgets },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HistorySeed {
    User(String),
    Assistant(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BathLevel {
    Calm,
    Warm,
    High,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextMeter {
    pub estimated_tokens: u32,
    pub threshold_tokens: u32,
    pub context_window: u32,
}

impl ContextMeter {
    pub fn pct(&self) -> u8 {
        if self.context_window == 0 {
            return 0;
        }
        let raw = (u64::from(self.estimated_tokens) * 100) / u64::from(self.context_window);
        raw.min(100) as u8
    }

    pub fn level(&self) -> BathLevel {
        if self.threshold_tokens > 0 && self.estimated_tokens >= self.threshold_tokens {
            BathLevel::High
        } else if self.threshold_tokens > 0
            && u64::from(self.estimated_tokens) * 100 >= u64::from(self.threshold_tokens) * 75
        {
            BathLevel::Warm
        } else {
            BathLevel::Calm
        }
    }
}

/// Snapshot passed from the driver when opening the live `/model` switcher modal.
#[derive(Debug, Clone)]
pub struct ModelSwitchSnapshot {
    pub active_provider: ProviderKind,
    pub active_model: String,
    pub catalog: ModelCatalog,
    pub configured_models: [Option<String>; 5],
}

/// User decision returned from the in-TUI `/plan` approval modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanReviewDecision {
    Approve,
    Revise(String),
    Abort,
}

/// One feature row rendered inside the in-TUI `/features` board modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureBoardItem {
    pub id: String,
    pub category: String,
    pub description: String,
    pub priority: u8,
    pub passes: bool,
}

/// A code selection attached from an IDE (VS Code, Cursor, Zed) or pinned by the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextAttachment {
    /// Canonical or workspace path of the source file.
    pub path: String,
    /// Project-relative display path shown inside the chip (e.g. `src/main.rs`).
    pub display_path: String,
    /// 1-indexed start line, when known.
    pub start_line: Option<u32>,
    /// 1-indexed end line (inclusive), when known.
    pub end_line: Option<u32>,
    /// Highlighted source text (preserves unsaved editor buffer edits).
    pub text: String,
    /// True if the snippet was truncated to fit the per-attachment size cap.
    pub truncated: bool,
}

impl ContextAttachment {
    /// Compact chip label such as `@src/main.rs:L42-L68` or `@src/main.rs:L42`.
    pub fn chip_label(&self) -> String {
        match (self.start_line, self.end_line) {
            (Some(s), Some(e)) if s == e => format!("@{}:L{s}", self.display_path),
            (Some(s), Some(e)) => format!("@{}:L{s}-L{e}", self.display_path),
            (Some(s), None) => format!("@{}:L{s}", self.display_path),
            _ => format!("@{}", self.display_path),
        }
    }

    /// Key used to deduplicate identical ranges when pinning or combining live + pinned chips.
    pub fn dedup_key(&self) -> (&str, Option<u32>, Option<u32>) {
        (&self.path, self.start_line, self.end_line)
    }
}

/// One row displayed in the interactive `/sessions` browser modal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionListItem {
    pub id: String,
    pub short_id: String,
    pub name: Option<String>,
    pub first_prompt: Option<String>,
    pub model: Option<String>,
    pub turns: usize,
    pub chain_badge: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TuiConfig {
    pub mode: UiMode,
    pub model: String,
    pub endpoint: String,
    pub cwd_label: String,
    pub session_short_id: Option<String>,
    pub session_name: Option<String>,
    pub show_reasoning: bool,
    pub price: Option<ModelPrice>,
    pub ascii_only: bool,
    pub mouse_capture: bool,
    pub theme: ThemeName,
    pub theme_colors: ThemeColorsConfig,
    pub initial_notices: Vec<String>,
    pub initial_history: Vec<HistorySeed>,
    pub initial_context: Option<ContextMeter>,
    /// When set, the TUI opens immediately into the first-run setup wizard.
    pub initial_setup: Option<Box<SetupSnapshot>>,
}

/// API key source for `/setup` discovery and connectivity probes.
/// Distinguishes an explicit draft key (including `None` when cleared by the user)
/// from falling back to stored `credentials.toml`.
#[derive(Clone, PartialEq, Eq)]
pub enum ProbeApiKey {
    /// Explicit key from the in-progress `/setup` draft (env var still takes priority,
    /// but `None` does NOT fall back to a previously saved key on disk).
    Draft(Option<String>),
    /// Resolve normally (env var > `credentials.toml`).
    Stored,
}

impl fmt::Debug for ProbeApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Draft(opt) => f
                .debug_tuple("Draft")
                .field(&opt.as_ref().map(|_| "[REDACTED]"))
                .finish(),
            Self::Stored => f.write_str("Stored"),
        }
    }
}

/// Commands sent from the TUI event loop to the agent/run driver.
#[derive(Clone, PartialEq)]
pub enum UiCommand {
    SubmitPrompt(String),
    SubmitPromptWithContext {
        prompt: String,
        attachments: Vec<ContextAttachment>,
    },
    CancelTurn,
    ForceStop,
    Clear,
    RequestUsage,
    OpenSetup,
    SaveSetup {
        config: Box<AppConfig>,
        credentials: Credentials,
    },
    DiscoverModels {
        provider: ProviderKind,
        endpoint: String,
        api_key: ProbeApiKey,
    },
    TestProvider {
        provider: ProviderKind,
        endpoint: String,
        api_key: ProbeApiKey,
    },
    RefreshCatalog,
    SetTheme(ThemeName),
    OpenModelPicker,
    SwitchModel {
        provider: Option<ProviderKind>,
        model: String,
        global: bool,
    },
    OpenSessionsPicker,
    ShowSessionChain(String),
    ResumeSession(String),
    ContinueLatestSession,
    UndoTurn(String),
    RedoTurn(String),
    ForkSession(String),
    ReplaySession(String),
    Checkpoints(String),
    RenameSession {
        session_id: Option<String>,
        name: String,
    },
    CompactNow,
    ShowConfig,
    RunDoctor,
    ShowMcp,
    ShowWasm,
    ShowSandbox,
    CodeIntelCommand(String),
    ShowPermissions,
    IdeCommand(String),
    TerminalFocused,
    PlanProject {
        goal: String,
        force: bool,
    },
    OpenFeaturesBoard,
    WorkFeature {
        args_raw: String,
    },
    StartAutonomousRun {
        args_raw: String,
    },
    RunParallel {
        args_raw: String,
    },
    Quit,
}

impl fmt::Debug for UiCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SubmitPrompt(p) => f.debug_tuple("SubmitPrompt").field(p).finish(),
            Self::SubmitPromptWithContext {
                prompt,
                attachments,
            } => f
                .debug_struct("SubmitPromptWithContext")
                .field("prompt", prompt)
                .field("attachments", &attachments.len())
                .finish(),
            Self::CancelTurn => f.write_str("CancelTurn"),
            Self::ForceStop => f.write_str("ForceStop"),
            Self::Clear => f.write_str("Clear"),
            Self::RequestUsage => f.write_str("RequestUsage"),
            Self::OpenSetup => f.write_str("OpenSetup"),
            Self::SaveSetup {
                config,
                credentials,
            } => f
                .debug_struct("SaveSetup")
                .field("provider", &config.provider)
                .field("credentials", credentials)
                .finish(),
            Self::DiscoverModels {
                provider,
                endpoint,
                api_key,
            } => f
                .debug_struct("DiscoverModels")
                .field("provider", provider)
                .field("endpoint", endpoint)
                .field("api_key", api_key)
                .finish(),
            Self::TestProvider {
                provider,
                endpoint,
                api_key,
            } => f
                .debug_struct("TestProvider")
                .field("provider", provider)
                .field("endpoint", endpoint)
                .field("api_key", api_key)
                .finish(),
            Self::RefreshCatalog => f.write_str("RefreshCatalog"),
            Self::SetTheme(t) => f.debug_tuple("SetTheme").field(t).finish(),
            Self::OpenModelPicker => f.write_str("OpenModelPicker"),
            Self::SwitchModel {
                provider,
                model,
                global,
            } => f
                .debug_struct("SwitchModel")
                .field("provider", provider)
                .field("model", model)
                .field("global", global)
                .finish(),
            Self::OpenSessionsPicker => f.write_str("OpenSessionsPicker"),
            Self::ShowSessionChain(id) => f.debug_tuple("ShowSessionChain").field(id).finish(),
            Self::ResumeSession(id) => f.debug_tuple("ResumeSession").field(id).finish(),
            Self::ContinueLatestSession => f.write_str("ContinueLatestSession"),
            Self::UndoTurn(args) => f.debug_tuple("UndoTurn").field(args).finish(),
            Self::RedoTurn(args) => f.debug_tuple("RedoTurn").field(args).finish(),
            Self::ForkSession(args) => f.debug_tuple("ForkSession").field(args).finish(),
            Self::ReplaySession(args) => f.debug_tuple("ReplaySession").field(args).finish(),
            Self::Checkpoints(args) => f.debug_tuple("Checkpoints").field(args).finish(),
            Self::RenameSession { session_id, name } => f
                .debug_struct("RenameSession")
                .field("session_id", session_id)
                .field("name", name)
                .finish(),
            Self::CompactNow => f.write_str("CompactNow"),
            Self::ShowConfig => f.write_str("ShowConfig"),
            Self::RunDoctor => f.write_str("RunDoctor"),
            Self::ShowMcp => f.write_str("ShowMcp"),
            Self::ShowWasm => f.write_str("ShowWasm"),
            Self::ShowSandbox => f.write_str("ShowSandbox"),
            Self::CodeIntelCommand(args) => f.debug_tuple("CodeIntelCommand").field(args).finish(),
            Self::ShowPermissions => f.write_str("ShowPermissions"),
            Self::IdeCommand(args) => f.debug_tuple("IdeCommand").field(args).finish(),
            Self::TerminalFocused => f.write_str("TerminalFocused"),
            Self::PlanProject { goal, force } => f
                .debug_struct("PlanProject")
                .field("goal", goal)
                .field("force", force)
                .finish(),
            Self::OpenFeaturesBoard => f.write_str("OpenFeaturesBoard"),
            Self::WorkFeature { args_raw } => f
                .debug_struct("WorkFeature")
                .field("args_raw", args_raw)
                .finish(),
            Self::StartAutonomousRun { args_raw } => f
                .debug_struct("StartAutonomousRun")
                .field("args_raw", args_raw)
                .finish(),
            Self::RunParallel { args_raw } => f
                .debug_struct("RunParallel")
                .field("args_raw", args_raw)
                .finish(),
            Self::Quit => f.write_str("Quit"),
        }
    }
}

/// Out-of-band lifecycle notifications pushed from the driver to the TUI
/// (complementing `AgentEvent` and `RunEvent`).
#[derive(Debug)]
pub enum DriverEvent {
    Notice(String),
    Error(String),
    UsageReport(String),
    SessionId(String),
    SessionName(Option<String>),
    SessionLoaded {
        short_id: String,
        name: Option<String>,
        history: Vec<HistorySeed>,
        context: ContextMeter,
        prompt_tokens: u64,
        completion_tokens: u64,
        model_calls: u32,
        notices: Vec<String>,
    },
    ContextUpdated(ContextMeter),
    TurnFinished {
        cancelled: bool,
        summary: Option<String>,
    },
    Cleared,
    SetupOpened(Box<SetupSnapshot>),
    ModelsDiscovered {
        provider: ProviderKind,
        result: Result<Vec<SetupDiscoveredModel>, String>,
    },
    ProviderTested {
        provider: ProviderKind,
        status: String,
    },
    CatalogRefreshed {
        catalog: Option<ModelCatalog>,
        message: String,
    },
    SetupSaved {
        model: String,
        endpoint: String,
        price: Option<ModelPrice>,
        context: Option<ContextMeter>,
        show_reasoning: bool,
        theme: ThemeName,
        theme_colors: ThemeColorsConfig,
        notices: Vec<String>,
    },
    SetupSaveFailed(String),
    ThemeSaved(ThemeName),
    ModelPickerOpened(Box<ModelSwitchSnapshot>),
    ModelSwitched {
        model: String,
        endpoint: String,
        price: Option<ModelPrice>,
        context: ContextMeter,
        notice: String,
    },
    SessionsPickerOpened(Vec<SessionListItem>),
    SessionRenamedInList {
        id: String,
        name: String,
    },
    PlanReviewNeeded {
        summary: String,
        respond: oneshot::Sender<PlanReviewDecision>,
    },
    ConfirmNeeded {
        title: String,
        body: String,
        respond: oneshot::Sender<bool>,
    },
    FeaturesBoardOpened {
        project: String,
        items: Vec<FeatureBoardItem>,
    },
    RunEntered {
        goal: String,
        budgets: RunBudgets,
    },
    RunEventPush(RunEvent),
    RunExitedToRepl,
    LiveSelectionChanged(Option<ContextAttachment>),
    SelectionPinned(ContextAttachment),
    RestorePinnedContext(Vec<ContextAttachment>),
    IdeLiveTrackingChanged(bool),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_meter_computes_percentage_and_levels() {
        let calm = ContextMeter {
            estimated_tokens: 8_000,
            threshold_tokens: 24_000,
            context_window: 32_000,
        };
        assert_eq!(calm.pct(), 25);
        assert_eq!(calm.level(), BathLevel::Calm);

        let warm = ContextMeter {
            estimated_tokens: 19_000,
            threshold_tokens: 24_000,
            context_window: 32_000,
        };
        assert_eq!(warm.pct(), 59);
        assert_eq!(warm.level(), BathLevel::Warm);

        let high = ContextMeter {
            estimated_tokens: 25_000,
            threshold_tokens: 24_000,
            context_window: 32_000,
        };
        assert_eq!(high.pct(), 78);
        assert_eq!(high.level(), BathLevel::High);

        let over = ContextMeter {
            estimated_tokens: 40_000,
            threshold_tokens: 24_000,
            context_window: 32_000,
        };
        assert_eq!(over.pct(), 100);
    }
}

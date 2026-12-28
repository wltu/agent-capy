//! Capybara terminal UI (`ratatui`) for interactive `capy` sessions and live
//! `capy run` dashboards.

pub mod clipboard;
pub mod commands;
pub mod event_loop;
pub mod markdown;
pub mod mascot;
pub mod protocol;
pub mod setup;
pub mod state;
pub mod terminal;
pub mod theme;
pub mod ui;

pub use event_loop::{TuiChannels, handle_key_event, handle_mouse_event, run_tui};
pub use mascot::MascotState;
pub use protocol::{
    BathLevel, ContextAttachment, ContextMeter, DriverEvent, FeatureBoardItem, HistorySeed,
    ModelSwitchSnapshot, PlanReviewDecision, ProbeApiKey, SessionListItem, TuiConfig, UiCommand,
    UiMode,
};
pub use setup::{SetupDiscoveredModel, SetupSnapshot, SetupState, SetupTab};
pub use state::{
    AppState, ConversationItem, ModelSwitchModalState, PendingApproval, RunDashboardState,
    SessionsModalState, TextSelection, ToolActivity, ToolStatus,
};
pub use terminal::{
    TerminalGuard, TuiTerminal, init_file_logging, install_panic_hook, restore_terminal,
    should_use_ascii,
};
pub use ui::{LayoutBreakpoint, breakpoint_for, render};

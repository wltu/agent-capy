//! Capybara terminal UI (`ratatui`) for interactive `capy` sessions and live
//! `capy run` dashboards.

pub mod event_loop;
pub mod mascot;
pub mod protocol;
pub mod state;
pub mod terminal;
pub mod ui;

pub use event_loop::{TuiChannels, handle_key_event, run_tui};
pub use mascot::MascotState;
pub use protocol::{
    BathLevel, ContextMeter, DriverEvent, HistorySeed, TuiConfig, UiCommand, UiMode,
};
pub use state::{
    AppState, ConversationItem, PendingApproval, RunDashboardState, ToolActivity, ToolStatus,
};
pub use terminal::{
    TerminalGuard, TuiTerminal, init_file_logging, install_panic_hook, restore_terminal,
    should_use_ascii,
};
pub use ui::{LayoutBreakpoint, breakpoint_for, render};

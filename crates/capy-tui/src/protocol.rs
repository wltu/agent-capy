use capy_core::config::ModelPrice;
use capy_harness::runner::RunBudgets;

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

    pub fn threshold_pct(&self) -> u8 {
        if self.context_window == 0 {
            return 80;
        }
        let raw = (u64::from(self.threshold_tokens) * 100) / u64::from(self.context_window);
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

#[derive(Debug, Clone)]
pub struct TuiConfig {
    pub mode: UiMode,
    pub model: String,
    pub endpoint: String,
    pub cwd_label: String,
    pub session_short_id: Option<String>,
    pub show_reasoning: bool,
    pub price: Option<ModelPrice>,
    pub ascii_only: bool,
    pub mouse_capture: bool,
    pub initial_notices: Vec<String>,
    pub initial_history: Vec<HistorySeed>,
    pub initial_context: Option<ContextMeter>,
}

/// Commands sent from the TUI event loop to the agent/run driver.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UiCommand {
    SubmitPrompt(String),
    CancelTurn,
    ForceStop,
    Clear,
    RequestUsage,
    Quit,
}

/// Out-of-band lifecycle notifications pushed from the driver to the TUI
/// (complementing `AgentEvent` and `RunEvent`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverEvent {
    Notice(String),
    Error(String),
    UsageReport(String),
    SessionId(String),
    ContextUpdated(ContextMeter),
    TurnFinished {
        cancelled: bool,
        summary: Option<String>,
    },
    Cleared,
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

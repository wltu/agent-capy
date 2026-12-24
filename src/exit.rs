use capy_core::agent::AgentError;
use capy_core::config::ConfigError;
use capy_core::provider::ProviderError;
use capy_core::session::SessionError;
use capy_harness::HarnessError;
use std::fmt;

pub const EXIT_OK: u8 = 0;
pub const EXIT_ERROR: u8 = 1;
pub const EXIT_USAGE: u8 = 2;
pub const EXIT_MAX_TURNS: u8 = 3;
pub const EXIT_CANCELLED: u8 = 130;

/// Typed CLI/usage error so `exit_code_for_error` classifies usage mistakes without string matching.
#[derive(Debug)]
pub struct UsageError(pub String);

impl UsageError {
    pub fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for UsageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UsageError {}

pub fn exit_code_for_error(err: &anyhow::Error) -> u8 {
    for cause in err.chain() {
        if cause.downcast_ref::<UsageError>().is_some()
            || cause.downcast_ref::<ConfigError>().is_some()
        {
            return EXIT_USAGE;
        }
        if let Some(ProviderError::MissingApiKey { .. }) = cause.downcast_ref::<ProviderError>() {
            return EXIT_USAGE;
        }
        if let Some(SessionError::NotFound(_) | SessionError::Ambiguous { .. }) =
            cause.downcast_ref::<SessionError>()
        {
            return EXIT_USAGE;
        }
        if let Some(HarnessError::UntrustedProject(_) | HarnessError::Validation(_)) =
            cause.downcast_ref::<HarnessError>()
        {
            return EXIT_USAGE;
        }
        if let Some(AgentError::MaxTurns(_)) = cause.downcast_ref::<AgentError>() {
            return EXIT_MAX_TURNS;
        }
    }
    EXIT_ERROR
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_typed_errors_through_anyhow_context_chain() {
        let max_turns = anyhow::Error::new(AgentError::MaxTurns(5)).context("turn failed");
        assert_eq!(exit_code_for_error(&max_turns), EXIT_MAX_TURNS);

        let usage = anyhow::Error::new(UsageError::new("bad flag")).context("startup");
        assert_eq!(exit_code_for_error(&usage), EXIT_USAGE);

        let cfg = anyhow::Error::new(ConfigError::Invalid("bad model".into()));
        assert_eq!(exit_code_for_error(&cfg), EXIT_USAGE);

        let missing_key = anyhow::Error::new(ProviderError::MissingApiKey {
            env_var: "ANTHROPIC_API_KEY",
        });
        assert_eq!(exit_code_for_error(&missing_key), EXIT_USAGE);

        let not_found = anyhow::Error::new(SessionError::NotFound("deadbeef".into()));
        assert_eq!(exit_code_for_error(&not_found), EXIT_USAGE);

        let ambiguous = anyhow::Error::new(SessionError::Ambiguous {
            prefix: "019b".into(),
            matches: vec!["019b1".into(), "019b2".into()],
        });
        assert_eq!(exit_code_for_error(&ambiguous), EXIT_USAGE);

        let http_err = anyhow::Error::new(ProviderError::HttpStatus {
            status: 500,
            snippet: "boom".into(),
            hint: "",
        });
        assert_eq!(exit_code_for_error(&http_err), EXIT_ERROR);

        let empty = anyhow::Error::new(AgentError::EmptyReply);
        assert_eq!(exit_code_for_error(&empty), EXIT_ERROR);

        let generic = anyhow::anyhow!("unexpected io failure");
        assert_eq!(exit_code_for_error(&generic), EXIT_ERROR);
    }
}

pub mod features;
pub mod features_tool;
pub mod git;
pub mod guard;
pub mod handoff;
pub mod handoff_tool;
pub mod init;
pub mod judge;
pub mod lifecycle;
pub mod parallel;
pub mod report;
pub mod roles;
pub mod runner;
pub mod shutdown;
pub mod sprint;
pub mod startup;
pub mod stub_scan;
pub mod trust;
pub mod verify;
pub mod worktree;
pub mod wrap_up;

use std::io;
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum HarnessError {
    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: io::Error,
    },
    #[error(transparent)]
    Tool(#[from] capy_tools::ToolError),
    #[error("failed to parse JSON {path}: {source}", path = path.display())]
    Json {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("failed to parse TOML {path}: {source}", path = path.display())]
    Toml {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("failed to serialize {context}: {message}")]
    Serialize { context: String, message: String },
    #[error("validation error: {0}")]
    Validation(String),
    #[error("git error: {0}")]
    Git(String),
    #[error("untrusted project configuration: {0}")]
    UntrustedProject(String),
}

impl HarnessError {
    pub fn io(context: impl Into<String>, source: io::Error) -> Self {
        Self::Io {
            context: context.into(),
            source,
        }
    }
}

//! Offline deterministic replay, transcript branching (`/fork`), hidden git-ref
//! & copy-on-write checkpoints, and `/undo` + `/redo` rollback for `agent-capy`.

pub mod checkpoint;
pub mod fork;
pub mod replay;
pub mod undo;

use capy_core::session::SessionError;
use capy_core::tool::ToolError;
use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum ReplayError {
    #[error(transparent)]
    Session(#[from] SessionError),
    #[error(transparent)]
    Tool(#[from] ToolError),
    #[error("git checkpoint error: {0}")]
    Git(String),
    #[error("checkpoint error: {0}")]
    Checkpoint(String),
    #[error("fork error: {0}")]
    Fork(String),
    #[error("undo/redo error: {0}")]
    Undo(String),
    #[error("I/O error at {path}: {source}", path = path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

impl ReplayError {
    pub fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }
}

pub use checkpoint::{
    AgentCheckpointHook, CheckpointCreateOutcome, CheckpointManager, CheckpointTarget,
    CowCheckpointStore, GitCheckpointStore, PruneReport, StoredCheckpointEntry,
    copy_workspace_entries_naive,
};
pub use fork::{ForkApplied, ForkPlan, apply_fork, plan_fork};
pub use replay::{
    Divergence, DivergenceKind, ReplayOptions, ReplayOverrides, ReplayProvider, ReplayReport,
    ReplayToolRegistry, replay_transcript,
};
pub use undo::{
    RedoApplied, RedoPlan, UndoApplied, UndoGranularity, UndoPlan, apply_redo, apply_undo,
    plan_redo, plan_undo,
};

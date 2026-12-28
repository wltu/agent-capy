pub mod engine;
pub mod index;
pub mod lang;
pub mod lsp;
pub mod model;
pub mod repomap;
pub mod tools;
pub mod watcher;

pub use engine::CodeIntel;
pub use index::{CodeIndex, IndexOptions, IndexStats};
pub use lang::{ExtractedFile, LanguageAdapter, adapter_for};
pub use lsp::{
    DiagnosticsWait, LspClient, LspError, LspManager, LspStatusEntry, ServerSpec, ServerState,
    detect_server_for, format_diagnostics,
};
pub use model::{IdentifierRef, Language, LineRange, ParsedFile, Symbol, SymbolKind};
pub use repomap::{RankedFile, RepoMap, RepoMapOptions, build_repo_map, rank_files};
pub use tools::{
    FindDefinitionTool, FindReferencesTool, LspLocation, LspNavFuture, LspNavProvider, OutlineTool,
};
pub use watcher::{IndexOnlyPostEditHook, IndexWatcher, refresh_index_sync};

use std::path::PathBuf;

/// Maximum individual source file size indexed (512 KiB).
pub const MAX_INDEX_FILE_BYTES: u64 = 512 * 1024;

/// Maximum total source files indexed in a single workspace scan.
pub const MAX_INDEXED_FILES: usize = 5_000;

/// Maximum length in bytes for normalized single-line symbol signatures.
pub const MAX_SIGNATURE_BYTES: usize = 160;

#[derive(Debug, thiserror::Error)]
pub enum CodeIntelError {
    #[error("failed to read {}: {source}", path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("tree-sitter language error for {language:?}: {message}")]
    Grammar { language: Language, message: String },
    #[error("tree-sitter failed to parse {}", path.display())]
    ParseFailed { path: PathBuf },
}

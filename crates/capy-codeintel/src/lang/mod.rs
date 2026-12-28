pub mod rust;

use crate::model::{IdentifierRef, Language, Symbol};

/// Extraction output for a single parsed file.
#[derive(Debug, Default)]
pub struct ExtractedFile {
    pub symbols: Vec<Symbol>,
    pub references: Vec<IdentifierRef>,
}

/// Language-specific tree-sitter grammar and symbol/reference extractor.
pub trait LanguageAdapter: Send + Sync {
    fn language(&self) -> Language;
    fn ts_language(&self) -> tree_sitter::Language;
    fn extract(&self, source: &str, tree: &tree_sitter::Tree) -> ExtractedFile;
}

static RUST_ADAPTER: rust::RustAdapter = rust::RustAdapter;

/// Returns the static adapter for a supported language.
pub fn adapter_for(language: Language) -> &'static dyn LanguageAdapter {
    match language {
        Language::Rust => &RUST_ADAPTER,
    }
}

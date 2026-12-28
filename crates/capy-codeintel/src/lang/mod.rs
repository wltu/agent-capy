pub mod go;
pub mod python;
pub mod rust;
pub mod typescript;

use crate::MAX_SIGNATURE_BYTES;
use crate::model::{
    IdentifierRef, Language, LineRange, Symbol, SymbolKind, normalize_signature, utf16_col_at_byte,
};
use std::collections::HashSet;
use std::path::Path;
use tree_sitter::Node;

/// Extraction output for a single parsed file.
#[derive(Debug, Default)]
pub struct ExtractedFile {
    pub symbols: Vec<Symbol>,
    pub references: Vec<IdentifierRef>,
}

/// Language-specific tree-sitter grammar and symbol/reference extractor.
pub trait LanguageAdapter: Send + Sync {
    fn ts_language(&self) -> tree_sitter::Language;
    /// Optional path-sensitive grammar selection (e.g. `.ts` vs `.tsx`).
    fn ts_language_for_path(&self, _path: &Path) -> tree_sitter::Language {
        self.ts_language()
    }
    fn extract(&self, source: &str, tree: &tree_sitter::Tree) -> ExtractedFile;
}

static RUST_ADAPTER: rust::RustAdapter = rust::RustAdapter;
static PYTHON_ADAPTER: python::PythonAdapter = python::PythonAdapter;
static GO_ADAPTER: go::GoAdapter = go::GoAdapter;
static TS_ADAPTER: typescript::TypeScriptAdapter = typescript::TypeScriptAdapter;

/// Returns the static adapter for a supported language.
pub fn adapter_for(language: Language) -> &'static dyn LanguageAdapter {
    match language {
        Language::Rust => &RUST_ADAPTER,
        Language::Python => &PYTHON_ADAPTER,
        Language::Go => &GO_ADAPTER,
        Language::TypeScript => &TS_ADAPTER,
    }
}

/// Shared extraction state threaded through language-specific AST walkers.
pub(crate) struct ExtractCtx<'a> {
    pub source: &'a str,
    pub symbols: Vec<Symbol>,
    pub defined_spans: HashSet<(usize, usize)>,
}

impl<'a> ExtractCtx<'a> {
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            symbols: Vec::new(),
            defined_spans: HashSet::new(),
        }
    }

    pub fn text(&self, node: Node<'_>) -> &'a str {
        &self.source[node.start_byte()..node.end_byte()]
    }

    /// Records a symbol whose name comes directly from `name_node` and marks `name_node`'s span
    /// as a definition so it is excluded from identifier references.
    pub fn push_symbol(
        &mut self,
        item_node: Node<'_>,
        name_node: Node<'_>,
        kind: SymbolKind,
        raw_signature: &str,
        parent: Option<&str>,
    ) {
        let name = self.text(name_node).to_string();
        self.defined_spans
            .insert((name_node.start_byte(), name_node.end_byte()));
        self.symbols.push(Symbol {
            name,
            kind,
            line_range: line_range_of(item_node),
            name_line: name_node.start_position().row + 1,
            name_col_utf16: utf16_col_at_byte(self.source, name_node.start_byte()),
            signature: normalize_signature(raw_signature, MAX_SIGNATURE_BYTES),
            parent: parent.map(ToString::to_string),
        });
    }

    pub fn into_extracted(
        self,
        root: Node<'_>,
        is_ref: impl Fn(Node<'_>, &str) -> bool,
    ) -> ExtractedFile {
        let references = collect_references(root, self.source, &self.defined_spans, is_ref);
        ExtractedFile {
            symbols: self.symbols,
            references,
        }
    }
}

pub(crate) fn line_range_of(node: Node<'_>) -> LineRange {
    let start = node.start_position().row + 1;
    let end_pos = node.end_position();
    // If a node ends at column 0 of the next line, its last non-empty line is `row`.
    let end = if end_pos.column == 0 && end_pos.row > node.start_position().row {
        end_pos.row
    } else {
        end_pos.row + 1
    };
    LineRange::new(start, end.max(start))
}

pub(crate) fn slice_before_field<'a>(
    source: &'a str,
    span_node: Node<'_>,
    decl_node: Node<'_>,
    field: &str,
) -> Option<&'a str> {
    let child = decl_node.child_by_field_name(field)?;
    source.get(span_node.start_byte()..child.start_byte())
}

pub(crate) fn collect_references(
    root: Node<'_>,
    source: &str,
    defined_spans: &HashSet<(usize, usize)>,
    is_ref: impl Fn(Node<'_>, &str) -> bool,
) -> Vec<IdentifierRef> {
    let mut refs = Vec::new();
    let mut cursor = root.walk();
    let mut reached_root = false;
    let source_is_ascii = source.is_ascii();

    while !reached_root {
        let node = cursor.node();
        if !defined_spans.contains(&(node.start_byte(), node.end_byte())) {
            let text = &source[node.start_byte()..node.end_byte()];
            if is_ref(node, text) {
                let pos = node.start_position();
                let col_utf16 = if source_is_ascii {
                    pos.column
                } else {
                    utf16_col_at_byte(source, node.start_byte())
                };
                refs.push(IdentifierRef {
                    name: text.to_string(),
                    line: pos.row + 1,
                    col_utf16,
                });
            }
        }

        if cursor.goto_first_child() {
            continue;
        }
        if cursor.goto_next_sibling() {
            continue;
        }
        loop {
            if !cursor.goto_parent() {
                reached_root = true;
                break;
            }
            if cursor.goto_next_sibling() {
                break;
            }
        }
    }

    refs
}

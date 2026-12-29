pub mod c_cpp;
pub mod go;
pub mod java;
pub mod javascript;
pub mod python;
pub mod rust;
pub mod typescript;

use crate::MAX_SIGNATURE_BYTES;
use crate::model::{
    IdentifierRef, Language, LineRange, Symbol, SymbolKind, normalize_signature, utf16_col_at_byte,
};
use std::path::Path;
use tree_sitter::Node;

/// Per-`kind_id` action looked up in O(1) during reference extraction.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KindAction {
    /// Not a reference; descend into children normally.
    Descend = 0,
    /// Emit as an identifier reference (after checking `defined_spans` and noise filter) and skip children.
    Emit = 1,
    /// Member identifier (`field_identifier` / `property_identifier`): emit only if `member_pred` holds, always skip children.
    CheckMember = 2,
    /// Leaf token, comment, or non-interpolated literal: skip descending into children.
    SkipSubtree = 3,
}

type MemberPred = fn(u16, &[u16]) -> bool;

/// Precomputed per-language lookup table mapping `node.kind_id()` to [`KindAction`].
pub(crate) struct RefKindTable {
    actions: Box<[KindAction]>,
    member_pred: Option<MemberPred>,
    is_noise: fn(&str) -> bool,
}

impl RefKindTable {
    pub fn build(
        lang: &tree_sitter::Language,
        emit_kinds: &[&str],
        member_kind: Option<(&str, MemberPred)>,
        skip_kinds: &[&str],
        is_noise: fn(&str) -> bool,
    ) -> Self {
        let count = lang.node_kind_count();
        let mut actions = vec![KindAction::Descend; count];

        // Unnamed nodes are anonymous terminal tokens (punctuation, keywords) with no children.
        for (id, slot) in actions.iter_mut().enumerate() {
            if !lang.node_kind_is_named(id as u16) {
                *slot = KindAction::SkipSubtree;
            }
        }
        for kind in skip_kinds {
            let id = lang.id_for_node_kind(kind, true) as usize;
            if id != 0 && id < count {
                actions[id] = KindAction::SkipSubtree;
            }
        }
        for kind in emit_kinds {
            let id = lang.id_for_node_kind(kind, true) as usize;
            if id != 0 && id < count {
                actions[id] = KindAction::Emit;
            }
        }
        let member_pred = if let Some((kind, pred)) = member_kind {
            let id = lang.id_for_node_kind(kind, true) as usize;
            if id != 0 && id < count {
                actions[id] = KindAction::CheckMember;
            }
            Some(pred)
        } else {
            None
        };

        Self {
            actions: actions.into_boxed_slice(),
            member_pred,
            is_noise,
        }
    }

    #[inline]
    fn action(&self, kind_id: u16) -> KindAction {
        self.actions
            .get(kind_id as usize)
            .copied()
            .unwrap_or(KindAction::Descend)
    }
}

/// Extraction output for a single parsed file.
#[derive(Debug, Default)]
pub struct ExtractedFile {
    pub symbols: Vec<Symbol>,
    pub references: Vec<IdentifierRef>,
}

/// Language-specific tree-sitter grammar and symbol/reference extractor.
pub trait LanguageAdapter: Send + Sync {
    fn ts_language(&self) -> tree_sitter::Language;
    /// Optional path-sensitive grammar selection (e.g. `.ts` vs `.tsx`, `.c` vs `.h`).
    fn ts_language_for_path(&self, _path: &Path) -> tree_sitter::Language {
        self.ts_language()
    }
    /// Cache key distinguishing path-sensitive grammar variants for parser reuse.
    fn grammar_key(&self, _path: &Path) -> u8 {
        0
    }
    fn extract(&self, source: &str, tree: &tree_sitter::Tree) -> ExtractedFile;
}

static RUST_ADAPTER: rust::RustAdapter = rust::RustAdapter;
static PYTHON_ADAPTER: python::PythonAdapter = python::PythonAdapter;
static GO_ADAPTER: go::GoAdapter = go::GoAdapter;
static TS_ADAPTER: typescript::TypeScriptAdapter = typescript::TypeScriptAdapter;
static JS_ADAPTER: javascript::JavaScriptAdapter = javascript::JavaScriptAdapter;
static JAVA_ADAPTER: java::JavaAdapter = java::JavaAdapter;
static C_ADAPTER: c_cpp::CAdapter = c_cpp::CAdapter;
static CPP_ADAPTER: c_cpp::CppAdapter = c_cpp::CppAdapter;

/// Returns the static adapter for a supported language.
pub fn adapter_for(language: Language) -> &'static dyn LanguageAdapter {
    match language {
        Language::Rust => &RUST_ADAPTER,
        Language::Python => &PYTHON_ADAPTER,
        Language::Go => &GO_ADAPTER,
        Language::TypeScript => &TS_ADAPTER,
        Language::JavaScript => &JS_ADAPTER,
        Language::Java => &JAVA_ADAPTER,
        Language::C => &C_ADAPTER,
        Language::Cpp => &CPP_ADAPTER,
    }
}

/// Shared extraction state threaded through language-specific AST walkers.
pub(crate) struct ExtractCtx<'a> {
    pub source: &'a str,
    pub symbols: Vec<Symbol>,
    pub defined_spans: Vec<(usize, usize)>,
}

impl<'a> ExtractCtx<'a> {
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            symbols: Vec::new(),
            defined_spans: Vec::new(),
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
            .push((name_node.start_byte(), name_node.end_byte()));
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

    pub fn into_extracted(mut self, root: Node<'_>, table: &RefKindTable) -> ExtractedFile {
        self.defined_spans.sort_unstable();
        self.defined_spans.dedup();
        let references = collect_references(root, self.source, &self.defined_spans, table);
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
    defined_spans: &[(usize, usize)],
    table: &RefKindTable,
) -> Vec<IdentifierRef> {
    let mut refs = Vec::with_capacity(source.len() / 24);
    let mut cursor = root.walk();
    let mut reached_root = false;
    let is_noise = table.is_noise;
    let mut def_idx = 0usize;
    let mut ancestors: Vec<u16> = Vec::with_capacity(32);

    while !reached_root {
        let node = cursor.node();
        let kind_id = node.kind_id();
        let action = table.action(kind_id);
        let should_emit = match action {
            KindAction::Emit => true,
            KindAction::CheckMember => table.member_pred.is_some_and(|pred| {
                let field_id = cursor.field_id().map_or(0, std::num::NonZeroU16::get);
                pred(field_id, &ancestors)
            }),
            KindAction::Descend | KindAction::SkipSubtree => false,
        };

        if should_emit {
            let start = node.start_byte();
            let end = node.end_byte();
            while def_idx < defined_spans.len() && defined_spans[def_idx].0 < start {
                def_idx += 1;
            }
            let is_defined =
                def_idx < defined_spans.len() && defined_spans[def_idx] == (start, end);
            if !is_defined && end <= u32::MAX as usize {
                let text = &source[start..end];
                if !is_noise(text) {
                    refs.push(IdentifierRef {
                        start_byte: start as u32,
                        end_byte: end as u32,
                        line: (node.start_position().row + 1) as u32,
                    });
                }
            }
        }

        if action == KindAction::Descend && cursor.goto_first_child() {
            ancestors.push(kind_id);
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
            ancestors.pop();
            if cursor.goto_next_sibling() {
                break;
            }
        }
    }

    refs
}

#[cfg(test)]
mod tests {
    use super::*;
    use tree_sitter::Parser;

    #[test]
    fn ref_table_handles_interpolations_comments_and_unicode_col_utf16() {
        // Python f-string interpolation must still capture `target_var`, while comments are skipped.
        let py_src = "# comment_ident\nmsg = f\"café 🦀 {target_var}\"\n";
        let mut parser = Parser::new();
        let py = adapter_for(Language::Python);
        parser.set_language(&py.ts_language()).unwrap();
        let tree = parser.parse(py_src, None).unwrap();
        let extracted = py.extract(py_src, &tree);
        let target = extracted
            .references
            .iter()
            .find(|r| r.name(py_src) == "target_var")
            .expect("f-string identifier captured");
        assert_eq!(target.line, 2);
        let expected_col: usize = "msg = f\"café 🦀 {".chars().map(char::len_utf16).sum();
        assert_eq!(target.col_utf16(py_src), expected_col);
        assert!(
            !extracted
                .references
                .iter()
                .any(|r| r.name(py_src) == "comment_ident")
        );

        // TypeScript template string interpolation must still capture `exprVal`, while plain strings are skipped.
        let ts_src = "const a = \"plain_str\";\nconst b = `hi ${exprVal}`;\n";
        let ts = adapter_for(Language::TypeScript);
        parser.set_language(&ts.ts_language()).unwrap();
        let tree = parser.parse(ts_src, None).unwrap();
        let extracted = ts.extract(ts_src, &tree);
        assert!(
            extracted
                .references
                .iter()
                .any(|r| r.name(ts_src) == "exprVal")
        );
        assert!(
            !extracted
                .references
                .iter()
                .any(|r| r.name(ts_src) == "plain_str")
        );

        // JavaScript template string interpolation captures `jsExpr`, skips plain string & comments.
        let js_src = "// js_comment\nconst s = \"js_plain\";\nconst t = `v=${jsExpr}`;\n";
        let js = adapter_for(Language::JavaScript);
        parser.set_language(&js.ts_language()).unwrap();
        let tree = parser.parse(js_src, None).unwrap();
        let extracted = js.extract(js_src, &tree);
        assert!(
            extracted
                .references
                .iter()
                .any(|r| r.name(js_src) == "jsExpr")
        );
        assert!(
            !extracted
                .references
                .iter()
                .any(|r| matches!(r.name(js_src), "js_comment" | "js_plain"))
        );

        // C++ skips raw string literals and comments while capturing identifiers.
        let cpp_src = "/* cpp_comment */\nconst char* s = R\"(raw_ident)\";\nint y = real_val;\n";
        let cpp = adapter_for(Language::Cpp);
        parser.set_language(&cpp.ts_language()).unwrap();
        let tree = parser.parse(cpp_src, None).unwrap();
        let extracted = cpp.extract(cpp_src, &tree);
        assert!(
            extracted
                .references
                .iter()
                .any(|r| r.name(cpp_src) == "real_val")
        );
        assert!(
            !extracted
                .references
                .iter()
                .any(|r| matches!(r.name(cpp_src), "cpp_comment" | "raw_ident"))
        );
    }
}

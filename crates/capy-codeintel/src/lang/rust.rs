use crate::MAX_SIGNATURE_BYTES;
use crate::lang::{ExtractedFile, LanguageAdapter};
use crate::model::{
    IdentifierRef, Language, LineRange, Symbol, SymbolKind, normalize_signature, utf16_col_at_byte,
};
use std::collections::HashSet;
use tree_sitter::{Node, Tree};

pub struct RustAdapter;

impl LanguageAdapter for RustAdapter {
    fn language(&self) -> Language {
        Language::Rust
    }

    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_rust::LANGUAGE.into()
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        let mut symbols = Vec::new();
        let mut defined_spans = HashSet::new();

        extract_items(
            tree.root_node(),
            source,
            None,
            &mut symbols,
            &mut defined_spans,
        );

        let references = extract_references(tree.root_node(), source, &defined_spans);

        ExtractedFile {
            symbols,
            references,
        }
    }
}

#[derive(Clone, Copy)]
enum ParentScope<'a> {
    Module(&'a str),
    Trait(&'a str),
    Impl(&'a str),
}

impl<'a> ParentScope<'a> {
    fn name(self) -> &'a str {
        match self {
            Self::Module(n) | Self::Trait(n) | Self::Impl(n) => n,
        }
    }

    fn is_method_container(self) -> bool {
        matches!(self, Self::Trait(_) | Self::Impl(_))
    }
}

fn extract_items(
    container: Node<'_>,
    source: &str,
    parent: Option<ParentScope<'_>>,
    symbols: &mut Vec<Symbol>,
    defined_spans: &mut HashSet<(usize, usize)>,
) {
    let mut cursor = container.walk();
    for child in container.children(&mut cursor) {
        match child.kind() {
            "function_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let kind = if parent.is_some_and(ParentScope::is_method_container) {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    };
                    let sig = slice_before_field(source, child, "body")
                        .unwrap_or_else(|| trim_decl(node_text(source, child)));
                    push_symbol(
                        child,
                        name_node,
                        node_text(source, name_node).to_string(),
                        kind,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            "function_signature_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = trim_decl(node_text(source, child));
                    push_symbol(
                        child,
                        name_node,
                        node_text(source, name_node).to_string(),
                        SymbolKind::Method,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            "struct_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = match child.child_by_field_name("body") {
                        Some(body) if body.kind() == "field_declaration_list" => {
                            &source[child.start_byte()..body.start_byte()]
                        }
                        _ => trim_decl(node_text(source, child)),
                    };
                    push_symbol(
                        child,
                        name_node,
                        node_text(source, name_node).to_string(),
                        SymbolKind::Struct,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            "enum_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = slice_before_field(source, child, "body")
                        .unwrap_or_else(|| trim_decl(node_text(source, child)));
                    push_symbol(
                        child,
                        name_node,
                        node_text(source, name_node).to_string(),
                        SymbolKind::Enum,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            "trait_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let trait_name = node_text(source, name_node).to_string();
                    let sig = slice_before_field(source, child, "body")
                        .unwrap_or_else(|| trim_decl(node_text(source, child)));
                    push_symbol(
                        child,
                        name_node,
                        trait_name.clone(),
                        SymbolKind::Trait,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_items(
                            body,
                            source,
                            Some(ParentScope::Trait(&trait_name)),
                            symbols,
                            defined_spans,
                        );
                    }
                }
            }
            "impl_item" => {
                if let Some(type_node) = child.child_by_field_name("type") {
                    let type_str = normalize_signature(node_text(source, type_node), 80);
                    let impl_name = match child.child_by_field_name("trait") {
                        Some(trait_node) => {
                            let trait_str = normalize_signature(node_text(source, trait_node), 80);
                            format!("{trait_str} for {type_str}")
                        }
                        None => type_str,
                    };
                    let sig = slice_before_field(source, child, "body")
                        .unwrap_or_else(|| trim_decl(node_text(source, child)));
                    let name_anchor = find_primary_type_ident(type_node).unwrap_or(type_node);
                    // Don't add impl target/trait type identifiers to `defined_spans` because an
                    // `impl Foo` or `impl Trait for Foo` references `Foo`/`Trait` rather than defining them.
                    let line_range = line_range_of(child);
                    symbols.push(Symbol {
                        name: impl_name.clone(),
                        kind: SymbolKind::Impl,
                        line_range,
                        name_line: name_anchor.start_position().row + 1,
                        name_col_utf16: utf16_col_at_byte(source, name_anchor.start_byte()),
                        signature: normalize_signature(sig, MAX_SIGNATURE_BYTES),
                        parent: parent.map(|p| p.name().to_string()),
                    });
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_items(
                            body,
                            source,
                            Some(ParentScope::Impl(&impl_name)),
                            symbols,
                            defined_spans,
                        );
                    }
                }
            }
            "mod_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let mod_name = node_text(source, name_node).to_string();
                    let sig = slice_before_field(source, child, "body")
                        .unwrap_or_else(|| trim_decl(node_text(source, child)));
                    push_symbol(
                        child,
                        name_node,
                        mod_name.clone(),
                        SymbolKind::Module,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_items(
                            body,
                            source,
                            Some(ParentScope::Module(&mod_name)),
                            symbols,
                            defined_spans,
                        );
                    }
                }
            }
            "const_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = slice_before_field(source, child, "value")
                        .map(|s| s.trim_end().trim_end_matches('=').trim_end())
                        .unwrap_or_else(|| trim_decl(node_text(source, child)));
                    push_symbol(
                        child,
                        name_node,
                        node_text(source, name_node).to_string(),
                        SymbolKind::Const,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            "static_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = slice_before_field(source, child, "value")
                        .map(|s| s.trim_end().trim_end_matches('=').trim_end())
                        .unwrap_or_else(|| trim_decl(node_text(source, child)));
                    push_symbol(
                        child,
                        name_node,
                        node_text(source, name_node).to_string(),
                        SymbolKind::Static,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            "type_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = trim_decl(node_text(source, child));
                    push_symbol(
                        child,
                        name_node,
                        node_text(source, name_node).to_string(),
                        SymbolKind::TypeAlias,
                        sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            "macro_definition" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = node_text(source, name_node).to_string();
                    let sig = format!("macro_rules! {name}");
                    push_symbol(
                        child,
                        name_node,
                        name,
                        SymbolKind::Macro,
                        &sig,
                        parent.map(ParentScope::name),
                        source,
                        symbols,
                        defined_spans,
                    );
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn push_symbol(
    item_node: Node<'_>,
    name_node: Node<'_>,
    name: String,
    kind: SymbolKind,
    raw_signature: &str,
    parent: Option<&str>,
    source: &str,
    symbols: &mut Vec<Symbol>,
    defined_spans: &mut HashSet<(usize, usize)>,
) {
    defined_spans.insert((name_node.start_byte(), name_node.end_byte()));
    symbols.push(Symbol {
        name,
        kind,
        line_range: line_range_of(item_node),
        name_line: name_node.start_position().row + 1,
        name_col_utf16: utf16_col_at_byte(source, name_node.start_byte()),
        signature: normalize_signature(raw_signature, MAX_SIGNATURE_BYTES),
        parent: parent.map(ToString::to_string),
    });
}

fn extract_references(
    root: Node<'_>,
    source: &str,
    defined_spans: &HashSet<(usize, usize)>,
) -> Vec<IdentifierRef> {
    let mut refs = Vec::new();
    let mut cursor = root.walk();
    let mut reached_root = false;
    let source_is_ascii = source.is_ascii();

    while !reached_root {
        let node = cursor.node();
        let kind = node.kind();
        let is_ref_node = match kind {
            "identifier" | "type_identifier" => true,
            "field_identifier" => is_method_call_field(node),
            _ => false,
        };

        if is_ref_node && !defined_spans.contains(&(node.start_byte(), node.end_byte())) {
            let text = node_text(source, node);
            if !is_noise_ident(text) {
                let start_pos = node.start_position();
                let col_utf16 = if source_is_ascii {
                    start_pos.column
                } else {
                    utf16_col_at_byte(source, node.start_byte())
                };
                refs.push(IdentifierRef {
                    name: text.to_string(),
                    line: start_pos.row + 1,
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

fn is_method_call_field(node: Node<'_>) -> bool {
    let Some(parent) = node.parent() else {
        return false;
    };
    if parent.kind() != "field_expression" {
        return false;
    }
    if parent.child_by_field_name("field").map(|n| n.id()) != Some(node.id()) {
        return false;
    }
    parent
        .parent()
        .is_some_and(|gp| gp.kind() == "call_expression")
}

fn is_noise_ident(name: &str) -> bool {
    matches!(name, "self" | "Self" | "super" | "crate" | "_")
}

fn find_primary_type_ident(node: Node<'_>) -> Option<Node<'_>> {
    match node.kind() {
        "type_identifier" => Some(node),
        "generic_type" => node
            .child_by_field_name("type")
            .and_then(find_primary_type_ident),
        "scoped_type_identifier" => node.child_by_field_name("name"),
        _ => None,
    }
}

fn line_range_of(node: Node<'_>) -> LineRange {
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

fn slice_before_field<'a>(source: &'a str, node: Node<'_>, field: &str) -> Option<&'a str> {
    let child = node.child_by_field_name(field)?;
    source.get(node.start_byte()..child.start_byte())
}

fn trim_decl(s: &str) -> &str {
    s.trim().trim_end_matches(';').trim_end()
}

fn node_text<'a>(source: &'a str, node: Node<'_>) -> &'a str {
    &source[node.start_byte()..node.end_byte()]
}

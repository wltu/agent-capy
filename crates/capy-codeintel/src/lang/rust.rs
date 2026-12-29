use crate::MAX_SIGNATURE_BYTES;
use crate::lang::{
    ExtractCtx, ExtractedFile, LanguageAdapter, RefKindTable, line_range_of, slice_before_field,
};
use crate::model::{Symbol, SymbolKind, normalize_signature, utf16_col_at_byte};
use std::sync::OnceLock;
use tree_sitter::{Node, Tree};

pub struct RustAdapter;

struct RustMemberIds {
    field_expression: u16,
    call_expression: u16,
    generic_function: u16,
    field_field_id: u16,
}

fn rust_member_ids() -> &'static RustMemberIds {
    static IDS: OnceLock<RustMemberIds> = OnceLock::new();
    IDS.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_rust::LANGUAGE.into();
        RustMemberIds {
            field_expression: lang.id_for_node_kind("field_expression", true),
            call_expression: lang.id_for_node_kind("call_expression", true),
            generic_function: lang.id_for_node_kind("generic_function", true),
            field_field_id: lang
                .field_id_for_name("field")
                .map_or(0, std::num::NonZeroU16::get),
        }
    })
}

fn rust_ref_table() -> &'static RefKindTable {
    static TABLE: OnceLock<RefKindTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_rust::LANGUAGE.into();
        RefKindTable::build(
            &lang,
            &["identifier", "type_identifier"],
            Some(("field_identifier", is_method_call_field)),
            &[
                "line_comment",
                "block_comment",
                "string_literal",
                "raw_string_literal",
                "char_literal",
                "integer_literal",
                "float_literal",
            ],
            is_noise_ident,
        )
    })
}

impl LanguageAdapter for RustAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_rust::LANGUAGE.into()
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        let mut ctx = ExtractCtx::new(source);
        extract_items(tree.root_node(), None, &mut ctx);
        ctx.into_extracted(tree.root_node(), rust_ref_table())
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

fn extract_items(container: Node<'_>, parent: Option<ParentScope<'_>>, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = container.walk();
    let parent_name = parent.map(ParentScope::name);
    for child in container.children(&mut cursor) {
        match child.kind() {
            "function_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let kind = if parent.is_some_and(ParentScope::is_method_container) {
                        SymbolKind::Method
                    } else {
                        SymbolKind::Function
                    };
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, kind, sig, parent_name);
                }
            }
            "function_signature_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = trim_decl(ctx.text(child));
                    ctx.push_symbol(child, name_node, SymbolKind::Method, sig, parent_name);
                }
            }
            "struct_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = match child.child_by_field_name("body") {
                        Some(body) if body.kind() == "field_declaration_list" => {
                            &ctx.source[child.start_byte()..body.start_byte()]
                        }
                        _ => trim_decl(ctx.text(child)),
                    };
                    ctx.push_symbol(child, name_node, SymbolKind::Struct, sig, parent_name);
                }
            }
            "enum_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, SymbolKind::Enum, sig, parent_name);
                }
            }
            "trait_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let trait_name = ctx.text(name_node).to_string();
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, SymbolKind::Trait, sig, parent_name);
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_items(body, Some(ParentScope::Trait(&trait_name)), ctx);
                    }
                }
            }
            "impl_item" => {
                if let Some(type_node) = child.child_by_field_name("type") {
                    let type_str = normalize_signature(ctx.text(type_node), 80);
                    let impl_name = match child.child_by_field_name("trait") {
                        Some(trait_node) => {
                            let trait_str = normalize_signature(ctx.text(trait_node), 80);
                            format!("{trait_str} for {type_str}")
                        }
                        None => type_str,
                    };
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    let name_anchor = find_primary_type_ident(type_node).unwrap_or(type_node);
                    // Don't add impl target/trait type identifiers to `defined_spans` because an
                    // `impl Foo` or `impl Trait for Foo` references `Foo`/`Trait` rather than defining them.
                    ctx.symbols.push(Symbol {
                        name: impl_name.clone(),
                        kind: SymbolKind::Impl,
                        line_range: line_range_of(child),
                        name_line: name_anchor.start_position().row + 1,
                        name_col_utf16: utf16_col_at_byte(ctx.source, name_anchor.start_byte()),
                        signature: normalize_signature(sig, MAX_SIGNATURE_BYTES),
                        parent: parent_name.map(ToString::to_string),
                    });
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_items(body, Some(ParentScope::Impl(&impl_name)), ctx);
                    }
                }
            }
            "mod_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let mod_name = ctx.text(name_node).to_string();
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, SymbolKind::Module, sig, parent_name);
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_items(body, Some(ParentScope::Module(&mod_name)), ctx);
                    }
                }
            }
            "const_item" | "static_item" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let kind = if child.kind() == "const_item" {
                        SymbolKind::Const
                    } else {
                        SymbolKind::Static
                    };
                    let sig = slice_before_field(ctx.source, child, child, "value")
                        .map(|s| s.trim_end().trim_end_matches('=').trim_end())
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, kind, sig, parent_name);
                }
            }
            "type_item" | "associated_type" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = trim_decl(ctx.text(child));
                    ctx.push_symbol(child, name_node, SymbolKind::TypeAlias, sig, parent_name);
                }
            }
            "macro_definition" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = format!("macro_rules! {}", ctx.text(name_node));
                    ctx.push_symbol(child, name_node, SymbolKind::Macro, &sig, parent_name);
                }
            }
            _ => {}
        }
    }
}

fn is_method_call_field(node: Node<'_>) -> bool {
    let ids = rust_member_ids();
    let Some(parent) = node.parent() else {
        return false;
    };
    if parent.kind_id() != ids.field_expression {
        return false;
    }
    if parent.child_by_field_id(ids.field_field_id).map(|n| n.id()) != Some(node.id()) {
        return false;
    }
    let Some(gp) = parent.parent() else {
        return false;
    };
    let gp_kind = gp.kind_id();
    gp_kind == ids.call_expression
        || (gp_kind == ids.generic_function
            && gp
                .parent()
                .is_some_and(|ggp| ggp.kind_id() == ids.call_expression))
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

fn trim_decl(s: &str) -> &str {
    s.trim().trim_end_matches(';').trim_end()
}

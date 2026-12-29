use crate::lang::{ExtractCtx, ExtractedFile, LanguageAdapter, RefKindTable, slice_before_field};
use crate::model::SymbolKind;
use std::sync::OnceLock;
use tree_sitter::{Node, Tree};

pub struct JavaAdapter;

fn is_java_noise(text: &str) -> bool {
    matches!(text, "this" | "super" | "null" | "true" | "false")
}

fn java_ref_table() -> &'static RefKindTable {
    static TABLE: OnceLock<RefKindTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_java::LANGUAGE.into();
        RefKindTable::build(
            &lang,
            &["identifier", "type_identifier"],
            None,
            &[
                "line_comment",
                "block_comment",
                "string_literal",
                "character_literal",
                "decimal_integer_literal",
                "hex_integer_literal",
                "octal_integer_literal",
                "binary_integer_literal",
                "decimal_floating_point_literal",
                "hex_floating_point_literal",
            ],
            is_java_noise,
        )
    })
}

impl LanguageAdapter for JavaAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_java::LANGUAGE.into()
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        let mut ctx = ExtractCtx::new(source);
        extract_members(tree.root_node(), None, &mut ctx);
        ctx.into_extracted(tree.root_node(), java_ref_table())
    }
}

fn extract_members(container: Node<'_>, parent: Option<&str>, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = container.walk();
    for child in container.children(&mut cursor) {
        match child.kind() {
            "class_declaration" | "record_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = ctx.text(name_node).to_string();
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, SymbolKind::Class, sig, parent);
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_members(body, Some(&name), ctx);
                    }
                }
            }
            "interface_declaration" | "annotation_type_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = ctx.text(name_node).to_string();
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, SymbolKind::Interface, sig, parent);
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_members(body, Some(&name), ctx);
                    }
                }
            }
            "enum_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let name = ctx.text(name_node).to_string();
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, SymbolKind::Enum, sig, parent);
                    if let Some(body) = child.child_by_field_name("body") {
                        extract_enum_body(body, &name, ctx);
                    }
                }
            }
            "method_declaration"
            | "constructor_declaration"
            | "compact_constructor_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(child)));
                    ctx.push_symbol(child, name_node, SymbolKind::Method, sig, parent);
                }
            }
            "annotation_type_element_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = trim_decl(ctx.text(child));
                    ctx.push_symbol(child, name_node, SymbolKind::Method, sig, parent);
                }
            }
            "constant_declaration" => {
                // Interface constants are implicitly `public static final`.
                extract_constant_fields(child, parent, ctx);
            }
            "field_declaration" if is_static_final_field(child) => {
                extract_constant_fields(child, parent, ctx);
            }
            _ => {}
        }
    }
}

fn extract_enum_body(body: Node<'_>, enum_name: &str, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = body.walk();
    for child in body.children(&mut cursor) {
        if child.kind() == "enum_body_declarations" {
            extract_members(child, Some(enum_name), ctx);
        }
    }
}

fn is_static_final_field(field: Node<'_>) -> bool {
    let mut cursor = field.walk();
    for child in field.children(&mut cursor) {
        if child.kind() == "modifiers" {
            let mut has_static = false;
            let mut has_final = false;
            let mut mod_cursor = child.walk();
            for m in child.children(&mut mod_cursor) {
                if !m.is_named() {
                    match m.kind() {
                        "static" => has_static = true,
                        "final" => has_final = true,
                        _ => {}
                    }
                }
            }
            return has_static && has_final;
        }
    }
    false
}

fn extract_constant_fields(decl: Node<'_>, parent: Option<&str>, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = decl.walk();
    let declarators: Vec<Node<'_>> = decl
        .children(&mut cursor)
        .filter(|c| c.kind() == "variable_declarator")
        .collect();
    let multi = declarators.len() > 1;
    let prefix = declarators
        .first()
        .and_then(|first| ctx.source.get(decl.start_byte()..first.start_byte()))
        .map(str::trim)
        .unwrap_or("");

    for d in declarators {
        let Some(name_node) = d.child_by_field_name("name") else {
            continue;
        };
        let owned;
        let sig = if multi {
            let name = ctx.text(name_node);
            owned = if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix} {name}")
            };
            owned.as_str()
        } else {
            match d.child_by_field_name("value") {
                Some(v) => ctx.source[decl.start_byte()..v.start_byte()]
                    .trim_end()
                    .trim_end_matches('=')
                    .trim_end(),
                None => trim_decl(ctx.text(decl)),
            }
        };
        let item_node = if multi { d } else { decl };
        ctx.push_symbol(item_node, name_node, SymbolKind::Const, sig, parent);
    }
}

fn trim_decl(s: &str) -> &str {
    s.trim().trim_end_matches(';').trim_end()
}

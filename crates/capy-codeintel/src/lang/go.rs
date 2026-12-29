use crate::lang::{ExtractCtx, ExtractedFile, LanguageAdapter, RefKindTable, slice_before_field};
use crate::model::SymbolKind;
use std::sync::OnceLock;
use tree_sitter::{Node, Tree};

pub struct GoAdapter;

fn go_selector_expr_id() -> u16 {
    static ID: OnceLock<u16> = OnceLock::new();
    *ID.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_go::LANGUAGE.into();
        lang.id_for_node_kind("selector_expression", true)
    })
}

fn is_go_selector_field(node: Node<'_>) -> bool {
    let selector_id = go_selector_expr_id();
    node.parent().is_some_and(|p| p.kind_id() == selector_id)
}

fn go_ref_table() -> &'static RefKindTable {
    static TABLE: OnceLock<RefKindTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_go::LANGUAGE.into();
        RefKindTable::build(
            &lang,
            &["identifier", "type_identifier"],
            Some(("field_identifier", is_go_selector_field)),
            &[
                "comment",
                "interpreted_string_literal",
                "raw_string_literal",
                "int_literal",
                "float_literal",
            ],
            |text| matches!(text, "_" | "nil" | "true" | "false" | "iota"),
        )
    })
}

impl LanguageAdapter for GoAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_go::LANGUAGE.into()
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        let mut ctx = ExtractCtx::new(source);
        extract_top_level(tree.root_node(), &mut ctx);
        ctx.into_extracted(tree.root_node(), go_ref_table())
    }
}

fn extract_top_level(root: Node<'_>, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = root.walk();
    for child in root.children(&mut cursor) {
        match child.kind() {
            "function_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| ctx.text(child));
                    ctx.push_symbol(child, name_node, SymbolKind::Function, sig, None);
                }
            }
            "method_declaration" => {
                if let Some(name_node) = child.child_by_field_name("name") {
                    let receiver = child
                        .child_by_field_name("receiver")
                        .and_then(|r| extract_receiver_type_name(r, ctx.source));
                    let sig = slice_before_field(ctx.source, child, child, "body")
                        .unwrap_or_else(|| ctx.text(child));
                    ctx.push_symbol(
                        child,
                        name_node,
                        SymbolKind::Method,
                        sig,
                        receiver.as_deref(),
                    );
                }
            }
            "type_declaration" => {
                let mut spec_cursor = child.walk();
                for spec in child.children(&mut spec_cursor) {
                    if matches!(spec.kind(), "type_spec" | "type_alias")
                        && let Some(name_node) = spec.child_by_field_name("name")
                        && let Some(ty_node) = spec.child_by_field_name("type")
                    {
                        let name = ctx.text(name_node).to_string();
                        let (kind, sig) = if spec.kind() == "type_alias" {
                            (SymbolKind::TypeAlias, format!("type {}", ctx.text(spec)))
                        } else {
                            match ty_node.kind() {
                                "struct_type" => {
                                    (SymbolKind::Struct, format!("type {name} struct"))
                                }
                                "interface_type" => {
                                    (SymbolKind::Interface, format!("type {name} interface"))
                                }
                                _ => (SymbolKind::TypeAlias, format!("type {}", ctx.text(spec))),
                            }
                        };
                        ctx.push_symbol(spec, name_node, kind, &sig, None);

                        if ty_node.kind() == "interface_type" {
                            extract_interface_methods(ty_node, &name, ctx);
                        }
                    }
                }
            }
            "const_declaration" | "var_declaration" => {
                let is_const = child.kind() == "const_declaration";
                let kind = if is_const {
                    SymbolKind::Const
                } else {
                    SymbolKind::Static
                };
                let kw = if is_const { "const" } else { "var" };
                let mut spec_cursor = child.walk();
                for spec in child.children(&mut spec_cursor) {
                    if spec.kind() == "var_spec_list" {
                        let mut inner_cursor = spec.walk();
                        for inner in spec.children(&mut inner_cursor) {
                            if inner.kind() == "var_spec" {
                                extract_value_spec(inner, kw, kind, ctx);
                            }
                        }
                    } else if matches!(spec.kind(), "const_spec" | "var_spec") {
                        extract_value_spec(spec, kw, kind, ctx);
                    }
                }
            }
            _ => {}
        }
    }
}

fn extract_value_spec(spec: Node<'_>, kw: &str, kind: SymbolKind, ctx: &mut ExtractCtx<'_>) {
    let ty_suffix = spec
        .child_by_field_name("type")
        .map(|ty| format!(" {}", ctx.text(ty)))
        .unwrap_or_default();
    let mut name_cursor = spec.walk();
    for name_node in spec.children_by_field_name("name", &mut name_cursor) {
        if name_node.kind() != "identifier" {
            continue;
        }
        let sig = format!("{kw} {}{ty_suffix}", ctx.text(name_node));
        ctx.push_symbol(spec, name_node, kind, &sig, None);
    }
}

fn extract_interface_methods(iface_node: Node<'_>, iface_name: &str, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = iface_node.walk();
    for child in iface_node.children(&mut cursor) {
        if child.kind() == "method_elem"
            && let Some(name_node) = child.child_by_field_name("name")
        {
            let sig = ctx.text(child);
            ctx.push_symbol(child, name_node, SymbolKind::Method, sig, Some(iface_name));
        }
    }
}

fn extract_receiver_type_name(receiver: Node<'_>, source: &str) -> Option<String> {
    let mut cursor = receiver.walk();
    let mut reached_root = false;
    while !reached_root {
        let node = cursor.node();
        if node.kind() == "type_identifier" {
            return Some(source[node.start_byte()..node.end_byte()].to_string());
        }
        if cursor.goto_first_child() {
            continue;
        }
        if cursor.goto_next_sibling() {
            continue;
        }
        loop {
            if !cursor.goto_parent() || cursor.node().id() == receiver.id() {
                reached_root = true;
                break;
            }
            if cursor.goto_next_sibling() {
                break;
            }
        }
    }
    None
}

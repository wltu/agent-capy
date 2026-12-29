use crate::lang::{ExtractCtx, ExtractedFile, LanguageAdapter, RefKindTable, slice_before_field};
use crate::model::SymbolKind;
use std::path::Path;
use std::sync::OnceLock;
use tree_sitter::{Node, Tree};

pub struct TypeScriptAdapter;

struct TsMemberIds {
    member_expression: u16,
    call_expression: u16,
}

fn ts_member_ids(is_tsx: bool) -> &'static TsMemberIds {
    static TS: OnceLock<TsMemberIds> = OnceLock::new();
    static TSX: OnceLock<TsMemberIds> = OnceLock::new();
    let init = |lang: tree_sitter::Language| TsMemberIds {
        member_expression: lang.id_for_node_kind("member_expression", true),
        call_expression: lang.id_for_node_kind("call_expression", true),
    };
    if is_tsx {
        TSX.get_or_init(|| init(tree_sitter_typescript::LANGUAGE_TSX.into()))
    } else {
        TS.get_or_init(|| init(tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()))
    }
}

fn is_ts_call_property(node: Node<'_>) -> bool {
    let ids = ts_member_ids(false);
    node.parent().is_some_and(|p| {
        p.kind_id() == ids.member_expression
            && p.parent()
                .is_some_and(|gp| gp.kind_id() == ids.call_expression)
    })
}

fn is_tsx_call_property(node: Node<'_>) -> bool {
    let ids = ts_member_ids(true);
    node.parent().is_some_and(|p| {
        p.kind_id() == ids.member_expression
            && p.parent()
                .is_some_and(|gp| gp.kind_id() == ids.call_expression)
    })
}

fn is_ts_noise(text: &str) -> bool {
    matches!(
        text,
        "this" | "super" | "undefined" | "null" | "true" | "false"
    )
}

fn ts_ref_table(is_tsx: bool) -> &'static RefKindTable {
    static TS_TABLE: OnceLock<RefKindTable> = OnceLock::new();
    static TSX_TABLE: OnceLock<RefKindTable> = OnceLock::new();
    if is_tsx {
        TSX_TABLE.get_or_init(|| {
            let lang: tree_sitter::Language = tree_sitter_typescript::LANGUAGE_TSX.into();
            RefKindTable::build(
                &lang,
                &["identifier", "type_identifier"],
                Some(("property_identifier", is_tsx_call_property)),
                &["comment", "string", "number"],
                is_ts_noise,
            )
        })
    } else {
        TS_TABLE.get_or_init(|| {
            let lang: tree_sitter::Language = tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into();
            RefKindTable::build(
                &lang,
                &["identifier", "type_identifier"],
                Some(("property_identifier", is_ts_call_property)),
                &["comment", "string", "number"],
                is_ts_noise,
            )
        })
    }
}

impl LanguageAdapter for TypeScriptAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
    }

    fn ts_language_for_path(&self, path: &Path) -> tree_sitter::Language {
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("tsx"))
        {
            tree_sitter_typescript::LANGUAGE_TSX.into()
        } else {
            tree_sitter_typescript::LANGUAGE_TYPESCRIPT.into()
        }
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        let mut ctx = ExtractCtx::new(source);
        extract_program(tree.root_node(), &mut ctx);
        let tsx_lang: tree_sitter::Language = tree_sitter_typescript::LANGUAGE_TSX.into();
        ctx.into_extracted(tree.root_node(), ts_ref_table(*tree.language() == tsx_lang))
    }
}

fn extract_program(container: Node<'_>, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = container.walk();
    for child in container.children(&mut cursor) {
        if child.kind() == "export_statement" {
            if let Some(decl) = child.child_by_field_name("declaration") {
                extract_decl(child, decl, ctx);
            }
        } else {
            extract_decl(child, child, ctx);
        }
    }
}

fn extract_decl(span_node: Node<'_>, decl: Node<'_>, ctx: &mut ExtractCtx<'_>) {
    match decl.kind() {
        "ambient_declaration" => {
            // `declare function/class/interface/const ...` (including `.d.ts` files).
            let mut cursor = decl.walk();
            for inner in decl.named_children(&mut cursor) {
                extract_decl(span_node, inner, ctx);
            }
        }
        "function_declaration" | "generator_function_declaration" | "function_signature" => {
            if let Some(name_node) = decl.child_by_field_name("name") {
                let sig = slice_before_field(ctx.source, span_node, decl, "body")
                    .unwrap_or_else(|| ctx.text(span_node).trim().trim_end_matches(';'));
                ctx.push_symbol(span_node, name_node, SymbolKind::Function, sig, None);
            }
        }
        "class_declaration" | "abstract_class_declaration" => {
            if let Some(name_node) = decl.child_by_field_name("name") {
                let class_name = ctx.text(name_node).to_string();
                let sig = slice_before_field(ctx.source, span_node, decl, "body")
                    .unwrap_or_else(|| ctx.text(span_node));
                ctx.push_symbol(span_node, name_node, SymbolKind::Class, sig, None);
                if let Some(body) = decl.child_by_field_name("body") {
                    extract_class_members(body, &class_name, ctx);
                }
            }
        }
        "interface_declaration" => {
            if let Some(name_node) = decl.child_by_field_name("name") {
                let iface_name = ctx.text(name_node).to_string();
                let sig = slice_before_field(ctx.source, span_node, decl, "body")
                    .unwrap_or_else(|| ctx.text(span_node));
                ctx.push_symbol(span_node, name_node, SymbolKind::Interface, sig, None);
                if let Some(body) = decl.child_by_field_name("body") {
                    extract_interface_members(body, &iface_name, ctx);
                }
            }
        }
        "enum_declaration" => {
            if let Some(name_node) = decl.child_by_field_name("name") {
                let sig = slice_before_field(ctx.source, span_node, decl, "body")
                    .unwrap_or_else(|| ctx.text(span_node));
                ctx.push_symbol(span_node, name_node, SymbolKind::Enum, sig, None);
            }
        }
        "type_alias_declaration" => {
            if let Some(name_node) = decl.child_by_field_name("name") {
                let sig = ctx.text(span_node).trim().trim_end_matches(';');
                ctx.push_symbol(span_node, name_node, SymbolKind::TypeAlias, sig, None);
            }
        }
        "lexical_declaration" | "variable_declaration" => {
            let mut cursor = decl.walk();
            let declarators: Vec<Node<'_>> = decl
                .children(&mut cursor)
                .filter(|c| c.kind() == "variable_declarator")
                .collect();
            let multi = declarators.len() > 1;
            let prefix = declarators
                .first()
                .and_then(|first| ctx.source.get(span_node.start_byte()..first.start_byte()))
                .map(str::trim)
                .unwrap_or("const");

            for child in declarators {
                if let Some(name_node) = child.child_by_field_name("name")
                    && name_node.kind() == "identifier"
                {
                    let value = child.child_by_field_name("value");
                    let is_fn = value.is_some_and(|v| {
                        matches!(v.kind(), "arrow_function" | "function_expression")
                    });
                    let kind = if is_fn {
                        SymbolKind::Function
                    } else {
                        SymbolKind::Const
                    };
                    let raw_start = if multi {
                        child.start_byte()
                    } else {
                        span_node.start_byte()
                    };
                    let body_sig = match value {
                        Some(v) if is_fn => {
                            let end = v
                                .child_by_field_name("body")
                                .map_or(v.end_byte(), |b| b.start_byte());
                            ctx.source[raw_start..end]
                                .trim_end()
                                .trim_end_matches("=>")
                                .trim_end()
                        }
                        Some(v) => ctx.source[raw_start..v.start_byte()]
                            .trim_end()
                            .trim_end_matches('=')
                            .trim_end(),
                        None => {
                            let end = if multi {
                                child.end_byte()
                            } else {
                                span_node.end_byte()
                            };
                            ctx.source[raw_start..end].trim().trim_end_matches(';')
                        }
                    };
                    let owned;
                    let sig = if multi {
                        owned = format!("{prefix} {body_sig}");
                        owned.as_str()
                    } else {
                        body_sig
                    };
                    let item_node = if multi { child } else { span_node };
                    ctx.push_symbol(item_node, name_node, kind, sig, None);
                }
            }
        }
        _ => {}
    }
}

fn extract_class_members(body: Node<'_>, class_name: &str, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = body.walk();
    for child in body.children(&mut cursor) {
        if matches!(
            child.kind(),
            "method_definition" | "abstract_method_signature" | "method_signature"
        ) && let Some(name_node) = child.child_by_field_name("name")
        {
            let sig = match child.child_by_field_name("body") {
                Some(b) => &ctx.source[child.start_byte()..b.start_byte()],
                None => ctx.text(child).trim().trim_end_matches(';'),
            };
            ctx.push_symbol(child, name_node, SymbolKind::Method, sig, Some(class_name));
        }
    }
}

fn extract_interface_members(body: Node<'_>, iface_name: &str, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = body.walk();
    for child in body.children(&mut cursor) {
        if child.kind() == "method_signature"
            && let Some(name_node) = child.child_by_field_name("name")
        {
            let sig = ctx.text(child).trim().trim_end_matches(';');
            ctx.push_symbol(child, name_node, SymbolKind::Method, sig, Some(iface_name));
        }
    }
}

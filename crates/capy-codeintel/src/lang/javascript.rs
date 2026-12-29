use crate::lang::typescript::extract_js_ts_var_decl;
use crate::lang::{ExtractCtx, ExtractedFile, LanguageAdapter, RefKindTable, slice_before_field};
use crate::model::SymbolKind;
use std::sync::OnceLock;
use tree_sitter::{Node, Tree};

pub struct JavaScriptAdapter;

struct JsMemberIds {
    member_expression: u16,
    call_expression: u16,
}

fn js_member_ids() -> &'static JsMemberIds {
    static IDS: OnceLock<JsMemberIds> = OnceLock::new();
    IDS.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_javascript::LANGUAGE.into();
        JsMemberIds {
            member_expression: lang.id_for_node_kind("member_expression", true),
            call_expression: lang.id_for_node_kind("call_expression", true),
        }
    })
}

fn is_js_call_property(node: Node<'_>) -> bool {
    let ids = js_member_ids();
    node.parent().is_some_and(|p| {
        p.kind_id() == ids.member_expression
            && p.parent()
                .is_some_and(|gp| gp.kind_id() == ids.call_expression)
    })
}

fn is_js_noise(text: &str) -> bool {
    matches!(
        text,
        "this" | "super" | "undefined" | "null" | "true" | "false" | "arguments"
    )
}

fn js_ref_table() -> &'static RefKindTable {
    static TABLE: OnceLock<RefKindTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_javascript::LANGUAGE.into();
        RefKindTable::build(
            &lang,
            &["identifier"],
            Some(("property_identifier", is_js_call_property)),
            &["comment", "string", "number"],
            is_js_noise,
        )
    })
}

impl LanguageAdapter for JavaScriptAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_javascript::LANGUAGE.into()
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        let mut ctx = ExtractCtx::new(source);
        extract_program(tree.root_node(), &mut ctx);
        ctx.into_extracted(tree.root_node(), js_ref_table())
    }
}

fn extract_program(container: Node<'_>, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = container.walk();
    for child in container.children(&mut cursor) {
        if child.kind() == "export_statement" {
            if let Some(decl) = child.child_by_field_name("declaration") {
                extract_decl(child, decl, ctx);
            } else if let Some(val) = child.child_by_field_name("value") {
                extract_decl(child, val, ctx);
            }
        } else {
            extract_decl(child, child, ctx);
        }
    }
}

fn extract_decl(span_node: Node<'_>, decl: Node<'_>, ctx: &mut ExtractCtx<'_>) {
    match decl.kind() {
        "function_declaration"
        | "generator_function_declaration"
        | "function_expression"
        | "generator_function" => {
            if let Some(name_node) = decl.child_by_field_name("name") {
                let sig = slice_before_field(ctx.source, span_node, decl, "body")
                    .unwrap_or_else(|| ctx.text(span_node).trim().trim_end_matches(';'));
                ctx.push_symbol(span_node, name_node, SymbolKind::Function, sig, None);
            }
        }
        "class_declaration" | "class" => {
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
        "lexical_declaration" | "variable_declaration" => {
            extract_js_ts_var_decl(span_node, decl, ctx);
        }
        "expression_statement" => {
            // CommonJS exports: `exports.foo = (...) => ...` or `module.exports.foo = function ...`
            if let Some(assign) = decl.named_child(0)
                && assign.kind() == "assignment_expression"
                && let Some(left) = assign.child_by_field_name("left")
                && let Some(right) = assign.child_by_field_name("right")
                && left.kind() == "member_expression"
                && let Some(obj) = left.child_by_field_name("object")
                && let Some(prop) = left.child_by_field_name("property")
                && prop.kind() == "property_identifier"
                && matches!(ctx.text(obj), "exports" | "module.exports")
            {
                let is_fn = matches!(
                    right.kind(),
                    "arrow_function" | "function_expression" | "generator_function"
                );
                let kind = if is_fn {
                    SymbolKind::Function
                } else {
                    SymbolKind::Const
                };
                let sig = if is_fn {
                    let end = right
                        .child_by_field_name("body")
                        .map_or(right.end_byte(), |b| b.start_byte());
                    ctx.source[span_node.start_byte()..end]
                        .trim_end()
                        .trim_end_matches("=>")
                        .trim_end()
                } else {
                    ctx.source[span_node.start_byte()..right.start_byte()]
                        .trim_end()
                        .trim_end_matches('=')
                        .trim_end()
                };
                ctx.push_symbol(span_node, prop, kind, sig, None);
            }
        }
        _ => {}
    }
}

fn extract_class_members(body: Node<'_>, class_name: &str, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = body.walk();
    for child in body.children(&mut cursor) {
        if child.kind() == "method_definition"
            && let Some(name_node) = child.child_by_field_name("name")
        {
            let sig = match child.child_by_field_name("body") {
                Some(b) => &ctx.source[child.start_byte()..b.start_byte()],
                None => ctx.text(child).trim().trim_end_matches(';'),
            };
            ctx.push_symbol(child, name_node, SymbolKind::Method, sig, Some(class_name));
        }
    }
}

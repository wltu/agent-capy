use crate::lang::{ExtractCtx, ExtractedFile, LanguageAdapter, RefKindTable};
use crate::model::SymbolKind;
use std::sync::OnceLock;
use tree_sitter::{Node, Tree};

pub struct PythonAdapter;

fn python_ref_table() -> &'static RefKindTable {
    static TABLE: OnceLock<RefKindTable> = OnceLock::new();
    TABLE.get_or_init(|| {
        let lang: tree_sitter::Language = tree_sitter_python::LANGUAGE.into();
        RefKindTable::build(
            &lang,
            &["identifier"],
            None,
            &["comment", "integer", "float"],
            |text| matches!(text, "self" | "cls" | "None" | "True" | "False" | "_"),
        )
    })
}

impl LanguageAdapter for PythonAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_python::LANGUAGE.into()
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        let mut ctx = ExtractCtx::new(source);
        extract_block(tree.root_node(), None, &mut ctx);
        ctx.into_extracted(tree.root_node(), python_ref_table())
    }
}

fn extract_block(container: Node<'_>, parent_class: Option<&str>, ctx: &mut ExtractCtx<'_>) {
    let mut cursor = container.walk();
    for child in container.children(&mut cursor) {
        match child.kind() {
            "decorated_definition" => {
                if let Some(def) = child.child_by_field_name("definition") {
                    extract_definition(child, def, parent_class, ctx);
                }
            }
            "class_definition" | "function_definition" => {
                extract_definition(child, child, parent_class, ctx);
            }
            "expression_statement" if parent_class.is_none() => {
                if let Some(assign) = child.named_child(0)
                    && assign.kind() == "assignment"
                    && let Some(left) = assign.child_by_field_name("left")
                    && left.kind() == "identifier"
                {
                    let name = ctx.text(left);
                    if is_python_const_name(name) {
                        let sig = match assign.child_by_field_name("type") {
                            Some(ty) => format!("{name}: {}", ctx.text(ty)),
                            None => name.to_string(),
                        };
                        ctx.push_symbol(child, left, SymbolKind::Const, &sig, None);
                    }
                }
            }
            _ => {}
        }
    }
}

fn extract_definition(
    span_node: Node<'_>,
    def_node: Node<'_>,
    parent_class: Option<&str>,
    ctx: &mut ExtractCtx<'_>,
) {
    let Some(name_node) = def_node.child_by_field_name("name") else {
        return;
    };
    let raw_sig = match def_node.child_by_field_name("body") {
        Some(body) => ctx.source[def_node.start_byte()..body.start_byte()]
            .trim_end()
            .trim_end_matches(':')
            .trim_end(),
        None => ctx.text(def_node).trim(),
    };

    match def_node.kind() {
        "class_definition" => {
            let name = ctx.text(name_node).to_string();
            ctx.push_symbol(
                span_node,
                name_node,
                SymbolKind::Class,
                raw_sig,
                parent_class,
            );
            if let Some(body) = def_node.child_by_field_name("body") {
                extract_block(body, Some(&name), ctx);
            }
        }
        "function_definition" => {
            let kind = if parent_class.is_some() {
                SymbolKind::Method
            } else {
                SymbolKind::Function
            };
            ctx.push_symbol(span_node, name_node, kind, raw_sig, parent_class);
        }
        _ => {}
    }
}

fn is_python_const_name(name: &str) -> bool {
    name.len() >= 2
        && name
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        && name.bytes().any(|b| b.is_ascii_uppercase())
}

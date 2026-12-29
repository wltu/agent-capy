use crate::lang::{ExtractCtx, ExtractedFile, LanguageAdapter, RefKindTable, slice_before_field};
use crate::model::SymbolKind;
use std::path::Path;
use std::sync::OnceLock;
use tree_sitter::{Node, Tree};

pub struct CAdapter;
pub struct CppAdapter;

struct CCppMemberIds {
    field_expression: u16,
    call_expression: u16,
}

fn c_cpp_member_ids(is_cpp: bool) -> &'static CCppMemberIds {
    static C_IDS: OnceLock<CCppMemberIds> = OnceLock::new();
    static CPP_IDS: OnceLock<CCppMemberIds> = OnceLock::new();
    let init = |lang: tree_sitter::Language| CCppMemberIds {
        field_expression: lang.id_for_node_kind("field_expression", true),
        call_expression: lang.id_for_node_kind("call_expression", true),
    };
    if is_cpp {
        CPP_IDS.get_or_init(|| init(tree_sitter_cpp::LANGUAGE.into()))
    } else {
        C_IDS.get_or_init(|| init(tree_sitter_c::LANGUAGE.into()))
    }
}

fn is_c_call_field(node: Node<'_>) -> bool {
    let ids = c_cpp_member_ids(false);
    node.parent().is_some_and(|p| {
        p.kind_id() == ids.field_expression
            && p.parent()
                .is_some_and(|gp| gp.kind_id() == ids.call_expression)
    })
}

fn is_cpp_call_field(node: Node<'_>) -> bool {
    let ids = c_cpp_member_ids(true);
    node.parent().is_some_and(|p| {
        p.kind_id() == ids.field_expression
            && p.parent()
                .is_some_and(|gp| gp.kind_id() == ids.call_expression)
    })
}

fn is_c_cpp_noise(text: &str) -> bool {
    matches!(text, "this" | "nullptr" | "NULL" | "true" | "false")
}

fn c_cpp_ref_table(is_cpp: bool) -> &'static RefKindTable {
    static C_TABLE: OnceLock<RefKindTable> = OnceLock::new();
    static CPP_TABLE: OnceLock<RefKindTable> = OnceLock::new();
    if is_cpp {
        CPP_TABLE.get_or_init(|| {
            let lang: tree_sitter::Language = tree_sitter_cpp::LANGUAGE.into();
            RefKindTable::build(
                &lang,
                &["identifier", "type_identifier", "namespace_identifier"],
                Some(("field_identifier", is_cpp_call_field)),
                &[
                    "comment",
                    "string_literal",
                    "raw_string_literal",
                    "char_literal",
                    "number_literal",
                ],
                is_c_cpp_noise,
            )
        })
    } else {
        C_TABLE.get_or_init(|| {
            let lang: tree_sitter::Language = tree_sitter_c::LANGUAGE.into();
            RefKindTable::build(
                &lang,
                &["identifier", "type_identifier"],
                Some(("field_identifier", is_c_call_field)),
                &[
                    "comment",
                    "string_literal",
                    "char_literal",
                    "number_literal",
                ],
                is_c_cpp_noise,
            )
        })
    }
}

impl LanguageAdapter for CAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_c::LANGUAGE.into()
    }

    /// Parses `.h` headers with `tree-sitter-cpp` (a superset of C header syntax) so C++
    /// headers using `.h` extract classes, namespaces, and templates alongside C declarations.
    fn ts_language_for_path(&self, path: &Path) -> tree_sitter::Language {
        if is_header_h(path) {
            tree_sitter_cpp::LANGUAGE.into()
        } else {
            tree_sitter_c::LANGUAGE.into()
        }
    }

    fn grammar_key(&self, path: &Path) -> u8 {
        u8::from(is_header_h(path))
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        extract_c_cpp(source, tree)
    }
}

impl LanguageAdapter for CppAdapter {
    fn ts_language(&self) -> tree_sitter::Language {
        tree_sitter_cpp::LANGUAGE.into()
    }

    fn extract(&self, source: &str, tree: &Tree) -> ExtractedFile {
        extract_c_cpp(source, tree)
    }
}

fn is_header_h(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("h"))
}

fn extract_c_cpp(source: &str, tree: &Tree) -> ExtractedFile {
    let mut ctx = ExtractCtx::new(source);
    extract_container(tree.root_node(), None, false, &mut ctx);
    let cpp_lang: tree_sitter::Language = tree_sitter_cpp::LANGUAGE.into();
    ctx.into_extracted(
        tree.root_node(),
        c_cpp_ref_table(*tree.language() == cpp_lang),
    )
}

fn extract_container(
    container: Node<'_>,
    parent: Option<&str>,
    in_type_body: bool,
    ctx: &mut ExtractCtx<'_>,
) {
    let mut cursor = container.walk();
    for child in container.children(&mut cursor) {
        extract_item(child, child, parent, in_type_body, ctx);
    }
}

fn extract_item(
    span_node: Node<'_>,
    node: Node<'_>,
    parent: Option<&str>,
    in_type_body: bool,
    ctx: &mut ExtractCtx<'_>,
) {
    match node.kind() {
        "preproc_ifdef" | "preproc_if" | "preproc_else" | "preproc_elif" => {
            // Recurse into preprocessor guard blocks (`#ifndef FOO_H ... #endif`).
            let mut cursor = node.walk();
            for child in node.children(&mut cursor) {
                extract_item(child, child, parent, in_type_body, ctx);
            }
        }
        "linkage_specification" => {
            // `extern "C" { ... }` or `extern "C" int foo();`
            if let Some(body) = node.child_by_field_name("body") {
                if body.kind() == "declaration_list" {
                    extract_container(body, parent, in_type_body, ctx);
                } else {
                    extract_item(node, body, parent, in_type_body, ctx);
                }
            }
        }
        "namespace_definition" => {
            let ns_name = node
                .child_by_field_name("name")
                .map(|n| ctx.text(n).to_string());
            if let (Some(name_node), Some(name)) = (node.child_by_field_name("name"), &ns_name) {
                let sig = slice_before_field(ctx.source, span_node, node, "body")
                    .unwrap_or_else(|| trim_decl(ctx.text(span_node)));
                ctx.push_symbol(span_node, name_node, SymbolKind::Module, sig, parent);
                if let Some(body) = node.child_by_field_name("body") {
                    extract_container(body, Some(name), false, ctx);
                }
            } else if let Some(body) = node.child_by_field_name("body") {
                extract_container(body, parent, false, ctx);
            }
        }
        "template_declaration" => {
            // Unwrap the templated declaration while keeping `span_node` for the full signature.
            let mut cursor = node.walk();
            for child in node.named_children(&mut cursor) {
                if !matches!(
                    child.kind(),
                    "template_parameter_list" | "requires_clause" | "comment"
                ) {
                    extract_item(span_node, child, parent, in_type_body, ctx);
                    break;
                }
            }
        }
        "function_definition" => {
            if let Some(declarator) = node.child_by_field_name("declarator")
                && let Some((name_node, qual_parent)) = extract_declarator_name(declarator, ctx)
            {
                let sig = slice_before_field(ctx.source, span_node, node, "body")
                    .unwrap_or_else(|| trim_decl(ctx.text(span_node)));
                let effective_parent = qual_parent.as_deref().or(parent);
                let kind = if in_type_body || qual_parent.is_some() {
                    SymbolKind::Method
                } else {
                    SymbolKind::Function
                };
                ctx.push_symbol(span_node, name_node, kind, sig, effective_parent);
            }
        }
        "class_specifier" | "struct_specifier" | "union_specifier" => {
            extract_record_specifier(span_node, node, parent, ctx);
        }
        "enum_specifier" => {
            if let Some(name_node) = node.child_by_field_name("name")
                && node.child_by_field_name("body").is_some()
            {
                let sig = slice_before_field(ctx.source, span_node, node, "body")
                    .unwrap_or_else(|| trim_decl(ctx.text(span_node)));
                ctx.push_symbol(span_node, name_node, SymbolKind::Enum, sig, parent);
            }
        }
        "declaration" | "field_declaration" => {
            extract_declaration(span_node, node, parent, in_type_body, ctx);
        }
        "type_definition" => {
            // `typedef struct foo { ... } Foo;` or `typedef int (*Cb)(int);`
            if let Some(ty) = node.child_by_field_name("type") {
                match ty.kind() {
                    "struct_specifier" | "union_specifier" | "class_specifier" => {
                        extract_record_specifier(ty, ty, parent, ctx);
                    }
                    "enum_specifier" => {
                        if let Some(name_node) = ty.child_by_field_name("name")
                            && ty.child_by_field_name("body").is_some()
                        {
                            let sig = slice_before_field(ctx.source, ty, ty, "body")
                                .unwrap_or_else(|| trim_decl(ctx.text(ty)));
                            ctx.push_symbol(ty, name_node, SymbolKind::Enum, sig, parent);
                        }
                    }
                    _ => {}
                }
            }
            let mut cursor = node.walk();
            for decl in node.children_by_field_name("declarator", &mut cursor) {
                if let Some((name_node, _)) = extract_declarator_name(decl, ctx) {
                    let sig = compact_typedef_sig(span_node, node, name_node, ctx.source);
                    ctx.push_symbol(span_node, name_node, SymbolKind::TypeAlias, &sig, parent);
                }
            }
        }
        "alias_declaration" => {
            // C++ `using Name = Type;`
            if let Some(name_node) = node.child_by_field_name("name") {
                let sig = trim_decl(ctx.text(span_node));
                ctx.push_symbol(span_node, name_node, SymbolKind::TypeAlias, sig, parent);
            }
        }
        "preproc_def" => {
            // Skip valueless include-guard macros like `#define MY_HEADER_H`.
            if node.child_by_field_name("value").is_some()
                && let Some(name_node) = node.child_by_field_name("name")
            {
                let sig = trim_decl(ctx.text(node));
                ctx.push_symbol(node, name_node, SymbolKind::Macro, sig, parent);
            }
        }
        "preproc_function_def" => {
            if let Some(name_node) = node.child_by_field_name("name") {
                let sig = match node.child_by_field_name("value") {
                    Some(v) => ctx.source[node.start_byte()..v.start_byte()].trim_end(),
                    None => trim_decl(ctx.text(node)),
                };
                ctx.push_symbol(node, name_node, SymbolKind::Macro, sig, parent);
            }
        }
        _ => {}
    }
}

fn extract_record_specifier(
    span_node: Node<'_>,
    node: Node<'_>,
    parent: Option<&str>,
    ctx: &mut ExtractCtx<'_>,
) {
    // Only record definitions (with a body) count as type definitions; skip forward refs like `struct Foo *p`.
    let Some(body) = node.child_by_field_name("body") else {
        return;
    };
    let Some(name_node) = node.child_by_field_name("name") else {
        return;
    };
    let name = ctx.text(name_node).to_string();
    let kind = if node.kind() == "class_specifier" {
        SymbolKind::Class
    } else {
        SymbolKind::Struct
    };
    let sig = slice_before_field(ctx.source, span_node, node, "body")
        .unwrap_or_else(|| trim_decl(ctx.text(span_node)));
    ctx.push_symbol(span_node, name_node, kind, sig, parent);
    extract_container(body, Some(&name), true, ctx);
}

fn extract_declaration(
    span_node: Node<'_>,
    node: Node<'_>,
    parent: Option<&str>,
    in_type_body: bool,
    ctx: &mut ExtractCtx<'_>,
) {
    // Check if the declaration defines a struct/class/union/enum (e.g. `class Foo { ... };`).
    if let Some(ty) = node.child_by_field_name("type") {
        match ty.kind() {
            "class_specifier" | "struct_specifier" | "union_specifier" => {
                extract_record_specifier(span_node, ty, parent, ctx);
            }
            "enum_specifier" => {
                if let Some(name_node) = ty.child_by_field_name("name")
                    && ty.child_by_field_name("body").is_some()
                {
                    let sig = slice_before_field(ctx.source, span_node, ty, "body")
                        .unwrap_or_else(|| trim_decl(ctx.text(span_node)));
                    ctx.push_symbol(span_node, name_node, SymbolKind::Enum, sig, parent);
                }
            }
            _ => {}
        }
    }

    // Extract function prototypes / method declarations (declarations containing a `function_declarator`).
    let mut cursor = node.walk();
    for decl in node.children_by_field_name("declarator", &mut cursor) {
        if has_function_declarator(decl)
            && let Some((name_node, qual_parent)) = extract_declarator_name(decl, ctx)
        {
            let sig = trim_decl(ctx.text(span_node));
            let effective_parent = qual_parent.as_deref().or(parent);
            let kind = if in_type_body || qual_parent.is_some() {
                SymbolKind::Method
            } else {
                SymbolKind::Function
            };
            ctx.push_symbol(span_node, name_node, kind, sig, effective_parent);
        }
    }
}

fn has_function_declarator(node: Node<'_>) -> bool {
    match node.kind() {
        "function_declarator" => true,
        "pointer_declarator"
        | "reference_declarator"
        | "parenthesized_declarator"
        | "attributed_declarator"
        | "init_declarator" => node
            .child_by_field_name("declarator")
            .is_some_and(has_function_declarator),
        _ => false,
    }
}

/// Descends through C/C++ declarator wrappers (`*`, `&`, `(...)`, `foo(...)`, `Cls::foo`)
/// to locate the primary name node and any explicit `Class::` qualifier.
fn extract_declarator_name<'a>(
    node: Node<'a>,
    ctx: &ExtractCtx<'_>,
) -> Option<(Node<'a>, Option<String>)> {
    match node.kind() {
        "identifier" | "type_identifier" | "field_identifier" | "destructor_name"
        | "operator_name" => Some((node, None)),
        "qualified_identifier" => {
            let scope = node
                .child_by_field_name("scope")
                .map(|s| ctx.text(s).to_string());
            let name = node.child_by_field_name("name")?;
            let (leaf, inner_scope) = extract_declarator_name(name, ctx)?;
            let combined = match (scope, inner_scope) {
                (Some(a), Some(b)) => Some(format!("{a}::{b}")),
                (Some(a), None) => Some(a),
                (None, b) => b,
            };
            Some((leaf, combined))
        }
        "template_function" => node
            .child_by_field_name("name")
            .and_then(|n| extract_declarator_name(n, ctx)),
        "function_declarator"
        | "pointer_declarator"
        | "reference_declarator"
        | "array_declarator"
        | "parenthesized_declarator"
        | "attributed_declarator"
        | "init_declarator" => node
            .child_by_field_name("declarator")
            .and_then(|d| extract_declarator_name(d, ctx))
            .or_else(|| {
                let mut cur = node.walk();
                node.named_children(&mut cur)
                    .find_map(|c| extract_declarator_name(c, ctx))
            }),
        _ => None,
    }
}

fn compact_typedef_sig(
    span_node: Node<'_>,
    typedef_node: Node<'_>,
    name_node: Node<'_>,
    source: &str,
) -> String {
    if let Some(ty) = typedef_node.child_by_field_name("type")
        && let Some(body) = ty.child_by_field_name("body")
    {
        let prefix = source[span_node.start_byte()..body.start_byte()].trim_end();
        let name = &source[name_node.start_byte()..name_node.end_byte()];
        return format!("{prefix} {{ ... }} {name}");
    }
    trim_decl(&source[span_node.start_byte()..span_node.end_byte()]).to_string()
}

fn trim_decl(s: &str) -> &str {
    s.trim().trim_end_matches(';').trim_end()
}

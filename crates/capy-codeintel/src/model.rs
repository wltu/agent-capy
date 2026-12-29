use serde::{Deserialize, Serialize};
use std::fmt;
use std::path::Path;

/// Supported source languages for tree-sitter indexing and LSP integration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Rust,
    Python,
    Go,
    TypeScript,
    JavaScript,
    Java,
    C,
    Cpp,
}

impl Language {
    /// All supported languages in deterministic display order.
    pub const ALL: &'static [Self] = &[
        Self::Rust,
        Self::Python,
        Self::Go,
        Self::TypeScript,
        Self::JavaScript,
        Self::Java,
        Self::C,
        Self::Cpp,
    ];

    /// Detects a supported language from a file path's extension.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?;
        match ext.to_ascii_lowercase().as_str() {
            "rs" => Some(Self::Rust),
            "py" | "pyi" => Some(Self::Python),
            "go" => Some(Self::Go),
            "ts" | "tsx" | "mts" | "cts" => Some(Self::TypeScript),
            "js" | "jsx" | "mjs" | "cjs" => Some(Self::JavaScript),
            "java" => Some(Self::Java),
            "c" | "h" => Some(Self::C),
            "cc" | "cpp" | "cxx" | "c++" | "hh" | "hpp" | "hxx" | "h++" | "ipp" | "tpp" => {
                Some(Self::Cpp)
            }
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::Go => "go",
            Self::TypeScript => "typescript",
            Self::JavaScript => "javascript",
            Self::Java => "java",
            Self::C => "c",
            Self::Cpp => "cpp",
        }
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Language-agnostic structural symbol categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    Module,
    Struct,
    Enum,
    Trait,
    Impl,
    Function,
    Method,
    Const,
    Static,
    TypeAlias,
    Macro,
    Class,
    Interface,
}

impl SymbolKind {
    pub fn short_label(self) -> &'static str {
        match self {
            Self::Module => "mod",
            Self::Struct => "struct",
            Self::Enum => "enum",
            Self::Trait => "trait",
            Self::Impl => "impl",
            Self::Function => "fn",
            Self::Method => "method",
            Self::Const => "const",
            Self::Static => "static",
            Self::TypeAlias => "type",
            Self::Macro => "macro",
            Self::Class => "class",
            Self::Interface => "interface",
        }
    }
}

impl fmt::Display for SymbolKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_label())
    }
}

/// 1-indexed inclusive source line span.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LineRange {
    pub start: usize,
    pub end: usize,
}

impl LineRange {
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

impl fmt::Display for LineRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.start == self.end {
            write!(f, "L{}", self.start)
        } else {
            write!(f, "L{}-{}", self.start, self.end)
        }
    }
}

/// A structural declaration extracted from a parsed syntax tree.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Symbol {
    pub name: String,
    pub kind: SymbolKind,
    pub line_range: LineRange,
    /// 1-indexed line number of the symbol's identifying name token.
    pub name_line: usize,
    /// 0-indexed UTF-16 code unit offset of the symbol's name on `name_line` (matches LSP `Position.character`).
    pub name_col_utf16: usize,
    /// Compact single-line declaration signature (without body).
    pub signature: String,
    /// Immediate enclosing container symbol name (e.g. trait, impl target, or inline module).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
}

/// A non-defining identifier occurrence used for reference graphs and `find_references`.
///
/// Stores byte offsets into the owning [`ParsedFile::source`] to avoid per-reference heap
/// allocations across large workspaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdentifierRef {
    /// Start byte offset of the identifier within `ParsedFile::source`.
    pub start_byte: u32,
    /// End byte offset of the identifier within `ParsedFile::source`.
    pub end_byte: u32,
    /// 1-indexed source line.
    pub line: u32,
}

impl IdentifierRef {
    /// Returns the identifier text slice from the owning file's `source`.
    #[inline]
    pub fn name<'a>(&self, source: &'a str) -> &'a str {
        source
            .get(self.start_byte as usize..self.end_byte as usize)
            .unwrap_or("")
    }

    /// Computes the 0-indexed UTF-16 code unit offset of this reference within its line.
    #[inline]
    pub fn col_utf16(&self, source: &str) -> usize {
        utf16_col_at_byte(source, self.start_byte as usize)
    }
}

/// Indexed representation of a single parsed source file.
pub struct ParsedFile {
    pub language: Language,
    pub source: String,
    pub line_count: usize,
    pub symbols: Vec<Symbol>,
    pub references: Vec<IdentifierRef>,
    /// Retained tree-sitter syntax tree for incremental reparsing (`NG4.4`).
    pub tree: tree_sitter::Tree,
}

impl fmt::Debug for ParsedFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParsedFile")
            .field("language", &self.language)
            .field("source_bytes", &self.source.len())
            .field("line_count", &self.line_count)
            .field("symbols", &self.symbols)
            .field("references_len", &self.references.len())
            .finish()
    }
}

/// Computes the 0-indexed UTF-16 code unit offset of `byte_offset` within its line in `source`.
pub fn utf16_col_at_byte(source: &str, byte_offset: usize) -> usize {
    let clamped = source.floor_char_boundary(byte_offset.min(source.len()));
    let line_start = source[..clamped].rfind('\n').map_or(0, |idx| idx + 1);
    let prefix = &source[line_start..clamped];
    if prefix.is_ascii() {
        prefix.len()
    } else {
        prefix.chars().map(char::len_utf16).sum()
    }
}

/// Normalizes a raw source slice into a compact single-line signature capped at `max_bytes`.
pub fn normalize_signature(raw: &str, max_bytes: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_bytes));
    let mut prev_space = true;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            if !prev_space && !out.ends_with(['(', '[']) {
                out.push(' ');
                prev_space = true;
            }
        } else {
            if matches!(ch, ')' | ']' | ',') && out.ends_with(' ') {
                out.pop();
            }
            if ch == ')' && out.ends_with(',') {
                out.pop();
            }
            out.push(ch);
            prev_space = false;
        }
    }
    let trimmed = out.trim_end();
    if trimmed.len() <= max_bytes {
        trimmed.to_string()
    } else if max_bytes < 3 {
        let cut = trimmed.floor_char_boundary(max_bytes);
        trimmed[..cut].to_string()
    } else {
        let cut = trimmed.floor_char_boundary(max_bytes - 3);
        format!("{}...", trimmed[..cut].trim_end())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf16_col_and_normalize_signature_handle_multibyte_and_tiny_caps() {
        let s = "/* 🦀 */ fn f()";
        // Mid-codepoint offset inside `🦀` (bytes 3..7) must not panic.
        assert_eq!(utf16_col_at_byte(s, 5), 3);
        assert_eq!(utf16_col_at_byte(s, 7), 5);

        assert!(normalize_signature("pub fn alpha()", 2).len() <= 2);
        assert!(normalize_signature("pub fn café_🦀_long()", 12).len() <= 12);
        assert_eq!(normalize_signature("pub fn alpha()", 0), "");
    }
}

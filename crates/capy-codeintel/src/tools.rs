use crate::index::CodeIndex;
use crate::model::{Language, Symbol, SymbolKind};
use capy_core::tool::{
    Tool, ToolError, ToolFuture, Typed, TypedTool, limits, truncate, truncate_line,
};
use capy_tools::PathGuard;
use schemars::JsonSchema;
use serde::Deserialize;
use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};

const MAX_DEFINITIONS: usize = 20;
const DEFINITION_SNIPPET_LINES: usize = 3;

/// Concrete source location returned by an LSP navigation query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LspLocation {
    /// Relative path from the project root.
    pub rel_path: PathBuf,
    /// 1-indexed line number.
    pub line: usize,
    /// 0-indexed UTF-16 column.
    pub col_utf16: usize,
}

pub type LspNavFuture<'a> = Pin<Box<dyn Future<Output = Option<Vec<LspLocation>>> + Send + 'a>>;

/// Optional LSP-backed navigation upgrade for `find_definition` and `find_references`.
pub trait LspNavProvider: Send + Sync {
    fn goto_definition<'a>(
        &'a self,
        language: Language,
        abs_path: PathBuf,
        line_1based: usize,
        col_utf16: usize,
    ) -> LspNavFuture<'a>;

    fn find_references<'a>(
        &'a self,
        language: Language,
        abs_path: PathBuf,
        line_1based: usize,
        col_utf16: usize,
    ) -> LspNavFuture<'a>;
}

// ---------------------------------------------------------------------------
// outline
// ---------------------------------------------------------------------------

#[derive(Deserialize, JsonSchema)]
pub struct OutlineArgs {
    /// Source file path relative to the project root
    pub path: String,
}

pub struct OutlineTool {
    index: Arc<RwLock<CodeIndex>>,
    guard: PathGuard,
}

impl OutlineTool {
    pub fn boxed(
        index: Arc<RwLock<CodeIndex>>,
        guard: PathGuard,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new("outline", description, Self { index, guard }))
    }
}

impl TypedTool for OutlineTool {
    type Input = OutlineArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let index = Arc::clone(&self.index);
        let guard = self.guard.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || run_outline(&index, &guard, &input.path)).await?
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        let target = self.guard.resolve_existing(&input.path)?;
        Ok(format!(
            "outline {}",
            self.guard.rel_display(&target, &input.path)
        ))
    }

    fn is_read_only(&self) -> bool {
        true
    }
}

fn run_outline(
    index: &Arc<RwLock<CodeIndex>>,
    guard: &PathGuard,
    raw_path: &str,
) -> Result<String, ToolError> {
    let target = guard.resolve_existing(raw_path)?;
    if target.is_dir() {
        return Err(ToolError::InvalidInput(format!(
            "{raw_path} is a directory; pass a source file path"
        )));
    }
    let rel = guard.rel_display(&target, raw_path);
    let rel_path = PathBuf::from(&rel);

    // Try reading from the index first; if missing (e.g. brand-new file), refresh once.
    let maybe_rendered = {
        let idx = index.read().expect("code index lock poisoned");
        idx.get(&rel_path).map(|parsed| {
            format_file_outline(&rel, parsed.language, parsed.line_count, &parsed.symbols)
        })
    };

    let rendered = match maybe_rendered {
        Some(text) => text,
        None => {
            if Language::from_path(&target).is_none() {
                return Err(ToolError::InvalidInput(format!(
                    "{rel}: unsupported language for structural outline (use read_file instead)"
                )));
            }
            let mut idx = index.write().expect("code index lock poisoned");
            idx.refresh_file(&target)
                .map_err(|e| ToolError::Execution(e.to_string()))?;
            match idx.get(&rel_path) {
                Some(parsed) => {
                    format_file_outline(&rel, parsed.language, parsed.line_count, &parsed.symbols)
                }
                None => {
                    return Err(ToolError::InvalidInput(format!(
                        "{rel}: could not index file (binary or exceeds size limit)"
                    )));
                }
            }
        }
    };

    let total = rendered.len() as u64;
    Ok(truncate(rendered, total))
}

fn format_file_outline(
    rel: &str,
    language: Language,
    line_count: usize,
    symbols: &[Symbol],
) -> String {
    let mut out = format!(
        "{rel} ({language}, {line_count} lines, {} symbols):\n",
        symbols.len()
    );
    if symbols.is_empty() {
        out.push_str("  (no structural symbols extracted)\n");
        return out;
    }
    for sym in symbols {
        let indent = if sym.parent.is_some() { "    " } else { "  " };
        let sig = truncate_line(&sym.signature);
        out.push_str(&format!("{indent}{sig} [{}]\n", sym.line_range));
    }
    out
}

// ---------------------------------------------------------------------------
// find_definition
// ---------------------------------------------------------------------------

#[derive(Deserialize, JsonSchema)]
pub struct FindDefinitionArgs {
    /// Symbol name to look up (e.g. `Provider`, `chat_stream`, `Policy`)
    pub symbol: String,
    /// Optional symbol kind filter (e.g. `fn`, `method`, `struct`, `enum`, `trait`, `class`, `const`, `type`)
    #[serde(default)]
    pub kind: Option<String>,
    /// Optional file or directory relative to the project root to narrow the search
    #[serde(default)]
    pub path: Option<String>,
}

pub struct FindDefinitionTool {
    index: Arc<RwLock<CodeIndex>>,
    guard: PathGuard,
    lsp: Option<Arc<dyn LspNavProvider>>,
}

impl FindDefinitionTool {
    pub fn boxed(
        index: Arc<RwLock<CodeIndex>>,
        guard: PathGuard,
        lsp: Option<Arc<dyn LspNavProvider>>,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "find_definition",
            description,
            Self { index, guard, lsp },
        ))
    }
}

impl TypedTool for FindDefinitionTool {
    type Input = FindDefinitionArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let index = Arc::clone(&self.index);
        let guard = self.guard.clone();
        let lsp = self.lsp.clone();
        Box::pin(async move { run_find_definition(index, guard, lsp, input).await })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        resolve_optional_scope(&self.guard, input.path.as_deref())?;
        Ok(format!("find_definition {}", input.symbol))
    }

    fn is_read_only(&self) -> bool {
        true
    }
}

async fn run_find_definition(
    index: Arc<RwLock<CodeIndex>>,
    guard: PathGuard,
    lsp: Option<Arc<dyn LspNavProvider>>,
    input: FindDefinitionArgs,
) -> Result<String, ToolError> {
    let symbol = input.symbol.trim().to_string();
    if symbol.is_empty() {
        return Err(ToolError::InvalidInput("symbol must not be empty".into()));
    }
    let kind_filter = match input.kind.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(parse_symbol_kind(raw.trim())?),
        _ => None,
    };

    let (path_scope, anchor) = {
        let index = Arc::clone(&index);
        let guard = guard.clone();
        let symbol = symbol.clone();
        let raw_path = input.path;
        let has_lsp = lsp.is_some();
        tokio::task::spawn_blocking(move || -> Result<_, ToolError> {
            let scope = resolve_optional_scope(&guard, raw_path.as_deref())?;
            let anchor = if has_lsp {
                let idx = index.read().expect("code index lock poisoned");
                find_lsp_anchor_for_definition(&idx, &guard, &symbol, kind_filter, scope.as_deref())
            } else {
                None
            };
            Ok((scope, anchor))
        })
        .await??
    };

    // If an LSP provider is active and we can locate an anchor in the requested scope,
    // prefer LSP goto_definition first, filtering results by path_scope and kind_filter.
    if let Some(lsp_provider) = lsp
        && let Some((lang, abs_path, line, col_utf16)) = anchor
        && let Some(locs) = lsp_provider
            .goto_definition(lang, abs_path, line, col_utf16)
            .await
        && !locs.is_empty()
    {
        let formatted = {
            let index = Arc::clone(&index);
            let guard = guard.clone();
            let symbol = symbol.clone();
            let path_scope = path_scope.clone();
            tokio::task::spawn_blocking(move || {
                let idx = index.read().expect("code index lock poisoned");
                format_lsp_definitions(
                    &idx,
                    &guard,
                    &symbol,
                    &locs,
                    kind_filter,
                    path_scope.as_deref(),
                )
            })
            .await?
        };
        if let Some(text) = formatted {
            let total = text.len() as u64;
            return Ok(truncate(text, total));
        }
    }

    let rendered = tokio::task::spawn_blocking(move || {
        let idx = index.read().expect("code index lock poisoned");
        find_definitions_treesitter(&idx, &guard, &symbol, kind_filter, path_scope.as_deref())
    })
    .await?;

    let total = rendered.len() as u64;
    Ok(truncate(rendered, total))
}

fn find_lsp_anchor_for_definition(
    idx: &CodeIndex,
    guard: &PathGuard,
    symbol: &str,
    kind_filter: Option<SymbolKind>,
    path_scope: Option<&Path>,
) -> Option<(Language, PathBuf, usize, usize)> {
    // When a kind filter is specified, prefer anchoring on an exact-kind definition inside scope
    // so overloaded names (e.g. a struct and a function with the same name) resolve to the right one.
    if let Some(kind) = kind_filter {
        for (rel, parsed) in idx.files() {
            if !matches_scope(rel, path_scope) {
                continue;
            }
            let abs = idx.root().join(rel);
            if guard.is_denied(&abs) {
                continue;
            }
            if let Some(s) = parsed
                .symbols
                .iter()
                .find(|s| s.name == symbol && s.kind == kind)
            {
                return Some((parsed.language, abs, s.name_line, s.name_col_utf16));
            }
        }
    }
    // Prefer a reference occurrence inside `path_scope` (most accurate for goto_definition).
    for (rel, parsed) in idx.files() {
        if !matches_scope(rel, path_scope) {
            continue;
        }
        let abs = idx.root().join(rel);
        if guard.is_denied(&abs) {
            continue;
        }
        if let Some(r) = parsed
            .references
            .iter()
            .find(|r| r.name(&parsed.source) == symbol)
        {
            return Some((
                parsed.language,
                abs,
                r.line as usize,
                r.col_utf16(&parsed.source),
            ));
        }
    }
    // Otherwise anchor on an extracted definition site.
    for (rel, parsed) in idx.files() {
        if !matches_scope(rel, path_scope) {
            continue;
        }
        let abs = idx.root().join(rel);
        if guard.is_denied(&abs) {
            continue;
        }
        if let Some(s) = parsed.symbols.iter().find(|s| s.name == symbol) {
            return Some((parsed.language, abs, s.name_line, s.name_col_utf16));
        }
    }
    None
}

fn lsp_location_matches_kind(
    idx: &CodeIndex,
    loc: &LspLocation,
    symbol: &str,
    kind: SymbolKind,
) -> bool {
    let Some(parsed) = idx.get(&loc.rel_path) else {
        return false;
    };
    parsed.symbols.iter().any(|s| {
        s.kind == kind
            && s.name.eq_ignore_ascii_case(symbol)
            && (s.name_line == loc.line
                || (s.line_range.start <= loc.line && loc.line <= s.line_range.end))
    })
}

fn format_lsp_definitions(
    idx: &CodeIndex,
    guard: &PathGuard,
    symbol: &str,
    locs: &[LspLocation],
    kind_filter: Option<SymbolKind>,
    path_scope: Option<&Path>,
) -> Option<String> {
    let mut valid: Vec<(&LspLocation, PathBuf)> = Vec::new();
    for loc in locs {
        if !matches_scope(&loc.rel_path, path_scope) {
            continue;
        }
        let Some(rel_str) = loc.rel_path.to_str() else {
            continue;
        };
        let Ok(abs) = guard.resolve_existing(rel_str) else {
            continue;
        };
        if let Some(kind) = kind_filter
            && !lsp_location_matches_kind(idx, loc, symbol, kind)
        {
            continue;
        }
        valid.push((loc, abs));
    }
    if valid.is_empty() {
        return None;
    }

    let mut out = format!("Definitions for `{symbol}` (via LSP):\n");
    for (loc, abs) in valid.iter().take(MAX_DEFINITIONS) {
        let rel_str = loc.rel_path.display().to_string();
        let snippet =
            read_snippet_lines(idx, &loc.rel_path, abs, loc.line, DEFINITION_SNIPPET_LINES);
        out.push_str(&format!("\n{rel_str}:{}\n", loc.line));
        if !snippet.is_empty() {
            out.push_str(&snippet);
        }
    }
    if valid.len() > MAX_DEFINITIONS {
        out.push_str(&format!(
            "\n[showing first {MAX_DEFINITIONS} of {} definitions]\n",
            valid.len()
        ));
    }
    Some(out)
}

fn find_definitions_treesitter(
    idx: &CodeIndex,
    guard: &PathGuard,
    symbol: &str,
    kind_filter: Option<SymbolKind>,
    path_scope: Option<&Path>,
) -> String {
    struct Match<'a> {
        rel: &'a Path,
        sym: &'a Symbol,
        exact: bool,
        file_rank: usize,
    }

    let needle_lower = symbol.to_ascii_lowercase();
    let mut matches: Vec<Match<'_>> = Vec::new();

    for (rel, parsed) in idx.files() {
        if !matches_scope(rel, path_scope) {
            continue;
        }
        if guard.is_denied(&idx.root().join(rel)) {
            continue;
        }
        for sym in &parsed.symbols {
            if let Some(k) = kind_filter
                && sym.kind != k
            {
                continue;
            }
            let exact = sym.name == symbol;
            let ci_match = !exact && sym.name.eq_ignore_ascii_case(&needle_lower);
            if exact || ci_match {
                matches.push(Match {
                    rel: rel.as_path(),
                    sym,
                    exact,
                    file_rank: usize::MAX,
                });
            }
        }
    }

    if matches.is_empty() {
        return format!("No definitions found for `{symbol}`.");
    }

    if matches.len() > 1 {
        let ranked = idx.cached_base_rank();
        let rank_pos: HashMap<&Path, usize> = ranked
            .iter()
            .enumerate()
            .map(|(pos, entry)| (entry.path.as_path(), pos))
            .collect();
        for m in &mut matches {
            m.file_rank = rank_pos.get(m.rel).copied().unwrap_or(usize::MAX);
        }
        matches.sort_by(|a, b| {
            b.exact
                .cmp(&a.exact)
                .then_with(|| a.file_rank.cmp(&b.file_rank))
                .then_with(|| a.rel.cmp(b.rel))
                .then_with(|| a.sym.line_range.start.cmp(&b.sym.line_range.start))
        });
    }

    let total = matches.len();
    let mut out = format!("Definitions for `{symbol}` ({total} found):\n");
    for m in matches.into_iter().take(MAX_DEFINITIONS) {
        let parent_note = m
            .sym
            .parent
            .as_deref()
            .map(|p| format!(" (in {p})"))
            .unwrap_or_default();
        out.push_str(&format!(
            "\n{}:{} [{}]{parent_note}\n",
            m.rel.display(),
            m.sym.line_range,
            m.sym.kind
        ));
        let abs = idx.root().join(m.rel);
        let snippet = read_snippet_lines(
            idx,
            m.rel,
            &abs,
            m.sym.line_range.start,
            DEFINITION_SNIPPET_LINES
                .min(m.sym.line_range.end.saturating_sub(m.sym.line_range.start) + 1),
        );
        if !snippet.is_empty() {
            out.push_str(&snippet);
        } else {
            out.push_str(&format!("  {}\n", truncate_line(&m.sym.signature)));
        }
    }
    if total > MAX_DEFINITIONS {
        out.push_str(&format!(
            "\n[showing first {MAX_DEFINITIONS} of {total} definitions; pass `path` or `kind` to narrow]\n"
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// find_references
// ---------------------------------------------------------------------------

#[derive(Deserialize, JsonSchema)]
pub struct FindReferencesArgs {
    /// Symbol name to find references/usages for
    pub symbol: String,
    /// Optional file or directory relative to the project root to disambiguate or filter results
    #[serde(default)]
    pub path: Option<String>,
}

pub struct FindReferencesTool {
    index: Arc<RwLock<CodeIndex>>,
    guard: PathGuard,
    lsp: Option<Arc<dyn LspNavProvider>>,
}

impl FindReferencesTool {
    pub fn boxed(
        index: Arc<RwLock<CodeIndex>>,
        guard: PathGuard,
        lsp: Option<Arc<dyn LspNavProvider>>,
        description: impl Into<String>,
    ) -> Box<dyn Tool> {
        Box::new(Typed::new(
            "find_references",
            description,
            Self { index, guard, lsp },
        ))
    }
}

impl TypedTool for FindReferencesTool {
    type Input = FindReferencesArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        let index = Arc::clone(&self.index);
        let guard = self.guard.clone();
        let lsp = self.lsp.clone();
        Box::pin(async move { run_find_references(index, guard, lsp, input).await })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        resolve_optional_scope(&self.guard, input.path.as_deref())?;
        Ok(format!("find_references {}", input.symbol))
    }

    fn is_read_only(&self) -> bool {
        true
    }
}

async fn run_find_references(
    index: Arc<RwLock<CodeIndex>>,
    guard: PathGuard,
    lsp: Option<Arc<dyn LspNavProvider>>,
    input: FindReferencesArgs,
) -> Result<String, ToolError> {
    let symbol = input.symbol.trim().to_string();
    if symbol.is_empty() {
        return Err(ToolError::InvalidInput("symbol must not be empty".into()));
    }

    let (path_scope, anchor, disambiguating_def_file) = {
        let index = Arc::clone(&index);
        let guard = guard.clone();
        let symbol = symbol.clone();
        let raw_path = input.path;
        let has_lsp = lsp.is_some();
        tokio::task::spawn_blocking(move || -> Result<_, ToolError> {
            let scope = resolve_optional_scope(&guard, raw_path.as_deref())?;
            let (anchor, disambiguating) = if has_lsp {
                let idx = index.read().expect("code index lock poisoned");
                find_lsp_anchor_for_references(&idx, &guard, &symbol, scope.as_deref())
            } else {
                (None, false)
            };
            Ok((scope, anchor, disambiguating))
        })
        .await??
    };

    if let Some(lsp_provider) = lsp
        && let Some((lang, abs_path, line, col_utf16)) = anchor
        && let Some(locs) = lsp_provider
            .find_references(lang, abs_path, line, col_utf16)
            .await
        && !locs.is_empty()
    {
        let formatted = {
            let index = Arc::clone(&index);
            let guard = guard.clone();
            let symbol = symbol.clone();
            let filter_scope = if disambiguating_def_file {
                None
            } else {
                path_scope.clone()
            };
            tokio::task::spawn_blocking(move || {
                let idx = index.read().expect("code index lock poisoned");
                format_lsp_references(&idx, &guard, &symbol, &locs, filter_scope.as_deref())
            })
            .await?
        };
        if let Some(text) = formatted {
            let total = text.len() as u64;
            return Ok(truncate(text, total));
        }
    }

    let rendered = tokio::task::spawn_blocking(move || {
        let idx = index.read().expect("code index lock poisoned");
        find_references_treesitter(&idx, &guard, &symbol, path_scope.as_deref())
    })
    .await?;

    let total = rendered.len() as u64;
    Ok(truncate(rendered, total))
}

fn find_lsp_anchor_for_references(
    idx: &CodeIndex,
    guard: &PathGuard,
    symbol: &str,
    path_scope: Option<&Path>,
) -> (Option<(Language, PathBuf, usize, usize)>, bool) {
    // If `path_scope` names a single defining file for `symbol`, anchor on it to disambiguate
    // overloaded symbols without filtering cross-file LSP references down to that one file.
    if let Some(scope) = path_scope
        && let Some(parsed) = idx.get(scope)
    {
        let abs = idx.root().join(scope);
        if !guard.is_denied(&abs)
            && let Some(s) = parsed
                .symbols
                .iter()
                .find(|s| s.name == symbol && !matches!(s.kind, SymbolKind::Impl))
        {
            return (
                Some((parsed.language, abs, s.name_line, s.name_col_utf16)),
                true,
            );
        }
    }
    // Otherwise prefer a definition inside `path_scope` (directory scope), then any across repo.
    for (rel, parsed) in idx.files() {
        if !matches_scope(rel, path_scope) {
            continue;
        }
        let abs = idx.root().join(rel);
        if guard.is_denied(&abs) {
            continue;
        }
        if let Some(s) = parsed
            .symbols
            .iter()
            .find(|s| s.name == symbol && !matches!(s.kind, SymbolKind::Impl))
        {
            return (
                Some((parsed.language, abs, s.name_line, s.name_col_utf16)),
                false,
            );
        }
    }
    for (rel, parsed) in idx.files() {
        let abs = idx.root().join(rel);
        if guard.is_denied(&abs) {
            continue;
        }
        if let Some(s) = parsed
            .symbols
            .iter()
            .find(|s| s.name == symbol && !matches!(s.kind, SymbolKind::Impl))
        {
            return (
                Some((parsed.language, abs, s.name_line, s.name_col_utf16)),
                false,
            );
        }
    }
    (None, false)
}

fn format_lsp_references(
    idx: &CodeIndex,
    guard: &PathGuard,
    symbol: &str,
    locs: &[LspLocation],
    path_scope: Option<&Path>,
) -> Option<String> {
    let mut filtered: Vec<(&LspLocation, PathBuf)> = locs
        .iter()
        .filter_map(|loc| {
            if !matches_scope(&loc.rel_path, path_scope) {
                return None;
            }
            let rel_str = loc.rel_path.to_str()?;
            let abs = guard.resolve_existing(rel_str).ok()?;
            Some((loc, abs))
        })
        .collect();
    if filtered.is_empty() {
        return None;
    }
    filtered.sort_by(|a, b| {
        a.0.rel_path
            .cmp(&b.0.rel_path)
            .then_with(|| a.0.line.cmp(&b.0.line))
    });
    filtered.dedup_by(|a, b| a.0.rel_path == b.0.rel_path && a.0.line == b.0.line);

    let total = filtered.len();
    let mut out = format!("References to `{symbol}` (via LSP, {total} lines):\n");
    for (loc, abs) in filtered.into_iter().take(limits::GREP_MAX_MATCHES) {
        let line_text = read_single_line(idx, &loc.rel_path, &abs, loc.line);
        out.push_str(&format!(
            "{}:{}: {}\n",
            loc.rel_path.display(),
            loc.line,
            truncate_line(line_text.trim())
        ));
    }
    if total > limits::GREP_MAX_MATCHES {
        out.push_str(&format!(
            "[showing first {} of {total} references; pass `path` to narrow]\n",
            limits::GREP_MAX_MATCHES
        ));
    }
    Some(out)
}

fn find_references_treesitter(
    idx: &CodeIndex,
    guard: &PathGuard,
    symbol: &str,
    path_scope: Option<&Path>,
) -> String {
    let mut hits: Vec<(&Path, usize, String)> = Vec::new();
    let mut total_hits = 0usize;

    for (rel, parsed) in idx.files() {
        if !matches_scope(rel, path_scope) {
            continue;
        }
        if guard.is_denied(&idx.root().join(rel)) {
            continue;
        }
        let mut last_line = 0u32;
        for r in &parsed.references {
            if r.name(&parsed.source) != symbol || r.line == last_line {
                continue;
            }
            last_line = r.line;
            total_hits += 1;
            if hits.len() < limits::GREP_MAX_MATCHES {
                let line_text = line_slice_at_byte(&parsed.source, r.start_byte as usize).trim();
                hits.push((
                    rel.as_path(),
                    r.line as usize,
                    truncate_line(line_text).into_owned(),
                ));
            }
        }
    }

    if total_hits == 0 {
        return format!("No references found for `{symbol}`.");
    }

    let mut out = format!("References to `{symbol}` ({total_hits} lines):\n");
    for (rel, line, text) in hits {
        out.push_str(&format!("{}:{}: {text}\n", rel.display(), line));
    }
    if total_hits > limits::GREP_MAX_MATCHES {
        out.push_str(&format!(
            "[showing first {} of {total_hits} references; pass `path` to narrow]\n",
            limits::GREP_MAX_MATCHES
        ));
    }
    out
}

fn line_slice_at_byte(source: &str, byte_offset: usize) -> &str {
    let clamped = source.floor_char_boundary(byte_offset.min(source.len()));
    let start = source[..clamped].rfind('\n').map_or(0, |i| i + 1);
    let end = source[clamped..]
        .find('\n')
        .map_or(source.len(), |i| clamped + i);
    source[start..end].trim_end_matches('\r')
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn resolve_optional_scope(
    guard: &PathGuard,
    raw_path: Option<&str>,
) -> Result<Option<PathBuf>, ToolError> {
    let Some(raw) = raw_path.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let target = guard.resolve_existing(raw)?;
    let rel = guard.rel_display(&target, raw);
    if rel == "." || rel.is_empty() {
        Ok(None)
    } else {
        Ok(Some(PathBuf::from(rel)))
    }
}

fn matches_scope(rel: &Path, scope: Option<&Path>) -> bool {
    match scope {
        None => true,
        Some(prefix) => rel == prefix || rel.starts_with(prefix),
    }
}

fn parse_symbol_kind(raw: &str) -> Result<SymbolKind, ToolError> {
    match raw.to_ascii_lowercase().as_str() {
        "fn" | "func" | "function" => Ok(SymbolKind::Function),
        "method" => Ok(SymbolKind::Method),
        "struct" => Ok(SymbolKind::Struct),
        "enum" => Ok(SymbolKind::Enum),
        "trait" => Ok(SymbolKind::Trait),
        "impl" => Ok(SymbolKind::Impl),
        "mod" | "module" => Ok(SymbolKind::Module),
        "const" | "constant" => Ok(SymbolKind::Const),
        "static" => Ok(SymbolKind::Static),
        "type" | "type_alias" | "typealias" => Ok(SymbolKind::TypeAlias),
        "macro" => Ok(SymbolKind::Macro),
        "class" => Ok(SymbolKind::Class),
        "interface" => Ok(SymbolKind::Interface),
        other => Err(ToolError::InvalidInput(format!(
            "unknown symbol kind `{other}` (expected one of: fn, method, struct, enum, trait, impl, mod, const, static, type, macro, class, interface)"
        ))),
    }
}

fn read_bounded_file(abs: &Path) -> Option<String> {
    let meta = std::fs::metadata(abs).ok()?;
    if !meta.is_file() || meta.len() > crate::MAX_INDEX_FILE_BYTES {
        return None;
    }
    std::fs::read_to_string(abs).ok()
}

fn read_snippet_lines(
    idx: &CodeIndex,
    rel: &Path,
    abs: &Path,
    start_line: usize,
    count: usize,
) -> String {
    let source_owned;
    let source: &str = match idx.get(rel) {
        Some(parsed) => &parsed.source,
        None => match read_bounded_file(abs) {
            Some(s) => {
                source_owned = s;
                &source_owned
            }
            None => return String::new(),
        },
    };
    let mut out = String::new();
    for (offset, line) in source
        .lines()
        .skip(start_line.saturating_sub(1))
        .take(count)
        .enumerate()
    {
        out.push_str(&format!(
            "  {}\t{}\n",
            start_line + offset,
            truncate_line(line)
        ));
    }
    out
}

fn read_single_line(idx: &CodeIndex, rel: &Path, abs: &Path, line: usize) -> String {
    if let Some(parsed) = idx.get(rel) {
        return parsed
            .source
            .lines()
            .nth(line.saturating_sub(1))
            .unwrap_or("")
            .to_string();
    }
    read_bounded_file(abs)
        .and_then(|s| {
            s.lines()
                .nth(line.saturating_sub(1))
                .map(ToString::to_string)
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use capy_core::policy::{Decision, Policy};
    use capy_core::prompts::Prompts;
    use serde_json::json;
    use std::fs;
    use tempfile::TempDir;

    fn write_file(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    fn setup_fixture() -> (TempDir, Arc<RwLock<CodeIndex>>, PathGuard) {
        let dir = TempDir::new().unwrap();
        write_file(
            dir.path(),
            "src/core.rs",
            r#"pub trait Worker {
    fn execute(&self, task: &str) -> bool;
}

pub struct Runner {
    pub name: String,
}

impl Worker for Runner {
    fn execute(&self, task: &str) -> bool {
        !task.is_empty()
    }
}
"#,
        );
        write_file(
            dir.path(),
            "src/app.rs",
            r#"use crate::core::{Runner, Worker};

pub fn boot() -> bool {
    let r = Runner { name: "ok".into() };
    r.execute("build")
}
"#,
        );
        let guard = PathGuard::default_for(dir.path()).unwrap();
        let index = Arc::new(RwLock::new(CodeIndex::build(dir.path()).unwrap()));
        (dir, index, guard)
    }

    #[tokio::test]
    async fn outline_find_definition_and_find_references_work_and_enforce_path_guard() {
        let (_dir, index, guard) = setup_fixture();
        let prompts = Prompts::builtin();

        let outline = OutlineTool::boxed(
            Arc::clone(&index),
            guard.clone(),
            prompts.tool("outline", 30),
        );
        let find_def = FindDefinitionTool::boxed(
            Arc::clone(&index),
            guard.clone(),
            None,
            prompts.tool("find_definition", 30),
        );
        let find_refs = FindReferencesTool::boxed(
            Arc::clone(&index),
            guard.clone(),
            None,
            prompts.tool("find_references", 30),
        );

        assert!(outline.is_read_only());
        assert!(find_def.is_read_only());
        assert!(find_refs.is_read_only());

        // Policy auto-allows all three in interactive and headless modes.
        let headless_policy = Policy::default().with_headless(true);
        for name in ["outline", "find_definition", "find_references"] {
            assert_eq!(headless_policy.decide(name, &json!({})), Decision::Allow);
        }

        // Valid outline call
        let out = outline.run(json!({ "path": "src/core.rs" })).await.unwrap();
        assert!(out.contains("pub trait Worker [L1-3]"), "{out}");
        assert!(out.contains("pub struct Runner [L5-7]"), "{out}");
        assert!(
            out.contains("fn execute(&self, task: &str) -> bool"),
            "{out}"
        );

        // Valid find_definition call
        let defs = find_def
            .run(json!({ "symbol": "Runner", "kind": "struct" }))
            .await
            .unwrap();
        assert!(defs.contains("src/core.rs:L5-7 [struct]"), "{defs}");
        assert!(defs.contains("pub struct Runner"), "{defs}");

        // Valid find_references call
        let refs = find_refs.run(json!({ "symbol": "Runner" })).await.unwrap();
        assert!(refs.contains("src/app.rs:1:"), "{refs}");
        assert!(refs.contains("src/app.rs:4:"), "{refs}");

        // PathGuard blocks outside-project paths on every tool.
        for bad in ["../etc/passwd", "/etc/hosts"] {
            assert!(outline.run(json!({ "path": bad })).await.is_err());
            assert!(
                find_def
                    .run(json!({ "symbol": "Runner", "path": bad }))
                    .await
                    .is_err()
            );
            assert!(
                find_refs
                    .run(json!({ "symbol": "Runner", "path": bad }))
                    .await
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn find_references_caps_matches_at_grep_limit() {
        let dir = TempDir::new().unwrap();
        let mut src = String::from("pub fn hot() {}\npub fn caller() {\n");
        for _ in 0..80 {
            src.push_str("    hot();\n");
        }
        src.push_str("}\n");
        write_file(dir.path(), "src/many.rs", &src);

        let guard = PathGuard::default_for(dir.path()).unwrap();
        let index = Arc::new(RwLock::new(CodeIndex::build(dir.path()).unwrap()));
        let find_refs = FindReferencesTool::boxed(index, guard, None, "find_references");

        let out = find_refs.run(json!({ "symbol": "hot" })).await.unwrap();
        assert!(out.contains("80 lines"), "{out}");
        assert!(
            out.contains(&format!("showing first {} of 80", limits::GREP_MAX_MATCHES)),
            "{out}"
        );
    }

    #[tokio::test]
    async fn structural_tools_run_concurrently_via_agent_parallel_read_only_dispatch() {
        use capy_core::agent::{
            AgentEvent, ApprovalDecision, Config as AgentConfig, Runtime, TurnOutcome, TurnState,
            run_cancellable,
        };
        use capy_core::context::ContextManager;
        use capy_core::message::{Message, ToolCall};
        use capy_core::provider::{ChatOptions, Provider, ProviderError, Reply, StreamEvent};
        use capy_core::tool::{Registry, ToolSpec};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::mpsc;

        struct TwoTurnProvider {
            turn: AtomicUsize,
        }

        impl Provider for TwoTurnProvider {
            fn name(&self) -> &str {
                "fake"
            }

            fn model(&self) -> &str {
                "fake-model"
            }

            fn endpoint_display(&self) -> &str {
                "http://localhost"
            }

            fn dry_run_request(
                &self,
                _messages: &[Message],
                _tools: &[ToolSpec],
            ) -> serde_json::Value {
                json!({})
            }

            fn chat_stream<'a>(
                &'a self,
                _messages: &'a [Message],
                _tools: &'a [ToolSpec],
                _options: ChatOptions<'a>,
                _tx: Option<mpsc::Sender<StreamEvent>>,
            ) -> Pin<Box<dyn Future<Output = Result<Reply, ProviderError>> + Send + 'a>>
            {
                Box::pin(async move {
                    if self.turn.fetch_add(1, Ordering::SeqCst) == 0 {
                        Ok(Reply {
                            reasoning: None,
                            text: None,
                            tool_calls: vec![
                                ToolCall {
                                    id: "c1".into(),
                                    name: "outline".into(),
                                    arguments: r#"{"path":"src/core.rs"}"#.into(),
                                    opaque_metadata: None,
                                },
                                ToolCall {
                                    id: "c2".into(),
                                    name: "find_definition".into(),
                                    arguments: r#"{"symbol":"Worker"}"#.into(),
                                    opaque_metadata: None,
                                },
                                ToolCall {
                                    id: "c3".into(),
                                    name: "find_references".into(),
                                    arguments: r#"{"symbol":"Runner"}"#.into(),
                                    opaque_metadata: None,
                                },
                            ],
                            usage: None,
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    } else {
                        Ok(Reply {
                            reasoning: None,
                            text: Some("all structural lookups done".into()),
                            tool_calls: Vec::new(),
                            usage: None,
                            cached_tokens: None,
                            cost_usd: None,
                            timing: None,
                            truncated: false,
                        })
                    }
                })
            }
        }

        let (_dir, index, guard) = setup_fixture();
        let prompts = Prompts::builtin();
        let mut registry = Registry::new();
        registry.register(OutlineTool::boxed(
            Arc::clone(&index),
            guard.clone(),
            prompts.tool("outline", 30),
        ));
        registry.register(FindDefinitionTool::boxed(
            Arc::clone(&index),
            guard.clone(),
            None,
            prompts.tool("find_definition", 30),
        ));
        registry.register(FindReferencesTool::boxed(
            Arc::clone(&index),
            guard,
            None,
            prompts.tool("find_references", 30),
        ));

        let mut messages = vec![
            Message::System("sys".into()),
            Message::User("inspect".into()),
        ];
        let mut policy = Policy::default();
        let mut context = ContextManager::default();
        let (tx, mut rx) = mpsc::channel(32);
        let collector = tokio::spawn(async move {
            let mut results = Vec::new();
            while let Some(ev) = rx.recv().await {
                match ev {
                    AgentEvent::ApprovalNeeded { respond, .. } => {
                        let _ = respond.send(ApprovalDecision::Decline);
                    }
                    AgentEvent::ToolResult {
                        id,
                        name,
                        content,
                        is_error,
                        ..
                    } => {
                        results.push((id, name, content, is_error));
                    }
                    _ => {}
                }
            }
            results
        });

        let provider = TwoTurnProvider {
            turn: AtomicUsize::new(0),
        };
        let cfg = AgentConfig {
            max_turns: 5,
            temperature: None,
        };
        let outcome = run_cancellable(
            Runtime {
                provider: &provider,
                config: &cfg,
                registry: &registry,
            },
            TurnState {
                policy: &mut policy,
                history: &mut messages,
                session: None,
                context: &mut context,
            },
            tx,
            std::future::pending::<()>(),
        )
        .await;
        assert!(
            matches!(outcome, TurnOutcome::Completed(Ok(()))),
            "unexpected outcome: {outcome:?}"
        );

        let results = collector.await.unwrap();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].0, "c1");
        assert!(!results[0].3, "outline error: {}", results[0].2);
        assert_eq!(results[1].0, "c2");
        assert!(!results[1].3, "find_definition error: {}", results[1].2);
        assert_eq!(results[2].0, "c3");
        assert!(!results[2].3, "find_references error: {}", results[2].2);
    }

    struct StaticLspNav {
        defs: Vec<LspLocation>,
        refs: Vec<LspLocation>,
    }

    impl LspNavProvider for StaticLspNav {
        fn goto_definition<'a>(
            &'a self,
            _language: Language,
            _abs_path: PathBuf,
            _line_1based: usize,
            _col_utf16: usize,
        ) -> LspNavFuture<'a> {
            let defs = self.defs.clone();
            Box::pin(async move { Some(defs) })
        }

        fn find_references<'a>(
            &'a self,
            _language: Language,
            _abs_path: PathBuf,
            _line_1based: usize,
            _col_utf16: usize,
        ) -> LspNavFuture<'a> {
            let refs = self.refs.clone();
            Box::pin(async move { Some(refs) })
        }
    }

    #[tokio::test]
    async fn deny_paths_enforced_across_treesitter_and_lsp_tools() {
        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        write_file(dir.path(), "src/public.rs", "pub struct Token;\n");
        write_file(
            dir.path(),
            "src/secret.rs",
            "pub struct Token;\npub fn secret_fn() { let _ = Token; }\n",
        );
        write_file(outside.path(), "leak.rs", "pub struct Token;\n");
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            outside.path().join("leak.rs"),
            dir.path().join("src/link.rs"),
        )
        .unwrap();

        // Build index without guard so tests prove the tools themselves also enforce deny_paths.
        let index = Arc::new(RwLock::new(CodeIndex::build(dir.path()).unwrap()));
        let guard = PathGuard::new(dir.path(), &["src/secret.rs".to_string()]).unwrap();
        let lsp: Arc<dyn LspNavProvider> = Arc::new(StaticLspNav {
            defs: vec![
                LspLocation {
                    rel_path: PathBuf::from("src/secret.rs"),
                    line: 1,
                    col_utf16: 11,
                },
                LspLocation {
                    rel_path: PathBuf::from("src/link.rs"),
                    line: 1,
                    col_utf16: 11,
                },
            ],
            refs: vec![
                LspLocation {
                    rel_path: PathBuf::from("src/secret.rs"),
                    line: 2,
                    col_utf16: 29,
                },
                LspLocation {
                    rel_path: PathBuf::from("src/link.rs"),
                    line: 1,
                    col_utf16: 11,
                },
            ],
        });

        let outline = OutlineTool::boxed(Arc::clone(&index), guard.clone(), "outline");
        assert!(
            outline
                .run(json!({ "path": "src/secret.rs" }))
                .await
                .is_err()
        );

        // Mock LSP only returned denied/symlink paths, so find_definition must filter them out
        // and fall back to tree-sitter, which also skips src/secret.rs.
        let find_def = FindDefinitionTool::boxed(
            Arc::clone(&index),
            guard.clone(),
            Some(Arc::clone(&lsp)),
            "find_definition",
        );
        let defs = find_def.run(json!({ "symbol": "Token" })).await.unwrap();
        assert!(defs.contains("src/public.rs"), "{defs}");
        assert!(!defs.contains("src/secret.rs"), "{defs}");
        assert!(!defs.contains("src/link.rs"), "{defs}");

        let find_refs = FindReferencesTool::boxed(index, guard, Some(lsp), "find_references");
        let refs = find_refs.run(json!({ "symbol": "Token" })).await.unwrap();
        assert!(!refs.contains("src/secret.rs"), "{refs}");
        assert!(!refs.contains("src/link.rs"), "{refs}");
    }

    #[tokio::test]
    async fn find_definition_lsp_respects_kind_and_path_filters_with_fallback() {
        let dir = TempDir::new().unwrap();
        write_file(dir.path(), "src/a.rs", "pub struct Item;\n");
        write_file(dir.path(), "src/b.rs", "pub fn Item() {}\n");

        let guard = PathGuard::default_for(dir.path()).unwrap();
        let index = Arc::new(RwLock::new(CodeIndex::build(dir.path()).unwrap()));
        // Mock LSP always returns the struct in src/a.rs.
        let lsp: Arc<dyn LspNavProvider> = Arc::new(StaticLspNav {
            defs: vec![LspLocation {
                rel_path: PathBuf::from("src/a.rs"),
                line: 1,
                col_utf16: 11,
            }],
            refs: Vec::new(),
        });
        let find_def = FindDefinitionTool::boxed(index, guard, Some(lsp), "find_definition");

        // Asking for kind=fn must reject the LSP struct location and fall back to src/b.rs.
        let fn_out = find_def
            .run(json!({ "symbol": "Item", "kind": "fn" }))
            .await
            .unwrap();
        assert!(fn_out.contains("src/b.rs"), "{fn_out}");
        assert!(!fn_out.contains("src/a.rs"), "{fn_out}");

        // Asking for path=src/b.rs must reject src/a.rs and fall back to src/b.rs.
        let path_out = find_def
            .run(json!({ "symbol": "Item", "path": "src/b.rs" }))
            .await
            .unwrap();
        assert!(path_out.contains("src/b.rs"), "{path_out}");
        assert!(!path_out.contains("src/a.rs"), "{path_out}");
    }

    #[tokio::test]
    async fn find_references_single_file_path_disambiguates_without_dropping_cross_file_lsp_refs() {
        let (_dir, index, guard) = setup_fixture();
        let lsp: Arc<dyn LspNavProvider> = Arc::new(StaticLspNav {
            defs: Vec::new(),
            refs: vec![
                LspLocation {
                    rel_path: PathBuf::from("src/core.rs"),
                    line: 2,
                    col_utf16: 7,
                },
                LspLocation {
                    rel_path: PathBuf::from("src/app.rs"),
                    line: 5,
                    col_utf16: 6,
                },
            ],
        });
        let find_refs = FindReferencesTool::boxed(index, guard, Some(lsp), "find_references");

        // `src/core.rs` defines `execute`, so passing it disambiguates without hiding `src/app.rs`.
        let disambiguated = find_refs
            .run(json!({ "symbol": "execute", "path": "src/core.rs" }))
            .await
            .unwrap();
        assert!(disambiguated.contains("src/app.rs:5:"), "{disambiguated}");
        assert!(disambiguated.contains("src/core.rs:2:"), "{disambiguated}");

        // `src/app.rs` does not define `execute`, so passing it filters results to `src/app.rs`.
        let narrowed = find_refs
            .run(json!({ "symbol": "execute", "path": "src/app.rs" }))
            .await
            .unwrap();
        assert!(narrowed.contains("src/app.rs:5:"), "{narrowed}");
        assert!(!narrowed.contains("src/core.rs:2:"), "{narrowed}");
    }

    #[test]
    fn preview_accepts_empty_path_matching_run() {
        let (_dir, index, guard) = setup_fixture();
        let find_def =
            FindDefinitionTool::boxed(Arc::clone(&index), guard.clone(), None, "find_definition");
        let find_refs = FindReferencesTool::boxed(index, guard, None, "find_references");

        assert!(
            find_def
                .preview(&json!({ "symbol": "Runner", "path": "" }))
                .is_ok()
        );
        assert!(
            find_def
                .preview(&json!({ "symbol": "Runner", "path": "   " }))
                .is_ok()
        );
        assert!(
            find_refs
                .preview(&json!({ "symbol": "Runner", "path": "" }))
                .is_ok()
        );
    }
}

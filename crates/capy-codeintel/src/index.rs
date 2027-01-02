use crate::lang::adapter_for;
use crate::model::{Language, ParsedFile};
use crate::{CodeIntelError, MAX_INDEX_FILE_BYTES, MAX_INDEXED_FILES};
use capy_tools::PathGuard;
use ignore::WalkBuilder;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use tree_sitter::{InputEdit, Parser, Point, Tree};

/// Configuration limits for indexing a workspace.
#[derive(Debug, Clone)]
pub struct IndexOptions {
    pub max_file_bytes: u64,
    pub max_files: usize,
    pub path_guard: Option<PathGuard>,
}

impl Default for IndexOptions {
    fn default() -> Self {
        Self {
            max_file_bytes: MAX_INDEX_FILE_BYTES,
            max_files: MAX_INDEXED_FILES,
            path_guard: None,
        }
    }
}

/// Summary counters from building or updating a [`CodeIndex`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IndexStats {
    pub files_indexed: usize,
    pub files_skipped_large: usize,
    pub files_skipped_binary: usize,
    pub files_skipped_cap: usize,
    pub parse_count: u64,
    pub build_duration_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct GitignoreStamp {
    mtime: Option<std::time::SystemTime>,
    len: u64,
    #[cfg(unix)]
    dev_ino: (u64, u64),
}

/// In-memory syntax and symbol index for a project root.
///
/// Backed by a [`BTreeMap`] keyed by normalized relative paths so iteration and
/// downstream repo-map generation are 100% deterministic across platforms and runs.
pub struct CodeIndex {
    root: PathBuf,
    files: BTreeMap<PathBuf, ParsedFile>,
    file_stamps: HashMap<PathBuf, GitignoreStamp>,
    options: IndexOptions,
    stats: IndexStats,
    cached_gitignore: Option<(GitignoreStamp, ignore::gitignore::Gitignore)>,
    cached_base_rank: std::sync::Mutex<Option<std::sync::Arc<Vec<crate::repomap::RankedFile>>>>,
}

struct CandidateFile {
    abs: PathBuf,
    rel: PathBuf,
    language: Language,
    size: u64,
}

impl CodeIndex {
    /// Builds a fresh index for `root` using default limits.
    pub fn build(root: impl AsRef<Path>) -> Result<Self, CodeIntelError> {
        Self::build_with_options(root, IndexOptions::default())
    }

    /// Builds a fresh index for `root` with custom [`IndexOptions`].
    pub fn build_with_options(
        root: impl AsRef<Path>,
        options: IndexOptions,
    ) -> Result<Self, CodeIntelError> {
        let started = Instant::now();
        let root_path = root.as_ref();
        let root = root_path
            .canonicalize()
            .unwrap_or_else(|_| root_path.to_path_buf());

        let mut stats = IndexStats::default();
        let mut candidates = Vec::new();
        let mut overflow: VecDeque<(PathBuf, Language)> = VecDeque::new();

        let walker = build_workspace_walker(&root, options.path_guard.as_ref(), true);

        for entry in walker.filter_map(Result::ok) {
            if !entry.file_type().is_some_and(|ft| ft.is_file()) {
                continue;
            }
            let abs_path = entry.into_path();
            let Some(language) = Language::from_path(&abs_path) else {
                continue;
            };

            if candidates.len() >= options.max_files {
                overflow.push_back((abs_path, language));
                continue;
            }

            let Ok(meta) = std::fs::metadata(&abs_path) else {
                continue;
            };
            if meta.len() > options.max_file_bytes {
                stats.files_skipped_large += 1;
                continue;
            }

            let rel = normalize_rel_path(&root, &abs_path);
            candidates.push(CandidateFile {
                abs: abs_path,
                rel,
                language,
                size: meta.len(),
            });
        }

        let (mut files, skipped_binary) = parse_candidates_parallel(candidates)?;
        stats.files_skipped_binary += skipped_binary;

        // Refill slots freed by binary/unreadable files in deterministic path order.
        while files.len() < options.max_files && !overflow.is_empty() {
            let needed = options.max_files - files.len();
            let mut refill = Vec::with_capacity(needed);
            while refill.len() < needed {
                let Some((abs_path, language)) = overflow.pop_front() else {
                    break;
                };
                let Ok(meta) = std::fs::metadata(&abs_path) else {
                    continue;
                };
                if meta.len() > options.max_file_bytes {
                    stats.files_skipped_large += 1;
                    continue;
                }
                let rel = normalize_rel_path(&root, &abs_path);
                refill.push(CandidateFile {
                    abs: abs_path,
                    rel,
                    language,
                    size: meta.len(),
                });
            }
            if refill.is_empty() {
                break;
            }
            let (more_files, more_binary) = parse_candidates_parallel(refill)?;
            stats.files_skipped_binary += more_binary;
            files.extend(more_files);
        }

        stats.files_skipped_cap += overflow.len();
        stats.parse_count = files.len() as u64;
        stats.files_indexed = files.len();
        stats.build_duration_ms = started.elapsed().as_millis() as u64;

        let cached_gitignore = load_root_gitignore(&root);
        let mut file_stamps = HashMap::with_capacity(files.len());
        for rel in files.keys() {
            if let Ok(meta) = std::fs::symlink_metadata(root.join(rel)) {
                file_stamps.insert(rel.clone(), stamp_from_meta(&meta));
            }
        }

        Ok(Self {
            root,
            files,
            file_stamps,
            options,
            stats,
            cached_gitignore,
            cached_base_rank: std::sync::Mutex::new(None),
        })
    }

    fn invalidate_rank_cache(&self) {
        if let Ok(mut guard) = self.cached_base_rank.lock() {
            *guard = None;
        }
    }

    pub(crate) fn cached_base_rank(&self) -> std::sync::Arc<Vec<crate::repomap::RankedFile>> {
        if let Ok(guard) = self.cached_base_rank.lock()
            && let Some(cached) = guard.as_ref()
        {
            return std::sync::Arc::clone(cached);
        }
        let computed = std::sync::Arc::new(crate::repomap::rank_files_uncached(self, &[]));
        if let Ok(mut guard) = self.cached_base_rank.lock() {
            *guard = Some(std::sync::Arc::clone(&computed));
        }
        computed
    }

    fn is_root_gitignored(&mut self, abs: &Path, is_dir: bool) -> bool {
        let gitignore_path = self.root.join(".gitignore");
        let cur_stamp = stat_gitignore(&gitignore_path);
        let needs_reload = match (&self.cached_gitignore, cur_stamp) {
            (None, None) => false,
            (Some((cached_stamp, _)), Some(cur)) => *cached_stamp != cur,
            _ => true,
        };
        if needs_reload {
            self.cached_gitignore = load_root_gitignore(&self.root);
        }
        self.cached_gitignore
            .as_ref()
            .is_some_and(|(_, gi)| gi.matched_path_or_any_parents(abs, is_dir).is_ignore())
    }

    fn remove_indexed(&mut self, rel: &Path) -> bool {
        self.file_stamps.remove(rel);
        let removed = self.files.remove(rel).is_some();
        if removed {
            self.invalidate_rank_cache();
            self.stats.files_indexed = self.files.len();
        }
        removed
    }

    pub(crate) fn has_indexed_dir(&self, dir_path: &Path) -> bool {
        let Ok(abs) = dir_path.canonicalize() else {
            return false;
        };
        if abs == self.root {
            return true;
        }
        let Ok(rel) = abs.strip_prefix(&self.root) else {
            return false;
        };
        self.files.keys().any(|k| k.starts_with(rel))
    }

    /// Re-parses a single file (using incremental `old_tree.edit(...)` when previously indexed),
    /// or removes it from the index if deleted, symlinked, outside root, denied, ignored,
    /// unsupported, binary, or over limits.
    pub fn refresh_file(&mut self, path: &Path) -> Result<bool, CodeIntelError> {
        let raw_abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.root.join(path)
        };

        let lmeta = match std::fs::symlink_metadata(&raw_abs) {
            Ok(m) => m,
            Err(_) => {
                let Some(rel) = resolve_rel_for_missing(&self.root, &raw_abs) else {
                    return Ok(false);
                };
                return Ok(self.remove_indexed(&rel));
            }
        };

        // Match `WalkBuilder::follow_links(false)`: never follow symlinks into or out of root.
        if lmeta.file_type().is_symlink() || !lmeta.is_file() {
            let Some(rel) = resolve_rel_for_missing(&self.root, &raw_abs) else {
                return Ok(false);
            };
            return Ok(self.remove_indexed(&rel));
        }

        let Ok(abs) = raw_abs.canonicalize() else {
            return Ok(false);
        };
        // Reject files outside `self.root` (including via symlinked parent directories).
        if !abs.starts_with(&self.root) {
            return Ok(false);
        }
        let rel = normalize_rel_path(&self.root, &abs);

        if has_ignored_dir_component(&rel) {
            return Ok(self.remove_indexed(&rel));
        }
        if let Some(guard) = &self.options.path_guard
            && guard.is_denied(&abs)
        {
            return Ok(self.remove_indexed(&rel));
        }
        if self.is_root_gitignored(&abs, false) {
            return Ok(self.remove_indexed(&rel));
        }
        let Some(language) = Language::from_path(&abs) else {
            return Ok(self.remove_indexed(&rel));
        };

        if lmeta.len() > self.options.max_file_bytes {
            return Ok(self.remove_indexed(&rel));
        }

        let cur_stamp = stamp_from_meta(&lmeta);
        if self.file_stamps.get(&rel) == Some(&cur_stamp)
            && self
                .files
                .get(&rel)
                .is_some_and(|existing| existing.language == language)
        {
            return Ok(false);
        }

        let bytes = std::fs::read(&abs).map_err(|source| CodeIntelError::Io {
            path: abs.clone(),
            source,
        })?;
        if bytes.contains(&0) {
            return Ok(self.remove_indexed(&rel));
        }
        let Ok(source) = String::from_utf8(bytes) else {
            return Ok(self.remove_indexed(&rel));
        };

        // Fast no-op if content is identical to what is already indexed.
        if let Some(existing) = self.files.get(&rel)
            && existing.language == language
            && existing.source == source
        {
            self.file_stamps.insert(rel, cur_stamp);
            return Ok(false);
        }

        // Enforce `max_files` on new inserts while still allowing updates to already-indexed files.
        if !self.files.contains_key(&rel) && self.files.len() >= self.options.max_files {
            self.stats.files_skipped_cap += 1;
            return Ok(false);
        }

        let mut parser = Parser::new();
        let adapter = adapter_for(language);
        parser
            .set_language(&adapter.ts_language_for_path(&abs))
            .map_err(|err| CodeIntelError::Grammar {
                language,
                message: err.to_string(),
            })?;

        let edited_old_tree = self.files.get(&rel).and_then(|existing| {
            if existing.language != language {
                return None;
            }
            let edit = compute_input_edit(&existing.source, &source)?;
            let mut cloned = existing.tree.clone();
            cloned.edit(&edit);
            Some(cloned)
        });

        let parsed = parse_source(
            &mut parser,
            language,
            &rel,
            source,
            edited_old_tree.as_ref(),
        )?;
        self.stats.parse_count += 1;
        self.file_stamps.insert(rel.clone(), cur_stamp);
        self.files.insert(rel, parsed);
        self.invalidate_rank_cache();
        self.stats.files_indexed = self.files.len();
        Ok(true)
    }

    /// Removes all indexed entries under `dir_path` (used when a directory is deleted or moved).
    pub fn remove_dir_prefix(&mut self, dir_path: &Path) -> bool {
        let raw_abs = if dir_path.is_absolute() {
            dir_path.to_path_buf()
        } else {
            self.root.join(dir_path)
        };
        let Some(rel_dir) = resolve_rel_for_missing(&self.root, &raw_abs) else {
            return false;
        };
        if rel_dir.as_os_str().is_empty() {
            return false;
        }
        let before = self.files.len();
        self.files.retain(|k, _| !k.starts_with(&rel_dir));
        self.file_stamps.retain(|k, _| !k.starts_with(&rel_dir));
        let changed = self.files.len() != before;
        if changed {
            self.invalidate_rank_cache();
        }
        self.stats.files_indexed = self.files.len();
        changed
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn options(&self) -> &IndexOptions {
        &self.options
    }

    pub fn files(&self) -> &BTreeMap<PathBuf, ParsedFile> {
        &self.files
    }

    pub fn get(&self, rel_path: impl AsRef<Path>) -> Option<&ParsedFile> {
        self.files.get(rel_path.as_ref())
    }

    pub fn stats(&self) -> &IndexStats {
        &self.stats
    }

    pub fn total_symbols(&self) -> usize {
        self.files.values().map(|f| f.symbols.len()).sum()
    }
}

fn read_candidate_source(abs: &Path) -> Option<Result<String, ()>> {
    let bytes = std::fs::read(abs).ok()?;
    if bytes.contains(&0) {
        return Some(Err(()));
    }
    match String::from_utf8(bytes) {
        Ok(s) => Some(Ok(s)),
        Err(_) => Some(Err(())),
    }
}

fn parse_candidates_parallel(
    mut candidates: Vec<CandidateFile>,
) -> Result<(BTreeMap<PathBuf, ParsedFile>, usize), CodeIntelError> {
    if candidates.len() <= 4 {
        let mut parsers = HashMap::new();
        let mut files = BTreeMap::new();
        let mut skipped_binary = 0usize;
        for c in candidates {
            let source = match read_candidate_source(&c.abs) {
                Some(Ok(s)) => s,
                Some(Err(())) => {
                    skipped_binary += 1;
                    continue;
                }
                None => continue,
            };
            let parser = parser_for(&mut parsers, c.language, &c.rel)?;
            let parsed = parse_source(parser, c.language, &c.rel, source, None)?;
            files.insert(c.rel, parsed);
        }
        return Ok((files, skipped_binary));
    }

    // Schedule largest files first (LPT) so tail workers finish on small files rather than
    // idling behind a single late large file. Output BTreeMap remains deterministic by path.
    candidates.sort_unstable_by_key(|c| std::cmp::Reverse(c.size));

    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(candidates.len());

    // Move each candidate into an Option slot so scoped workers can take ownership cleanly
    // without cloning path buffers.
    let slots: Vec<std::sync::Mutex<Option<CandidateFile>>> = candidates
        .into_iter()
        .map(|c| std::sync::Mutex::new(Some(c)))
        .collect();
    let next = AtomicUsize::new(0);

    type WorkerParseResult = Result<(Vec<(PathBuf, ParsedFile)>, usize), CodeIntelError>;
    let per_worker_results: Vec<WorkerParseResult> = std::thread::scope(|scope| {
        let slots_ref = &slots;
        let next_ref = &next;
        let handles: Vec<_> = (0..worker_count)
            .map(|_| {
                scope.spawn(move || {
                    let mut parsers = HashMap::new();
                    let mut local = Vec::new();
                    let mut local_binary = 0usize;
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= slots_ref.len() {
                            break;
                        }
                        let Some(c) = slots_ref[idx].lock().unwrap().take() else {
                            continue;
                        };
                        let source = match read_candidate_source(&c.abs) {
                            Some(Ok(s)) => s,
                            Some(Err(())) => {
                                local_binary += 1;
                                continue;
                            }
                            None => continue,
                        };
                        let parser = parser_for(&mut parsers, c.language, &c.rel)?;
                        let parsed = parse_source(parser, c.language, &c.rel, source, None)?;
                        local.push((c.rel, parsed));
                    }
                    Ok((local, local_binary))
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| h.join().expect("parser worker panicked"))
            .collect()
    });

    let mut files = BTreeMap::new();
    let mut skipped_binary = 0usize;
    for worker_res in per_worker_results {
        let (worker_files, worker_bin) = worker_res?;
        skipped_binary += worker_bin;
        for (rel, parsed) in worker_files {
            files.insert(rel, parsed);
        }
    }
    Ok((files, skipped_binary))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ParserKey {
    language: Language,
    grammar_key: u8,
}

fn parser_for<'a>(
    parsers: &'a mut HashMap<ParserKey, Parser>,
    language: Language,
    path: &Path,
) -> Result<&'a mut Parser, CodeIntelError> {
    let adapter = adapter_for(language);
    let key = ParserKey {
        language,
        grammar_key: adapter.grammar_key(path),
    };
    match parsers.entry(key) {
        std::collections::hash_map::Entry::Occupied(entry) => Ok(entry.into_mut()),
        std::collections::hash_map::Entry::Vacant(entry) => {
            let mut parser = Parser::new();
            parser
                .set_language(&adapter.ts_language_for_path(path))
                .map_err(|err| CodeIntelError::Grammar {
                    language,
                    message: err.to_string(),
                })?;
            Ok(entry.insert(parser))
        }
    }
}

fn parse_source(
    parser: &mut Parser,
    language: Language,
    rel_path: &Path,
    source: String,
    old_tree: Option<&Tree>,
) -> Result<ParsedFile, CodeIntelError> {
    let tree = parser
        .parse(&source, old_tree)
        .ok_or_else(|| CodeIntelError::ParseFailed {
            path: rel_path.to_path_buf(),
        })?;
    let adapter = adapter_for(language);
    let extracted = adapter.extract(&source, &tree);
    let line_count = if source.is_empty() {
        0
    } else {
        source.as_bytes().iter().filter(|&&b| b == b'\n').count()
            + usize::from(!source.ends_with('\n'))
    };
    Ok(ParsedFile {
        language,
        source,
        line_count,
        symbols: extracted.symbols,
        references: extracted.references,
        tree,
    })
}

/// Computes a minimal single-range [`InputEdit`] transforming `old` into `new`.
fn compute_input_edit(old: &str, new: &str) -> Option<InputEdit> {
    if old == new {
        return None;
    }
    let old_b = old.as_bytes();
    let new_b = new.as_bytes();

    let mut start = 0;
    let min_len = old_b.len().min(new_b.len());
    while start < min_len && old_b[start] == new_b[start] {
        start += 1;
    }

    let mut old_end = old_b.len();
    let mut new_end = new_b.len();
    while old_end > start && new_end > start && old_b[old_end - 1] == new_b[new_end - 1] {
        old_end -= 1;
        new_end -= 1;
    }

    let start_position = byte_offset_to_point(old, start);
    let old_end_position = byte_offset_to_point(old, old_end);
    let new_end_position = byte_offset_to_point(new, new_end);

    Some(InputEdit {
        start_byte: start,
        old_end_byte: old_end,
        new_end_byte: new_end,
        start_position,
        old_end_position,
        new_end_position,
    })
}

fn byte_offset_to_point(source: &str, byte_offset: usize) -> Point {
    let prefix = &source.as_bytes()[..byte_offset.min(source.len())];
    let mut row = 0;
    let mut last_nl = None;
    for (idx, &b) in prefix.iter().enumerate() {
        if b == b'\n' {
            row += 1;
            last_nl = Some(idx);
        }
    }
    let col = match last_nl {
        Some(idx) => prefix.len() - (idx + 1),
        None => prefix.len(),
    };
    Point::new(row, col)
}

pub(crate) fn is_ignored_dir_name(name: &std::ffi::OsStr) -> bool {
    name.eq_ignore_ascii_case(".git")
        || name == ".capy"
        || name == "target"
        || name == "node_modules"
        || name == ".venv"
        || name == "__pycache__"
        || name == ".worktrees"
}

fn build_workspace_walker(root: &Path, guard: Option<&PathGuard>, sort: bool) -> ignore::Walk {
    let filter_guard = guard.cloned();
    let mut builder = WalkBuilder::new(root);
    builder
        .hidden(false)
        .require_git(false)
        .parents(false)
        .follow_links(false);
    if sort {
        builder.sort_by_file_path(Ord::cmp);
    }
    builder
        .filter_entry(move |entry| {
            if entry.depth() == 0 {
                return true;
            }
            if is_ignored_dir(entry) {
                return false;
            }
            if let Some(g) = &filter_guard
                && g.is_denied(entry.path())
            {
                return false;
            }
            true
        })
        .build()
}

/// Counts indexable source files under `root`, stopping early once `limit` is reached.
///
/// Used by `CodeIntel::start_if_eligible` to skip tree-sitter indexing, repo-map injection,
/// and symbol tool registration on tiny repositories without paying parse cost.
pub fn count_supported_files_up_to(
    root: impl AsRef<Path>,
    guard: Option<&PathGuard>,
    limit: usize,
) -> usize {
    if limit == 0 {
        return 0;
    }
    let root_path = root.as_ref();
    let root = root_path
        .canonicalize()
        .unwrap_or_else(|_| root_path.to_path_buf());
    let walker = build_workspace_walker(&root, guard, false);

    let mut count = 0usize;
    for entry in walker.filter_map(Result::ok) {
        if !entry.file_type().is_some_and(|ft| ft.is_file()) {
            continue;
        }
        let abs_path = entry.into_path();
        if Language::from_path(&abs_path).is_none() {
            continue;
        }
        if std::fs::metadata(&abs_path).is_ok_and(|m| m.len() <= crate::MAX_INDEX_FILE_BYTES) {
            count += 1;
            if count >= limit {
                break;
            }
        }
    }
    count
}

fn is_ignored_dir(entry: &ignore::DirEntry) -> bool {
    entry.file_type().is_some_and(|ft| ft.is_dir()) && is_ignored_dir_name(entry.file_name())
}

fn has_ignored_dir_component(rel: &Path) -> bool {
    rel.parent()
        .is_some_and(|p| p.components().any(|c| is_ignored_dir_name(c.as_os_str())))
}

fn stamp_from_meta(meta: &std::fs::Metadata) -> GitignoreStamp {
    #[cfg(unix)]
    let dev_ino = {
        use std::os::unix::fs::MetadataExt;
        (meta.dev(), meta.ino())
    };
    GitignoreStamp {
        mtime: meta.modified().ok(),
        len: meta.len(),
        #[cfg(unix)]
        dev_ino,
    }
}

fn stat_gitignore(path: &Path) -> Option<GitignoreStamp> {
    let meta = std::fs::metadata(path).ok()?;
    if !meta.is_file() {
        return None;
    }
    Some(stamp_from_meta(&meta))
}

fn load_root_gitignore(root: &Path) -> Option<(GitignoreStamp, ignore::gitignore::Gitignore)> {
    let gitignore_path = root.join(".gitignore");
    let stamp = stat_gitignore(&gitignore_path)?;
    let (gi, _err) = ignore::gitignore::Gitignore::new(gitignore_path);
    Some((stamp, gi))
}

/// Resolves a missing, deleted, or symlinked path relative to canonical `root` by canonicalizing
/// the longest existing ancestor directory and normalizing trailing components. Returns `None` if
/// the resolved path lies outside `root`.
fn resolve_rel_for_missing(root: &Path, raw_abs: &Path) -> Option<PathBuf> {
    use std::path::Component;

    // Lexically collapse `.` and `..` first so ancestor probing handles `src/../src/b.rs`.
    let mut normalized = PathBuf::new();
    for comp in raw_abs.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other),
        }
    }

    let mut existing = normalized.as_path();
    let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
    // Never canonicalize a symlink leaf itself; start from its parent when the leaf is a symlink.
    if std::fs::symlink_metadata(existing).is_ok_and(|m| m.file_type().is_symlink())
        && let (Some(parent), Some(name)) = (existing.parent(), existing.file_name())
    {
        tail.push(name);
        existing = parent;
    }
    while std::fs::symlink_metadata(existing).is_err() {
        let name = existing.file_name()?;
        tail.push(name);
        existing = existing.parent()?;
    }
    let mut canon = existing.canonicalize().ok()?;
    for seg in tail.into_iter().rev() {
        canon.push(seg);
    }
    let rel = canon.strip_prefix(root).ok()?;
    if cfg!(windows) {
        Some(PathBuf::from(rel.to_string_lossy().replace('\\', "/")))
    } else {
        Some(rel.to_path_buf())
    }
}

fn normalize_rel_path(root: &Path, abs: &Path) -> PathBuf {
    let rel = abs.strip_prefix(root).unwrap_or(abs);
    if cfg!(windows) {
        PathBuf::from(rel.to_string_lossy().replace('\\', "/"))
    } else {
        rel.to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::SymbolKind;
    use std::fs;
    use tempfile::TempDir;

    fn write_fixture(root: &Path, rel: &str, content: &str) {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    #[test]
    fn extracts_rust_symbols_nested_impls_and_exact_positions() {
        let dir = TempDir::new().unwrap();
        write_fixture(
            dir.path(),
            "src/lib.rs",
            r#"pub mod config;

pub const DEFAULT_PORT: u16 = 8080;
pub static APP_NAME: &str = "demo";
pub type BoxFuture<T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send>>;

pub trait Service {
    fn name(&self) -> &str;
    fn start(&mut self) -> Result<(), Error> {
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Server<T> {
    inner: T,
}

pub struct Wrapper(pub usize);

pub enum Error {
    Io(std::io::Error),
    Stopped,
}

impl<T> Server<T> {
    pub fn new(inner: T) -> Self {
        Self { inner }
    }

    pub async fn run(
        &mut self,
        port: u16,
    ) -> Result<(), Error> {
        let _ = DEFAULT_PORT;
        let _ = port;
        Ok(())
    }
}

impl<T> Service for Server<T> {
    fn name(&self) -> &str {
        APP_NAME
    }
}

pub mod helpers {
    pub fn greet(who: &str) -> String {
        format!("hi {who}")
    }
}

macro_rules! make_err {
    () => {
        Error::Stopped
    };
}
"#,
        );

        let index = CodeIndex::build(dir.path()).unwrap();
        assert_eq!(index.stats().files_indexed, 1);
        let parsed = index.get("src/lib.rs").expect("src/lib.rs indexed");

        // Snapshot all extracted symbols (names, kinds, exact line ranges, UTF-16 cols, signatures, parents).
        insta::assert_json_snapshot!("rust_fixture_symbols", &parsed.symbols);

        // Verify references capture cross-symbol usages and omit defining name spans.
        let ref_names: Vec<&str> = parsed
            .references
            .iter()
            .map(|r| r.name(&parsed.source))
            .collect();
        assert!(ref_names.contains(&"DEFAULT_PORT"), "{ref_names:?}");
        assert!(ref_names.contains(&"APP_NAME"), "{ref_names:?}");
        assert!(ref_names.contains(&"Error"), "{ref_names:?}");
        assert!(ref_names.contains(&"Service"), "{ref_names:?}");
        assert!(ref_names.contains(&"Server"), "{ref_names:?}");

        // The defining `DEFAULT_PORT` on line 3 should NOT appear as a reference on line 3.
        assert!(
            !parsed
                .references
                .iter()
                .any(|r| r.name(&parsed.source) == "DEFAULT_PORT" && r.line == 3),
            "defining token should be excluded from references"
        );
        // The usage on line 35 SHOULD appear.
        assert!(
            parsed
                .references
                .iter()
                .any(|r| r.name(&parsed.source) == "DEFAULT_PORT" && r.line == 35),
            "usage of DEFAULT_PORT should be recorded: {:?}",
            parsed.references
        );
    }

    #[test]
    fn utf16_columns_handle_multibyte_unicode_prefixes() {
        let dir = TempDir::new().unwrap();
        // Leading comment with 2-byte (`é`) and 4-byte (`🦀` = 2 UTF-16 code units) chars on same line
        write_fixture(
            dir.path(),
            "src/uni.rs",
            "/* café 🦀 */ pub fn hello() {}\n",
        );

        let index = CodeIndex::build(dir.path()).unwrap();
        let parsed = index.get("src/uni.rs").unwrap();
        let sym = parsed
            .symbols
            .iter()
            .find(|s| s.name == "hello")
            .expect("hello symbol");
        assert_eq!(sym.kind, SymbolKind::Function);
        assert_eq!(sym.name_line, 1);
        let expected_col: usize = "/* café 🦀 */ pub fn ".chars().map(char::len_utf16).sum();
        assert_eq!(sym.name_col_utf16, expected_col);
    }

    #[test]
    fn respects_gitignore_size_cap_file_cap_and_binary_files() {
        let dir = TempDir::new().unwrap();
        // Initialize a git repo so `.gitignore` is honored by `ignore::WalkBuilder`.
        fs::create_dir_all(dir.path().join(".git")).unwrap();
        write_fixture(dir.path(), ".gitignore", "ignored_dir/\n*.gen.rs\n");
        write_fixture(dir.path(), "src/ok.rs", "pub fn ok() {}\n");
        write_fixture(dir.path(), "ignored_dir/skip.rs", "pub fn nope() {}\n");
        write_fixture(dir.path(), "src/auto.gen.rs", "pub fn nope2() {}\n");
        write_fixture(
            dir.path(),
            "target/debug/out.rs",
            "pub fn target_skip() {}\n",
        );
        fs::write(dir.path().join("src/bin.rs"), b"pub fn x() {}\0binary").unwrap();
        write_fixture(dir.path(), "src/big.rs", &"a".repeat(2048));

        let index = CodeIndex::build_with_options(
            dir.path(),
            IndexOptions {
                max_file_bytes: 1024,
                max_files: 10,
                path_guard: None,
            },
        )
        .unwrap();

        let keys: Vec<&Path> = index.files().keys().map(PathBuf::as_path).collect();
        assert_eq!(keys, vec![Path::new("src/ok.rs")]);
        assert_eq!(index.stats().files_skipped_large, 1);
        assert_eq!(index.stats().files_skipped_binary, 1);
        assert_eq!(index.stats().files_skipped_cap, 0);
    }

    #[test]
    fn enforces_max_files_cap_deterministically() {
        let dir = TempDir::new().unwrap();
        for i in 0..5 {
            write_fixture(dir.path(), &format!("src/f{i}.rs"), "pub fn f() {}\n");
        }
        let index = CodeIndex::build_with_options(
            dir.path(),
            IndexOptions {
                max_file_bytes: MAX_INDEX_FILE_BYTES,
                max_files: 3,
                path_guard: None,
            },
        )
        .unwrap();
        assert_eq!(index.stats().files_indexed, 3);
        assert_eq!(index.stats().files_skipped_cap, 2);
        let keys: Vec<String> = index
            .files()
            .keys()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        assert_eq!(keys, vec!["src/f0.rs", "src/f1.rs", "src/f2.rs"]);
    }

    #[test]
    fn binary_files_do_not_consume_max_files_slots_and_gitignore_cache_reloads() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join(".git")).unwrap();
        write_fixture(dir.path(), ".gitignore", "src/skip.rs\n");
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(dir.path().join("src/a_bin.rs"), b"pub fn bad() {}\0").unwrap();
        write_fixture(dir.path(), "src/b_ok.rs", "pub fn b() {}\n");
        write_fixture(dir.path(), "src/c_ok.rs", "pub fn c() {}\n");
        write_fixture(dir.path(), "src/d_cap.rs", "pub fn d() {}\n");
        write_fixture(dir.path(), "src/skip.rs", "pub fn skip() {}\n");

        let mut index = CodeIndex::build_with_options(
            dir.path(),
            IndexOptions {
                max_file_bytes: MAX_INDEX_FILE_BYTES,
                max_files: 2,
                path_guard: None,
            },
        )
        .unwrap();

        assert_eq!(index.stats().files_indexed, 2);
        assert_eq!(index.stats().files_skipped_binary, 1);
        assert_eq!(index.stats().files_skipped_cap, 1);
        let keys: Vec<String> = index
            .files()
            .keys()
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        assert_eq!(keys, vec!["src/b_ok.rs", "src/c_ok.rs"]);

        // Initially ignored by `.gitignore`.
        assert!(!index.refresh_file(Path::new("src/skip.rs")).unwrap());
        assert!(index.get("src/skip.rs").is_none());

        // Atomically replace `.gitignore` with a same-length pattern (new inode even within
        // the same filesystem mtime tick) and free one slot so `src/skip.rs` can be indexed.
        fs::remove_file(dir.path().join("src/c_ok.rs")).unwrap();
        assert!(index.refresh_file(Path::new("src/c_ok.rs")).unwrap());

        let tmp_gi = dir.path().join(".gitignore.tmp");
        fs::write(&tmp_gi, "src/none.rs\n").unwrap();
        fs::rename(&tmp_gi, dir.path().join(".gitignore")).unwrap();

        assert!(index.refresh_file(Path::new("src/skip.rs")).unwrap());
        assert!(index.get("src/skip.rs").is_some());
    }

    #[test]
    fn refresh_file_incrementally_updates_middle_eof_noop_and_deletion() {
        let dir = TempDir::new().unwrap();
        write_fixture(dir.path(), "src/a.rs", "pub fn alpha() {}\n");
        write_fixture(dir.path(), "src/b.rs", "pub fn beta() {}\n");

        let mut index = CodeIndex::build(dir.path()).unwrap();
        assert_eq!(index.stats().parse_count, 2);

        // Unchanged file is a fast no-op.
        assert!(!index.refresh_file(Path::new("src/a.rs")).unwrap());
        assert_eq!(index.stats().parse_count, 2);

        // Append at EOF via incremental InputEdit.
        write_fixture(
            dir.path(),
            "src/a.rs",
            "pub fn alpha() {}\npub fn gamma() {}\n",
        );
        assert!(index.refresh_file(Path::new("src/a.rs")).unwrap());
        assert_eq!(index.stats().parse_count, 3);
        let a_names: Vec<&str> = index
            .get("src/a.rs")
            .unwrap()
            .symbols
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(a_names, vec!["alpha", "gamma"]);

        // Insert in middle and check updated line ranges.
        write_fixture(
            dir.path(),
            "src/a.rs",
            "pub fn alpha() {}\n/* café 🦀 */\npub fn middle() {}\npub fn gamma() {}\n",
        );
        assert!(index.refresh_file(Path::new("src/a.rs")).unwrap());
        assert_eq!(index.stats().parse_count, 4);
        let a_syms = &index.get("src/a.rs").unwrap().symbols;
        let summary: Vec<(&str, usize)> = a_syms
            .iter()
            .map(|s| (s.name.as_str(), s.line_range.start))
            .collect();
        assert_eq!(summary, vec![("alpha", 1), ("middle", 3), ("gamma", 4)]);

        // Deletion removes entry (including via non-canonical relative paths).
        fs::remove_file(dir.path().join("src/b.rs")).unwrap();
        assert!(index.refresh_file(Path::new("./src/../src/b.rs")).unwrap());
        assert!(index.get("src/b.rs").is_none());

        // Growing past max_file_bytes or becoming binary removes entry and returns Ok(true).
        let mut small = CodeIndex::build_with_options(
            dir.path(),
            IndexOptions {
                max_file_bytes: 128,
                max_files: 10,
                path_guard: None,
            },
        )
        .unwrap();
        assert!(small.get("src/a.rs").is_some());
        write_fixture(dir.path(), "src/a.rs", &"a".repeat(256));
        assert!(small.refresh_file(Path::new("src/a.rs")).unwrap());
        assert!(small.get("src/a.rs").is_none());
    }

    #[test]
    fn refresh_file_enforces_root_symlinks_deny_paths_ignored_dirs_and_max_files() {
        let dir = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        write_fixture(dir.path(), "src/ok.rs", "pub fn ok() {}\n");
        write_fixture(
            dir.path(),
            "secrets/keys.rs",
            "pub const SECRET: &str = \"x\";\n",
        );
        write_fixture(outside.path(), "leak.rs", "pub fn leaked() {}\n");

        let guard = PathGuard::with_extra_denies(dir.path(), &["secrets/**".into()]).unwrap();
        let mut index = CodeIndex::build_with_options(
            dir.path(),
            IndexOptions {
                max_file_bytes: MAX_INDEX_FILE_BYTES,
                max_files: 1,
                path_guard: Some(guard),
            },
        )
        .unwrap();
        assert_eq!(index.files().len(), 1);
        assert!(index.get("secrets/keys.rs").is_none());

        // Refreshing a denied path, outside path, or ignored dir must not index it.
        assert!(!index.refresh_file(Path::new("secrets/keys.rs")).unwrap());
        assert!(!index.refresh_file(&outside.path().join("leak.rs")).unwrap());
        write_fixture(dir.path(), "target/gen.rs", "pub fn gen() {}\n");
        assert!(!index.refresh_file(Path::new("target/gen.rs")).unwrap());

        // Symlink pointing outside root must never be indexed.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                outside.path().join("leak.rs"),
                dir.path().join("src/link.rs"),
            )
            .unwrap();
            assert!(!index.refresh_file(Path::new("src/link.rs")).unwrap());
            assert!(index.get("src/link.rs").is_none());
        }

        // max_files = 1 prevents unbounded growth on new files while allowing updates to src/ok.rs.
        write_fixture(dir.path(), "src/extra.rs", "pub fn extra() {}\n");
        assert!(!index.refresh_file(Path::new("src/extra.rs")).unwrap());
        assert!(index.get("src/extra.rs").is_none());
        write_fixture(dir.path(), "src/ok.rs", "pub fn ok_v2() {}\n");
        assert!(index.refresh_file(Path::new("src/ok.rs")).unwrap());
        assert_eq!(index.get("src/ok.rs").unwrap().symbols[0].name, "ok_v2");
    }

    #[test]
    fn indexes_agent_capy_workspace_under_200ms() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let index = CodeIndex::build(repo_root).unwrap();

        eprintln!(
            "indexed {} files ({} symbols) in {}ms",
            index.stats().files_indexed,
            index.total_symbols(),
            index.stats().build_duration_ms
        );

        assert!(
            index.stats().files_indexed >= 40,
            "expected >= 40 Rust files in agent-capy, got {}",
            index.stats().files_indexed
        );
        assert!(
            index.total_symbols() >= 400,
            "expected >= 400 symbols in agent-capy, got {}",
            index.total_symbols()
        );
        #[cfg(not(debug_assertions))]
        const BUDGET_MS: u64 = 200;
        // Debug builds run our Rust AST walker unoptimized alongside ~29 parallel unit tests
        // on 3-4 vCPU CI runners across the full 400+ file polyglot workspace (while tree-sitter
        // C grammars compile at opt-level=2).
        #[cfg(debug_assertions)]
        const BUDGET_MS: u64 = 2_500;
        assert!(
            index.stats().build_duration_ms < BUDGET_MS,
            "indexing agent-capy took {}ms (budget < {BUDGET_MS}ms)",
            index.stats().build_duration_ms
        );

        // Spot-check key core symbols in agent-capy.
        let tool_rs = index
            .get("crates/capy-core/src/tool.rs")
            .expect("tool.rs indexed");
        assert!(
            tool_rs
                .symbols
                .iter()
                .any(|s| s.name == "TypedTool" && s.kind == SymbolKind::Trait)
        );
        assert!(
            tool_rs
                .symbols
                .iter()
                .any(|s| s.name == "Registry" && s.kind == SymbolKind::Struct)
        );
    }
}

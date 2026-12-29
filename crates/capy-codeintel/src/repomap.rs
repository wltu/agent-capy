use crate::index::CodeIndex;
use crate::model::{Language, ParsedFile, Symbol, SymbolKind};
use capy_core::context::estimate_str_tokens;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

const PAGERANK_DAMPING: f64 = 0.85;
const PAGERANK_ITERATIONS: usize = 20;
const FOCUS_PERSONALIZATION_BOOST: f64 = 4.0;
const MAX_SYMBOLS_PER_FILE: usize = 24;
const MIN_CONDENSED_REMAINING_TOKENS: u32 = 40;
const MIN_BLOCK_REMAINING_TOKENS: u32 = 8;
/// Skip symbols defined in more than this many files so ubiquitous names cannot trigger O(N^2) edges.
const MAX_GRAPH_DEF_FILES: usize = 64;

/// Options controlling repo-map ranking and token budgeting.
#[derive(Debug, Clone)]
pub struct RepoMapOptions {
    pub max_tokens: u32,
    /// Relative paths (or path substrings) to boost in PageRank personalization,
    /// e.g. files explicitly named by the user or recently edited.
    pub focus_files: Vec<PathBuf>,
}

impl Default for RepoMapOptions {
    fn default() -> Self {
        Self {
            max_tokens: capy_core::config::DEFAULT_REPO_MAP_TOKENS,
            focus_files: Vec::new(),
        }
    }
}

/// Ranked entry for a file in the repository graph.
#[derive(Debug, Clone, PartialEq)]
pub struct RankedFile {
    pub path: PathBuf,
    pub score: f64,
}

/// Rendered token-budgeted repository symbol map.
#[derive(Debug, Clone)]
pub struct RepoMap {
    pub content: String,
    pub estimated_tokens: u32,
    pub files_included: usize,
    pub files_total: usize,
    pub ranked_files: Vec<RankedFile>,
}

/// Builds a PageRank-ranked, token-budgeted repo map from `index`.
///
/// Output is 100% deterministic across runs because every structure uses sorted
/// path indices and deterministic tie-breaking.
pub fn build_repo_map(index: &CodeIndex, options: &RepoMapOptions) -> RepoMap {
    let ranked_files = rank_files(index, &options.focus_files);
    let files_total = ranked_files.len();

    if options.max_tokens == 0 || ranked_files.is_empty() || index.total_symbols() == 0 {
        return RepoMap {
            content: String::new(),
            estimated_tokens: 0,
            files_included: 0,
            files_total,
            ranked_files,
        };
    }

    let mut content = String::new();
    let mut files_included = 0usize;

    for entry in &ranked_files {
        let used = estimate_str_tokens(&content);
        if options.max_tokens.saturating_sub(used) < MIN_BLOCK_REMAINING_TOKENS {
            break;
        }
        let Some(parsed) = index.get(&entry.path) else {
            continue;
        };
        if parsed.symbols.is_empty() {
            continue;
        }

        let full_block = render_file_block(&entry.path, parsed, false);
        if try_append_block(&mut content, &full_block, options.max_tokens) {
            files_included += 1;
            continue;
        }

        // If the full block doesn't fit, try a condensed top-level-only summary when meaningful
        // budget remains.
        if options.max_tokens.saturating_sub(used) >= MIN_CONDENSED_REMAINING_TOKENS {
            let condensed = render_file_block(&entry.path, parsed, true);
            if try_append_block(&mut content, &condensed, options.max_tokens) {
                files_included += 1;
            }
        }
    }

    let estimated_tokens = if content.is_empty() {
        0
    } else {
        estimate_str_tokens(&content)
    };

    RepoMap {
        content,
        estimated_tokens,
        files_included,
        files_total,
        ranked_files,
    }
}

/// Computes damped PageRank scores over the directed file-reference graph.
///
/// An edge `src -> dst` exists whenever `src` references a symbol defined in `dst`
/// (`src != dst`), weighted by `ln(1 + ref_count) / defining_file_count` so core
/// uniquely-defined abstractions outweigh ubiquitous method names.
pub fn rank_files(index: &CodeIndex, focus_files: &[PathBuf]) -> Vec<RankedFile> {
    if focus_files.is_empty() {
        return (*index.cached_base_rank()).clone();
    }
    rank_files_uncached(index, focus_files)
}

pub(crate) fn rank_files_uncached(index: &CodeIndex, focus_files: &[PathBuf]) -> Vec<RankedFile> {
    let entries: Vec<(&PathBuf, &ParsedFile)> = index.files().iter().collect();
    let n = entries.len();
    if n == 0 {
        return Vec::new();
    }

    // Map symbol name -> sorted distinct `(file_idx, kind_weight)` entries.
    // Because `entries` is iterated in ascending `idx` order, each Vec stays sorted by `idx`.
    let mut definitions: std::collections::HashMap<&str, Vec<(usize, f64)>> =
        std::collections::HashMap::with_capacity(n * 8);
    for (idx, &(_, parsed)) in entries.iter().enumerate() {
        let trait_names: HashSet<&str> = if parsed.language == Language::Rust {
            parsed
                .symbols
                .iter()
                .filter(|s| s.kind == SymbolKind::Trait)
                .map(|s| s.name.as_str())
                .collect()
        } else {
            HashSet::new()
        };
        for sym in &parsed.symbols {
            let is_trait_method = parsed.language == Language::Rust
                && sym.kind == SymbolKind::Method
                && sym
                    .parent
                    .as_deref()
                    .is_some_and(|p| p.contains(" for ") || trait_names.contains(p));
            let Some(kind_weight) = graph_definition_weight(sym, parsed.language, is_trait_method)
            else {
                continue;
            };
            let list = definitions.entry(sym.name.as_str()).or_default();
            if let Some(last) = list.last_mut()
                && last.0 == idx
            {
                if kind_weight > last.1 {
                    last.1 = kind_weight;
                }
            } else {
                list.push((idx, kind_weight));
            }
        }
    }

    // Build weighted directed adjacency lists: out_edges[src] = Vec<(dst, weight)>.
    let mut out_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut out_weight_sum: Vec<f64> = vec![0.0; n];
    let mut ref_counts: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::with_capacity(256);
    let mut ref_sorted: Vec<(&str, usize)> = Vec::with_capacity(256);
    let mut dst_weights: Vec<f64> = vec![0.0; n];
    let mut touched: Vec<usize> = Vec::with_capacity(64);
    let is_test: Vec<bool> = entries.iter().map(|&(p, _)| is_test_path(p)).collect();

    for (src_idx, &(_, parsed)) in entries.iter().enumerate() {
        ref_counts.clear();
        for r in &parsed.references {
            let name = r.name(&parsed.source);
            if definitions.contains_key(name) {
                *ref_counts.entry(name).or_insert(0) += 1;
            }
        }
        // Sort matched identifiers once so floating-point accumulation order is 100% deterministic.
        ref_sorted.clear();
        ref_sorted.extend(ref_counts.iter().map(|(&k, &v)| (k, v)));
        ref_sorted.sort_unstable_by_key(|&(k, _)| k);

        touched.clear();
        for &(ident, count) in &ref_sorted {
            let Some(def_files) = definitions.get(ident) else {
                continue;
            };
            if def_files.len() > MAX_GRAPH_DEF_FILES {
                continue;
            }
            let idf = 1.0 / (def_files.len() as f64);
            let tf = (1.0 + count as f64).ln();
            let scale = tf * idf;
            for &(dst_idx, kind_weight) in def_files {
                if dst_idx != src_idx {
                    if dst_weights[dst_idx] == 0.0 {
                        touched.push(dst_idx);
                    }
                    dst_weights[dst_idx] += scale * kind_weight;
                }
            }
        }

        touched.sort_unstable();
        let mut total = 0.0;
        for &dst_idx in &touched {
            let mut w = dst_weights[dst_idx];
            dst_weights[dst_idx] = 0.0;
            if is_test[dst_idx] {
                w *= 0.15;
            }
            if w > 0.0 {
                out_edges[src_idx].push((dst_idx, w));
                total += w;
            }
        }
        out_weight_sum[src_idx] = total;
    }

    // Personalization vector (uniform base, downweighted for test paths, boosted for focus files).
    let mut personalization = vec![0.0f64; n];
    let mut p_sum = 0.0;
    for (idx, &(path, _)) in entries.iter().enumerate() {
        let mut p = if is_test[idx] { 0.25 } else { 1.0 };
        if is_focused(path, focus_files) {
            p += FOCUS_PERSONALIZATION_BOOST;
        }
        personalization[idx] = p;
        p_sum += p;
    }
    for p in &mut personalization {
        *p /= p_sum;
    }

    // Power iteration for damped PageRank.
    let mut ranks = personalization.clone();
    let mut next = vec![0.0f64; n];

    for _ in 0..PAGERANK_ITERATIONS {
        let mut dangling_mass = 0.0;
        for i in 0..n {
            if out_weight_sum[i] == 0.0 {
                dangling_mass += ranks[i];
            }
        }

        for i in 0..n {
            next[i] = (1.0 - PAGERANK_DAMPING) * personalization[i]
                + PAGERANK_DAMPING * dangling_mass * personalization[i];
        }

        for src in 0..n {
            let sum = out_weight_sum[src];
            if sum == 0.0 {
                continue;
            }
            let contrib = PAGERANK_DAMPING * ranks[src] / sum;
            for &(dst, w) in &out_edges[src] {
                next[dst] += contrib * w;
            }
        }

        std::mem::swap(&mut ranks, &mut next);
    }

    let mut ranked: Vec<RankedFile> = entries
        .into_iter()
        .enumerate()
        .map(|(idx, (path, _))| RankedFile {
            path: path.clone(),
            score: ranks[idx],
        })
        .collect();

    // Quantize score to 1e-12 for cross-platform floating-point determinism, breaking ties by path.
    ranked.sort_by(|a, b| {
        let qa = (a.score * 1e12).round() as i64;
        let qb = (b.score * 1e12).round() as i64;
        qb.cmp(&qa).then_with(|| a.path.cmp(&b.path))
    });

    ranked
}

fn try_append_block(content: &mut String, block: &str, max_tokens: u32) -> bool {
    if block.is_empty() {
        return false;
    }
    let sep = if content.is_empty() { "" } else { "\n" };
    let candidate_tokens = estimate_str_tokens(content)
        .saturating_add(estimate_str_tokens(block))
        .saturating_add(u32::from(!sep.is_empty()));
    // Exact check only when near the boundary to stay aligned with `estimate_str_tokens`.
    if candidate_tokens > max_tokens {
        let mut combined = String::with_capacity(content.len() + sep.len() + block.len());
        combined.push_str(content);
        combined.push_str(sep);
        combined.push_str(block);
        if estimate_str_tokens(&combined) > max_tokens {
            return false;
        }
        *content = combined;
        return true;
    }
    content.push_str(sep);
    content.push_str(block);
    true
}

fn render_file_block(path: &Path, parsed: &ParsedFile, condensed: bool) -> String {
    let selected = select_symbols(&parsed.symbols, condensed);
    if selected.is_empty() {
        return String::new();
    }

    let mut out = format!("{}:\n", path.display());
    for sym in selected {
        let indent = if sym.parent.is_some() { "    " } else { "  " };
        out.push_str(&format!("{indent}{} [{}]\n", sym.signature, sym.line_range));
    }
    out
}

fn select_symbols(symbols: &[Symbol], condensed: bool) -> Vec<&Symbol> {
    // Filter out `mod tests` and its nested unit-test functions from the repo map so
    // core declarations get the token budget (outline tool still shows everything!).
    let non_test: Vec<&Symbol> = symbols.iter().filter(|s| !is_test_symbol(s)).collect();
    let source = if non_test.is_empty() {
        symbols.iter().collect::<Vec<_>>()
    } else {
        non_test
    };

    if condensed {
        let top_level: Vec<&Symbol> = source
            .into_iter()
            .filter(|s| {
                s.parent.is_none()
                    && !matches!(
                        s.kind,
                        SymbolKind::Impl | SymbolKind::Const | SymbolKind::Static
                    )
            })
            .take(12)
            .collect();
        return top_level;
    }

    if source.len() <= MAX_SYMBOLS_PER_FILE {
        return source;
    }

    // Prioritize primary types/traits/pub declarations while keeping source order.
    let mut scored: Vec<(usize, u8)> = source
        .iter()
        .enumerate()
        .map(|(idx, sym)| (idx, symbol_priority(sym)))
        .collect();
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut keep_indices: Vec<usize> = scored
        .into_iter()
        .take(MAX_SYMBOLS_PER_FILE)
        .map(|(idx, _)| idx)
        .collect();
    keep_indices.sort_unstable();
    keep_indices.into_iter().map(|idx| source[idx]).collect()
}

fn symbol_priority(sym: &Symbol) -> u8 {
    let is_pub = sym.signature.starts_with("pub ")
        || sym.signature.starts_with("pub(")
        || sym.signature.starts_with("export ");
    let base = match sym.kind {
        SymbolKind::Trait | SymbolKind::Interface => 6,
        SymbolKind::Struct | SymbolKind::Enum | SymbolKind::Class => 5,
        SymbolKind::Impl => 3,
        SymbolKind::Function | SymbolKind::Method => 4,
        SymbolKind::TypeAlias => 3,
        SymbolKind::Module => 2,
        SymbolKind::Const | SymbolKind::Static | SymbolKind::Macro => 1,
    };
    base + u8::from(is_pub) * 3 + u8::from(sym.parent.is_none())
}

fn graph_definition_weight(
    sym: &Symbol,
    language: Language,
    is_rust_trait_method: bool,
) -> Option<f64> {
    if is_test_symbol(sym) || sym.name.len() < 3 {
        return None;
    }
    if matches!(
        sym.name.as_str(),
        "new"
            | "default"
            | "from"
            | "into"
            | "fmt"
            | "drop"
            | "clone"
            | "get"
            | "set"
            | "run"
            | "read"
            | "write"
            | "load"
            | "save"
            | "parse"
            | "check"
            | "build"
            | "main"
            | "test"
            | "tests"
            | "len"
            | "is_empty"
            | "constructor"
            | "__init__"
            | "toString"
            | "equals"
            | "hashCode"
    ) {
        return None;
    }
    let is_private_rust = language == Language::Rust
        && !is_rust_trait_method
        && !sym.signature.starts_with("pub")
        && (sym.signature.starts_with("fn ")
            || sym.signature.starts_with("async fn ")
            || sym.signature.starts_with("const ")
            || sym.signature.starts_with("static "));
    if is_private_rust && sym.parent.is_none() {
        return None;
    }
    match sym.kind {
        SymbolKind::Trait | SymbolKind::Interface => Some(3.0),
        SymbolKind::Struct | SymbolKind::Enum | SymbolKind::Class => Some(2.5),
        SymbolKind::TypeAlias => Some(1.5),
        SymbolKind::Function | SymbolKind::Method => {
            if is_private_rust {
                None
            } else {
                Some(1.0)
            }
        }
        SymbolKind::Const | SymbolKind::Static | SymbolKind::Macro => Some(0.8),
        SymbolKind::Impl | SymbolKind::Module => None,
    }
}

fn is_test_symbol(sym: &Symbol) -> bool {
    sym.name == "tests" && sym.kind == SymbolKind::Module || sym.parent.as_deref() == Some("tests")
}

fn is_test_path(path: &Path) -> bool {
    path.components().any(|c| {
        let s = c.as_os_str();
        s == "tests"
            || s == "test"
            || s == "__tests__"
            || s == "fixtures"
            || s == "evals"
            || s == "benches"
    }) || path.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
        n.ends_with("_test.rs")
            || n.ends_with("_test.go")
            || n.ends_with("_test.py")
            || n.ends_with("_test.c")
            || n.ends_with("_test.cc")
            || n.ends_with("_test.cpp")
            || n.ends_with("_test.cxx")
            || n.ends_with(".test.ts")
            || n.ends_with(".test.tsx")
            || n.ends_with(".spec.ts")
            || n.ends_with(".spec.tsx")
            || n.ends_with(".test.js")
            || n.ends_with(".test.jsx")
            || n.ends_with(".spec.js")
            || n.ends_with(".spec.jsx")
            || n.ends_with(".test.mjs")
            || n.ends_with(".spec.mjs")
            || n.ends_with("Test.java")
            || n.ends_with("Tests.java")
            || n.ends_with("IT.java")
            || n.starts_with("test_")
    })
}

fn is_focused(path: &Path, focus_files: &[PathBuf]) -> bool {
    focus_files
        .iter()
        .any(|f| !f.as_os_str().is_empty() && (path == f.as_path() || path.ends_with(f)))
}

#[cfg(test)]
mod tests {
    use super::*;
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
    fn pagerank_prioritizes_central_types_and_focus_files() {
        let dir = TempDir::new().unwrap();
        write_fixture(
            dir.path(),
            "src/core.rs",
            "pub trait Engine { fn step(&self); }\npub struct Config { pub id: u32 }\n",
        );
        write_fixture(
            dir.path(),
            "src/worker_a.rs",
            "use crate::core::{Engine, Config};\npub fn run_a(e: &dyn Engine, c: &Config) { e.step(); }\n",
        );
        write_fixture(
            dir.path(),
            "src/worker_b.rs",
            "use crate::core::{Engine, Config};\npub fn run_b(e: &dyn Engine, c: &Config) { e.step(); }\n",
        );
        write_fixture(
            dir.path(),
            "src/leaf.rs",
            "pub fn isolated_helper() -> usize { 42 }\n",
        );

        let index = CodeIndex::build(dir.path()).unwrap();
        let map = build_repo_map(&index, &RepoMapOptions::default());

        assert_eq!(map.ranked_files[0].path, Path::new("src/core.rs"));
        assert!(map.content.contains("src/core.rs:"));
        assert!(map.content.contains("pub trait Engine [L1]"));
        assert!(map.estimated_tokens <= DEFAULT_REPO_MAP_TOKENS);

        // Boosting `src/leaf.rs` via focus_files raises its score above unreferenced peers.
        let focused = build_repo_map(
            &index,
            &RepoMapOptions {
                max_tokens: 1500,
                focus_files: vec![PathBuf::from("src/leaf.rs")],
            },
        );
        let leaf_pos = focused
            .ranked_files
            .iter()
            .position(|f| f.path == Path::new("src/leaf.rs"))
            .unwrap();
        let worker_pos = focused
            .ranked_files
            .iter()
            .position(|f| f.path == Path::new("src/worker_a.rs"))
            .unwrap();
        assert!(leaf_pos < worker_pos, "{:?}", focused.ranked_files);
    }

    use capy_core::config::DEFAULT_REPO_MAP_TOKENS;

    #[test]
    fn repo_map_on_agent_capy_respects_budget_ranks_core_traits_and_is_deterministic() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let index = CodeIndex::build(repo_root).unwrap();

        let opts = RepoMapOptions {
            max_tokens: 1_500,
            focus_files: Vec::new(),
        };
        let map1 = build_repo_map(&index, &opts);
        let map2 = build_repo_map(&index, &opts);

        // 100% deterministic across both cached and uncached PageRank runs.
        assert_eq!(map1.content, map2.content);
        assert_eq!(map1.estimated_tokens, map2.estimated_tokens);
        assert_eq!(
            rank_files_uncached(&index, &[]),
            rank_files_uncached(&index, &[])
        );

        // Strictly under configured token budget.
        assert!(map1.estimated_tokens > 0);
        assert!(
            map1.estimated_tokens <= 1_500,
            "repo map used {} tokens (max 1500)",
            map1.estimated_tokens
        );
        assert_eq!(estimate_str_tokens(&map1.content), map1.estimated_tokens);

        // Core capy-core files rank well ahead of leaf integration tests.
        let pos = |rel: &str| {
            map1.ranked_files
                .iter()
                .position(|r| r.path == Path::new(rel))
                .unwrap_or_else(|| panic!("missing {rel} from ranked_files"))
        };
        for core_file in [
            "crates/capy-core/src/tool.rs",
            "crates/capy-core/src/config.rs",
            "crates/capy-core/src/session.rs",
            "crates/capy-core/src/provider.rs",
        ] {
            let p = pos(core_file);
            assert!(
                p < 20,
                "expected core file {core_file} in top 20, got rank {p}"
            );
        }
        let policy_pos = pos("crates/capy-core/src/policy.rs");
        let leaf_test_pos = pos("tests/agent_integration.rs");
        assert!(
            policy_pos < leaf_test_pos,
            "expected policy.rs ({policy_pos}) ahead of tests/agent_integration.rs ({leaf_test_pos})"
        );

        // Strict tiny budget never overflows.
        let tiny = build_repo_map(
            &index,
            &RepoMapOptions {
                max_tokens: 120,
                focus_files: Vec::new(),
            },
        );
        assert!(tiny.estimated_tokens <= 120);
    }

    #[test]
    fn pagerank_edge_cases_rust_trait_methods_go_consts_and_empty_focus() {
        // Empty repo and zero budget produce clean empty maps.
        let empty = TempDir::new().unwrap();
        let empty_idx = CodeIndex::build(empty.path()).unwrap();
        let empty_map = build_repo_map(&empty_idx, &RepoMapOptions::default());
        assert!(empty_map.content.is_empty());
        assert_eq!(empty_map.files_total, 0);

        // Rust trait method and Go const must contribute graph weight (not dropped as private Rust).
        let dir = TempDir::new().unwrap();
        write_fixture(
            dir.path(),
            "src/traits.rs",
            "pub trait T { fn dispatch_custom(&self); }\n",
        );
        write_fixture(
            dir.path(),
            "src/caller.rs",
            "pub fn call(x: &dyn crate::traits::T) { x.dispatch_custom(); }\n",
        );
        write_fixture(dir.path(), "src/leaf.rs", "pub fn unrelated() {}\n");
        write_fixture(
            dir.path(),
            "pkg/consts.go",
            "package pkg\nconst MagicLimit = 42\n",
        );
        write_fixture(
            dir.path(),
            "pkg/use.go",
            "package pkg\nfunc Use() int { return MagicLimit }\n",
        );

        let idx = CodeIndex::build(dir.path()).unwrap();
        let ranks = rank_files(&idx, &[PathBuf::from("")]);
        let pos = |p: &str| ranks.iter().position(|r| r.path == Path::new(p)).unwrap();
        assert!(pos("src/traits.rs") < pos("src/leaf.rs"), "{ranks:?}");
        assert!(pos("pkg/consts.go") < pos("src/leaf.rs"), "{ranks:?}");

        let zero = build_repo_map(
            &idx,
            &RepoMapOptions {
                max_tokens: 0,
                focus_files: Vec::new(),
            },
        );
        assert!(zero.content.is_empty());
    }

    #[test]
    fn cached_base_rank_invalidates_on_refresh_file_and_remove_dir_prefix() {
        let dir = TempDir::new().unwrap();
        write_fixture(dir.path(), "src/a.rs", "pub struct Alpha;\n");
        let mut idx = CodeIndex::build(dir.path()).unwrap();
        let r0 = rank_files(&idx, &[]);
        assert_eq!(r0.len(), 1);

        // Adding a new file via refresh_file invalidates cached_base_rank.
        write_fixture(
            dir.path(),
            "src/sub/b.rs",
            "pub fn use_alpha(_: Alpha) {}\n",
        );
        assert!(idx.refresh_file(Path::new("src/sub/b.rs")).unwrap());
        let r1 = rank_files(&idx, &[]);
        assert_eq!(r1.len(), 2);

        // Removing the directory via remove_dir_prefix invalidates cached_base_rank.
        assert!(idx.remove_dir_prefix(Path::new("src/sub")));
        let r2 = rank_files(&idx, &[]);
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].path, Path::new("src/a.rs"));
    }
}

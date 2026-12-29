use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const SPLIT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum SplitError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML at {path}: {message}")]
    Toml { path: PathBuf, message: String },
    #[error("split integrity violation: {0}")]
    Violation(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitTaskEntry {
    pub name: String,
    pub sha256: String,
    pub repo_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SplitManifest {
    pub schema_version: u32,
    pub train_dir: String,
    pub held_out_dir: String,
    pub train: Vec<SplitTaskEntry>,
    pub held_out: Vec<SplitTaskEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitVerification {
    pub train_count: usize,
    pub held_out_count: usize,
    pub train_task_names: Vec<String>,
}

#[derive(Deserialize)]
struct MinimalTaskManifest {
    name: String,
}

fn should_skip_dir_name(name: &str) -> bool {
    matches!(
        name,
        "target" | ".git" | "__pycache__" | ".pytest_cache" | ".DS_Store" | "node_modules"
    )
}

/// Deterministically SHA-256 hashes all non-ignored files under `root`.
pub fn hash_directory_deterministic(root: &Path) -> Result<String, SplitError> {
    if !root.is_dir() {
        return Err(SplitError::Violation(format!(
            "directory does not exist: {}",
            root.display()
        )));
    }
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    collect_files(root, root, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut hasher = Sha256::new();
    for (rel, full) in files {
        let bytes = fs::read(&full).map_err(|source| SplitError::Io { path: full, source })?;
        hasher.update(rel.as_bytes());
        hasher.update([0u8]);
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
        hasher.update([0xffu8]);
    }
    Ok(hex_lower(&hasher.finalize()))
}

fn collect_files(
    base: &Path,
    dir: &Path,
    out: &mut Vec<(String, PathBuf)>,
) -> Result<(), SplitError> {
    let entries = fs::read_dir(dir).map_err(|source| SplitError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| SplitError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if should_skip_dir_name(&name_str) {
            continue;
        }
        let path = entry.path();
        let ty = entry.file_type().map_err(|source| SplitError::Io {
            path: path.clone(),
            source,
        })?;
        if ty.is_symlink() {
            return Err(SplitError::Violation(format!(
                "symlink not allowed inside eval split directory: {}",
                path.display()
            )));
        }
        if ty.is_dir() {
            collect_files(base, &path, out)?;
        } else if ty.is_file() {
            let rel = path
                .strip_prefix(base)
                .unwrap_or(&path)
                .to_string_lossy()
                .replace('\\', "/");
            out.push((rel, path));
        }
    }
    Ok(())
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Scans a suite directory (`train/` or `held-out/`) and computes deterministic content hashes
/// for every task subdirectory containing `task.toml`.
pub fn scan_split_dir(suite_dir: &Path) -> Result<Vec<SplitTaskEntry>, SplitError> {
    if !suite_dir.is_dir() {
        return Err(SplitError::Violation(format!(
            "split directory not found: {}",
            suite_dir.display()
        )));
    }
    let mut entries = Vec::new();
    let mut seen_names = BTreeSet::new();

    for item in fs::read_dir(suite_dir).map_err(|source| SplitError::Io {
        path: suite_dir.to_path_buf(),
        source,
    })? {
        let item = item.map_err(|source| SplitError::Io {
            path: suite_dir.to_path_buf(),
            source,
        })?;
        let dir = item.path();
        let item_ty = item.file_type().map_err(|source| SplitError::Io {
            path: dir.clone(),
            source,
        })?;
        if item_ty.is_symlink() {
            return Err(SplitError::Violation(format!(
                "symlink not allowed inside eval split directory: {}",
                dir.display()
            )));
        }
        if !item_ty.is_dir() {
            continue;
        }
        let manifest_path = dir.join("task.toml");
        let manifest_meta = match fs::symlink_metadata(&manifest_path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(source) => {
                return Err(SplitError::Io {
                    path: manifest_path,
                    source,
                });
            }
        };
        if manifest_meta.file_type().is_symlink() {
            return Err(SplitError::Violation(format!(
                "symlink not allowed for task manifest: {}",
                manifest_path.display()
            )));
        }
        if !manifest_meta.is_file() {
            continue;
        }
        let raw = fs::read_to_string(&manifest_path).map_err(|source| SplitError::Io {
            path: manifest_path.clone(),
            source,
        })?;
        let parsed: MinimalTaskManifest = toml::from_str(&raw).map_err(|e| SplitError::Toml {
            path: manifest_path,
            message: e.to_string(),
        })?;
        if !seen_names.insert(parsed.name.clone()) {
            return Err(SplitError::Violation(format!(
                "duplicate task ID `{}` inside {}",
                parsed.name,
                suite_dir.display()
            )));
        }
        let sha256 = hash_directory_deterministic(&dir)?;
        let repo_dir = dir.join("repo");
        let repo_sha256 = hash_directory_deterministic(&repo_dir)?;
        entries.push(SplitTaskEntry {
            name: parsed.name,
            sha256,
            repo_sha256,
        });
    }

    entries.sort_by(|a, b| a.name.cmp(&b.name));
    if entries.is_empty() {
        return Err(SplitError::Violation(format!(
            "no eval tasks found in {}",
            suite_dir.display()
        )));
    }
    Ok(entries)
}

fn canonical_or_abs(path: &Path) -> PathBuf {
    fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

fn ensure_disjoint_paths(
    a: &Path,
    b: &Path,
    label_a: &str,
    label_b: &str,
) -> Result<(), SplitError> {
    let ca = canonical_or_abs(a);
    let cb = canonical_or_abs(b);
    if ca == cb || ca.starts_with(&cb) || cb.starts_with(&ca) {
        return Err(SplitError::Violation(format!(
            "{label_a} ({}) overlaps {label_b} ({})",
            a.display(),
            b.display()
        )));
    }
    Ok(())
}

/// Checks that two sets of split entries have zero overlap by task ID, full task SHA-256,
/// or `repo/` content SHA-256.
pub fn assert_disjoint_entries(
    train: &[SplitTaskEntry],
    held_out: &[SplitTaskEntry],
) -> Result<(), SplitError> {
    let held_names: BTreeSet<&str> = held_out.iter().map(|e| e.name.as_str()).collect();
    let held_hashes: BTreeMap<&str, &str> = held_out
        .iter()
        .map(|e| (e.sha256.as_str(), e.name.as_str()))
        .collect();
    let held_repo_hashes: BTreeMap<&str, &str> = held_out
        .iter()
        .map(|e| (e.repo_sha256.as_str(), e.name.as_str()))
        .collect();

    for entry in train {
        if held_names.contains(entry.name.as_str()) {
            return Err(SplitError::Violation(format!(
                "task ID `{}` appears in both train and held-out",
                entry.name
            )));
        }
        if let Some(other) = held_hashes.get(entry.sha256.as_str()) {
            return Err(SplitError::Violation(format!(
                "train task `{}` has identical content hash to held-out task `{other}`",
                entry.name
            )));
        }
        if let Some(other) = held_repo_hashes.get(entry.repo_sha256.as_str()) {
            return Err(SplitError::Violation(format!(
                "train task `{}` has identical repo/ fixture hash to held-out task `{other}`",
                entry.name
            )));
        }
    }
    Ok(())
}

/// Generates a fresh `SplitManifest` after validating that `train_dir` and `held_out_dir`
/// are strictly disjoint by path, task ID, and fixture content hashes.
pub fn generate_manifest(
    train_dir: &Path,
    held_out_dir: &Path,
    train_rel: &str,
    held_out_rel: &str,
) -> Result<SplitManifest, SplitError> {
    ensure_disjoint_paths(train_dir, held_out_dir, "train_dir", "held_out_dir")?;
    let train = scan_split_dir(train_dir)?;
    let held_out = scan_split_dir(held_out_dir)?;
    assert_disjoint_entries(&train, &held_out)?;
    Ok(SplitManifest {
        schema_version: SPLIT_SCHEMA_VERSION,
        train_dir: train_rel.to_string(),
        held_out_dir: held_out_rel.to_string(),
        train,
        held_out,
    })
}

pub fn load_manifest(path: &Path) -> Result<SplitManifest, SplitError> {
    let raw = fs::read_to_string(path).map_err(|source| SplitError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let manifest: SplitManifest = toml::from_str(&raw).map_err(|e| SplitError::Toml {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    if manifest.schema_version != SPLIT_SCHEMA_VERSION {
        return Err(SplitError::Violation(format!(
            "unsupported split manifest schema_version {} (expected {SPLIT_SCHEMA_VERSION})",
            manifest.schema_version
        )));
    }
    Ok(manifest)
}

/// Verifies `evals/split.toml` against live directories on disk and (optionally) guards a
/// requested `--train` directory for `capy-eval tune` so tuning can never read or overlap
/// `held-out/`.
pub fn verify_split(
    manifest_path: &Path,
    repo_root: &Path,
    requested_train_dir: Option<&Path>,
) -> Result<SplitVerification, SplitError> {
    let manifest = load_manifest(manifest_path)?;
    assert_disjoint_entries(&manifest.train, &manifest.held_out)?;

    let manifest_train_dir = resolve_against(repo_root, Path::new(&manifest.train_dir));
    let manifest_held_out_dir = resolve_against(repo_root, Path::new(&manifest.held_out_dir));
    ensure_disjoint_paths(
        &manifest_train_dir,
        &manifest_held_out_dir,
        "train_dir",
        "held_out_dir",
    )?;

    let live_train = scan_split_dir(&manifest_train_dir)?;
    let live_held_out = scan_split_dir(&manifest_held_out_dir)?;
    assert_disjoint_entries(&live_train, &live_held_out)?;

    verify_matches_manifest("train", &manifest.train, &live_train)?;
    verify_matches_manifest("held-out", &manifest.held_out, &live_held_out)?;

    if let Some(req_train) = requested_train_dir {
        let req_abs = resolve_against(repo_root, req_train);
        ensure_disjoint_paths(&req_abs, &manifest_held_out_dir, "--train", "held_out_dir")?;
        let req_entries = scan_split_dir(&req_abs)?;
        assert_disjoint_entries(&req_entries, &live_held_out)?;
        assert_disjoint_entries(&req_entries, &manifest.held_out)?;
    }

    Ok(SplitVerification {
        train_count: live_train.len(),
        held_out_count: live_held_out.len(),
        train_task_names: live_train.into_iter().map(|e| e.name).collect(),
    })
}

fn resolve_against(base: &Path, path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        base.join(path)
    }
}

fn verify_matches_manifest(
    label: &str,
    expected: &[SplitTaskEntry],
    actual: &[SplitTaskEntry],
) -> Result<(), SplitError> {
    let mut exp_map: BTreeMap<&str, &SplitTaskEntry> = BTreeMap::new();
    for entry in expected {
        if exp_map.insert(entry.name.as_str(), entry).is_some() {
            return Err(SplitError::Violation(format!(
                "duplicate {label} task `{}` in split manifest",
                entry.name
            )));
        }
    }
    let act_map: BTreeMap<&str, &SplitTaskEntry> =
        actual.iter().map(|e| (e.name.as_str(), e)).collect();

    for (name, exp) in &exp_map {
        match act_map.get(name) {
            None => {
                return Err(SplitError::Violation(format!(
                    "{label} task `{name}` listed in split manifest is missing on disk"
                )));
            }
            Some(act) => {
                if act.sha256 != exp.sha256 || act.repo_sha256 != exp.repo_sha256 {
                    return Err(SplitError::Violation(format!(
                        "{label} task `{name}` content hash drifted from split manifest (run `capy-eval split-verify --write` if intentional)"
                    )));
                }
            }
        }
    }
    for name in act_map.keys() {
        if !exp_map.contains_key(name) {
            return Err(SplitError::Violation(format!(
                "untracked {label} task `{name}` on disk is not recorded in split manifest"
            )));
        }
    }
    Ok(())
}

/// Collects task IDs and non-generic fixture file stems from a training suite directory
/// for lexical leak detection in candidate `TuningOverlay`s.
pub fn collect_train_leak_tokens(train_dir: &Path) -> Result<Vec<String>, SplitError> {
    if !train_dir.is_dir() {
        return Err(SplitError::Violation(format!(
            "train directory not found: {}",
            train_dir.display()
        )));
    }
    const GENERIC_STEMS: &[&str] = &[
        "lib", "main", "mod", "cargo", "readme", "init", "__init__", "test", "tests", "task",
        "utils", "util", "types", "error", "errors", "config", "cli", "app", "core", "model",
        "models",
    ];
    let mut tokens = BTreeSet::new();

    for item in fs::read_dir(train_dir).map_err(|source| SplitError::Io {
        path: train_dir.to_path_buf(),
        source,
    })? {
        let item = item.map_err(|source| SplitError::Io {
            path: train_dir.to_path_buf(),
            source,
        })?;
        let dir = item.path();
        if !dir.is_dir() || !dir.join("task.toml").is_file() {
            continue;
        }
        if let Ok(raw) = fs::read_to_string(dir.join("task.toml"))
            && let Ok(parsed) = toml::from_str::<MinimalTaskManifest>(&raw)
            && parsed.name.len() >= 4
        {
            tokens.insert(parsed.name.to_ascii_lowercase());
        }
        let repo = dir.join("repo");
        if repo.is_dir() {
            let mut files = Vec::new();
            collect_files(&repo, &repo, &mut files)?;
            for (rel, _) in files {
                let fname = Path::new(&rel)
                    .file_name()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                let stem = Path::new(&rel)
                    .file_stem()
                    .map(|s| s.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if stem.len() >= 5 && !GENERIC_STEMS.contains(&stem.as_str()) {
                    tokens.insert(fname);
                    // Only blacklist bare stems when compound (e.g. `token_bucket`),
                    // avoiding false positives on everyday English words like `runner`,
                    // `version`, `range`, `entry`, `cache`, or `parser`.
                    if (stem.contains('_') || stem.contains('-')) && !stem.starts_with("test_") {
                        tokens.insert(stem);
                    }
                }
            }
        }
    }

    Ok(tokens.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn make_task(parent: &Path, dir_name: &str, task_name: &str, code: &str) {
        let dir = parent.join(dir_name);
        fs::create_dir_all(dir.join("repo/src")).unwrap();
        fs::write(
            dir.join("task.toml"),
            format!("name = \"{task_name}\"\nprompt = \"fix\"\n"),
        )
        .unwrap();
        fs::write(dir.join("repo/src/lib.rs"), code).unwrap();
    }

    #[test]
    fn generates_and_verifies_clean_disjoint_split() {
        let root = TempDir::new().unwrap();
        let train = root.path().join("evals/train");
        let held = root.path().join("evals/held-out");
        make_task(&train, "t1", "task-alpha", "pub fn a() -> i32 { 1 }\n");
        make_task(&held, "h1", "task-beta", "pub fn b() -> i32 { 2 }\n");

        let manifest = generate_manifest(&train, &held, "evals/train", "evals/held-out").unwrap();
        let manifest_path = root.path().join("evals/split.toml");
        fs::write(&manifest_path, toml::to_string_pretty(&manifest).unwrap()).unwrap();

        let v = verify_split(&manifest_path, root.path(), Some(&train)).unwrap();
        assert_eq!(v.train_count, 1);
        assert_eq!(v.held_out_count, 1);
        assert_eq!(v.train_task_names, vec!["task-alpha"]);
    }

    #[test]
    fn rejects_duplicate_task_id_or_duplicate_repo_hash() {
        let root = TempDir::new().unwrap();
        let train = root.path().join("train");
        let held = root.path().join("held-out");

        // Same task ID
        make_task(&train, "t1", "shared-id", "fn a() {}");
        make_task(&held, "h1", "shared-id", "fn b() {}");
        let err = generate_manifest(&train, &held, "train", "held-out").unwrap_err();
        assert!(err.to_string().contains("shared-id"), "{err}");

        // Different task ID, identical repo/ content
        let root2 = TempDir::new().unwrap();
        let train2 = root2.path().join("train");
        let held2 = root2.path().join("held-out");
        make_task(&train2, "t1", "task-one", "fn identical() {}");
        make_task(&held2, "h1", "task-two", "fn identical() {}");
        let err2 = generate_manifest(&train2, &held2, "train", "held-out").unwrap_err();
        assert!(err2.to_string().contains("identical repo/"), "{err2}");
    }

    #[test]
    fn rejects_tune_pointing_at_held_out_or_drifted_manifest() {
        let root = TempDir::new().unwrap();
        let train = root.path().join("evals/train");
        let held = root.path().join("evals/held-out");
        make_task(&train, "t1", "task-alpha", "fn a() {}");
        make_task(&held, "h1", "task-beta", "fn b() {}");

        let manifest = generate_manifest(&train, &held, "evals/train", "evals/held-out").unwrap();
        let manifest_path = root.path().join("evals/split.toml");
        fs::write(&manifest_path, toml::to_string_pretty(&manifest).unwrap()).unwrap();

        // Trying to pass held-out as --train must fail loudly
        let err = verify_split(&manifest_path, root.path(), Some(&held)).unwrap_err();
        assert!(err.to_string().contains("overlaps"), "{err}");

        // Tampering with a file causes hash drift failure
        fs::write(held.join("h1/repo/src/lib.rs"), "fn tampered() {}").unwrap();
        let drift = verify_split(&manifest_path, root.path(), Some(&train)).unwrap_err();
        assert!(drift.to_string().contains("drifted"), "{drift}");
    }

    #[test]
    fn collects_non_generic_train_leak_tokens() {
        let root = TempDir::new().unwrap();
        let train = root.path().join("train");
        let dir = train.join("rate-limiter");
        fs::create_dir_all(dir.join("repo/src")).unwrap();
        fs::write(
            dir.join("task.toml"),
            "name = \"rs-rate-limiter\"\nprompt = \"fix\"\n",
        )
        .unwrap();
        fs::write(dir.join("repo/src/lib.rs"), "").unwrap();
        fs::write(dir.join("repo/src/token_bucket.rs"), "").unwrap();
        fs::write(dir.join("repo/src/runner.py"), "").unwrap();
        fs::write(dir.join("repo/src/test_smoke.py"), "").unwrap();

        let tokens = collect_train_leak_tokens(&train).unwrap();
        assert!(
            tokens.contains(&"rs-rate-limiter".to_string()),
            "{tokens:?}"
        );
        assert!(
            tokens.contains(&"token_bucket.rs".to_string()),
            "{tokens:?}"
        );
        assert!(tokens.contains(&"token_bucket".to_string()), "{tokens:?}");
        assert!(tokens.contains(&"runner.py".to_string()), "{tokens:?}");
        assert!(!tokens.contains(&"runner".to_string()), "{tokens:?}");
        assert!(!tokens.contains(&"test_smoke".to_string()), "{tokens:?}");
        assert!(!tokens.contains(&"lib".to_string()), "{tokens:?}");
    }

    #[test]
    fn rejects_symlinks_and_duplicate_manifest_entries() {
        let root = TempDir::new().unwrap();
        let train = root.path().join("evals/train");
        let held = root.path().join("evals/held-out");
        make_task(&train, "t1", "task-alpha", "fn a() {}");
        make_task(&held, "h1", "task-beta", "fn b() {}");

        let mut manifest =
            generate_manifest(&train, &held, "evals/train", "evals/held-out").unwrap();
        // Duplicate entry in manifest must be rejected even if the second entry matches disk.
        let dup = manifest.held_out[0].clone();
        manifest.held_out.push(dup);
        let manifest_path = root.path().join("evals/split.toml");
        fs::write(&manifest_path, toml::to_string_pretty(&manifest).unwrap()).unwrap();
        let err = verify_split(&manifest_path, root.path(), None).unwrap_err();
        assert!(err.to_string().contains("duplicate"), "{err}");

        #[cfg(unix)]
        {
            let ext = root.path().join("external.rs");
            fs::write(&ext, "fn secret() {}").unwrap();
            std::os::unix::fs::symlink(&ext, held.join("h1/repo/src/link.rs")).unwrap();
            let sym_err =
                generate_manifest(&train, &held, "evals/train", "evals/held-out").unwrap_err();
            assert!(sym_err.to_string().contains("symlink"), "{sym_err}");
        }
    }
}

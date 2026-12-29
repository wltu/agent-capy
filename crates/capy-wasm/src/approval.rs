use crate::manifest::ToolScope;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const APPROVALS_FILE_NAME: &str = "wasm-approvals.toml";

#[derive(Debug, Default, Serialize, Deserialize)]
struct ApprovalsFile {
    #[serde(default)]
    global: BTreeMap<String, String>,
    #[serde(default)]
    projects: BTreeMap<String, BTreeMap<String, String>>,
}

#[derive(Debug, thiserror::Error)]
pub enum ApprovalError {
    #[error("could not determine user data directory for WASM approval store")]
    MissingDataDir,
    #[error("failed to read WASM approval store {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("failed to parse WASM approval store {path}: {message}")]
    Parse { path: PathBuf, message: String },
    #[error("failed to serialize WASM approval store: {0}")]
    Serialize(String),
    #[error("failed to write WASM approval store: {0}")]
    Write(String),
    #[error("failed to canonicalize project root {path}: {source}")]
    Canonicalize {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid --trust-wasm value `{0}`: expected `<name>=<64-hex-sha256>`")]
    InvalidTrustArg(String),
}

/// A parsed `--trust-wasm <name>=<sha256>` CLI grant for headless `-p` runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustedWasmGrant {
    pub name: String,
    pub sha256: String,
}

impl TrustedWasmGrant {
    pub fn parse(raw: &str) -> Result<Self, ApprovalError> {
        let Some((name, hash)) = raw.split_once('=') else {
            return Err(ApprovalError::InvalidTrustArg(raw.to_string()));
        };
        let name = name.trim();
        let hash = hash.trim().to_ascii_lowercase();
        if name.is_empty() || hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(ApprovalError::InvalidTrustArg(raw.to_string()));
        }
        Ok(Self {
            name: name.to_string(),
            sha256: hash,
        })
    }
}

/// User-side approval store (`$XDG_DATA_HOME/capy/wasm-approvals.toml`).
///
/// Repo-local tools are scoped by canonical project root so approving a tool
/// in repo A never silently trusts it in repo B.
#[derive(Debug, Clone)]
pub struct WasmApprovalStore {
    path: PathBuf,
}

impl WasmApprovalStore {
    pub fn default_store() -> Result<Self, ApprovalError> {
        let dir = capy_core::config::user_data_dir().ok_or(ApprovalError::MissingDataDir)?;
        Ok(Self {
            path: dir.join(APPROVALS_FILE_NAME),
        })
    }

    pub fn at_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_approved(
        &self,
        scope: &ToolScope,
        tool_name: &str,
        digest: &str,
    ) -> Result<bool, ApprovalError> {
        let data = self.load()?;
        let saved = match scope {
            ToolScope::Global => data.global.get(tool_name),
            ToolScope::Project(root) => {
                let key = canonical_project_key(root)?;
                data.projects.get(&key).and_then(|m| m.get(tool_name))
            }
        };
        Ok(saved.is_some_and(|s| s.eq_ignore_ascii_case(digest)))
    }

    pub fn record_approval(
        &self,
        scope: &ToolScope,
        tool_name: &str,
        digest: &str,
    ) -> Result<(), ApprovalError> {
        let mut data = self.load()?;
        match scope {
            ToolScope::Global => {
                data.global
                    .insert(tool_name.to_string(), digest.to_ascii_lowercase());
            }
            ToolScope::Project(root) => {
                let key = canonical_project_key(root)?;
                data.projects
                    .entry(key)
                    .or_default()
                    .insert(tool_name.to_string(), digest.to_ascii_lowercase());
            }
        }
        self.save(&data)
    }

    pub fn revoke(&self, scope: &ToolScope, tool_name: &str) -> Result<bool, ApprovalError> {
        let mut data = self.load()?;
        let removed = match scope {
            ToolScope::Global => data.global.remove(tool_name).is_some(),
            ToolScope::Project(root) => {
                let key = canonical_project_key(root)?;
                let removed = data
                    .projects
                    .get_mut(&key)
                    .and_then(|m| m.remove(tool_name))
                    .is_some();
                if data.projects.get(&key).is_some_and(BTreeMap::is_empty) {
                    data.projects.remove(&key);
                }
                removed
            }
        };
        if removed {
            self.save(&data)?;
        }
        Ok(removed)
    }

    fn load(&self) -> Result<ApprovalsFile, ApprovalError> {
        match fs::read_to_string(&self.path) {
            Ok(raw) => toml::from_str(&raw).map_err(|e| ApprovalError::Parse {
                path: self.path.clone(),
                message: e.to_string(),
            }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(ApprovalsFile::default()),
            Err(source) => Err(ApprovalError::Read {
                path: self.path.clone(),
                source,
            }),
        }
    }

    fn save(&self, data: &ApprovalsFile) -> Result<(), ApprovalError> {
        let mut body =
            toml::to_string_pretty(data).map_err(|e| ApprovalError::Serialize(e.to_string()))?;
        if !body.ends_with('\n') {
            body.push('\n');
        }
        capy_tools::write_atomic(&self.path, body.as_bytes())
            .map_err(|e| ApprovalError::Write(e.to_string()))
    }
}

/// Tracks `(scope_key, tool_name, digest)` triples declined during the current session
/// so hot-reload doesn't re-prompt on every turn unless the file changes.
#[derive(Debug, Default)]
pub struct SessionDeclines {
    declined: HashSet<(String, String, String)>,
}

impl SessionDeclines {
    pub fn record(&mut self, scope: &ToolScope, tool_name: &str, digest: &str) {
        self.declined.insert((
            scope_cache_key(scope),
            tool_name.to_string(),
            digest.to_ascii_lowercase(),
        ));
    }

    pub fn is_declined(&self, scope: &ToolScope, tool_name: &str, digest: &str) -> bool {
        self.declined.contains(&(
            scope_cache_key(scope),
            tool_name.to_string(),
            digest.to_ascii_lowercase(),
        ))
    }
}

fn scope_cache_key(scope: &ToolScope) -> String {
    match scope {
        ToolScope::Global => "global".to_string(),
        ToolScope::Project(root) => {
            canonical_project_key(root).unwrap_or_else(|_| root.to_string_lossy().into_owned())
        }
    }
}

fn canonical_project_key(project_root: &Path) -> Result<String, ApprovalError> {
    let canon = fs::canonicalize(project_root).map_err(|source| ApprovalError::Canonicalize {
        path: project_root.to_path_buf(),
        source,
    })?;
    Ok(canon.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn approvals_are_scoped_per_project_and_global() {
        let tmp = TempDir::new().unwrap();
        let repo_a = tmp.path().join("repo-a");
        let repo_b = tmp.path().join("repo-b");
        fs::create_dir_all(&repo_a).unwrap();
        fs::create_dir_all(&repo_b).unwrap();

        let store = WasmApprovalStore::at_path(tmp.path().join("wasm-approvals.toml"));
        let digest = "a".repeat(64);
        let scope_a = ToolScope::Project(repo_a);
        let scope_b = ToolScope::Project(repo_b);

        assert!(!store.is_approved(&scope_a, "scanner", &digest).unwrap());
        store.record_approval(&scope_a, "scanner", &digest).unwrap();

        assert!(store.is_approved(&scope_a, "scanner", &digest).unwrap());
        assert!(!store.is_approved(&scope_b, "scanner", &digest).unwrap());
        assert!(
            !store
                .is_approved(&ToolScope::Global, "scanner", &digest)
                .unwrap()
        );

        // Digest change invalidates approval.
        let digest_v2 = "b".repeat(64);
        assert!(!store.is_approved(&scope_a, "scanner", &digest_v2).unwrap());

        assert!(store.revoke(&scope_a, "scanner").unwrap());
        assert!(!store.is_approved(&scope_a, "scanner", &digest).unwrap());
    }

    #[test]
    fn parses_trust_wasm_grants() {
        let hex = "0123456789abcdef".repeat(4);
        let parsed = TrustedWasmGrant::parse(&format!("word-count={hex}")).unwrap();
        assert_eq!(parsed.name, "word-count");
        assert_eq!(parsed.sha256, hex);

        assert!(TrustedWasmGrant::parse("word-count").is_err());
        assert!(TrustedWasmGrant::parse("=abcd").is_err());
        assert!(TrustedWasmGrant::parse("word-count=nothex").is_err());
    }
}

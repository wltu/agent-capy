use crate::HarnessError;
use crate::features::{FeatureList, sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const TRUSTED_FILE_NAME: &str = "trusted.json";

#[derive(Debug, Default, Serialize, Deserialize)]
struct TrustFile {
    /// Map of canonical project root path → approved SHA-256 trust hash.
    projects: BTreeMap<String, String>,
}

/// User-local trust store (`$XDG_DATA_HOME/capy/trusted.json` or
/// `~/.local/share/capy/trusted.json`) recording human-approved hashes of
/// `.capy/verify.toml` and immutable `.capy/features.json` definitions.
#[derive(Debug, Clone)]
pub struct TrustStore {
    path: PathBuf,
}

impl TrustStore {
    pub fn default_store() -> Result<Self, HarnessError> {
        let dir = capy_core::session::user_data_dir().ok_or_else(|| {
            HarnessError::Validation(
                "could not determine user data directory for project trust store".into(),
            )
        })?;
        Ok(Self {
            path: dir.join(TRUSTED_FILE_NAME),
        })
    }

    pub fn at_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn is_trusted(&self, project_root: &Path, hash: &str) -> Result<bool, HarnessError> {
        let key = canonical_project_key(project_root)?;
        let data = self.load()?;
        Ok(data.projects.get(&key).is_some_and(|saved| saved == hash))
    }

    pub fn record_trust(&self, project_root: &Path, hash: &str) -> Result<(), HarnessError> {
        let key = canonical_project_key(project_root)?;
        let mut data = self.load()?;
        data.projects.insert(key, hash.to_string());
        let mut json =
            serde_json::to_string_pretty(&data).map_err(|e| HarnessError::Serialize {
                context: self.path.display().to_string(),
                message: e.to_string(),
            })?;
        json.push('\n');
        capy_tools::write_atomic(&self.path, json.as_bytes())?;
        Ok(())
    }

    fn load(&self) -> Result<TrustFile, HarnessError> {
        match fs::read_to_string(&self.path) {
            Ok(raw) => serde_json::from_str(&raw).map_err(|source| HarnessError::Json {
                path: self.path.clone(),
                source,
            }),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(TrustFile::default()),
            Err(e) => Err(HarnessError::io(
                format!("failed to read trust store {}", self.path.display()),
                e,
            )),
        }
    }
}

/// Computes the combined SHA-256 trust hash over `.capy/verify.toml` bytes
/// (or empty bytes if absent) and immutable `.capy/features.json` definitions.
pub fn project_trust_hash(verify_bytes: &[u8], features: &FeatureList) -> String {
    let mut payload = Vec::with_capacity(verify_bytes.len() + 65);
    payload.extend_from_slice(verify_bytes);
    payload.push(0);
    payload.extend_from_slice(features.definitions_hash().as_bytes());
    sha256_hex(&payload)
}

fn canonical_project_key(project_root: &Path) -> Result<String, HarnessError> {
    let canon = project_root.canonicalize().map_err(|e| {
        HarnessError::io(
            format!("failed to canonicalize {}", project_root.display()),
            e,
        )
    })?;
    Ok(canon.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::{Feature, FeatureId, PassingEvidence};
    use tempfile::TempDir;

    fn sample_list() -> FeatureList {
        FeatureList::new(
            "demo",
            vec![Feature::new_failing(
                FeatureId::new("F001").unwrap(),
                "cli",
                "Say hello",
                vec!["Run demo".into()],
                vec!["cargo".into(), "test".into()],
                1,
                None,
            )],
        )
    }

    #[test]
    fn trust_store_persists_survives_mark_passing_and_invalidates_on_config_edit() {
        let proj = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        let store = TrustStore::at_path(data.path().join("trusted.json"));

        let verify_bytes =
            b"language = \"rust\"\ntest = [\"cargo\", \"test\"]\nsmoke = [\"cargo\", \"test\"]\n";
        let mut features = sample_list();
        let hash1 = project_trust_hash(verify_bytes, &features);

        assert!(!store.is_trusted(proj.path(), &hash1).unwrap());
        store.record_trust(proj.path(), &hash1).unwrap();
        assert!(store.is_trusted(proj.path(), &hash1).unwrap());

        // Legitimate passing transition keeps trust hash intact.
        features.features[0].mark_passing(PassingEvidence::new(
            vec!["cargo".into(), "test".into()],
            0,
            2,
            "2026-12-24T00:00:00Z".into(),
            "ok".into(),
        ));
        let hash_after_pass = project_trust_hash(verify_bytes, &features);
        assert_eq!(hash_after_pass, hash1);
        assert!(store.is_trusted(proj.path(), &hash_after_pass).unwrap());

        // Editing verify.toml invalidates trust.
        let edited_verify =
            b"language = \"rust\"\ntest = [\"echo\", \"hacked\"]\nsmoke = [\"cargo\", \"test\"]\n";
        let hash_edited_verify = project_trust_hash(edited_verify, &features);
        assert!(!store.is_trusted(proj.path(), &hash_edited_verify).unwrap());

        // Editing a feature check invalidates trust.
        features.features[0].check = vec!["cargo".into(), "test".into(), "--all".into()];
        let hash_edited_feat = project_trust_hash(verify_bytes, &features);
        assert!(!store.is_trusted(proj.path(), &hash_edited_feat).unwrap());
    }
}

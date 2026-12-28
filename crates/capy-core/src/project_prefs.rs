use crate::config::{AppConfig, ConfigError, ProviderKind, user_data_dir};
use crate::session;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

const PROJECTS_DIR_NAME: &str = "projects";

/// Per-folder user preferences stored outside the repository at
/// `$XDG_DATA_HOME/capy/projects/<project-key>.toml`.
///
/// Storing folder-scoped `/model` selections here keeps `git status` clean and
/// preserves the security invariant that an untrusted repo's `.capy/config.toml`
/// can never switch providers or paid models.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProjectPrefs {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<ProviderKind>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

impl ProjectPrefs {
    pub fn is_empty(&self) -> bool {
        self.provider.is_none() && self.model.is_none()
    }

    /// Applies per-folder preferences directly onto `cfg`, including model-only
    /// overrides against the active provider's `[providers.<active>].model`.
    pub fn apply_to(&self, cfg: &mut AppConfig) {
        if let Some(kind) = self.provider {
            cfg.provider = kind;
        }
        if let Some(trimmed) = self
            .model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            cfg.providers.get_mut(cfg.provider).model = Some(trimmed.to_string());
        }
    }
}

pub fn prefs_path_for(project_root: &Path) -> Option<PathBuf> {
    let base = user_data_dir()?;
    Some(prefs_path_in(&base, project_root))
}

pub fn prefs_path_in(data_dir: &Path, project_root: &Path) -> PathBuf {
    let key = session::project_key(project_root);
    data_dir.join(PROJECTS_DIR_NAME).join(format!("{key}.toml"))
}

pub fn load_for_project(project_root: &Path) -> Result<Option<ProjectPrefs>, ConfigError> {
    let Some(path) = prefs_path_for(project_root) else {
        return Ok(None);
    };
    load_from_path(&path)
}

pub fn load_from_path(path: &Path) -> Result<Option<ProjectPrefs>, ConfigError> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(ConfigError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    let parsed: ProjectPrefs = toml::from_str(&raw).map_err(|e| ConfigError::Parse {
        path: path.to_path_buf(),
        line: None,
        col: None,
        message: e.message().to_string(),
    })?;
    if parsed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(parsed))
    }
}

pub fn save_for_project(project_root: &Path, prefs: &ProjectPrefs) -> Result<PathBuf, ConfigError> {
    let path = prefs_path_for(project_root).ok_or_else(|| {
        ConfigError::Invalid("could not determine user data directory for project prefs".into())
    })?;
    save_to_path(&path, prefs)?;
    Ok(path)
}

pub fn save_to_path(path: &Path, prefs: &ProjectPrefs) -> Result<(), ConfigError> {
    let mut normalized = prefs.clone();
    if normalized.updated_at.is_none() {
        normalized.updated_at = Some(session::utc_now_rfc3339());
    }
    let mut body = toml::to_string_pretty(&normalized)
        .map_err(|e| ConfigError::Invalid(format!("failed to serialize project prefs: {e}")))?;
    if !body.ends_with('\n') {
        body.push('\n');
    }

    crate::write_file_atomic(path, body.as_bytes(), false).map_err(|source| ConfigError::Io {
        path: path.to_path_buf(),
        source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::AppConfig;
    use tempfile::TempDir;

    #[test]
    fn roundtrip_save_load_and_apply_partial() {
        let dir = TempDir::new().unwrap();
        let path = prefs_path_in(dir.path(), dir.path());
        let prefs = ProjectPrefs {
            provider: Some(ProviderKind::Anthropic),
            model: Some("claude-sonnet-4-6".into()),
            updated_at: None,
        };
        save_to_path(&path, &prefs).unwrap();

        let loaded = load_from_path(&path).unwrap().unwrap();
        assert_eq!(loaded.provider, Some(ProviderKind::Anthropic));
        assert_eq!(loaded.model.as_deref(), Some("claude-sonnet-4-6"));
        assert!(loaded.updated_at.is_some());

        let mut cfg = AppConfig::default();
        loaded.apply_to(&mut cfg);
        assert_eq!(cfg.provider, ProviderKind::Anthropic);
        assert_eq!(cfg.resolved_model(), Some("claude-sonnet-4-6"));

        // Model-only folder prefs override the active provider's configured model.
        let model_only = ProjectPrefs {
            provider: None,
            model: Some("claude-opus-4-6".into()),
            updated_at: None,
        };
        model_only.apply_to(&mut cfg);
        assert_eq!(cfg.provider, ProviderKind::Anthropic);
        assert_eq!(cfg.resolved_model(), Some("claude-opus-4-6"));
    }

    #[test]
    fn missing_file_returns_none() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("does-not-exist.toml");
        assert_eq!(load_from_path(&path).unwrap(), None);
    }
}

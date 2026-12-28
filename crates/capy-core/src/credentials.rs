use crate::config::{ProviderKind, user_config_dir};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const CREDENTIALS_FILE_NAME: &str = "credentials.toml";

/// User-only API key store persisted separately from `config.toml` at
/// `$XDG_CONFIG_HOME/capy/credentials.toml` (mode `0600` on Unix).
/// Environment variables always take precedence over values stored here.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Credentials {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anthropic: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub openai: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gemini: Option<String>,
}

impl fmt::Debug for Credentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Credentials")
            .field("anthropic", &self.anthropic.as_ref().map(|_| "[REDACTED]"))
            .field("openai", &self.openai.as_ref().map(|_| "[REDACTED]"))
            .field("gemini", &self.gemini.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl Credentials {
    pub fn get(&self, kind: ProviderKind) -> Option<&str> {
        let raw = match kind {
            ProviderKind::Ollama | ProviderKind::CapyInfer => None,
            ProviderKind::Anthropic => self.anthropic.as_deref(),
            ProviderKind::OpenAi => self.openai.as_deref(),
            ProviderKind::Gemini => self.gemini.as_deref(),
        };
        raw.map(str::trim).filter(|s| !s.is_empty())
    }

    pub fn set(&mut self, kind: ProviderKind, value: Option<String>) {
        let cleaned = value.and_then(|v| {
            let t = v.trim();
            if t.is_empty() {
                None
            } else {
                Some(t.to_string())
            }
        });
        match kind {
            ProviderKind::Ollama | ProviderKind::CapyInfer => {}
            ProviderKind::Anthropic => self.anthropic = cleaned,
            ProviderKind::OpenAi => self.openai = cleaned,
            ProviderKind::Gemini => self.gemini = cleaned,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    EnvVar(&'static str),
    CredentialsFile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyStatus {
    NotRequired,
    FromEnv(&'static str),
    FromFile,
    Missing(&'static str),
}

impl KeyStatus {
    pub fn label(self) -> String {
        match self {
            Self::NotRequired => "no key needed".into(),
            Self::FromEnv(var) => format!("set via ${var}"),
            Self::FromFile => "saved in credentials.toml".into(),
            Self::Missing(var) => format!("missing (set in /setup or ${var})"),
        }
    }
}

pub fn env_var_for(kind: ProviderKind) -> Option<&'static str> {
    match kind {
        ProviderKind::Ollama | ProviderKind::CapyInfer => None,
        ProviderKind::Anthropic => Some("ANTHROPIC_API_KEY"),
        ProviderKind::OpenAi => Some("OPENAI_API_KEY"),
        ProviderKind::Gemini => Some("GEMINI_API_KEY"),
    }
}

pub fn credentials_path() -> Option<PathBuf> {
    user_config_dir().map(|dir| dir.join(CREDENTIALS_FILE_NAME))
}

#[derive(Debug, thiserror::Error)]
pub enum CredentialsError {
    #[error("could not determine user config directory for credentials.toml")]
    NoConfigDir,
    #[error("failed to read/write credentials at {path}: {source}", path = path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid credentials file {path}: {message}", path = path.display())]
    Parse { path: PathBuf, message: String },
}

pub fn load_default() -> Result<Credentials, CredentialsError> {
    let Some(path) = credentials_path() else {
        return Ok(Credentials::default());
    };
    load_from_path(&path)
}

pub fn load_from_path(path: &Path) -> Result<Credentials, CredentialsError> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Credentials::default()),
        Err(source) => {
            return Err(CredentialsError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };
    toml::from_str::<Credentials>(&raw).map_err(|e| CredentialsError::Parse {
        path: path.to_path_buf(),
        message: e.message().to_string(),
    })
}

pub fn save_default(creds: &Credentials) -> Result<PathBuf, CredentialsError> {
    let path = credentials_path().ok_or(CredentialsError::NoConfigDir)?;
    save_to_path(&path, creds)?;
    Ok(path)
}

/// Atomically writes `credentials.toml` with restrictive `0600` permissions on Unix
/// set on file creation (before writing secret bytes).
pub fn save_to_path(path: &Path, creds: &Credentials) -> Result<(), CredentialsError> {
    let mut normalized = Credentials::default();
    normalized.set(
        ProviderKind::Anthropic,
        creds.get(ProviderKind::Anthropic).map(ToString::to_string),
    );
    normalized.set(
        ProviderKind::OpenAi,
        creds.get(ProviderKind::OpenAi).map(ToString::to_string),
    );
    normalized.set(
        ProviderKind::Gemini,
        creds.get(ProviderKind::Gemini).map(ToString::to_string),
    );

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|source| CredentialsError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }

    let mut content = String::from(
        "# Managed by capy (/setup). Keep this file private (mode 0600) and out of git.\n\
         # Environment variables (ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY) take priority.\n",
    );
    let body = toml::to_string_pretty(&normalized).map_err(|e| CredentialsError::Parse {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    if !body.trim().is_empty() {
        content.push('\n');
        content.push_str(&body);
    }

    crate::write_file_atomic(path, content.as_bytes(), true).map_err(|source| {
        CredentialsError::Io {
            path: path.to_path_buf(),
            source,
        }
    })
}

/// Resolves an API key for `kind` with precedence: environment variable > `credentials.toml`.
pub fn resolve_api_key(kind: ProviderKind) -> Option<(String, KeySource)> {
    let env_var = env_var_for(kind)?;
    if let Ok(val) = std::env::var(env_var) {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.to_string(), KeySource::EnvVar(env_var)));
        }
    }
    let creds = load_default().ok()?;
    creds
        .get(kind)
        .map(|k| (k.to_string(), KeySource::CredentialsFile))
}

pub fn resolve_api_key_from(
    kind: ProviderKind,
    env_val: Option<String>,
    creds: &Credentials,
) -> Option<(String, KeySource)> {
    let env_var = env_var_for(kind)?;
    if let Some(val) = env_val {
        let trimmed = val.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.to_string(), KeySource::EnvVar(env_var)));
        }
    }
    creds
        .get(kind)
        .map(|k| (k.to_string(), KeySource::CredentialsFile))
}

pub fn api_key_status(kind: ProviderKind) -> KeyStatus {
    let Some(env_var) = env_var_for(kind) else {
        return KeyStatus::NotRequired;
    };
    if let Ok(val) = std::env::var(env_var)
        && !val.trim().is_empty()
    {
        return KeyStatus::FromEnv(env_var);
    }
    match load_default().ok().and_then(|c| c.get(kind).map(|_| ())) {
        Some(()) => KeyStatus::FromFile,
        None => KeyStatus::Missing(env_var),
    }
}

pub fn api_key_status_from(
    kind: ProviderKind,
    env_val: Option<String>,
    creds: &Credentials,
) -> KeyStatus {
    let Some(env_var) = env_var_for(kind) else {
        return KeyStatus::NotRequired;
    };
    match resolve_api_key_from(kind, env_val, creds) {
        Some((_, KeySource::EnvVar(var))) => KeyStatus::FromEnv(var),
        Some((_, KeySource::CredentialsFile)) => KeyStatus::FromFile,
        None => KeyStatus::Missing(env_var),
    }
}

/// Returns a masked representation suitable for display in `/setup`, e.g. `sk-a••••1234`.
pub fn mask_secret(secret: &str) -> String {
    let trimmed = secret.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() <= 8 {
        return "•".repeat(chars.len().max(4));
    }
    let head: String = chars[..4].iter().collect();
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("{head}••••{tail}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn debug_redacts_all_api_keys() {
        let creds = Credentials {
            anthropic: Some("sk-ant-secret-123".into()),
            openai: Some("sk-openai-secret-456".into()),
            gemini: Some("AIza-secret-789".into()),
        };
        let dbg = format!("{creds:?}");
        assert!(!dbg.contains("secret"));
        assert!(dbg.contains("[REDACTED]"));
    }

    #[test]
    fn save_and_load_roundtrip_with_0600_permissions() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("capy").join("credentials.toml");
        let creds = Credentials {
            anthropic: Some("  sk-ant-test-key  ".into()),
            openai: Some("   ".into()),
            gemini: Some("AIzaTestKey".into()),
        };
        save_to_path(&path, &creds).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "credentials.toml must be mode 0600");
        }

        let loaded = load_from_path(&path).unwrap();
        assert_eq!(loaded.get(ProviderKind::Anthropic), Some("sk-ant-test-key"));
        assert_eq!(loaded.get(ProviderKind::OpenAi), None);
        assert_eq!(loaded.get(ProviderKind::Gemini), Some("AIzaTestKey"));
    }

    #[test]
    fn env_var_always_overrides_credentials_file() {
        let creds = Credentials {
            anthropic: Some("file-key".into()),
            ..Credentials::default()
        };
        assert_eq!(
            resolve_api_key_from(ProviderKind::Anthropic, Some("env-key".into()), &creds),
            Some(("env-key".into(), KeySource::EnvVar("ANTHROPIC_API_KEY")))
        );
        assert_eq!(
            resolve_api_key_from(ProviderKind::Anthropic, Some("   ".into()), &creds),
            Some(("file-key".into(), KeySource::CredentialsFile))
        );
        assert_eq!(
            api_key_status_from(ProviderKind::Anthropic, None, &creds),
            KeyStatus::FromFile
        );
        assert_eq!(
            api_key_status_from(ProviderKind::OpenAi, None, &creds),
            KeyStatus::Missing("OPENAI_API_KEY")
        );
        assert_eq!(
            api_key_status_from(ProviderKind::Ollama, None, &creds),
            KeyStatus::NotRequired
        );
    }

    #[test]
    fn mask_secret_hides_middle() {
        assert_eq!(mask_secret("sk-ant-1234567890abcd"), "sk-a••••abcd");
        assert_eq!(mask_secret("short"), "•••••");
        assert_eq!(mask_secret(""), "");
    }
}

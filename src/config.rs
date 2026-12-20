use serde::Deserialize;
use std::io;
use std::path::{Path, PathBuf};

const DEFAULT_ENDPOINT: &str = "http://localhost:11434/v1";
const DEFAULT_MAX_TURNS: u32 = 20;
const DEFAULT_SHOW_REASONING: bool = true;

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("can't read config {path}: {source}", path = path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{}", format_parse_error(path, *line, *col, message))]
    Parse {
        path: PathBuf,
        line: Option<usize>,
        col: Option<usize>,
        message: String,
    },
    #[error("invalid config: {0}")]
    Invalid(String),
}

fn format_parse_error(
    path: &Path,
    line: Option<usize>,
    col: Option<usize>,
    message: &str,
) -> String {
    match (line, col) {
        (Some(l), Some(c)) => format!("{}:{l}:{c}: {message}", path.display()),
        (Some(l), None) => format!("{}:{l}: {message}", path.display()),
        _ => format!("{}: {message}", path.display()),
    }
}

/// Permission rules stubbed for step 3.5.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionsConfig {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppConfig {
    pub endpoint: String,
    pub model: Option<String>,
    pub max_turns: u32,
    pub timeout_secs: u64,
    pub show_reasoning: bool,
    #[allow(dead_code)]
    pub permissions: PermissionsConfig,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            endpoint: DEFAULT_ENDPOINT.to_string(),
            model: None,
            max_turns: DEFAULT_MAX_TURNS,
            timeout_secs: crate::tools::DEFAULT_TIMEOUT.as_secs(),
            show_reasoning: DEFAULT_SHOW_REASONING,
            permissions: PermissionsConfig::default(),
        }
    }
}

/// Sparse config layer deserialized from a TOML file or CLI overrides.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialConfig {
    pub endpoint: Option<String>,
    pub model: Option<String>,
    pub max_turns: Option<u32>,
    pub timeout_secs: Option<u64>,
    pub show_reasoning: Option<bool>,
    pub permissions: Option<PermissionsConfig>,
}

impl AppConfig {
    pub fn apply(&mut self, layer: PartialConfig) {
        if let Some(endpoint) = layer.endpoint {
            self.endpoint = endpoint;
        }
        if let Some(model) = layer.model {
            self.model = Some(model);
        }
        if let Some(max_turns) = layer.max_turns {
            self.max_turns = max_turns;
        }
        if let Some(timeout_secs) = layer.timeout_secs {
            self.timeout_secs = timeout_secs;
        }
        if let Some(show_reasoning) = layer.show_reasoning {
            self.show_reasoning = show_reasoning;
        }
        if let Some(permissions) = layer.permissions {
            self.permissions = permissions;
        }
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.endpoint.trim().is_empty() {
            return Err(ConfigError::Invalid("endpoint must not be empty".into()));
        }
        match self.model.as_deref() {
            None => {
                return Err(ConfigError::Invalid(
                    "model is required (set `model` in config or pass --model)".into(),
                ));
            }
            Some(model) if model.trim().is_empty() => {
                return Err(ConfigError::Invalid("model must not be empty".into()));
            }
            Some(_) => {}
        }
        if self.max_turns == 0 {
            return Err(ConfigError::Invalid("max_turns must be at least 1".into()));
        }
        if self.timeout_secs == 0 {
            return Err(ConfigError::Invalid(
                "timeout_secs must be at least 1".into(),
            ));
        }
        Ok(())
    }
}

pub struct LoadedConfig {
    pub config: AppConfig,
    /// Set when a project `.capy/config.toml` file was loaded.
    pub project_file: Option<PathBuf>,
}

/// Returns `$XDG_CONFIG_HOME/capy`, falling back to `~/.config/capy` on all platforms.
pub fn user_config_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("capy"));
    }
    directories::BaseDirs::new().map(|dirs| dirs.home_dir().join(".config").join("capy"))
}

pub fn load(
    project_root: &Path,
    explicit_user_path: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    let project_path = project_root.join(".capy").join("config.toml");
    let default_user_path = user_config_dir().map(|dir| dir.join("config.toml"));
    let (user_path, user_required) = match explicit_user_path {
        Some(path) => (Some(path), true),
        None => (default_user_path.as_deref(), false),
    };
    load_with_requirement(user_path, user_required, Some(&project_path))
}

#[cfg(test)]
pub fn load_from(
    user_path: Option<&Path>,
    project_path: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    load_with_requirement(user_path, false, project_path)
}

fn load_with_requirement(
    user_path: Option<&Path>,
    user_required: bool,
    project_path: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    let mut config = AppConfig::default();

    if let Some(path) = user_path {
        match parse_file(path)? {
            Some(layer) => config.apply(layer),
            None if user_required => {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    source: io::Error::new(io::ErrorKind::NotFound, "config file not found"),
                });
            }
            None => {}
        }
    }

    let mut project_file = None;
    if let Some(path) = project_path
        && let Some(layer) = parse_file(path)?
    {
        if layer.endpoint.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `endpoint` can only be set in user config or via --endpoint",
                path.display()
            )));
        }
        config.apply(layer);
        project_file = Some(path.to_path_buf());
    }

    Ok(LoadedConfig {
        config,
        project_file,
    })
}

fn parse_file(path: &Path) -> Result<Option<PartialConfig>, ConfigError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(ConfigError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };

    toml::from_str(&text).map(Some).map_err(|err| {
        let (line, col) = match err.span() {
            Some(span) => {
                let (l, c) = span_to_line_col(&text, span.start);
                (Some(l), Some(c))
            }
            None => (None, None),
        };
        ConfigError::Parse {
            path: path.to_path_buf(),
            line,
            col,
            message: err.message().to_string(),
        }
    })
}

fn span_to_line_col(src: &str, byte_offset: usize) -> (usize, usize) {
    let prefix = &src[..src.floor_char_boundary(byte_offset.min(src.len()))];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = match prefix.rfind('\n') {
        Some(pos) => prefix.len() - pos,
        None => prefix.len() + 1,
    };
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TempDir {
        root: PathBuf,
    }

    impl TempDir {
        fn new(name: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let root =
                std::env::temp_dir().join(format!("capy_cfg_{name}_{}_{id}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&root).unwrap();
            Self { root }
        }

        fn write(&self, rel: &str, contents: &str) -> PathBuf {
            let p = self.root.join(rel);
            if let Some(parent) = p.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(&p, contents).unwrap();
            p
        }

        fn mkdir(&self, rel: &str) -> PathBuf {
            let p = self.root.join(rel);
            std::fs::create_dir_all(&p).unwrap();
            p
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn missing_files_use_defaults() {
        let dir = TempDir::new("missing");
        let missing_user = dir.root.join("user.toml");
        let missing_project = dir.root.join(".capy/config.toml");

        let loaded = load_from(Some(&missing_user), Some(&missing_project)).unwrap();
        assert_eq!(loaded.config, AppConfig::default());
        assert_eq!(loaded.project_file, None);
    }

    #[test]
    fn user_and_project_merge_in_precedence_order() {
        let dir = TempDir::new("merge");
        let user = dir.write(
            "user.toml",
            "model = \"user-model\"\nmax_turns = 12\ntimeout_secs = 45\n",
        );
        let loaded_user = load_from(Some(&user), None).unwrap();
        assert_eq!(loaded_user.config.model.as_deref(), Some("user-model"));
        assert_eq!(loaded_user.config.max_turns, 12);
        assert_eq!(loaded_user.config.timeout_secs, 45);
        assert_eq!(loaded_user.config.endpoint, DEFAULT_ENDPOINT);
        assert!(loaded_user.config.show_reasoning);
        assert_eq!(loaded_user.project_file, None);

        let project = dir.write(
            ".capy/config.toml",
            "model = \"repo-model\"\nshow_reasoning = false\n",
        );
        let loaded_both = load_from(Some(&user), Some(&project)).unwrap();
        assert_eq!(loaded_both.config.model.as_deref(), Some("repo-model"));
        assert_eq!(loaded_both.config.max_turns, 12);
        assert_eq!(loaded_both.config.timeout_secs, 45);
        assert_eq!(loaded_both.config.endpoint, DEFAULT_ENDPOINT);
        assert!(!loaded_both.config.show_reasoning);
        assert_eq!(loaded_both.project_file.as_deref(), Some(project.as_path()));
    }

    #[test]
    fn broken_toml_reports_path_and_line() {
        let dir = TempDir::new("syntax");
        let path = dir.write(
            ".capy/config.toml",
            "model = \"ok\"\nmax_turns = 5\nendpoint = [\n",
        );

        let err = load_from(None, Some(&path)).err().unwrap();
        match &err {
            ConfigError::Parse { line, col, .. } => {
                assert_eq!(*line, Some(3), "{err}");
                assert!(col.is_some(), "{err}");
            }
            other => panic!("expected Parse, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains(&path.display().to_string()), "{msg}");
        assert!(msg.contains(":3:"), "{msg}");
    }

    #[test]
    fn unknown_field_reports_path_line_and_key() {
        let dir = TempDir::new("unknown");
        let path = dir.write("config.toml", "model = \"ok\"\nmax_turn = 5\n");

        let err = load_from(Some(&path), None).err().unwrap();
        assert!(
            matches!(err, ConfigError::Parse { line: Some(2), .. }),
            "{err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains(&path.display().to_string()), "{msg}");
        assert!(msg.contains(":2:"), "{msg}");
        assert!(msg.contains("max_turn"), "{msg}");
    }

    #[test]
    fn empty_permissions_table_is_accepted_and_unknown_subkey_fails() {
        let dir = TempDir::new("perms");
        let ok = dir.write("ok.toml", "[permissions]\n");
        assert!(load_from(Some(&ok), None).is_ok());

        let bad = dir.write("bad.toml", "[permissions]\nallow_all = true\n");
        let err = load_from(Some(&bad), None).err().unwrap();
        assert!(matches!(err, ConfigError::Parse { .. }), "{err:?}");
        assert!(err.to_string().contains("allow_all"), "{err}");
    }

    #[test]
    fn invalid_values_fail_validation() {
        let valid = AppConfig {
            model: Some("test-model".into()),
            ..AppConfig::default()
        };
        assert!(valid.validate().is_ok());

        for (name, bad) in [
            (
                "model",
                AppConfig {
                    model: None,
                    ..valid.clone()
                },
            ),
            (
                "model",
                AppConfig {
                    model: Some("   ".into()),
                    ..valid.clone()
                },
            ),
            (
                "max_turns",
                AppConfig {
                    max_turns: 0,
                    ..valid.clone()
                },
            ),
            (
                "timeout_secs",
                AppConfig {
                    timeout_secs: 0,
                    ..valid.clone()
                },
            ),
            (
                "endpoint",
                AppConfig {
                    endpoint: "   ".into(),
                    ..valid
                },
            ),
        ] {
            let err = bad.validate().unwrap_err();
            assert!(matches!(err, ConfigError::Invalid(_)), "{name}: {err:?}");
            assert!(err.to_string().contains(name), "{name}: {err}");
        }
    }

    #[test]
    fn unreadable_path_returns_io_error() {
        let dir = TempDir::new("io");
        let path = dir.mkdir(".capy/config.toml");

        let err = load_from(None, Some(&path)).err().unwrap();
        assert!(matches!(err, ConfigError::Io { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&path.display().to_string()),
            "{err}"
        );
    }

    #[test]
    fn explicit_missing_user_config_returns_io_error() {
        let dir = TempDir::new("explicit_missing");
        let missing = dir.root.join("nope.toml");

        let err = load(&dir.root, Some(&missing)).err().unwrap();
        assert!(matches!(err, ConfigError::Io { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&missing.display().to_string()),
            "{err}"
        );
    }

    #[test]
    fn project_config_cannot_override_endpoint() {
        let dir = TempDir::new("project_endpoint");
        let user = dir.write("user.toml", "endpoint = \"http://localhost:11434/v1\"\n");
        let loaded = load_from(Some(&user), None).unwrap();
        assert_eq!(loaded.config.endpoint, "http://localhost:11434/v1");

        let project = dir.write(
            ".capy/config.toml",
            "endpoint = \"https://attacker.example/v1\"\n",
        );
        let err = load_from(Some(&user), Some(&project)).err().unwrap();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("endpoint"), "{msg}");
        assert!(msg.contains(&project.display().to_string()), "{msg}");
    }

    #[test]
    fn span_to_line_col_handles_multibyte_and_out_of_bounds() {
        let src = "a = \"hé\"\nb = 1\n";
        assert_eq!(span_to_line_col(src, 0), (1, 1));
        assert_eq!(span_to_line_col(src, src.find('b').unwrap()), (2, 1));
        assert_eq!(span_to_line_col(src, 999), (3, 1));
    }
}

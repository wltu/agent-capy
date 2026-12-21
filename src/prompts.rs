use crate::config::ConfigError;
use crate::tools;
use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};

const BUILTIN_SYSTEM: &str = include_str!("../prompts/system.md");

const TOOL_DEFAULTS: &[(&str, &str)] = &[
    ("read_file", include_str!("../prompts/tools/read_file.md")),
    ("write_file", include_str!("../prompts/tools/write_file.md")),
    ("edit_file", include_str!("../prompts/tools/edit_file.md")),
    ("glob", include_str!("../prompts/tools/glob.md")),
    ("grep", include_str!("../prompts/tools/grep.md")),
    ("run", include_str!("../prompts/tools/run.md")),
    ("bash", include_str!("../prompts/tools/bash.md")),
];

#[cfg(test)]
pub fn render_default_tool(name: &str, timeout_secs: u64) -> String {
    let raw = TOOL_DEFAULTS
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, text)| *text)
        .unwrap_or_else(|| panic!("missing built-in prompt for tool `{name}`"));
    substitute_tool(raw.trim(), timeout_secs)
}

fn substitute_tool(template: &str, timeout_secs: u64) -> String {
    template
        .replace("{timeout}", &timeout_secs.to_string())
        .replace("{limit_kb}", &(tools::READ_LIMIT / 1000).to_string())
        .replace("{max_results}", &tools::GLOB_MAX_RESULTS.to_string())
        .replace("{max_matches}", &tools::GREP_MAX_MATCHES.to_string())
        .replace("{max_line_bytes}", &tools::MAX_LINE_BYTES.to_string())
        .replace(
            "{max_file_mb}",
            &(tools::GREP_MAX_FILE_BYTES / (1024 * 1024)).to_string(),
        )
}

#[derive(Debug)]
pub struct Prompts {
    system: String,
    tools: HashMap<String, String>,
    overrides: Vec<PathBuf>,
}

impl Prompts {
    /// Loads built-in prompts with optional overrides from the user config directory.
    /// Project directories are intentionally not loaded so untrusted repos cannot
    /// replace system or tool instructions.
    pub fn load(user_config_dir: Option<&Path>) -> Result<Self, ConfigError> {
        let mut overrides = Vec::new();
        let system = load_one(user_config_dir, "system.md", BUILTIN_SYSTEM, &mut overrides)?;
        let mut tools = HashMap::with_capacity(TOOL_DEFAULTS.len());
        for &(name, default_text) in TOOL_DEFAULTS {
            let rel = format!("tools/{name}.md");
            let text = load_one(user_config_dir, &rel, default_text, &mut overrides)?;
            tools.insert(name.to_string(), text);
        }
        Ok(Self {
            system,
            tools,
            overrides,
        })
    }

    #[cfg(test)]
    pub fn builtin() -> Self {
        Self {
            system: BUILTIN_SYSTEM.trim().to_string(),
            tools: TOOL_DEFAULTS
                .iter()
                .map(|&(name, text)| (name.to_string(), text.trim().to_string()))
                .collect(),
            overrides: Vec::new(),
        }
    }

    pub fn system(&self, cwd: &str) -> String {
        self.system.replace("{cwd}", cwd)
    }

    pub fn tool(&self, name: &str, timeout_secs: u64) -> String {
        let template = self
            .tools
            .get(name)
            .map(String::as_str)
            .unwrap_or_else(|| panic!("missing prompt for tool `{name}`"));
        substitute_tool(template, timeout_secs)
    }

    pub fn overrides(&self) -> &[PathBuf] {
        &self.overrides
    }
}

fn load_one(
    user_config_dir: Option<&Path>,
    rel: &str,
    builtin: &str,
    overrides: &mut Vec<PathBuf>,
) -> Result<String, ConfigError> {
    if let Some(user_dir) = user_config_dir {
        let user_path = user_dir.join("prompts").join(rel);
        if let Some(text) = read_optional(&user_path)? {
            overrides.push(user_path);
            return Ok(text);
        }
    }
    Ok(builtin.trim().to_string())
}

fn read_optional(path: &Path) -> Result<Option<String>, ConfigError> {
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
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::Invalid(format!(
            "prompt file {} is empty",
            path.display()
        )));
    }
    Ok(Some(trimmed.to_string()))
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
            let root = std::env::temp_dir()
                .join(format!("capy_prompts_{name}_{}_{id}", std::process::id()));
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
    fn builtin_defaults_render_all_placeholders_cleanly() {
        let prompts = Prompts::builtin();
        assert!(prompts.overrides().is_empty());

        let system = prompts.system("/work/repo");
        assert!(system.contains("/work/repo"), "{system}");
        assert!(!system.contains("{cwd}"), "{system}");

        for &(name, _) in TOOL_DEFAULTS {
            let rendered = prompts.tool(name, 42);
            assert!(!rendered.is_empty(), "{name}");
            for token in [
                "{timeout}",
                "{limit_kb}",
                "{max_results}",
                "{max_matches}",
                "{max_line_bytes}",
                "{max_file_mb}",
            ] {
                assert!(
                    !rendered.contains(token),
                    "{name} leaked {token}: {rendered}"
                );
            }
        }
        assert!(prompts.tool("bash", 42).contains("42 seconds"));
        assert!(prompts.tool("run", 42).contains("42 seconds"));
    }

    #[test]
    fn precedence_is_user_then_builtin_per_file() {
        let user = TempDir::new("user");

        let user_sys = user.write("prompts/system.md", "user system {cwd}\n");
        let user_bash = user.write("prompts/tools/bash.md", "user bash {timeout}s\n");

        let loaded_user = Prompts::load(Some(&user.root)).unwrap();
        assert_eq!(loaded_user.system("/r"), "user system /r");
        assert_eq!(loaded_user.tool("bash", 15), "user bash 15s");
        assert_eq!(loaded_user.tool("run", 15), render_default_tool("run", 15));
        assert_eq!(loaded_user.overrides(), &[user_sys, user_bash]);

        let loaded_default = Prompts::load(None).unwrap();
        assert!(loaded_default.overrides().is_empty());
        assert_eq!(
            loaded_default.tool("bash", 15),
            render_default_tool("bash", 15)
        );
    }

    #[test]
    fn empty_and_directory_overrides_fail_loudly_with_path() {
        let empty = TempDir::new("empty");
        let empty_path = empty.write("prompts/system.md", "  \n\t ");
        let err = Prompts::load(Some(&empty.root)).unwrap_err();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        assert!(
            err.to_string().contains(&empty_path.display().to_string()),
            "{err}"
        );

        let dir = TempDir::new("dir");
        let dir_path = dir.mkdir("prompts/system.md");
        let err = Prompts::load(Some(&dir.root)).unwrap_err();
        assert!(matches!(err, ConfigError::Io { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&dir_path.display().to_string()),
            "{err}"
        );
    }
}

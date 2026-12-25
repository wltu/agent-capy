use crate::HarnessError;
use crate::features::validate_check_command;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;

pub const VERIFY_REL_PATH: &str = ".capy/verify.toml";

/// Language-agnostic verification configuration stored in `.capy/verify.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VerifyConfig {
    pub language: String,
    #[serde(default)]
    pub build: Vec<String>,
    pub test: Vec<String>,
    pub smoke: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub caches: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stub_patterns: Vec<String>,
}

impl VerifyConfig {
    pub fn validate(&self) -> Result<(), HarnessError> {
        if self.language.trim().is_empty() {
            return Err(HarnessError::Validation(
                "verify.toml `language` must not be empty".into(),
            ));
        }
        if let Some(first) = self.build.first()
            && first.trim().is_empty()
        {
            return Err(HarnessError::Validation(
                "verify.toml `build` program must not be blank".into(),
            ));
        }
        validate_check_command(&self.test, "verify.toml `test`")?;
        validate_check_command(&self.smoke, "verify.toml `smoke`")?;
        if let Some(secs) = self.timeout_secs
            && secs == 0
        {
            return Err(HarnessError::Validation(
                "verify.toml `timeout_secs` must be >= 1".into(),
            ));
        }
        for pat in &self.stub_patterns {
            if pat.trim().is_empty() {
                return Err(HarnessError::Validation(
                    "verify.toml `stub_patterns` entries must not be empty".into(),
                ));
            }
            regex::Regex::new(pat).map_err(|e| {
                HarnessError::Validation(format!(
                    "verify.toml invalid regex in `stub_patterns` (`{pat}`): {e}"
                ))
            })?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectedLanguage {
    Rust,
    Go,
    Python,
    Node,
    Cpp,
}

impl DetectedLanguage {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Go => "go",
            Self::Python => "python",
            Self::Node => "node",
            Self::Cpp => "cpp",
        }
    }

    pub fn default_verify_config(self, root: &Path) -> VerifyConfig {
        match self {
            Self::Rust => VerifyConfig {
                language: "rust".into(),
                build: vec!["cargo".into(), "build".into()],
                test: vec!["cargo".into(), "test".into()],
                smoke: vec!["cargo".into(), "test".into(), "--no-fail-fast".into()],
                timeout_secs: None,
                caches: vec!["target".into()],
                stub_patterns: vec![
                    r"todo!\s*\(".into(),
                    r"unimplemented!\s*\(".into(),
                    r#"panic!\s*\(\s*"not implemented"#.into(),
                ],
            },
            Self::Go => VerifyConfig {
                language: "go".into(),
                build: vec!["go".into(), "build".into(), "./...".into()],
                test: vec![
                    "go".into(),
                    "test".into(),
                    "-count=1".into(),
                    "./...".into(),
                ],
                smoke: vec![
                    "go".into(),
                    "test".into(),
                    "-count=1".into(),
                    "./...".into(),
                ],
                timeout_secs: None,
                caches: vec![],
                stub_patterns: vec![
                    r#"panic\(\s*"not implemented"#.into(),
                    r#"panic\(\s*"TODO"#.into(),
                ],
            },
            Self::Python => {
                let uses_pytest = fs::read_to_string(root.join("pyproject.toml"))
                    .map(|raw| raw.contains("pytest"))
                    .unwrap_or(false);
                let cmd = if uses_pytest {
                    vec!["pytest".into()]
                } else {
                    vec![
                        "python3".into(),
                        "-m".into(),
                        "unittest".into(),
                        "discover".into(),
                    ]
                };
                VerifyConfig {
                    language: "python".into(),
                    build: vec![],
                    test: cmd.clone(),
                    smoke: cmd,
                    timeout_secs: None,
                    caches: vec!["__pycache__".into(), ".venv".into(), ".pytest_cache".into()],
                    stub_patterns: vec![
                        r"\braise\s+NotImplementedError\b".into(),
                        r"^\s*pass\s*#\s*TODO\b".into(),
                    ],
                }
            }
            Self::Node => VerifyConfig {
                language: "node".into(),
                build: vec![],
                test: vec!["npm".into(), "test".into()],
                smoke: vec!["npm".into(), "test".into()],
                timeout_secs: None,
                caches: vec!["node_modules".into()],
                stub_patterns: vec![r#"throw\s+new\s+Error\(\s*["']not implemented"#.into()],
            },
            Self::Cpp => {
                let uses_meson =
                    root.join("meson.build").is_file() && !root.join("CMakeLists.txt").is_file();
                let (build, test) = if uses_meson {
                    (
                        vec![
                            "meson".into(),
                            "compile".into(),
                            "-C".into(),
                            "build".into(),
                        ],
                        vec!["meson".into(), "test".into(), "-C".into(), "build".into()],
                    )
                } else {
                    (
                        vec!["cmake".into(), "--build".into(), "build".into()],
                        vec![
                            "ctest".into(),
                            "--test-dir".into(),
                            "build".into(),
                            "--output-on-failure".into(),
                        ],
                    )
                };
                VerifyConfig {
                    language: "cpp".into(),
                    build,
                    test: test.clone(),
                    smoke: test,
                    timeout_secs: None,
                    caches: vec!["build".into()],
                    stub_patterns: vec![r#"std::logic_error\(\s*"not implemented"#.into()],
                }
            }
        }
    }

    pub fn default_gitignore(self) -> &'static str {
        match self {
            Self::Rust => "/target\n",
            Self::Go => "/bin\n*.out\n",
            Self::Python => "__pycache__/\n*.py[cod]\n.venv/\n.pytest_cache/\n",
            Self::Node => "node_modules/\ndist/\n",
            Self::Cpp => "/build\n/cmake-build-*\n*.o\n*.obj\n",
        }
    }
}

impl fmt::Display for DetectedLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Detection {
    Detected(DetectedLanguage, VerifyConfig),
    Ambiguous(Vec<DetectedLanguage>),
    Unknown,
}

/// Inspects project root markers to detect the repository language.
/// Multiple markers return `Detection::Ambiguous` rather than guessing.
pub fn detect_language(root: &Path) -> Detection {
    let mut found = Vec::new();
    if root.join("Cargo.toml").is_file() {
        found.push(DetectedLanguage::Rust);
    }
    if root.join("go.mod").is_file() {
        found.push(DetectedLanguage::Go);
    }
    if root.join("pyproject.toml").is_file()
        || root.join("requirements.txt").is_file()
        || root.join("setup.py").is_file()
    {
        found.push(DetectedLanguage::Python);
    }
    if root.join("package.json").is_file() {
        found.push(DetectedLanguage::Node);
    }
    if root.join("CMakeLists.txt").is_file() || root.join("meson.build").is_file() {
        found.push(DetectedLanguage::Cpp);
    }

    match found.as_slice() {
        [] => Detection::Unknown,
        [single] => Detection::Detected(*single, single.default_verify_config(root)),
        _ => Detection::Ambiguous(found),
    }
}

pub fn load_verify_config(path: &Path) -> Result<VerifyConfig, HarnessError> {
    let raw = fs::read_to_string(path)
        .map_err(|e| HarnessError::io(format!("failed to read {}", path.display()), e))?;
    let cfg: VerifyConfig = toml::from_str(&raw).map_err(|source| HarnessError::Toml {
        path: path.to_path_buf(),
        source,
    })?;
    cfg.validate()?;
    Ok(cfg)
}

pub fn save_verify_config_atomic(path: &Path, cfg: &VerifyConfig) -> Result<(), HarnessError> {
    cfg.validate()?;
    let rendered = toml::to_string_pretty(cfg).map_err(|e| HarnessError::Serialize {
        context: path.display().to_string(),
        message: e.to_string(),
    })?;
    capy_tools::write_atomic(path, rendered.as_bytes())?;
    Ok(())
}

/// Loads `.capy/verify.toml` when present, falling back to single-language
/// marker detection when absent.
pub fn load_or_detect_verify(root: &Path) -> Result<VerifyConfig, HarnessError> {
    let explicit = root.join(VERIFY_REL_PATH);
    if explicit.exists() {
        return load_verify_config(&explicit);
    }

    match detect_language(root) {
        Detection::Detected(_, cfg) => {
            cfg.validate()?;
            Ok(cfg)
        }
        Detection::Ambiguous(langs) => {
            let names: Vec<&str> = langs.iter().map(|l| l.as_str()).collect();
            Err(HarnessError::Validation(format!(
                "multiple language markers detected ({}); create {VERIFY_REL_PATH} explicitly instead of relying on auto-detection",
                names.join(", ")
            )))
        }
        Detection::Unknown => Err(HarnessError::Validation(format!(
            "could not detect project language from root markers; create {VERIFY_REL_PATH} explicitly"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn verify_config_round_trips_for_compiled_and_interpreted_languages() {
        let dir = TempDir::new().unwrap();
        let rust_path = dir.path().join(".capy/verify_rust.toml");
        let rust_cfg = VerifyConfig {
            language: "rust".into(),
            build: vec!["cargo".into(), "build".into()],
            test: vec!["cargo".into(), "test".into()],
            smoke: vec!["cargo".into(), "test".into(), "--no-fail-fast".into()],
            timeout_secs: Some(60),
            caches: vec!["target".into()],
            stub_patterns: vec!["todo!".into(), "unimplemented!".into()],
        };
        save_verify_config_atomic(&rust_path, &rust_cfg).unwrap();
        assert_eq!(load_verify_config(&rust_path).unwrap(), rust_cfg);

        // Interpreted language with empty `build` and omitted optional fields.
        let py_path = dir.path().join(".capy/verify_py.toml");
        let py_cfg = VerifyConfig {
            language: "python".into(),
            build: vec![],
            test: vec!["python3".into(), "-m".into(), "unittest".into()],
            smoke: vec!["python3".into(), "-m".into(), "unittest".into()],
            timeout_secs: None,
            caches: vec![],
            stub_patterns: vec![],
        };
        save_verify_config_atomic(&py_path, &py_cfg).unwrap();
        assert_eq!(load_verify_config(&py_path).unwrap(), py_cfg);
    }

    #[test]
    fn verify_config_rejects_noop_commands_and_unknown_fields() {
        let bad_toml = r#"
language = "rust"
test = ["true"]
smoke = ["cargo", "test"]
"#;
        let cfg: VerifyConfig = toml::from_str(bad_toml).unwrap();
        assert!(cfg.validate().is_err());

        let unknown_field = r#"
language = "go"
test = ["go", "test", "./..."]
smoke = ["go", "test", "./..."]
extra = "nope"
"#;
        assert!(toml::from_str::<VerifyConfig>(unknown_field).is_err());
    }

    #[test]
    fn detect_language_identifies_rust_go_python_and_node() {
        let rust = TempDir::new().unwrap();
        fs::write(rust.path().join("Cargo.toml"), "[package]\n").unwrap();
        assert!(matches!(
            detect_language(rust.path()),
            Detection::Detected(DetectedLanguage::Rust, _)
        ));

        let go = TempDir::new().unwrap();
        fs::write(go.path().join("go.mod"), "module example.com/demo\n").unwrap();
        match detect_language(go.path()) {
            Detection::Detected(DetectedLanguage::Go, cfg) => {
                assert!(cfg.test.contains(&"-count=1".to_string()));
            }
            other => panic!("expected Go, got {other:?}"),
        }

        let py_unittest = TempDir::new().unwrap();
        fs::write(py_unittest.path().join("pyproject.toml"), "[project]\n").unwrap();
        match detect_language(py_unittest.path()) {
            Detection::Detected(DetectedLanguage::Python, cfg) => {
                assert!(cfg.build.is_empty());
                assert_eq!(cfg.test, vec!["python3", "-m", "unittest", "discover"]);
            }
            other => panic!("expected Python unittest, got {other:?}"),
        }

        let py_pytest = TempDir::new().unwrap();
        fs::write(
            py_pytest.path().join("pyproject.toml"),
            "[tool.pytest.ini_options]\n",
        )
        .unwrap();
        match detect_language(py_pytest.path()) {
            Detection::Detected(DetectedLanguage::Python, cfg) => {
                assert_eq!(cfg.test, vec!["pytest"]);
            }
            other => panic!("expected Python pytest, got {other:?}"),
        }

        let node = TempDir::new().unwrap();
        fs::write(node.path().join("package.json"), "{}\n").unwrap();
        assert!(matches!(
            detect_language(node.path()),
            Detection::Detected(DetectedLanguage::Node, _)
        ));

        let cpp_cmake = TempDir::new().unwrap();
        fs::write(
            cpp_cmake.path().join("CMakeLists.txt"),
            "cmake_minimum_required(VERSION 3.20)\n",
        )
        .unwrap();
        match detect_language(cpp_cmake.path()) {
            Detection::Detected(DetectedLanguage::Cpp, cfg) => {
                assert_eq!(cfg.language, "cpp");
                assert_eq!(cfg.build, vec!["cmake", "--build", "build"]);
                assert_eq!(
                    cfg.test,
                    vec!["ctest", "--test-dir", "build", "--output-on-failure"]
                );
            }
            other => panic!("expected C++ CMake, got {other:?}"),
        }

        let cpp_meson = TempDir::new().unwrap();
        fs::write(
            cpp_meson.path().join("meson.build"),
            "project('demo', 'cpp')\n",
        )
        .unwrap();
        match detect_language(cpp_meson.path()) {
            Detection::Detected(DetectedLanguage::Cpp, cfg) => {
                assert_eq!(cfg.language, "cpp");
                assert_eq!(cfg.build, vec!["meson", "compile", "-C", "build"]);
                assert_eq!(cfg.test, vec!["meson", "test", "-C", "build"]);
            }
            other => panic!("expected C++ Meson, got {other:?}"),
        }

        let empty = TempDir::new().unwrap();
        assert_eq!(detect_language(empty.path()), Detection::Unknown);
    }

    #[test]
    fn monorepo_returns_ambiguous_until_explicit_verify_toml_overrides() {
        let dir = TempDir::new().unwrap();
        fs::write(dir.path().join("Cargo.toml"), "[package]\n").unwrap();
        fs::write(dir.path().join("package.json"), "{}\n").unwrap();

        assert_eq!(
            detect_language(dir.path()),
            Detection::Ambiguous(vec![DetectedLanguage::Rust, DetectedLanguage::Node])
        );
        let err = load_or_detect_verify(dir.path()).unwrap_err();
        assert!(
            err.to_string().contains("multiple language markers"),
            "{err}"
        );

        let explicit = VerifyConfig {
            language: "monorepo".into(),
            build: vec!["cargo".into(), "build".into()],
            test: vec!["cargo".into(), "test".into()],
            smoke: vec!["cargo".into(), "test".into()],
            timeout_secs: None,
            caches: vec![],
            stub_patterns: vec![],
        };
        save_verify_config_atomic(&dir.path().join(VERIFY_REL_PATH), &explicit).unwrap();
        assert_eq!(load_or_detect_verify(dir.path()).unwrap(), explicit);
    }
}

use crate::HarnessError;
use crate::features::validate_check_command;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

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
        Ok(())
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
}

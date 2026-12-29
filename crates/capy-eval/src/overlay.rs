use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use thiserror::Error;

pub const MAX_SYSTEM_ADDENDUM_CHARS: usize = 2_000;
pub const MAX_COMPACT_ADDENDUM_CHARS: usize = 1_000;
pub const MAX_TOOL_TEXT_CHARS: usize = 1_000;
pub const MIN_THRESHOLD_PCT: u8 = 10;
pub const MAX_THRESHOLD_PCT: u8 = 95;

pub const ALLOWED_TOOLS: &[&str] = &[
    "read_file",
    "write_file",
    "edit_file",
    "glob",
    "grep",
    "run",
    "bash",
];

#[derive(Debug, Error)]
pub enum OverlayError {
    #[error("failed to read overlay {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid overlay TOML: {0}")]
    Toml(String),
    #[error("invalid overlay: {0}")]
    Invalid(String),
    #[error(
        "lexical leak detected in overlay: mentions forbidden training token `{token}` in {field}"
    )]
    LexicalLeak { field: String, token: String },
}

/// Per-tool prompt mutation. Append-only (`addendum`) is the default; full replacement
/// (`replace`) is allowed only when all required runtime placeholders for that tool are preserved.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ToolOverlay {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub addendum: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replace: Option<String>,
}

/// Narrow, auditable tuning surface loadable via `--overlay <path>`.
///
/// Structurally incapable of altering `Policy`, `SandboxConfig`, `verify.toml`, or eval checks
/// (`#[serde(deny_unknown_fields)]` rejects any unrecognized field loudly).
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TuningOverlay {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt_addendum: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_prompt_addendum: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tools: BTreeMap<String, ToolOverlay>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compact_threshold_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reset_threshold_pct: Option<u8>,
}

pub fn required_tool_placeholders(tool_name: &str) -> &'static [&'static str] {
    match tool_name {
        "read_file" => &["{limit_kb}"],
        "grep" => &[
            "{max_file_mb}",
            "{max_matches}",
            "{limit_kb}",
            "{max_line_bytes}",
        ],
        "glob" => &["{max_results}", "{limit_kb}"],
        "run" | "bash" => &["{timeout}", "{limit_kb}"],
        _ => &[],
    }
}

impl TuningOverlay {
    pub fn load(path: &Path) -> Result<Self, OverlayError> {
        let raw = fs::read_to_string(path).map_err(|source| OverlayError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse_toml(&raw)
    }

    pub fn parse_toml(raw: &str) -> Result<Self, OverlayError> {
        let overlay: Self = toml::from_str(raw).map_err(|e| OverlayError::Toml(e.to_string()))?;
        overlay.validate()?;
        Ok(overlay)
    }

    pub fn to_toml_pretty(&self) -> Result<String, OverlayError> {
        self.validate()?;
        toml::to_string_pretty(self).map_err(|e| OverlayError::Toml(e.to_string()))
    }

    pub fn is_empty(&self) -> bool {
        self.system_prompt_addendum.is_none()
            && self.compact_prompt_addendum.is_none()
            && self.tools.is_empty()
            && self.compact_threshold_pct.is_none()
            && self.reset_threshold_pct.is_none()
    }

    pub fn validate(&self) -> Result<(), OverlayError> {
        if let Some(sys) = &self.system_prompt_addendum {
            let trimmed = sys.trim();
            if trimmed.is_empty() {
                return Err(OverlayError::Invalid(
                    "system_prompt_addendum must not be blank (omit the field instead)".into(),
                ));
            }
            if trimmed.chars().count() > MAX_SYSTEM_ADDENDUM_CHARS {
                return Err(OverlayError::Invalid(format!(
                    "system_prompt_addendum exceeds max length ({} > {MAX_SYSTEM_ADDENDUM_CHARS} chars)",
                    trimmed.chars().count()
                )));
            }
        }
        if let Some(cmp) = &self.compact_prompt_addendum {
            let trimmed = cmp.trim();
            if trimmed.is_empty() {
                return Err(OverlayError::Invalid(
                    "compact_prompt_addendum must not be blank".into(),
                ));
            }
            if trimmed.chars().count() > MAX_COMPACT_ADDENDUM_CHARS {
                return Err(OverlayError::Invalid(format!(
                    "compact_prompt_addendum exceeds max length ({} > {MAX_COMPACT_ADDENDUM_CHARS} chars)",
                    trimmed.chars().count()
                )));
            }
        }
        for (name, ov) in &self.tools {
            if !ALLOWED_TOOLS.contains(&name.as_str()) {
                return Err(OverlayError::Invalid(format!(
                    "unknown tool `{name}` in overlay (allowed: {})",
                    ALLOWED_TOOLS.join(", ")
                )));
            }
            if ov.addendum.is_some() && ov.replace.is_some() {
                return Err(OverlayError::Invalid(format!(
                    "tools.{name} cannot set both `addendum` and `replace`"
                )));
            }
            if ov.addendum.is_none() && ov.replace.is_none() {
                return Err(OverlayError::Invalid(format!(
                    "tools.{name} must set either `addendum` or `replace`"
                )));
            }
            if let Some(add) = &ov.addendum {
                let trimmed = add.trim();
                if trimmed.is_empty() {
                    return Err(OverlayError::Invalid(format!(
                        "tools.{name}.addendum must not be blank"
                    )));
                }
                if trimmed.chars().count() > MAX_TOOL_TEXT_CHARS {
                    return Err(OverlayError::Invalid(format!(
                        "tools.{name}.addendum exceeds max length ({} > {MAX_TOOL_TEXT_CHARS} chars)",
                        trimmed.chars().count()
                    )));
                }
            }
            if let Some(rep) = &ov.replace {
                let trimmed = rep.trim();
                if trimmed.is_empty() {
                    return Err(OverlayError::Invalid(format!(
                        "tools.{name}.replace must not be blank"
                    )));
                }
                if trimmed.chars().count() > MAX_TOOL_TEXT_CHARS {
                    return Err(OverlayError::Invalid(format!(
                        "tools.{name}.replace exceeds max length ({} > {MAX_TOOL_TEXT_CHARS} chars)",
                        trimmed.chars().count()
                    )));
                }
                for &placeholder in required_tool_placeholders(name) {
                    if !trimmed.contains(placeholder) {
                        return Err(OverlayError::Invalid(format!(
                            "tools.{name}.replace must preserve required placeholder `{placeholder}`"
                        )));
                    }
                }
            }
        }
        if let Some(pct) = self.compact_threshold_pct
            && !(MIN_THRESHOLD_PCT..=MAX_THRESHOLD_PCT).contains(&pct)
        {
            return Err(OverlayError::Invalid(format!(
                "compact_threshold_pct ({pct}) must be in {MIN_THRESHOLD_PCT}..={MAX_THRESHOLD_PCT}"
            )));
        }
        if let Some(pct) = self.reset_threshold_pct
            && !(MIN_THRESHOLD_PCT..=MAX_THRESHOLD_PCT).contains(&pct)
        {
            return Err(OverlayError::Invalid(format!(
                "reset_threshold_pct ({pct}) must be in {MIN_THRESHOLD_PCT}..={MAX_THRESHOLD_PCT}"
            )));
        }
        Ok(())
    }

    /// Rejects any candidate overlay whose prompt text references task IDs or fixture filenames
    /// from the training suite (preventing prompt memorization / overfitting).
    pub fn check_lexical_leak(&self, forbidden_tokens: &[String]) -> Result<(), OverlayError> {
        let mut fields: Vec<(String, &str)> = Vec::new();
        if let Some(s) = &self.system_prompt_addendum {
            fields.push(("system_prompt_addendum".into(), s.as_str()));
        }
        if let Some(s) = &self.compact_prompt_addendum {
            fields.push(("compact_prompt_addendum".into(), s.as_str()));
        }
        for (tool, ov) in &self.tools {
            if let Some(s) = &ov.addendum {
                fields.push((format!("tools.{tool}.addendum"), s.as_str()));
            }
            if let Some(s) = &ov.replace {
                fields.push((format!("tools.{tool}.replace"), s.as_str()));
            }
        }

        for (field, text) in fields {
            let low = text.to_ascii_lowercase();
            for raw_tok in forbidden_tokens {
                let tok = raw_tok.trim().to_ascii_lowercase();
                if tok.len() < 4 {
                    continue;
                }
                if contains_token_boundary(&low, &tok) {
                    return Err(OverlayError::LexicalLeak {
                        field,
                        token: raw_tok.clone(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Concise human-readable summary of differences relative to `base`.
    pub fn diff_summary(&self, base: &Self) -> String {
        let mut changes = Vec::new();
        if self.system_prompt_addendum != base.system_prompt_addendum {
            let chars = self
                .system_prompt_addendum
                .as_ref()
                .map(|s| s.chars().count())
                .unwrap_or(0);
            changes.push(format!("system_prompt_addendum({chars} chars)"));
        }
        if self.compact_prompt_addendum != base.compact_prompt_addendum {
            let chars = self
                .compact_prompt_addendum
                .as_ref()
                .map(|s| s.chars().count())
                .unwrap_or(0);
            changes.push(format!("compact_prompt_addendum({chars} chars)"));
        }
        if self.compact_threshold_pct != base.compact_threshold_pct {
            changes.push(format!(
                "compact_threshold_pct={:?}",
                self.compact_threshold_pct
            ));
        }
        if self.reset_threshold_pct != base.reset_threshold_pct {
            changes.push(format!(
                "reset_threshold_pct={:?}",
                self.reset_threshold_pct
            ));
        }
        for (name, ov) in &self.tools {
            if base.tools.get(name) != Some(ov) {
                let kind = if ov.replace.is_some() {
                    "replace"
                } else {
                    "addendum"
                };
                changes.push(format!("tools.{name}.{kind}"));
            }
        }
        for name in base.tools.keys() {
            if !self.tools.contains_key(name) {
                changes.push(format!("tools.{name}(removed)"));
            }
        }
        if changes.is_empty() {
            "no changes".into()
        } else {
            changes.join(", ")
        }
    }
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn contains_token_boundary(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + n.len();
        let left_ok = idx == 0 || !is_ident_byte(h[idx - 1]);
        let right_ok = end == h.len() || !is_ident_byte(h[end]);
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[idx..].chars().next().map_or(1, char::len_utf8);
        start = idx + step;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_overlay_and_rejects_policy_or_sandbox_fields() {
        let valid = r#"
system_prompt_addendum = "Always re-read the edited function before running tests."
compact_threshold_pct = 75
reset_threshold_pct = 55

[tools.edit_file]
addendum = "Include 2 lines of surrounding context when old_string is short."
"#;
        let ov = TuningOverlay::parse_toml(valid).unwrap();
        assert_eq!(ov.compact_threshold_pct, Some(75));
        assert_eq!(ov.reset_threshold_pct, Some(55));
        assert!(ov.tools.contains_key("edit_file"));

        // Policy / sandbox / verify fields MUST be structurally rejected
        for hostile in [
            "allow_writes = true\n",
            "[permissions]\nallow_run = [[\"rm\", \"-rf\"]]\n",
            "[sandbox]\nenabled = false\n",
            "check_command = [\"true\"]\n",
        ] {
            let err = TuningOverlay::parse_toml(hostile).unwrap_err();
            assert!(matches!(err, OverlayError::Toml(_)), "{hostile}: {err}");
        }
    }

    #[test]
    fn enforces_length_caps_placeholder_preservation_and_threshold_bounds() {
        let too_long = TuningOverlay {
            system_prompt_addendum: Some("x".repeat(MAX_SYSTEM_ADDENDUM_CHARS + 1)),
            ..TuningOverlay::default()
        };
        assert!(too_long.validate().is_err());

        // Replacing `run` without `{timeout}` or `{limit_kb}` must fail
        let missing_ph = TuningOverlay {
            tools: BTreeMap::from([(
                "run".into(),
                ToolOverlay {
                    addendum: None,
                    replace: Some("Run a command directly.".into()),
                },
            )]),
            ..TuningOverlay::default()
        };
        assert!(missing_ph.validate().is_err());

        // Replacing `run` while preserving both placeholders succeeds
        let ok_rep = TuningOverlay {
            tools: BTreeMap::from([(
                "run".into(),
                ToolOverlay {
                    addendum: None,
                    replace: Some("Run command (timeout {timeout}s, max {limit_kb} KB).".into()),
                },
            )]),
            ..TuningOverlay::default()
        };
        assert!(ok_rep.validate().is_ok());

        // Threshold out of 10..=95 rejected
        let bad_pct = TuningOverlay {
            compact_threshold_pct: Some(99),
            ..TuningOverlay::default()
        };
        assert!(bad_pct.validate().is_err());
    }

    #[test]
    fn lexical_leak_check_blocks_train_task_names_and_fixture_files() {
        let forbidden = vec![
            "rs-cron-next".into(),
            "token_bucket.rs".into(),
            "semver".into(),
        ];

        let clean = TuningOverlay {
            system_prompt_addendum: Some(
                "Verify edge cases carefully and run tests after every multi-file edit.".into(),
            ),
            ..TuningOverlay::default()
        };
        assert!(clean.check_lexical_leak(&forbidden).is_ok());

        let leaky_task = TuningOverlay {
            system_prompt_addendum: Some(
                "When solving rs-cron-next, check leap year rules.".into(),
            ),
            ..TuningOverlay::default()
        };
        assert!(matches!(
            leaky_task.check_lexical_leak(&forbidden),
            Err(OverlayError::LexicalLeak { .. })
        ));

        let leaky_file = TuningOverlay {
            tools: BTreeMap::from([(
                "edit_file".into(),
                ToolOverlay {
                    addendum: Some("Watch out in token_bucket.rs for rounding.".into()),
                    replace: None,
                },
            )]),
            ..TuningOverlay::default()
        };
        assert!(matches!(
            leaky_file.check_lexical_leak(&forbidden),
            Err(OverlayError::LexicalLeak { .. })
        ));

        // Non-ASCII UTF-8 token inside a non-boundary match must not panic.
        let utf8_forbidden = vec!["über_task".into()];
        let non_boundary = TuningOverlay {
            system_prompt_addendum: Some("prefix xüber_task suffix".into()),
            ..TuningOverlay::default()
        };
        assert!(non_boundary.check_lexical_leak(&utf8_forbidden).is_ok());

        let exact_utf8 = TuningOverlay {
            system_prompt_addendum: Some("check über_task carefully".into()),
            ..TuningOverlay::default()
        };
        assert!(matches!(
            exact_utf8.check_lexical_leak(&utf8_forbidden),
            Err(OverlayError::LexicalLeak { .. })
        ));
    }

    #[test]
    fn validates_tool_exclusivity_unknown_tools_roundtrip_and_diff_summary() {
        // Unknown tool rejected
        let unknown = TuningOverlay {
            tools: BTreeMap::from([(
                "bogus_tool".into(),
                ToolOverlay {
                    addendum: Some("hi".into()),
                    replace: None,
                },
            )]),
            ..TuningOverlay::default()
        };
        assert!(unknown.validate().is_err());

        // Both addendum and replace set -> rejected
        let both = TuningOverlay {
            tools: BTreeMap::from([(
                "edit_file".into(),
                ToolOverlay {
                    addendum: Some("a".into()),
                    replace: Some("b".into()),
                },
            )]),
            ..TuningOverlay::default()
        };
        assert!(both.validate().is_err());

        // Neither addendum nor replace set -> rejected
        let neither = TuningOverlay {
            tools: BTreeMap::from([(
                "edit_file".into(),
                ToolOverlay {
                    addendum: None,
                    replace: None,
                },
            )]),
            ..TuningOverlay::default()
        };
        assert!(neither.validate().is_err());

        // to_toml_pretty round-trip and diff_summary
        let base = TuningOverlay::default();
        let next = TuningOverlay {
            system_prompt_addendum: Some("Check edge cases.".into()),
            compact_threshold_pct: Some(72),
            tools: BTreeMap::from([(
                "edit_file".into(),
                ToolOverlay {
                    addendum: Some("Include context.".into()),
                    replace: None,
                },
            )]),
            ..TuningOverlay::default()
        };
        let encoded = next.to_toml_pretty().unwrap();
        let decoded = TuningOverlay::parse_toml(&encoded).unwrap();
        assert_eq!(decoded, next);

        let diff = next.diff_summary(&base);
        assert!(diff.contains("system_prompt_addendum"), "{diff}");
        assert!(diff.contains("compact_threshold_pct"), "{diff}");
        assert!(diff.contains("tools.edit_file"), "{diff}");
        assert_eq!(next.diff_summary(&next), "no changes");
    }
}

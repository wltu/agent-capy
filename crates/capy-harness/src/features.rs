use crate::HarnessError;
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fmt;
use std::fs;
use std::path::Path;

pub const SCHEMA_VERSION: u32 = 1;
pub const FEATURES_REL_PATH: &str = ".capy/features.json";
const MAX_FEATURE_ID_LEN: usize = 64;

/// Validated feature identifier (e.g. `"F001"`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, JsonSchema)]
#[schemars(transparent)]
#[serde(transparent)]
pub struct FeatureId(String);

impl FeatureId {
    pub fn new(raw: impl Into<String>) -> Result<Self, HarnessError> {
        let s = raw.into();
        if s.is_empty() {
            return Err(HarnessError::Validation(
                "feature id must not be empty".into(),
            ));
        }
        if s.len() > MAX_FEATURE_ID_LEN {
            return Err(HarnessError::Validation(format!(
                "feature id `{s}` exceeds {MAX_FEATURE_ID_LEN} bytes"
            )));
        }
        let mut chars = s.chars();
        let first = chars.next().expect("non-empty checked above");
        if !first.is_ascii_alphanumeric() {
            return Err(HarnessError::Validation(format!(
                "feature id `{s}` must start with an ASCII letter or digit"
            )));
        }
        if !s
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
        {
            return Err(HarnessError::Validation(format!(
                "feature id `{s}` may only contain ASCII letters, digits, '-' or '_'"
            )));
        }
        Ok(Self(s))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for FeatureId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for FeatureId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for FeatureId {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = String::deserialize(deserializer)?;
        FeatureId::new(raw).map_err(serde::de::Error::custom)
    }
}

/// Verification proof attached when the harness observes a feature's check pass
/// twice back-to-back. Constructible only inside `capy-harness`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassingEvidence {
    command: Vec<String>,
    exit_code: i32,
    runs: u8,
    passed_at: String,
    output_snippet: String,
}

impl PassingEvidence {
    pub(crate) fn new(
        command: Vec<String>,
        exit_code: i32,
        runs: u8,
        passed_at: String,
        output_snippet: String,
    ) -> Self {
        Self {
            command,
            exit_code,
            runs,
            passed_at,
            output_snippet,
        }
    }

    pub fn command(&self) -> &[String] {
        &self.command
    }

    pub fn exit_code(&self) -> i32 {
        self.exit_code
    }

    pub fn runs(&self) -> u8 {
        self.runs
    }

    pub fn passed_at(&self) -> &str {
        &self.passed_at
    }

    pub fn output_snippet(&self) -> &str {
        &self.output_snippet
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    pub id: FeatureId,
    pub category: String,
    pub description: String,
    pub verification_steps: Vec<String>,
    pub check: Vec<String>,
    /// Priority where `1` is highest; ties break by list order.
    pub priority: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_secs: Option<u64>,
    passes: bool,
    #[serde(default)]
    evidence: Option<PassingEvidence>,
}

impl Feature {
    pub fn new_failing(
        id: FeatureId,
        category: impl Into<String>,
        description: impl Into<String>,
        verification_steps: Vec<String>,
        check: Vec<String>,
        priority: u32,
        timeout_secs: Option<u64>,
    ) -> Self {
        Self {
            id,
            category: category.into(),
            description: description.into(),
            verification_steps,
            check,
            priority,
            timeout_secs,
            passes: false,
            evidence: None,
        }
    }

    pub fn passes(&self) -> bool {
        self.passes
    }

    pub fn evidence(&self) -> Option<&PassingEvidence> {
        self.evidence.as_ref()
    }

    pub(crate) fn mark_passing(&mut self, evidence: PassingEvidence) {
        self.passes = true;
        self.evidence = Some(evidence);
    }

    /// Returns a human-readable warning if `check` appears to only compile or
    /// typecheck without exercising behavior.
    pub fn compile_only_warning(&self) -> Option<&'static str> {
        compile_only_warning(&self.check)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureList {
    pub schema_version: u32,
    pub project: String,
    pub features: Vec<Feature>,
}

impl FeatureList {
    pub fn new(project: impl Into<String>, features: Vec<Feature>) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            project: project.into(),
            features,
        }
    }

    pub fn validate(&self) -> Result<(), HarnessError> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(HarnessError::Validation(format!(
                "unsupported features.json schema_version {} (expected {SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if self.project.trim().is_empty() {
            return Err(HarnessError::Validation(
                "features.json `project` must not be empty".into(),
            ));
        }
        if self.features.is_empty() {
            return Err(HarnessError::Validation(
                "features.json must contain at least one feature".into(),
            ));
        }

        let mut seen_ids = HashSet::with_capacity(self.features.len());
        for feature in &self.features {
            if !seen_ids.insert(&feature.id) {
                return Err(HarnessError::Validation(format!(
                    "duplicate feature id `{}`",
                    feature.id
                )));
            }
            if feature.category.trim().is_empty() {
                return Err(HarnessError::Validation(format!(
                    "feature `{}` has an empty category",
                    feature.id
                )));
            }
            if feature.description.trim().is_empty() {
                return Err(HarnessError::Validation(format!(
                    "feature `{}` has an empty description",
                    feature.id
                )));
            }
            if feature.priority == 0 {
                return Err(HarnessError::Validation(format!(
                    "feature `{}` has priority 0 (must be >= 1, where 1 is highest)",
                    feature.id
                )));
            }
            if let Some(secs) = feature.timeout_secs
                && secs == 0
            {
                return Err(HarnessError::Validation(format!(
                    "feature `{}` has timeout_secs 0 (must be >= 1)",
                    feature.id
                )));
            }
            validate_check_command(&feature.check, &format!("feature `{}` check", feature.id))?;

            match (feature.passes, &feature.evidence) {
                (false, None) => {}
                (true, Some(ev)) => {
                    if ev.exit_code != 0 {
                        return Err(HarnessError::Validation(format!(
                            "feature `{}` is marked passing with non-zero exit_code {}",
                            feature.id, ev.exit_code
                        )));
                    }
                    if ev.runs < 2 {
                        return Err(HarnessError::Validation(format!(
                            "feature `{}` is marked passing with only {} run(s) (requires >= 2)",
                            feature.id, ev.runs
                        )));
                    }
                    if ev.command.is_empty() {
                        return Err(HarnessError::Validation(format!(
                            "feature `{}` passing evidence has empty command",
                            feature.id
                        )));
                    }
                    if ev.passed_at.trim().is_empty() {
                        return Err(HarnessError::Validation(format!(
                            "feature `{}` passing evidence has empty passed_at",
                            feature.id
                        )));
                    }
                }
                (true, None) => {
                    return Err(HarnessError::Validation(format!(
                        "feature `{}` has passes=true without passing evidence",
                        feature.id
                    )));
                }
                (false, Some(_)) => {
                    return Err(HarnessError::Validation(format!(
                        "feature `{}` has passes=false with non-null passing evidence",
                        feature.id
                    )));
                }
            }
        }
        Ok(())
    }

    /// Picks the highest-priority (lowest `priority` number) failing feature,
    /// breaking ties by list order.
    pub fn pick_next(&self) -> Option<&Feature> {
        self.pick_next_excluding(&HashSet::new())
    }

    /// Picks the highest-priority failing feature not in `excluded`, breaking ties by list order.
    pub fn pick_next_excluding(&self, excluded: &HashSet<FeatureId>) -> Option<&Feature> {
        self.features
            .iter()
            .filter(|f| !f.passes() && !excluded.contains(&f.id))
            .min_by_key(|f| f.priority)
    }

    /// Returns `(passing_count, total_count)`.
    pub fn counts(&self) -> (usize, usize) {
        let passing = self.features.iter().filter(|f| f.passes()).count();
        (passing, self.features.len())
    }

    pub fn get(&self, id: &FeatureId) -> Option<&Feature> {
        self.features.iter().find(|f| &f.id == id)
    }

    pub(crate) fn get_mut(&mut self, id: &FeatureId) -> Option<&mut Feature> {
        self.features.iter_mut().find(|f| &f.id == id)
    }

    /// Deterministic SHA-256 hex digest over immutable feature definitions
    /// (excluding `passes` and `evidence`) so legitimate `mark_passing` updates
    /// do not invalidate project trust.
    pub fn definitions_hash(&self) -> String {
        #[derive(Serialize)]
        struct CanonicalFeature<'a> {
            id: &'a FeatureId,
            category: &'a str,
            description: &'a str,
            verification_steps: &'a [String],
            check: &'a [String],
            priority: u32,
            timeout_secs: Option<u64>,
        }

        #[derive(Serialize)]
        struct CanonicalList<'a> {
            schema_version: u32,
            project: &'a str,
            features: Vec<CanonicalFeature<'a>>,
        }

        let canonical = CanonicalList {
            schema_version: self.schema_version,
            project: &self.project,
            features: self
                .features
                .iter()
                .map(|f| CanonicalFeature {
                    id: &f.id,
                    category: &f.category,
                    description: &f.description,
                    verification_steps: &f.verification_steps,
                    check: &f.check,
                    priority: f.priority,
                    timeout_secs: f.timeout_secs,
                })
                .collect(),
        };

        let bytes =
            serde_json::to_vec(&canonical).expect("canonical feature definitions serialize");
        sha256_hex(&bytes)
    }
}

pub fn load_features(path: &Path) -> Result<FeatureList, HarnessError> {
    let raw = fs::read_to_string(path)
        .map_err(|e| HarnessError::io(format!("failed to read {}", path.display()), e))?;
    let list: FeatureList = serde_json::from_str(&raw).map_err(|source| HarnessError::Json {
        path: path.to_path_buf(),
        source,
    })?;
    list.validate()?;
    Ok(list)
}

pub fn save_features_atomic(path: &Path, list: &FeatureList) -> Result<(), HarnessError> {
    list.validate()?;
    let mut json = serde_json::to_string_pretty(list).map_err(|e| HarnessError::Serialize {
        context: path.display().to_string(),
        message: e.to_string(),
    })?;
    json.push('\n');
    capy_tools::write_atomic(path, json.as_bytes())?;
    Ok(())
}

pub(crate) fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    hex_encode(Sha256::digest(bytes).as_slice())
}

/// Validates an argv check command, rejecting empty commands and trivial no-ops.
pub(crate) fn validate_check_command(argv: &[String], context: &str) -> Result<(), HarnessError> {
    if argv.is_empty() {
        return Err(HarnessError::Validation(format!(
            "{context} command must not be empty"
        )));
    }
    if argv[0].trim().is_empty() {
        return Err(HarnessError::Validation(format!(
            "{context} program must not be blank"
        )));
    }

    let (program, rest) = unwrap_env_prefix(argv).ok_or_else(|| {
        HarnessError::Validation(format!("{context} command must name an executable"))
    })?;
    let base = program_basename(program);

    if matches!(base, "true" | ":" | "echo" | "printf") {
        return Err(HarnessError::Validation(format!(
            "{context} command `{}` is a trivial no-op that always passes",
            argv.join(" ")
        )));
    }

    if matches!(base, "test" | "[") && rest.is_empty() {
        return Err(HarnessError::Validation(format!(
            "{context} command `{}` is an empty test command",
            argv.join(" ")
        )));
    }

    if matches!(base, "sh" | "bash" | "zsh" | "dash" | "fish")
        && let Some(script) = shell_c_script(rest)
        && is_noop_shell_script(script)
    {
        return Err(HarnessError::Validation(format!(
            "{context} shell command `{}` is a trivial no-op",
            argv.join(" ")
        )));
    }

    Ok(())
}

/// Returns a warning if `argv` appears to only compile or typecheck without
/// running behavioral tests.
pub fn compile_only_warning(argv: &[String]) -> Option<&'static str> {
    let (program, rest) = unwrap_env_prefix(argv)?;
    let base = program_basename(program);
    let first_arg = rest.first().map(String::as_str);

    match (base, first_arg) {
        ("cargo", Some("check" | "build" | "clippy")) => Some(
            "check only compiles/lints without running tests or exercising behavior; prefer `cargo test ...` or running the built binary",
        ),
        ("go", Some("build" | "vet")) => Some(
            "check only compiles/vets without running tests or exercising behavior; prefer `go test -count=1 ./...`",
        ),
        ("rustc", _) => Some("check only invokes rustc without running behavioral tests"),
        ("tsc", _) if rest.iter().any(|a| a == "--noEmit") => {
            Some("check only typechecks with `tsc --noEmit` without executing tests")
        }
        ("python" | "python3", Some("-m"))
            if matches!(
                rest.get(1).map(String::as_str),
                Some("py_compile" | "compileall")
            ) =>
        {
            Some("check only syntax-checks Python bytecode without running tests")
        }
        _ => None,
    }
}

fn unwrap_env_prefix(argv: &[String]) -> Option<(&str, &[String])> {
    let mut idx = 0;
    while idx < argv.len() {
        let token = argv[idx].as_str();
        if program_basename(token) == "env" {
            idx += 1;
            while idx < argv.len() && (argv[idx].starts_with('-') || argv[idx].contains('=')) {
                idx += 1;
            }
            continue;
        }
        return Some((token, &argv[idx + 1..]));
    }
    None
}

fn program_basename(program: &str) -> &str {
    Path::new(program)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(program)
}

fn shell_c_script(args: &[String]) -> Option<&str> {
    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        if matches!(arg.as_str(), "-c" | "-lc" | "-ec" | "-ce") {
            return iter.next().map(String::as_str);
        }
    }
    None
}

fn is_noop_shell_script(script: &str) -> bool {
    let trimmed = script.trim();
    if trimmed.is_empty() {
        return true;
    }
    // Split chained clauses; if every non-empty clause is a trivial no-op,
    // the entire script is a no-op.
    let clauses: Vec<&str> = trimmed
        .split([';', '\n'])
        .flat_map(|part| part.split("&&"))
        .flat_map(|part| part.split("||"))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if clauses.is_empty() {
        return true;
    }
    clauses.into_iter().all(is_noop_shell_clause)
}

fn is_noop_shell_clause(clause: &str) -> bool {
    if clause.contains('|') || clause.contains('`') || clause.contains("$(") {
        return false;
    }
    let mut parts = clause.split_whitespace();
    let Some(cmd) = parts.next() else {
        return true;
    };
    match program_basename(cmd) {
        "true" | ":" | "echo" | "printf" => true,
        "exit" => matches!(parts.next(), None | Some("0")),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn sample_feature(id: &str, priority: u32, check: &[&str]) -> Feature {
        Feature::new_failing(
            FeatureId::new(id).unwrap(),
            "cli",
            format!("Implement {id}"),
            vec!["Run CLI and verify stdout".into()],
            check.iter().map(|s| (*s).to_string()).collect(),
            priority,
            None,
        )
    }

    #[test]
    fn feature_id_validation_accepts_clean_ids_and_rejects_bad_ones() {
        for ok in ["F001", "auth_login-2", "1", "a"] {
            let id = FeatureId::new(ok).unwrap();
            assert_eq!(id.as_str(), ok);
        }
        for bad in [
            "", " ", " F001", "F001 ", "-bad", "_bad", "a/b", "a b", "f.1",
        ] {
            assert!(FeatureId::new(bad).is_err(), "expected err for {bad:?}");
        }
        let too_long = "a".repeat(MAX_FEATURE_ID_LEN + 1);
        assert!(FeatureId::new(too_long).is_err());
    }

    #[test]
    fn features_round_trip_and_preserve_invariants() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join(".capy/features.json");

        let mut f1 = sample_feature("F001", 2, &["cargo", "test", "--test", "cli_basic"]);
        let f2 = sample_feature("F002", 1, &["cargo", "test", "--test", "cli_list"]);
        f1.mark_passing(PassingEvidence::new(
            f1.check.clone(),
            0,
            2,
            "2026-12-24T00:00:00Z".into(),
            "test result: ok".into(),
        ));

        let list = FeatureList::new("demo-cli", vec![f1, f2]);
        save_features_atomic(&path, &list).unwrap();

        let loaded = load_features(&path).unwrap();
        assert_eq!(loaded, list);
        assert!(loaded.features[0].passes());
        assert_eq!(loaded.features[0].evidence().unwrap().runs(), 2);
        assert!(!loaded.features[1].passes());
        assert!(loaded.features[1].evidence().is_none());
    }

    #[test]
    fn pick_next_chooses_lowest_priority_number_breaking_ties_by_order() {
        let mut f1 = sample_feature("F001", 1, &["cargo", "test", "f1"]);
        f1.mark_passing(PassingEvidence::new(
            f1.check.clone(),
            0,
            2,
            "2026-12-24T00:00:00Z".into(),
            "ok".into(),
        ));
        let f2 = sample_feature("F002", 3, &["cargo", "test", "f2"]);
        let f3 = sample_feature("F003", 2, &["cargo", "test", "f3"]);
        let f4 = sample_feature("F004", 2, &["cargo", "test", "f4"]);

        let list = FeatureList::new("demo", vec![f1, f2, f3, f4]);
        assert_eq!(list.pick_next().unwrap().id.as_str(), "F003");
    }

    #[test]
    fn validation_rejects_inconsistent_passing_state_and_bad_metadata() {
        // passes: true without evidence
        let raw_no_ev = r#"{
            "schema_version": 1,
            "project": "demo",
            "features": [{
                "id": "F001",
                "category": "cli",
                "description": "Add item",
                "verification_steps": [],
                "check": ["cargo", "test"],
                "priority": 1,
                "passes": true,
                "evidence": null
            }]
        }"#;
        let parsed: FeatureList = serde_json::from_str(raw_no_ev).unwrap();
        assert!(parsed.validate().is_err());

        // passes: false with evidence
        let raw_false_with_ev = r#"{
            "schema_version": 1,
            "project": "demo",
            "features": [{
                "id": "F001",
                "category": "cli",
                "description": "Add item",
                "verification_steps": [],
                "check": ["cargo", "test"],
                "priority": 1,
                "passes": false,
                "evidence": {
                    "command": ["cargo", "test"],
                    "exit_code": 0,
                    "runs": 2,
                    "passed_at": "2026-12-24T00:00:00Z",
                    "output_snippet": "ok"
                }
            }]
        }"#;
        let parsed: FeatureList = serde_json::from_str(raw_false_with_ev).unwrap();
        assert!(parsed.validate().is_err());

        // runs < 2 in forged evidence
        let raw_one_run = r#"{
            "schema_version": 1,
            "project": "demo",
            "features": [{
                "id": "F001",
                "category": "cli",
                "description": "Add item",
                "verification_steps": [],
                "check": ["cargo", "test"],
                "priority": 1,
                "passes": true,
                "evidence": {
                    "command": ["cargo", "test"],
                    "exit_code": 0,
                    "runs": 1,
                    "passed_at": "2026-12-24T00:00:00Z",
                    "output_snippet": "ok"
                }
            }]
        }"#;
        let parsed: FeatureList = serde_json::from_str(raw_one_run).unwrap();
        assert!(parsed.validate().is_err());

        // Duplicate IDs
        let dup = FeatureList::new(
            "demo",
            vec![
                sample_feature("F001", 1, &["cargo", "test"]),
                sample_feature("F001", 2, &["cargo", "test"]),
            ],
        );
        assert!(dup.validate().is_err());

        // Priority 0
        let p0 = FeatureList::new("demo", vec![sample_feature("F001", 0, &["cargo", "test"])]);
        assert!(p0.validate().is_err());

        // Bad schema version
        let mut bad_ver =
            FeatureList::new("demo", vec![sample_feature("F001", 1, &["cargo", "test"])]);
        bad_ver.schema_version = 99;
        assert!(bad_ver.validate().is_err());
    }

    #[test]
    fn validation_rejects_noop_checks_and_accepts_real_checks() {
        for bad in [
            vec![],
            vec![""],
            vec!["   "],
            vec!["true"],
            vec!["/usr/bin/true"],
            vec![":"],
            vec!["echo", "ok"],
            vec!["printf", "ok\n"],
            vec!["env", "FOO=1", "true"],
            vec!["sh", "-c", ""],
            vec!["sh", "-c", "true"],
            vec!["bash", "-c", "exit 0"],
            vec!["sh", "-c", "echo ok && true"],
        ] {
            let argv: Vec<String> = bad.into_iter().map(String::from).collect();
            assert!(
                validate_check_command(&argv, "test").is_err(),
                "expected noop rejection for {argv:?}"
            );
        }

        for ok in [
            vec!["cargo", "test", "--test", "cli"],
            vec!["python3", "-m", "unittest", "discover"],
            vec!["go", "test", "-count=1", "./..."],
            vec!["sh", "-c", "cargo test && echo passed"],
            vec!["env", "RUST_BACKTRACE=1", "cargo", "test"],
        ] {
            let argv: Vec<String> = ok.into_iter().map(String::from).collect();
            assert!(
                validate_check_command(&argv, "test").is_ok(),
                "expected valid check for {argv:?}"
            );
        }
    }

    #[test]
    fn compile_only_warning_flags_build_checks_but_not_tests() {
        for weak in [
            vec!["cargo", "check"],
            vec!["cargo", "build", "--release"],
            vec!["cargo", "clippy"],
            vec!["go", "build", "./..."],
            vec!["go", "vet", "./..."],
            vec!["tsc", "--noEmit"],
            vec!["python3", "-m", "py_compile", "app.py"],
        ] {
            let argv: Vec<String> = weak.into_iter().map(String::from).collect();
            assert!(
                compile_only_warning(&argv).is_some(),
                "expected compile-only warning for {argv:?}"
            );
        }

        for strong in [
            vec!["cargo", "test", "--test", "cli"],
            vec!["go", "test", "-count=1", "./..."],
            vec!["python3", "-m", "unittest", "discover"],
            vec!["npm", "test"],
        ] {
            let argv: Vec<String> = strong.into_iter().map(String::from).collect();
            assert!(
                compile_only_warning(&argv).is_none(),
                "unexpected compile-only warning for {argv:?}"
            );
        }
    }

    #[test]
    fn definitions_hash_ignores_passes_and_evidence_but_detects_definition_edits() {
        let f1 = sample_feature("F001", 1, &["cargo", "test", "f1"]);
        let mut list = FeatureList::new("demo", vec![f1]);
        let before = list.definitions_hash();

        list.features[0].mark_passing(PassingEvidence::new(
            vec!["cargo".into(), "test".into(), "f1".into()],
            0,
            2,
            "2026-12-24T00:00:00Z".into(),
            "ok".into(),
        ));
        assert_eq!(
            list.definitions_hash(),
            before,
            "flipping passes/evidence must not change definitions hash"
        );

        list.features[0].check.push("--nocapture".into());
        assert_ne!(
            list.definitions_hash(),
            before,
            "editing check command must change definitions hash"
        );
    }
}

use crate::HarnessError;
use crate::features::{
    FEATURES_REL_PATH, Feature, FeatureId, FeatureList, compile_only_warning, save_features_atomic,
};
use crate::guard::PROGRESS_REL_PATH;
use crate::trust::{TrustStore, project_trust_hash};
use crate::verify::{
    Detection, VERIFY_REL_PATH, VerifyConfig, detect_language, save_verify_config_atomic,
};
use capy_core::config::WorkUnitSize;
use capy_core::tool::{Tool, ToolError, ToolFuture, Typed, TypedTool};
use schemars::JsonSchema;
use serde::Deserialize;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

const INIT_INSTRUCTIONS: &str = include_str!("../prompts/init.md");

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProposedFeature {
    /// Short unique identifier such as "F001"
    pub id: String,
    /// Category label such as "cli", "core", "storage", or "api"
    pub category: String,
    /// Clear description of the user-visible behavior to implement
    pub description: String,
    /// Concrete end-to-end verification steps a human or harness follows
    #[serde(default)]
    pub verification_steps: Vec<String>,
    /// External argv command (no shell) verifying this feature's behavior
    pub check: Vec<String>,
    /// Priority number (1 = highest priority)
    pub priority: u32,
    /// Optional per-feature command timeout in seconds
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProposeInitArgs {
    /// Short project name
    pub project: String,
    /// Verification commands for `.capy/verify.toml`
    pub verify: VerifyConfig,
    /// Ordered list of initial features (all initialized with passes=false)
    pub features: Vec<ProposedFeature>,
}

/// Validated initialization draft held in memory until the user approves it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InitDraft {
    pub verify: VerifyConfig,
    pub features: FeatureList,
}

impl InitDraft {
    pub fn from_args(args: ProposeInitArgs) -> Result<Self, HarnessError> {
        args.verify.validate()?;
        let mut features = Vec::with_capacity(args.features.len());
        for pf in args.features {
            let id = FeatureId::new(pf.id)?;
            features.push(Feature::new_failing(
                id,
                pf.category,
                pf.description,
                pf.verification_steps,
                pf.check,
                pf.priority,
                pf.timeout_secs,
            ));
        }
        let list = FeatureList::new(args.project, features);
        list.validate()?;
        Ok(Self {
            verify: args.verify,
            features: list,
        })
    }
}

/// Tool exposed exclusively during `capy init` so the model submits a validated
/// draft rather than writing `.capy/*` directly before human review.
pub struct ProposeInitTool {
    draft: Arc<Mutex<Option<InitDraft>>>,
    stop_flag: Arc<AtomicBool>,
}

impl ProposeInitTool {
    pub fn boxed(
        draft: Arc<Mutex<Option<InitDraft>>>,
        stop_flag: Arc<AtomicBool>,
    ) -> Box<dyn Tool> {
        let description = "Submit the proposed `.capy/verify.toml` and `.capy/features.json` \
             draft for user review and approval. Validates all feature IDs, priorities, and check commands.";
        Box::new(Typed::new(
            "propose_init",
            description,
            Self { draft, stop_flag },
        ))
    }
}

impl TypedTool for ProposeInitTool {
    type Input = ProposeInitArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            let validated =
                InitDraft::from_args(input).map_err(|e| ToolError::InvalidInput(e.to_string()))?;
            let count = validated.features.features.len();
            *self.draft.lock().expect("init draft mutex poisoned") = Some(validated);
            self.stop_flag.store(true, Ordering::SeqCst);
            Ok(format!(
                "Draft accepted ({count} feature(s)) and queued for user approval."
            ))
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!(
            "propose_init {} ({} features)",
            input.project,
            input.features.len()
        ))
    }
}

/// Builds the initial user prompt for `capy init "<description>"`, injecting
/// language marker detection results and model profile `unit_size` scoping guidance.
pub fn build_init_prompt(root: &Path, description: &str) -> String {
    build_init_prompt_for_unit(root, description, WorkUnitSize::Medium)
}

pub fn build_init_prompt_for_unit(
    root: &Path,
    description: &str,
    unit_size: WorkUnitSize,
) -> String {
    let detection_note = match detect_language(root) {
        Detection::Detected(lang, cfg) => format!(
            "Detected project language: `{lang}`\n\
             Suggested defaults:\n\
             - build: {:?}\n\
             - test: {:?}\n\
             - smoke: {:?}\n\
             Suggested `.gitignore` entries:\n{}",
            cfg.build,
            cfg.test,
            cfg.smoke,
            lang.default_gitignore()
        ),
        Detection::Ambiguous(langs) => {
            let names: Vec<&str> = langs.iter().map(|l| l.as_str()).collect();
            format!(
                "Detected multiple language markers at project root ({}). \
                 Inspect the repo and specify explicit `verify` commands in `propose_init`.",
                names.join(", ")
            )
        }
        Detection::Unknown => {
            "No existing language marker found at project root. Choose the appropriate language \
             for the user's description, scaffold minimal starter files if helpful, and specify \
             explicit `verify` commands in `propose_init`."
                .into()
        }
    };

    let sizing_guidance = match unit_size {
        WorkUnitSize::Small => {
            "Target work unit size: `small`. Decompose the project into small, tightly scoped \
             single-concern features (~1–3 file edits each) that fit comfortably in a small local \
             model context window and can be verified by one focused command."
        }
        WorkUnitSize::Medium => {
            "Target work unit size: `medium`. Decompose the project into standard cohesive \
             user-visible features, each verifiable by one clear end-to-end check."
        }
        WorkUnitSize::Large => {
            "Target work unit size: `large`. Cohesive multi-step capabilities per feature are \
             acceptable as long as each feature remains independently verifiable."
        }
    };

    format!(
        "{INIT_INSTRUCTIONS}\n\
         ## Project root\n{}\n\n\
         ## Environment detection\n{detection_note}\n\n\
         ## Feature scoping (`unit_size`)\n{sizing_guidance}\n\n\
         ## User project description\n{}\n",
        root.display(),
        description.trim()
    )
}

/// Renders every verify command and every feature check clearly for human
/// approval, highlighting compile-only checks with a visible warning.
pub fn render_approval_summary(draft: &InitDraft) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "=== Proposed project memory: {} ===\n\n",
        draft.features.project
    ));

    out.push_str(&format!("Verification config ({VERIFY_REL_PATH}):\n"));
    out.push_str(&format!("  language: {}\n", draft.verify.language));
    out.push_str(&format!(
        "  build:    {}\n",
        format_argv(&draft.verify.build)
    ));
    out.push_str(&format!(
        "  test:     {}\n",
        format_argv(&draft.verify.test)
    ));
    out.push_str(&format!(
        "  smoke:    {}\n",
        format_argv(&draft.verify.smoke)
    ));
    if let Some(secs) = draft.verify.timeout_secs {
        out.push_str(&format!("  timeout:  {secs}s\n"));
    }
    if let Some(warn) = compile_only_warning(&draft.verify.smoke) {
        out.push_str(&format!("  ⚠ WARNING (smoke): {warn}\n"));
    }

    out.push_str(&format!(
        "\nFeatures ({FEATURES_REL_PATH}, {} total, all passes=false):\n",
        draft.features.features.len()
    ));

    let mut warning_count = 0usize;
    for f in &draft.features.features {
        out.push_str(&format!(
            "\n  {} [P{}, {}] {}\n",
            f.id, f.priority, f.category, f.description
        ));
        out.push_str(&format!("    check: {}\n", format_argv(&f.check)));
        if let Some(warn) = f.compile_only_warning() {
            warning_count += 1;
            out.push_str(&format!("    ⚠ WARNING: {warn}\n"));
        }
        for (i, step) in f.verification_steps.iter().enumerate() {
            out.push_str(&format!("    step {}: {step}\n", i + 1));
        }
    }

    if warning_count > 0 {
        out.push_str(&format!(
            "\n⚠ {warning_count} feature(s) have compile-only checks — press `r` to ask for behavioral checks before approving.\n"
        ));
    }

    out
}

/// Atomically writes `.capy/features.json`, `.capy/verify.toml`, and initial
/// `.capy/progress.md`, then records the approved hash in `TrustStore`.
/// Never runs `git commit` automatically.
pub fn write_init_files(
    root: &Path,
    draft: &InitDraft,
    trust: &TrustStore,
) -> Result<(), HarnessError> {
    draft.verify.validate()?;
    draft.features.validate()?;

    let verify_path = root.join(VERIFY_REL_PATH);
    let features_path = root.join(FEATURES_REL_PATH);
    let progress_path = root.join(PROGRESS_REL_PATH);

    save_verify_config_atomic(&verify_path, &draft.verify)?;
    save_features_atomic(&features_path, &draft.features)?;

    let ts = capy_core::session::utc_now_rfc3339();
    let progress = format!(
        "# Progress — {}\n\n- {ts}: Initialized {} feature(s) via `capy init`.\n",
        draft.features.project,
        draft.features.features.len()
    );
    capy_tools::write_atomic(&progress_path, progress.as_bytes())?;

    let verify_bytes = fs::read(&verify_path)
        .map_err(|e| HarnessError::io(format!("failed to read {}", verify_path.display()), e))?;
    let hash = project_trust_hash(&verify_bytes, &draft.features);
    trust.record_trust(root, &hash)?;
    Ok(())
}

fn format_argv(argv: &[String]) -> String {
    if argv.is_empty() {
        "(none)".into()
    } else {
        argv.join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::load_features;
    use crate::verify::load_verify_config;
    use serde_json::json;
    use tempfile::TempDir;

    #[tokio::test]
    async fn propose_init_validates_draft_flags_compile_only_and_writes_files_without_git_commit() {
        let proj = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        let trust = TrustStore::at_path(data.path().join("trusted.json"));

        let draft_slot = Arc::new(Mutex::new(None));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tool = ProposeInitTool::boxed(Arc::clone(&draft_slot), Arc::clone(&stop_flag));

        // Rejects trivial no-op check
        let bad = tool
            .run(json!({
                "project": "kv",
                "verify": {
                    "language": "rust",
                    "build": ["cargo", "build"],
                    "test": ["cargo", "test"],
                    "smoke": ["cargo", "test"]
                },
                "features": [{
                    "id": "F001",
                    "category": "cli",
                    "description": "Set key",
                    "check": ["true"],
                    "priority": 1
                }]
            }))
            .await;
        assert!(bad.is_err());
        assert!(!stop_flag.load(Ordering::SeqCst));

        // Accepts valid draft and highlights compile-only warning in summary
        let ok = tool
            .run(json!({
                "project": "kv",
                "verify": {
                    "language": "rust",
                    "build": ["cargo", "build"],
                    "test": ["cargo", "test"],
                    "smoke": ["cargo", "test"]
                },
                "features": [
                    {
                        "id": "F001",
                        "category": "cli",
                        "description": "Set key",
                        "verification_steps": ["Run kv set a 1"],
                        "check": ["cargo", "test", "--test", "cli_set"],
                        "priority": 1
                    },
                    {
                        "id": "F002",
                        "category": "cli",
                        "description": "Compile check example",
                        "check": ["cargo", "check"],
                        "priority": 2
                    }
                ]
            }))
            .await
            .unwrap();
        assert!(ok.contains("2 feature(s)"), "{ok}");
        assert!(stop_flag.load(Ordering::SeqCst));

        let draft = draft_slot.lock().unwrap().clone().unwrap();
        assert!(draft.features.features.iter().all(|f| !f.passes()));

        let summary = render_approval_summary(&draft);
        assert!(summary.contains("cargo test --test cli_set"), "{summary}");
        assert!(summary.contains("⚠ WARNING:"), "{summary}");

        write_init_files(proj.path(), &draft, &trust).unwrap();
        assert!(proj.path().join(FEATURES_REL_PATH).is_file());
        assert!(proj.path().join(VERIFY_REL_PATH).is_file());
        assert!(proj.path().join(PROGRESS_REL_PATH).is_file());
        assert!(!proj.path().join(".git").exists(), "init must not run git");

        let loaded_features = load_features(&proj.path().join(FEATURES_REL_PATH)).unwrap();
        let loaded_verify = load_verify_config(&proj.path().join(VERIFY_REL_PATH)).unwrap();
        assert_eq!(loaded_features.features.len(), 2);
        assert_eq!(loaded_verify.language, "rust");

        let verify_bytes = fs::read(proj.path().join(VERIFY_REL_PATH)).unwrap();
        let hash = project_trust_hash(&verify_bytes, &loaded_features);
        assert!(trust.is_trusted(proj.path(), &hash).unwrap());
    }
}

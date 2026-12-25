use crate::HarnessError;
use crate::features::{
    FEATURES_REL_PATH, Feature, FeatureId, FeatureList, compile_only_warning, save_features_atomic,
};
use crate::guard::{PROGRESS_REL_PATH, SPEC_REL_PATH};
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
const MAX_SPEC_BYTES: usize = 8_000;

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

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WritePlanArgs {
    /// Short project name
    pub project: String,
    /// Concise high-level goal of the project (user-facing, no code snippets)
    pub goal: String,
    /// Key user-visible workflows / behaviors the software must support
    pub user_flows: Vec<String>,
    /// High-level constraints (language, storage, CLI/API conventions, error handling)
    #[serde(default)]
    pub constraints: Vec<String>,
    /// Explicit non-goals / out-of-scope items so scope stays focused
    #[serde(default)]
    pub out_of_scope: Vec<String>,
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
    /// High-level user-facing `.capy/spec.md` produced by the Planner role (when `use_planner = true`).
    pub spec_md: Option<String>,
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
            spec_md: None,
        })
    }

    pub fn from_plan_args(args: WritePlanArgs) -> Result<Self, HarnessError> {
        if args.goal.trim().is_empty() {
            return Err(HarnessError::Validation(
                "write_plan `goal` must not be empty".into(),
            ));
        }
        if args.user_flows.is_empty() || args.user_flows.iter().all(|f| f.trim().is_empty()) {
            return Err(HarnessError::Validation(
                "write_plan requires at least one concrete entry in `user_flows`".into(),
            ));
        }
        let spec_md = render_spec_markdown(&args);
        if spec_md.contains("```") {
            return Err(HarnessError::Validation(
                "write_plan spec must stay high-level and user-facing (remove fenced code blocks ``` from goal/user_flows/constraints/out_of_scope)".into(),
            ));
        }
        if spec_md.len() > MAX_SPEC_BYTES {
            return Err(HarnessError::Validation(format!(
                "write_plan spec is too long ({} bytes > {MAX_SPEC_BYTES} byte limit); keep the spec high-level without implementation blueprints",
                spec_md.len()
            )));
        }
        let mut draft = Self::from_args(ProposeInitArgs {
            project: args.project,
            verify: args.verify,
            features: args.features,
        })?;
        draft.spec_md = Some(spec_md);
        Ok(draft)
    }
}

fn render_spec_markdown(args: &WritePlanArgs) -> String {
    let mut out = format!(
        "# Spec: {}\n\n## Goal\n{}\n\n## User Flows\n",
        args.project.trim(),
        args.goal.trim()
    );
    for flow in &args.user_flows {
        let trimmed = flow.trim();
        if !trimmed.is_empty() {
            out.push_str(&format!("- {trimmed}\n"));
        }
    }
    if !args.constraints.is_empty() {
        out.push_str("\n## Constraints\n");
        for item in &args.constraints {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                out.push_str(&format!("- {trimmed}\n"));
            }
        }
    }
    if !args.out_of_scope.is_empty() {
        out.push_str("\n## Out of Scope\n");
        for item in &args.out_of_scope {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                out.push_str(&format!("- {trimmed}\n"));
            }
        }
    }
    out
}

/// Tool exposed exclusively to the Planner role during `capy init` (when `use_planner = true`)
/// to produce a validated high-level `.capy/spec.md`, `.capy/verify.toml`, and `.capy/features.json`
/// for one-shot human approval.
pub struct WritePlanTool {
    draft: Arc<Mutex<Option<InitDraft>>>,
    stop_flag: Arc<AtomicBool>,
}

impl WritePlanTool {
    pub fn boxed(
        draft: Arc<Mutex<Option<InitDraft>>>,
        stop_flag: Arc<AtomicBool>,
    ) -> Box<dyn Tool> {
        let description = "Submit the high-level project spec (`.capy/spec.md`), verification config \
             (`.capy/verify.toml`), and ordered feature list (`.capy/features.json`) for user review \
             and approval. Rejects fenced code blocks and oversized implementation blueprints.";
        Box::new(Typed::new(
            "write_plan",
            description,
            Self { draft, stop_flag },
        ))
    }
}

impl TypedTool for WritePlanTool {
    type Input = WritePlanArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            let validated = InitDraft::from_plan_args(input)
                .map_err(|e| ToolError::InvalidInput(e.to_string()))?;
            let count = validated.features.features.len();
            *self.draft.lock().expect("plan draft mutex poisoned") = Some(validated);
            self.stop_flag.store(true, Ordering::SeqCst);
            Ok(format!(
                "Plan accepted (spec + {count} feature(s)) and queued for user approval."
            ))
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!(
            "write_plan {} ({} features)",
            input.project,
            input.features.len()
        ))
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

/// Builds the Planner role user prompt for `capy init "<description>"` when `use_planner = true`.
pub fn build_planner_prompt_for_unit(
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
             - smoke: {:?}\n",
            cfg.build, cfg.test, cfg.smoke
        ),
        Detection::Ambiguous(langs) => {
            let names: Vec<&str> = langs.iter().map(|l| l.as_str()).collect();
            format!(
                "Detected multiple language markers at project root ({}). \
                 Inspect the repo (read-only) and specify explicit `verify` commands in `write_plan`.",
                names.join(", ")
            )
        }
        Detection::Unknown => {
            "Empty or uninitialized repository (no language marker at root). Do NOT try to create \
             starter files — make minimal project scaffolding Feature `F001` for the Generator, and \
             specify explicit `verify` commands in `write_plan`."
                .into()
        }
    };

    let sizing_guidance = match unit_size {
        WorkUnitSize::Small => {
            "Target work unit size: `small`. Decompose into tightly scoped single-concern features \
             (~1–3 file edits each) verifiable by one focused command."
        }
        WorkUnitSize::Medium => {
            "Target work unit size: `medium`. Decompose into standard cohesive user-visible features, \
             each verifiable by one clear end-to-end check."
        }
        WorkUnitSize::Large => {
            "Target work unit size: `large`. Cohesive multi-step capabilities per feature are acceptable \
             as long as each feature remains independently verifiable."
        }
    };

    format!(
        "## Project root\n{}\n\n\
         ## Environment detection\n{detection_note}\n\
         ## Feature scoping (`unit_size`)\n{sizing_guidance}\n\n\
         ## User project description\n{}\n\n\
         Inspect any existing files using `glob`/`grep`/`read_file`, then call `write_plan` with a \
         high-level user-facing spec (no fenced code blocks) and ordered features.\n",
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
    if let Some(spec) = &draft.spec_md {
        out.push_str(&format!("High-level spec ({SPEC_REL_PATH}):\n{spec}\n"));
    }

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
    if let Some(spec) = &draft.spec_md {
        let spec_path = root.join(SPEC_REL_PATH);
        capy_tools::write_atomic(&spec_path, spec.as_bytes())?;
    }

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

    #[tokio::test]
    async fn write_plan_enforces_high_level_spec_and_writes_spec_md() {
        let proj = TempDir::new().unwrap();
        let data = TempDir::new().unwrap();
        let trust = TrustStore::at_path(data.path().join("trusted.json"));

        let draft_slot = Arc::new(Mutex::new(None));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let tool = WritePlanTool::boxed(Arc::clone(&draft_slot), Arc::clone(&stop_flag));

        // Rejects fenced code blocks in spec fields.
        let fenced_err = tool
            .run(json!({
                "project": "todo",
                "goal": "A CLI todo manager\n```rust\nstruct Todo {}\n```",
                "user_flows": ["User adds a task via `todo add`"],
                "verify": {
                    "language": "rust",
                    "build": ["cargo", "build"],
                    "test": ["cargo", "test"],
                    "smoke": ["cargo", "test"]
                },
                "features": [{
                    "id": "F001",
                    "category": "cli",
                    "description": "Add task",
                    "check": ["cargo", "test", "add"],
                    "priority": 1
                }]
            }))
            .await
            .unwrap_err();
        assert!(
            fenced_err.to_string().contains("fenced code blocks"),
            "{fenced_err}"
        );
        assert!(!stop_flag.load(Ordering::SeqCst));

        // Accepts clean high-level plan and writes .capy/spec.md alongside features + verify.
        let ok = tool
            .run(json!({
                "project": "todo",
                "goal": "A fast command-line todo list persisted locally in JSON.",
                "user_flows": [
                    "Add a task with a title and priority",
                    "List open tasks sorted by priority",
                    "Mark a task done by ID"
                ],
                "constraints": ["Single binary, deterministic exit codes"],
                "out_of_scope": ["Cloud sync or web UI"],
                "verify": {
                    "language": "rust",
                    "build": ["cargo", "build"],
                    "test": ["cargo", "test"],
                    "smoke": ["cargo", "test"]
                },
                "features": [{
                    "id": "F001",
                    "category": "cli",
                    "description": "Scaffold crate and add-task command",
                    "verification_steps": ["Run add and verify task appears in list"],
                    "check": ["cargo", "test", "add"],
                    "priority": 1
                }]
            }))
            .await
            .unwrap();
        assert!(ok.contains("spec + 1 feature(s)"), "{ok}");
        assert!(stop_flag.load(Ordering::SeqCst));

        let draft = draft_slot.lock().unwrap().clone().unwrap();
        assert!(draft.spec_md.as_deref().unwrap().contains("## User Flows"));
        let summary = render_approval_summary(&draft);
        assert!(summary.contains(SPEC_REL_PATH), "{summary}");

        write_init_files(proj.path(), &draft, &trust).unwrap();
        assert!(proj.path().join(SPEC_REL_PATH).is_file());
        assert!(proj.path().join(FEATURES_REL_PATH).is_file());
        assert!(proj.path().join(VERIFY_REL_PATH).is_file());
    }
}

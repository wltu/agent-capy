use crate::HarnessError;
use crate::features::{
    FEATURES_REL_PATH, Feature, FeatureId, PassingEvidence, load_features, save_features_atomic,
    validate_check_command,
};
use crate::features_tool::{
    FeatureVerification, SessionFeatureOutcome, truncate_snippet, verify_feature_and_smoke,
};
use crate::guard::{ProtectedFiles, verify_or_denied};
use crate::verify::VerifyConfig;
use capy_core::sandbox::SandboxRuntime;
use capy_core::tool::{Tool, ToolError, ToolFuture, ToolSpec, Typed, TypedTool};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub const SPRINTS_REL_DIR: &str = ".capy/sprints";
const REQUIRED_PASS_RUNS: u8 = 2;
const EVIDENCE_SNIPPET_MAX_BYTES: usize = 500;

/// Allocates the next sequential sprint directory `.capy/sprints/001-<feature_id>/`
/// and ensures `.capy/sprints/` is present in `.gitignore` if a `.gitignore` exists.
#[derive(Debug, Clone)]
pub struct SprintPaths {
    pub sprint_id: String,
    pub rel_dir: PathBuf,
    pub abs_dir: PathBuf,
}

impl SprintPaths {
    pub fn allocate(project_root: &Path, feature_id: &FeatureId) -> Result<Self, HarnessError> {
        let sprints_root = project_root.join(SPRINTS_REL_DIR);
        fs::create_dir_all(&sprints_root).map_err(|e| {
            HarnessError::io(format!("failed to create {}", sprints_root.display()), e)
        })?;

        let mut max_num = 0u32;
        for entry in fs::read_dir(&sprints_root).map_err(|e| {
            HarnessError::io(format!("failed to read {}", sprints_root.display()), e)
        })? {
            let entry = entry.map_err(|e| {
                HarnessError::io(format!("failed to read {}", sprints_root.display()), e)
            })?;
            let name = entry.file_name();
            if let Some(s) = name.to_str()
                && let Some((prefix, _)) = s.split_once('-')
                && let Ok(n) = prefix.parse::<u32>()
            {
                max_num = max_num.max(n);
            }
        }

        let next = max_num.saturating_add(1);
        let sprint_id = format!("{next:03}-{feature_id}");
        let rel_dir = PathBuf::from(SPRINTS_REL_DIR).join(&sprint_id);
        let abs_dir = project_root.join(&rel_dir);
        fs::create_dir_all(&abs_dir)
            .map_err(|e| HarnessError::io(format!("failed to create {}", abs_dir.display()), e))?;

        Ok(Self {
            sprint_id,
            rel_dir,
            abs_dir,
        })
    }

    pub fn open(project_root: &Path, sprint_id: &str) -> Result<Self, HarnessError> {
        crate::runner::validate_safe_id("sprint_id", sprint_id)?;
        let rel_dir = PathBuf::from(SPRINTS_REL_DIR).join(sprint_id);
        let abs_dir = project_root.join(&rel_dir);
        fs::create_dir_all(&abs_dir)
            .map_err(|e| HarnessError::io(format!("failed to create {}", abs_dir.display()), e))?;
        Ok(Self {
            sprint_id: sprint_id.to_string(),
            rel_dir,
            abs_dir,
        })
    }

    pub fn rel_file(&self, name: &str) -> PathBuf {
        self.rel_dir.join(name)
    }

    pub fn abs_file(&self, name: &str) -> PathBuf {
        self.abs_dir.join(name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Criterion {
    /// Short unique criterion ID such as "C1", "C2"
    pub id: String,
    /// Concrete observable behavior that must hold for this criterion to pass
    pub description: String,
    /// External argv command (no shell) proving this criterion (e.g. ["cargo", "test", "foo"])
    pub check_command: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SprintContract {
    pub sprint_id: String,
    pub feature_id: FeatureId,
    pub round: u32,
    pub summary: String,
    pub criteria: Vec<Criterion>,
    pub agreed: bool,
}

impl SprintContract {
    pub fn default_from_feature(sprint_id: &str, feature: &Feature) -> Self {
        let mut criteria = vec![Criterion {
            id: "C1".into(),
            description: feature.description.clone(),
            check_command: feature.check.clone(),
        }];
        for (idx, step) in feature.verification_steps.iter().enumerate() {
            if idx == 0 && step.trim().eq_ignore_ascii_case(feature.description.trim()) {
                continue;
            }
            criteria.push(Criterion {
                id: format!("C{}", criteria.len() + 1),
                description: step.clone(),
                check_command: feature.check.clone(),
            });
        }
        Self {
            sprint_id: sprint_id.to_string(),
            feature_id: feature.id.clone(),
            round: 0,
            summary: format!("Default contract for {}", feature.id),
            criteria,
            agreed: true,
        }
    }

    pub fn validate(&self) -> Result<(), HarnessError> {
        if self.summary.trim().is_empty() {
            return Err(HarnessError::Validation(
                "contract `summary` must not be empty".into(),
            ));
        }
        if self.criteria.is_empty() {
            return Err(HarnessError::Validation(
                "contract must contain at least one criterion".into(),
            ));
        }
        let mut seen = HashSet::new();
        for c in &self.criteria {
            let id = c.id.trim();
            if id.is_empty() {
                return Err(HarnessError::Validation(
                    "contract criterion `id` must not be empty".into(),
                ));
            }
            if !seen.insert(id.to_string()) {
                return Err(HarnessError::Validation(format!(
                    "duplicate contract criterion id `{id}`"
                )));
            }
            if c.description.trim().is_empty() {
                return Err(HarnessError::Validation(format!(
                    "contract criterion `{id}` description must not be empty"
                )));
            }
            validate_check_command(&c.check_command, &format!("contract criterion `{id}`"))?;
        }
        Ok(())
    }

    pub fn render_markdown(&self) -> String {
        let status = if self.agreed { "AGREED" } else { "DRAFT" };
        let mut out = format!(
            "# Sprint Contract: {} ({})\n\n\
             - Feature: `{}`\n\
             - Round: {}\n\
             - Status: {status}\n\n\
             ## Summary\n{}\n\n\
             ## Done Criteria\n\n\
             | ID | Criterion | Verification Command |\n\
             |---|---|---|\n",
            self.sprint_id,
            status,
            self.feature_id,
            self.round,
            self.summary.trim()
        );
        for c in &self.criteria {
            let desc = c.description.replace('|', "\\|").replace('\n', " ");
            let cmd = c.check_command.join(" ").replace('|', "\\|");
            out.push_str(&format!("| `{}` | {desc} | `{cmd}` |\n", c.id));
        }
        out
    }

    pub fn save(
        &self,
        paths: &SprintPaths,
        guard: &Arc<Mutex<ProtectedFiles>>,
    ) -> Result<(), HarnessError> {
        self.validate()?;
        let md = self.render_markdown();
        let json = serde_json::to_string_pretty(self).map_err(|e| HarnessError::Serialize {
            context: "contract.json".into(),
            message: e.to_string(),
        })?;
        capy_tools::write_atomic(&paths.abs_file("contract.md"), md.as_bytes())?;
        capy_tools::write_atomic(&paths.abs_file("contract.json"), json.as_bytes())?;
        let mut g = guard.lock().expect("protected files mutex poisoned");
        g.refresh_path(paths.rel_file("contract.md"))?;
        g.refresh_path(paths.rel_file("contract.json"))?;
        Ok(())
    }

    pub fn load(paths: &SprintPaths) -> Result<Option<Self>, HarnessError> {
        let path = paths.abs_file("contract.json");
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(HarnessError::io(
                    format!("failed to read {}", path.display()),
                    e,
                ));
            }
        };
        let contract: Self =
            serde_json::from_slice(&bytes).map_err(|source| HarnessError::Json { path, source })?;
        Ok(Some(contract))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ContractReview {
    /// True if the contract criteria and checks are clear, behavioral, and complete
    pub accepted: bool,
    /// Concise review summary explaining acceptance or required amendments
    pub feedback: String,
    /// Specific amendments required when `accepted == false`
    #[serde(default)]
    pub requested_changes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SprintReport {
    pub sprint_id: String,
    pub feature_id: FeatureId,
    pub round: u32,
    pub summary: String,
    pub checks_run: Vec<String>,
    pub notes: Option<String>,
    pub check_output: String,
}

impl SprintReport {
    pub fn render_markdown(&self) -> String {
        let mut out = format!(
            "# Sprint Report: {} (Round {})\n\n\
             - Feature: `{}`\n\n\
             ## Summary\n{}\n\n\
             ## Checks Run\n",
            self.sprint_id,
            self.round,
            self.feature_id,
            self.summary.trim()
        );
        for check in &self.checks_run {
            out.push_str(&format!("- `{check}`\n"));
        }
        if let Some(notes) = &self.notes
            && !notes.trim().is_empty()
        {
            out.push_str(&format!("\n## Implementation Notes\n{}\n", notes.trim()));
        }
        out.push_str(&format!(
            "\n## Harness Verification Output\n```\n{}\n```\n",
            self.check_output.trim_end()
        ));
        out
    }

    pub fn save(
        &self,
        paths: &SprintPaths,
        guard: &Arc<Mutex<ProtectedFiles>>,
    ) -> Result<(), HarnessError> {
        let md = self.render_markdown();
        let json = serde_json::to_string_pretty(self).map_err(|e| HarnessError::Serialize {
            context: "report.json".into(),
            message: e.to_string(),
        })?;
        capy_tools::write_atomic(&paths.abs_file("report.md"), md.as_bytes())?;
        capy_tools::write_atomic(&paths.abs_file("report.json"), json.as_bytes())?;
        let mut g = guard.lock().expect("protected files mutex poisoned");
        g.refresh_path(paths.rel_file("report.md"))?;
        g.refresh_path(paths.rel_file("report.json"))?;
        Ok(())
    }

    pub fn load(paths: &SprintPaths) -> Result<Option<Self>, HarnessError> {
        let path = paths.abs_file("report.json");
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => {
                return Err(HarnessError::io(
                    format!("failed to read {}", path.display()),
                    e,
                ));
            }
        };
        let report: Self =
            serde_json::from_slice(&bytes).map_err(|source| HarnessError::Json { path, source })?;
        Ok(Some(report))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum VerdictKind {
    Pass,
    Fail,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CriterionGrade {
    /// Exact criterion ID from contract.md (e.g. "C1")
    pub criterion_id: String,
    /// True only if the criterion passed with concrete observed command evidence
    pub passed: bool,
    /// Exact command executed via `run` or `bash` to verify this criterion
    pub command: String,
    /// Concrete observed output/evidence from running `command`
    pub evidence: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SprintVerdict {
    pub sprint_id: String,
    pub feature_id: FeatureId,
    pub round: u32,
    pub verdict: VerdictKind,
    pub summary: String,
    pub criteria: Vec<CriterionGrade>,
    pub stub_flags: Vec<String>,
}

impl SprintVerdict {
    pub fn render_markdown(&self) -> String {
        let badge = match self.verdict {
            VerdictKind::Pass => "PASS",
            VerdictKind::Fail => "FAIL",
        };
        let mut out = format!(
            "# Evaluator Feedback: {} (Round {} — {badge})\n\n\
             - Feature: `{}`\n\
             - Verdict: **{badge}**\n\n\
             ## Summary\n{}\n\n\
             ## Criteria Results\n\n\
             | ID | Result | Command | Observed Evidence |\n\
             |---|---|---|---|\n",
            self.sprint_id,
            self.round,
            self.feature_id,
            self.summary.trim()
        );
        for c in &self.criteria {
            let res = if c.passed { "PASS" } else { "FAIL" };
            let cmd = c.command.replace('|', "\\|").replace('\n', " ");
            let ev = c.evidence.replace('|', "\\|").replace('\n', " ");
            out.push_str(&format!(
                "| `{}` | {res} | `{cmd}` | {ev} |\n",
                c.criterion_id
            ));
        }
        if !self.stub_flags.is_empty() {
            out.push_str("\n## Stub Detection Red Flags\n");
            for flag in &self.stub_flags {
                out.push_str(&format!("- {flag}\n"));
            }
        }
        out
    }

    pub fn save(
        &self,
        paths: &SprintPaths,
        guard: &Arc<Mutex<ProtectedFiles>>,
    ) -> Result<(), HarnessError> {
        let md = self.render_markdown();
        let json = serde_json::to_string_pretty(self).map_err(|e| HarnessError::Serialize {
            context: "verdict.json".into(),
            message: e.to_string(),
        })?;
        capy_tools::write_atomic(&paths.abs_file("feedback.md"), md.as_bytes())?;
        capy_tools::write_atomic(&paths.abs_file("verdict.json"), json.as_bytes())?;
        let mut g = guard.lock().expect("protected files mutex poisoned");
        g.refresh_path(paths.rel_file("feedback.md"))?;
        g.refresh_path(paths.rel_file("verdict.json"))?;
        Ok(())
    }
}

/// Tool decorator for Evaluator's `run` and `bash` tools that records every
/// executed command string so `GradeSprintTool` can verify that cited evidence
/// came from commands that actually ran during this Evaluator session.
pub struct CommandLogTool {
    inner: Box<dyn Tool>,
    executed: Arc<Mutex<Vec<String>>>,
}

impl CommandLogTool {
    pub fn wrap(inner: Box<dyn Tool>, executed: Arc<Mutex<Vec<String>>>) -> Box<dyn Tool> {
        Box::new(Self { inner, executed })
    }
}

impl Tool for CommandLogTool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn spec(&self) -> ToolSpec {
        self.inner.spec()
    }

    fn preview(&self, input: &Value) -> Result<String, ToolError> {
        self.inner.preview(input)
    }

    fn is_read_only(&self) -> bool {
        self.inner.is_read_only()
    }

    fn side_effect(&self) -> capy_core::tool::SideEffect {
        self.inner.side_effect()
    }

    fn run<'a>(&'a self, input: Value) -> ToolFuture<'a> {
        let denied_git = evaluator_unsafe_git_flag(self.inner.name(), &input);
        let denied_bg = self.inner.name() == "bash"
            && input.get("background").and_then(Value::as_bool) == Some(true);
        let recorded = extract_command_string(self.inner.name(), &input);
        let executed = Arc::clone(&self.executed);
        Box::pin(async move {
            if let Some(flag) = denied_git {
                return Err(ToolError::Denied(format!(
                    "evaluator `git` commands may not use `{flag}`"
                )));
            }
            if denied_bg {
                return Err(ToolError::Denied(
                    "evaluator may not launch background bash jobs; run commands synchronously"
                        .into(),
                ));
            }
            let res = self.inner.run(input).await;
            if res.is_ok()
                && let Some(cmd) = recorded
            {
                executed
                    .lock()
                    .expect("executed commands mutex poisoned")
                    .push(cmd);
            }
            res
        })
    }
}

fn evaluator_unsafe_git_flag(tool_name: &str, input: &Value) -> Option<String> {
    if tool_name != "run" {
        return None;
    }
    let prog = input.get("program")?.as_str()?;
    let is_git = Path::new(prog)
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n == "git");
    if !is_git {
        return None;
    }
    let args = input.get("args")?.as_array()?;
    let arg_strs: Vec<&str> = args.iter().filter_map(Value::as_str).collect();
    let is_diff = arg_strs.first().copied() == Some("diff");
    for arg in &arg_strs {
        if *arg == "--output"
            || arg.starts_with("--output=")
            || *arg == "--ext-diff"
            || *arg == "--textconv"
            || *arg == "--no-index"
            || *arg == "--orderfile"
            || arg.starts_with("--orderfile=")
            || arg.starts_with("-O")
        {
            return Some((*arg).to_string());
        }
        // Reject outside-repo paths on `git diff` so implicit `--no-index` cannot read host files.
        if is_diff && !arg.starts_with('-') {
            let p = Path::new(arg);
            if p.is_absolute()
                || p.components()
                    .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return Some((*arg).to_string());
            }
        }
    }
    None
}

fn extract_command_string(tool_name: &str, input: &Value) -> Option<String> {
    match tool_name {
        "run" => {
            let prog = input.get("program")?.as_str()?.trim();
            if prog.is_empty() {
                return None;
            }
            let mut parts = vec![prog.to_string()];
            if let Some(args) = input.get("args").and_then(Value::as_array) {
                for a in args {
                    if let Some(s) = a.as_str() {
                        parts.push(s.to_string());
                    }
                }
            }
            Some(parts.join(" "))
        }
        "bash" => input
            .get("command")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        _ => None,
    }
}

fn normalize_cmd_for_match(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn command_was_executed(cited: &str, executed: &[String]) -> bool {
    let norm_cited = normalize_cmd_for_match(cited);
    if norm_cited.is_empty() {
        return false;
    }
    executed
        .iter()
        .any(|ran| normalize_cmd_for_match(ran) == norm_cited)
}

// ---------------------------------------------------------------------------
// ProposeContractTool (Generator, contract phase)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProposeContractArgs {
    /// Concise summary of what this sprint will deliver
    pub summary: String,
    /// Concrete behavioral done criteria with external verification commands
    pub criteria: Vec<Criterion>,
}

pub struct ProposeContractTool {
    pub sprint_paths: SprintPaths,
    pub feature_id: FeatureId,
    pub round: u32,
    pub guard: Arc<Mutex<ProtectedFiles>>,
    pub out: Arc<Mutex<Option<SprintContract>>>,
    pub stop_flag: Arc<AtomicBool>,
}

impl ProposeContractTool {
    pub fn boxed(self) -> Box<dyn Tool> {
        let desc = "Propose the sprint contract (done criteria + external verification commands) \
                    for Evaluator review before writing code. Writes `.capy/sprints/<id>/contract.md` \
                    and `contract.json`.";
        Box::new(Typed::new("propose_contract", desc, self))
    }
}

impl TypedTool for ProposeContractTool {
    type Input = ProposeContractArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            verify_or_denied(&self.guard)?;
            let contract = SprintContract {
                sprint_id: self.sprint_paths.sprint_id.clone(),
                feature_id: self.feature_id.clone(),
                round: self.round,
                summary: input.summary,
                criteria: input.criteria,
                agreed: false,
            };
            contract
                .save(&self.sprint_paths, &self.guard)
                .map_err(|e| ToolError::InvalidInput(e.to_string()))?;
            let count = contract.criteria.len();
            *self.out.lock().expect("contract slot mutex poisoned") = Some(contract);
            self.stop_flag.store(true, Ordering::SeqCst);
            Ok(format!(
                "Sprint contract draft saved ({count} criterion/criteria) for Evaluator review."
            ))
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!(
            "propose_contract ({} criteria)",
            input.criteria.len()
        ))
    }
}

// ---------------------------------------------------------------------------
// ReviewContractTool (Evaluator, contract phase)
// ---------------------------------------------------------------------------

pub struct ReviewContractTool {
    pub sprint_paths: SprintPaths,
    pub draft: SprintContract,
    pub guard: Arc<Mutex<ProtectedFiles>>,
    pub out: Arc<Mutex<Option<ContractReview>>>,
    pub stop_flag: Arc<AtomicBool>,
}

impl ReviewContractTool {
    pub fn boxed(self) -> Box<dyn Tool> {
        let desc = "Accept or request amendments to the Generator's sprint contract draft. \
                    When accepting, marks contract.md/contract.json as AGREED; when amending, \
                    requires concrete `feedback` and `requested_changes`.";
        Box::new(Typed::new("review_contract", desc, self))
    }
}

impl TypedTool for ReviewContractTool {
    type Input = ContractReview;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            verify_or_denied(&self.guard)?;
            if input.feedback.trim().is_empty() {
                return Err(ToolError::InvalidInput(
                    "`feedback` must not be empty".into(),
                ));
            }
            if !input.accepted && input.requested_changes.iter().all(|c| c.trim().is_empty()) {
                return Err(ToolError::InvalidInput(
                    "rejecting a contract requires at least one concrete entry in `requested_changes`"
                        .into(),
                ));
            }
            if input.accepted {
                let mut agreed = self.draft.clone();
                agreed.agreed = true;
                agreed
                    .save(&self.sprint_paths, &self.guard)
                    .map_err(|e| ToolError::Execution(e.to_string()))?;
            }
            let status_msg = if input.accepted {
                "Sprint contract ACCEPTED and finalized."
            } else {
                "Sprint contract amendments recorded for Generator revision."
            };
            *self.out.lock().expect("contract review mutex poisoned") = Some(input);
            self.stop_flag.store(true, Ordering::SeqCst);
            Ok(status_msg.into())
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!(
            "review_contract ({})",
            if input.accepted { "accept" } else { "amend" }
        ))
    }
}

// ---------------------------------------------------------------------------
// SubmitReportTool (Generator, gated completion when use_evaluator = true)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SubmitReportArgs {
    /// Concise 1-line summary of what was implemented
    pub summary: String,
    /// Commands you ran to verify the implementation
    #[serde(default)]
    pub checks_run: Vec<String>,
    /// Optional notes on edge cases handled or files changed
    #[serde(default)]
    pub notes: Option<String>,
}

pub struct SubmitReportTool {
    pub project_root: PathBuf,
    pub sprint_paths: SprintPaths,
    pub verify: VerifyConfig,
    pub active_feature: Feature,
    pub round: u32,
    pub default_timeout: Duration,
    pub guard: Arc<Mutex<ProtectedFiles>>,
    pub outcome: Arc<Mutex<SessionFeatureOutcome>>,
    pub out: Arc<Mutex<Option<SprintReport>>>,
    pub stop_flag: Arc<AtomicBool>,
    pub sandbox: Option<Arc<SandboxRuntime>>,
}

impl SubmitReportTool {
    pub fn boxed(self) -> Box<dyn Tool> {
        let desc = "Submit your completed implementation for Evaluator review. Runs the active \
                    feature's check command twice plus the smoke check, writes `report.md` and \
                    `report.json` under `.capy/sprints/`, and hands off to the Evaluator (does NOT \
                    flip `passes=true` until the Evaluator approves via `grade_sprint`).";
        Box::new(Typed::new("submit_report", desc, self))
    }
}

impl TypedTool for SubmitReportTool {
    type Input = SubmitReportArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            if input.summary.trim().is_empty() {
                return Err(ToolError::InvalidInput(
                    "`summary` must not be empty".into(),
                ));
            }
            verify_or_denied(&self.guard)?;

            let check_timeout = self
                .active_feature
                .timeout_secs
                .or(self.verify.timeout_secs)
                .map(Duration::from_secs)
                .unwrap_or(self.default_timeout);
            let smoke_timeout = self
                .verify
                .timeout_secs
                .map(Duration::from_secs)
                .unwrap_or(self.default_timeout);

            // Run the feature check back-to-back plus smoke check before handing off.
            let last_run = match verify_feature_and_smoke(
                &self.project_root,
                &self.active_feature.check,
                check_timeout,
                &self.verify.smoke,
                smoke_timeout,
                &self.guard,
                self.sandbox.as_deref(),
            )
            .await?
            {
                FeatureVerification::Passed { last_run } => last_run,
                FeatureVerification::CheckFailed {
                    run,
                    flaky,
                    formatted,
                } => {
                    let mut guard_out = self.outcome.lock().expect("outcome mutex poisoned");
                    guard_out.last_check_output = Some(formatted.clone());
                    if flaky {
                        guard_out.flaky_detected = true;
                    }
                    return Ok(format!(
                        "Submission rejected for `{}`: check (run {run}/{REQUIRED_PASS_RUNS}) failed (passes remains false; fix before resubmitting).\n{formatted}",
                        self.active_feature.id
                    ));
                }
                FeatureVerification::SmokeFailed { formatted } => {
                    self.outcome
                        .lock()
                        .expect("outcome mutex poisoned")
                        .last_check_output = Some(formatted.clone());
                    return Ok(format!(
                        "Submission rejected for `{}`: smoke check failed (fix baseline regression before resubmitting).\n{formatted}",
                        self.active_feature.id
                    ));
                }
            };

            let snippet = truncate_snippet(&last_run.format_for_tool(), EVIDENCE_SNIPPET_MAX_BYTES);
            let mut checks_run = input.checks_run;
            let primary_cmd = self.active_feature.check.join(" ");
            if !checks_run.iter().any(|c| c.trim() == primary_cmd) {
                checks_run.insert(0, primary_cmd);
            }
            let report = SprintReport {
                sprint_id: self.sprint_paths.sprint_id.clone(),
                feature_id: self.active_feature.id.clone(),
                round: self.round,
                summary: input.summary.trim().to_string(),
                checks_run,
                notes: input.notes,
                check_output: snippet,
            };
            report
                .save(&self.sprint_paths, &self.guard)
                .map_err(|e| ToolError::Execution(e.to_string()))?;

            {
                let mut o = self.outcome.lock().expect("outcome mutex poisoned");
                o.submitted_for_eval = true;
                o.summary = Some(report.summary.clone());
                o.last_check_output = None;
            }
            *self.out.lock().expect("report slot mutex poisoned") = Some(report);
            self.stop_flag.store(true, Ordering::SeqCst);

            Ok(format!(
                "Report submitted for `{}` (2x check + smoke passed). Handing off to Evaluator for grading.",
                self.active_feature.id
            ))
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!("submit_report {}", input.summary))
    }
}

// ---------------------------------------------------------------------------
// GradeSprintTool (Evaluator, grading phase)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GradeSprintArgs {
    /// Overall verdict ("pass" or "fail"). Forced to "fail" if ANY criterion has passed=false.
    pub verdict: VerdictKind,
    /// Concise overall justification citing the strongest evidence or failure
    pub summary: String,
    /// One entry per criterion ID in contract.md (all criteria must be graded with real command evidence)
    pub criteria: Vec<CriterionGrade>,
}

pub struct GradeSprintTool {
    pub project_root: PathBuf,
    pub sprint_paths: SprintPaths,
    pub feature: Feature,
    pub contract: SprintContract,
    pub round: u32,
    pub stub_flags: Vec<String>,
    pub executed_commands: Arc<Mutex<Vec<String>>>,
    pub guard: Arc<Mutex<ProtectedFiles>>,
    pub out: Arc<Mutex<Option<SprintVerdict>>>,
    pub stop_flag: Arc<AtomicBool>,
}

impl GradeSprintTool {
    pub fn boxed(self) -> Box<dyn Tool> {
        let desc = "Submit the final Pass/Fail sprint grade with per-criterion command + observed \
                    output evidence. Rejects approvals missing evidence or citing commands not \
                    actually executed during this Evaluator session; any single failing criterion \
                    forces verdict=fail. Only Pass flips `passes=true` in `.capy/features.json`.";
        Box::new(Typed::new("grade_sprint", desc, self))
    }
}

impl TypedTool for GradeSprintTool {
    type Input = GradeSprintArgs;

    fn run<'a>(&'a self, input: Self::Input) -> ToolFuture<'a> {
        Box::pin(async move {
            verify_or_denied(&self.guard)?;

            if input.summary.trim().is_empty() {
                return Err(ToolError::InvalidInput(
                    "grade_sprint requires a non-empty `summary`".into(),
                ));
            }
            if input.criteria.is_empty() {
                return Err(ToolError::InvalidInput(
                    "grade_sprint requires grading every criterion in the contract".into(),
                ));
            }

            let expected_ids: Vec<&str> = self
                .contract
                .criteria
                .iter()
                .map(|c| c.id.as_str())
                .collect();
            let mut seen_ids = HashSet::new();
            let executed = self
                .executed_commands
                .lock()
                .expect("executed commands mutex poisoned")
                .clone();

            for g in &input.criteria {
                let cid = g.criterion_id.trim();
                if cid.is_empty() {
                    return Err(ToolError::InvalidInput(
                        "every criterion entry must specify a non-empty `criterion_id`".into(),
                    ));
                }
                if !expected_ids.contains(&cid) {
                    return Err(ToolError::InvalidInput(format!(
                        "unknown criterion_id `{cid}`; expected one of: {}",
                        expected_ids.join(", ")
                    )));
                }
                if !seen_ids.insert(cid.to_string()) {
                    return Err(ToolError::InvalidInput(format!(
                        "duplicate grade for criterion_id `{cid}`"
                    )));
                }
                if g.command.trim().is_empty() || g.evidence.trim().is_empty() {
                    return Err(ToolError::InvalidInput(format!(
                        "criterion `{cid}` must include both non-empty `command` and observed `evidence`"
                    )));
                }
                if !command_was_executed(&g.command, &executed) {
                    return Err(ToolError::InvalidInput(format!(
                        "criterion `{cid}` cites command `{}` which was NOT executed via `run` or `bash` during this Evaluator session; run the verification command first and cite its actual output",
                        g.command.trim()
                    )));
                }
            }

            let missing: Vec<&str> = expected_ids
                .iter()
                .copied()
                .filter(|id| !seen_ids.contains(*id))
                .collect();
            if !missing.is_empty() {
                return Err(ToolError::InvalidInput(format!(
                    "missing grade(s) for contract criteria: {}",
                    missing.join(", ")
                )));
            }

            let all_passed = input.criteria.iter().all(|c| c.passed);
            if input.verdict == VerdictKind::Pass && !all_passed {
                return Err(ToolError::InvalidInput(
                    "cannot set `verdict: \"pass\"` when one or more criteria have `passed: false`; set `verdict: \"fail\"`".into(),
                ));
            }
            let effective_verdict = if all_passed {
                input.verdict
            } else {
                VerdictKind::Fail
            };

            let verdict = SprintVerdict {
                sprint_id: self.sprint_paths.sprint_id.clone(),
                feature_id: self.feature.id.clone(),
                round: self.round,
                verdict: effective_verdict,
                summary: input.summary.trim().to_string(),
                criteria: input.criteria,
                stub_flags: self.stub_flags.clone(),
            };
            verdict
                .save(&self.sprint_paths, &self.guard)
                .map_err(|e| ToolError::Execution(e.to_string()))?;

            if verdict.verdict == VerdictKind::Pass {
                let features_path = self.project_root.join(FEATURES_REL_PATH);
                let mut list = load_features(&features_path)
                    .map_err(|e| ToolError::Execution(e.to_string()))?;
                if let Some(feat) = list.get_mut(&self.feature.id) {
                    let snippet = truncate_snippet(&verdict.summary, EVIDENCE_SNIPPET_MAX_BYTES);
                    feat.mark_passing(PassingEvidence::new(
                        self.feature.check.clone(),
                        0,
                        REQUIRED_PASS_RUNS,
                        capy_core::session::utc_now_rfc3339(),
                        format!("[evaluator pass] {snippet}"),
                    ));
                }
                save_features_atomic(&features_path, &list)
                    .map_err(|e| ToolError::Execution(e.to_string()))?;
                self.guard
                    .lock()
                    .expect("protected files mutex poisoned")
                    .refresh_path(FEATURES_REL_PATH)
                    .map_err(|e| ToolError::Execution(e.to_string()))?;
            }

            let badge = match verdict.verdict {
                VerdictKind::Pass => "PASS",
                VerdictKind::Fail => "FAIL",
            };
            *self.out.lock().expect("verdict slot mutex poisoned") = Some(verdict);
            self.stop_flag.store(true, Ordering::SeqCst);

            Ok(format!(
                "Sprint `{}` graded {badge}. Wrote feedback.md and verdict.json.",
                self.sprint_paths.sprint_id
            ))
        })
    }

    fn preview(&self, input: &Self::Input) -> Result<String, ToolError> {
        Ok(format!(
            "grade_sprint ({:?}, {} criteria)",
            input.verdict,
            input.criteria.len()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::features::FeatureList;
    use serde_json::json;
    use tempfile::TempDir;

    fn make_feature_and_contract(
        dir: &TempDir,
    ) -> (
        Feature,
        SprintPaths,
        SprintContract,
        Arc<Mutex<ProtectedFiles>>,
    ) {
        let feat = Feature::new_failing(
            FeatureId::new("F001").unwrap(),
            "core",
            "Parse input cleanly",
            vec!["Reject empty input".into()],
            vec!["sh".into(), "-c".into(), "test -f ok".into()],
            1,
            Some(5),
        );
        let list = FeatureList::new("demo", vec![feat.clone()]);
        save_features_atomic(&dir.path().join(FEATURES_REL_PATH), &list).unwrap();
        let guard = Arc::new(Mutex::new(ProtectedFiles::snapshot(dir.path()).unwrap()));
        let paths = SprintPaths::allocate(dir.path(), &feat.id).unwrap();
        let contract = SprintContract {
            sprint_id: paths.sprint_id.clone(),
            feature_id: feat.id.clone(),
            round: 1,
            summary: "Implement parser".into(),
            criteria: vec![
                Criterion {
                    id: "C1".into(),
                    description: "Happy path passes".into(),
                    check_command: vec!["cargo".into(), "test".into(), "happy".into()],
                },
                Criterion {
                    id: "C2".into(),
                    description: "Empty input rejected".into(),
                    check_command: vec!["cargo".into(), "test".into(), "empty".into()],
                },
            ],
            agreed: true,
        };
        contract.save(&paths, &guard).unwrap();
        (feat, paths, contract, guard)
    }

    #[tokio::test]
    async fn grade_sprint_rejects_missing_evidence_unexecuted_command_and_contradictory_pass() {
        let dir = TempDir::new().unwrap();
        let (feat, paths, contract, guard) = make_feature_and_contract(&dir);
        let executed = Arc::new(Mutex::new(vec!["cargo test happy".to_string()]));
        let out = Arc::new(Mutex::new(None));
        let stop = Arc::new(AtomicBool::new(false));

        let tool = GradeSprintTool {
            project_root: dir.path().to_path_buf(),
            sprint_paths: paths.clone(),
            feature: feat.clone(),
            contract: contract.clone(),
            round: 1,
            stub_flags: vec![],
            executed_commands: Arc::clone(&executed),
            guard: Arc::clone(&guard),
            out: Arc::clone(&out),
            stop_flag: Arc::clone(&stop),
        }
        .boxed();

        // 1. Missing evidence rejected.
        let err = tool
            .run(json!({
                "verdict": "pass",
                "summary": "looks good",
                "criteria": [
                    { "criterion_id": "C1", "passed": true, "command": "cargo test happy", "evidence": "" },
                    { "criterion_id": "C2", "passed": true, "command": "cargo test empty", "evidence": "ok" }
                ]
            }))
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("non-empty `command` and observed `evidence`"),
            "{err}"
        );

        // 2. Command never executed via run/bash rejected (anti-fabrication).
        let err = tool
            .run(json!({
                "verdict": "pass",
                "summary": "looks good",
                "criteria": [
                    { "criterion_id": "C1", "passed": true, "command": "cargo test happy", "evidence": "1 passed" },
                    { "criterion_id": "C2", "passed": true, "command": "cargo test empty", "evidence": "1 passed" }
                ]
            }))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("NOT executed"), "{err}");

        // 2b. Substring bypass rejected (running `cargo test happy` must NOT satisfy
        // citing `cargo test happy && cargo test empty` or shorter prefix `cargo test`).
        for spoofed in ["cargo test happy && cargo test empty", "cargo test"] {
            let err = tool
                .run(json!({
                    "verdict": "pass",
                    "summary": "spoofed",
                    "criteria": [
                        { "criterion_id": "C1", "passed": true, "command": "cargo test happy", "evidence": "1 passed" },
                        { "criterion_id": "C2", "passed": true, "command": spoofed, "evidence": "1 passed" }
                    ]
                }))
                .await
                .unwrap_err();
            assert!(err.to_string().contains("NOT executed"), "{spoofed}: {err}");
        }

        // Record second command as executed.
        executed.lock().unwrap().push("cargo test empty".into());

        // 3. Contradictory Pass when C2 failed rejected!
        let err = tool
            .run(json!({
                "verdict": "pass",
                "summary": "mostly works",
                "criteria": [
                    { "criterion_id": "C1", "passed": true, "command": "cargo test happy", "evidence": "1 passed" },
                    { "criterion_id": "C2", "passed": false, "command": "cargo test empty", "evidence": "panicked" }
                ]
            }))
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("cannot set `verdict: \"pass\"`"),
            "{err}"
        );

        // 4. Valid Fail writes feedback.md + verdict.json and keeps passes=false.
        let msg = tool
            .run(json!({
                "verdict": "fail",
                "summary": "C2 panicked on empty input",
                "criteria": [
                    { "criterion_id": "C1", "passed": true, "command": "cargo test happy", "evidence": "1 passed" },
                    { "criterion_id": "C2", "passed": false, "command": "cargo test empty", "evidence": "panicked" }
                ]
            }))
            .await
            .unwrap();
        assert!(msg.contains("FAIL"), "{msg}");
        assert!(stop.load(Ordering::SeqCst));
        assert!(paths.abs_file("feedback.md").is_file());
        assert!(paths.abs_file("verdict.json").is_file());
        let saved = load_features(&dir.path().join(FEATURES_REL_PATH)).unwrap();
        assert!(!saved.get(&feat.id).unwrap().passes());

        // 5. Valid Pass flips passes=true in features.json!
        stop.store(false, Ordering::SeqCst);
        let msg_pass = tool
            .run(json!({
                "verdict": "pass",
                "summary": "All criteria verified",
                "criteria": [
                    { "criterion_id": "C1", "passed": true, "command": "cargo test happy", "evidence": "1 passed" },
                    { "criterion_id": "C2", "passed": true, "command": "cargo test empty", "evidence": "1 passed" }
                ]
            }))
            .await
            .unwrap();
        assert!(msg_pass.contains("PASS"), "{msg_pass}");
        let saved2 = load_features(&dir.path().join(FEATURES_REL_PATH)).unwrap();
        assert!(saved2.get(&feat.id).unwrap().passes());
    }

    #[tokio::test]
    async fn command_log_tool_blocks_unsafe_git_flags_and_skips_failed_runs() {
        struct StubTool {
            name: &'static str,
            fail: bool,
        }
        impl Tool for StubTool {
            fn name(&self) -> &str {
                self.name
            }
            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    name: self.name.into(),
                    description: "stub".into(),
                    parameters: json!({}),
                }
            }
            fn preview(&self, _input: &Value) -> Result<String, ToolError> {
                Ok(self.name.into())
            }
            fn run<'a>(&'a self, _input: Value) -> ToolFuture<'a> {
                let fail = self.fail;
                Box::pin(async move {
                    if fail {
                        Err(ToolError::Execution("boom".into()))
                    } else {
                        Ok("ok".into())
                    }
                })
            }
        }

        let log = Arc::new(Mutex::new(Vec::new()));
        let ok_run = CommandLogTool::wrap(
            Box::new(StubTool {
                name: "run",
                fail: false,
            }),
            Arc::clone(&log),
        );
        // Unsafe git diff flags and outside-repo paths are denied before running and not logged.
        for bad_args in [
            vec!["diff", "--output=src/lib.rs"],
            vec!["diff", "--no-index", "/etc/hosts", "/dev/null"],
            vec!["diff", "/etc/hosts", "/dev/null"],
            vec!["diff", "../outside.txt"],
            vec!["diff", "-O/etc/passwd"],
        ] {
            let err = ok_run
                .run(json!({"program": "git", "args": bad_args}))
                .await
                .unwrap_err();
            assert!(matches!(err, ToolError::Denied(_)), "{err:?}");
        }
        assert!(log.lock().unwrap().is_empty());

        // Safe git diff succeeds and is logged.
        ok_run
            .run(json!({"program": "git", "args": ["diff", "src/lib.rs"]}))
            .await
            .unwrap();
        assert_eq!(*log.lock().unwrap(), vec!["git diff src/lib.rs"]);

        // Errored run is NOT logged as executed evidence.
        let err_run = CommandLogTool::wrap(
            Box::new(StubTool {
                name: "run",
                fail: true,
            }),
            Arc::clone(&log),
        );
        let _ = err_run
            .run(json!({"program": "cargo", "args": ["test"]}))
            .await
            .unwrap_err();
        assert_eq!(*log.lock().unwrap(), vec!["git diff src/lib.rs"]);
    }
}

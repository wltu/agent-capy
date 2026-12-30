//! Headless (`capy -p --attempts N`) and interactive (`/parallel`) driver wiring
//! `capy-harness::parallel` into the CLI, REPL, and TUI.

use crate::cli::{DIM, RED, RESET};
use crate::{
    BuiltinToolsConfig, SandboxVerbosity, build_context_manager, build_provider,
    build_provider_for_role, diagnostics, exit, headless, init_sandbox_runtime,
    load_agents_with_notice, parse_bool_flag, provider_kind_name, register_builtin_tools,
    time_travel,
};
use capy_core::catalog::ModelCatalog;
use capy_core::config::{AppConfig, ModelPrice, RoleKind};
use capy_core::message::Message;
use capy_core::policy::Policy;
use capy_core::prompts::Prompts;
use capy_core::provider::Provider;
use capy_core::session::{self, SessionChainMeta, SessionEvent, SessionWriter};
use capy_core::text::sanitize_terminal_text;
use capy_core::tool::Registry;
use capy_harness::HarnessError;
use capy_harness::features::{FEATURES_REL_PATH, load_features};
use capy_harness::judge::{AttemptSummary, WinnerSelectionReason};
use capy_harness::parallel::{
    AttemptEnvFactory, AttemptEnvFuture, AttemptEnvironment, AttemptStage, CheckCommand,
    DiversityMode, ParallelConfig, ParallelProgressEvent, ParallelRunOutcome, default_concurrency,
    default_model_concurrency, run_parallel_attempts,
};
use capy_harness::trust::{TrustStore, project_trust_hash};
use capy_harness::verify::{VERIFY_REL_PATH, load_verify_config};
use capy_harness::worktree::{
    BuildEnvOverrides, apply_patch, check_patch_applies, cleanup_all_registered_worktrees,
};
use capy_tools::{PathGuard, write_atomic};
use std::collections::BTreeMap;
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use time::OffsetDateTime;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

const DEFAULT_CHECK_TIMEOUT_SECS: u64 = 120;
#[cfg(feature = "tui")]
const MAX_PREVIEW_DIFF_CHARS: usize = 8_000;

/// Stored result of the most recent interactive `/parallel` run (paired with its original task
/// so follow-up `--apply-attempt N` logs the real task rather than an empty string).
#[derive(Debug, Clone)]
pub struct LastParallelRun {
    pub task: String,
    pub outcome: ParallelRunOutcome,
}

/// Options for running parallel attempts from `capy -p --attempts N`.
#[derive(Debug, Clone)]
pub struct HeadlessParallelOptions {
    pub task: String,
    pub attempts: usize,
    pub concurrency: Option<usize>,
    pub model_concurrency: Option<usize>,
    pub check: Option<String>,
    pub diversity: DiversityMode,
    pub wait_all: bool,
    pub model_judge: bool,
    pub judge_model: Option<String>,
    pub apply: bool,
    pub output_patch: Option<PathBuf>,
    pub shared_target: bool,
    pub allow_writes: bool,
    pub trust: bool,
    pub no_sandbox: bool,
    pub temperature: Option<f32>,
    pub output_format: headless::OutputFormat,
    pub seed_history: Vec<Message>,
}

/// Parsed arguments for the interactive `/parallel` slash command in TUI & REPL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedParallelSlashArgs {
    pub task: String,
    pub attempts: usize,
    pub concurrency: Option<usize>,
    pub model_concurrency: Option<usize>,
    pub check: Option<String>,
    pub diversity: DiversityMode,
    pub wait_all: bool,
    pub model_judge: bool,
    pub judge_model: Option<String>,
    pub shared_target: bool,
    /// Inspect diff of a specific attempt from the previous `/parallel` run.
    pub diff_attempt: Option<usize>,
    /// Apply a specific attempt from the previous `/parallel` run.
    pub apply_attempt: Option<usize>,
}

/// Parses `/parallel [--attempts N] [--concurrency K] [--model-concurrency M] [--check "cmd"]
/// [--diversity both|temp|prompt|none] [--wait-all] [--model-judge] [--judge-model M]
/// [--shared-target] <task>` (plus `--diff <id>` / `--apply-attempt <id>`).
pub fn parse_parallel_slash_args(raw: &str) -> Result<ParsedParallelSlashArgs, String> {
    let tokens = split_shell_words(raw)?;
    let mut attempts: usize = 4;
    let mut concurrency: Option<usize> = None;
    let mut model_concurrency: Option<usize> = None;
    let mut check: Option<String> = None;
    let mut diversity = DiversityMode::Both;
    let mut wait_all = false;
    let mut model_judge = false;
    let mut judge_model: Option<String> = None;
    let mut shared_target = false;
    let mut diff_attempt: Option<usize> = None;
    let mut apply_attempt: Option<usize> = None;
    let mut task_parts: Vec<String> = Vec::new();

    let mut end_of_opts = false;
    let mut i = 0;
    while i < tokens.len() {
        let tok = &tokens[i];
        if end_of_opts {
            task_parts.push(tok.clone());
            i += 1;
            continue;
        }
        if tok == "--" {
            end_of_opts = true;
            i += 1;
            continue;
        }
        let (flag, inline_val) = match tok.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f, Some(v)),
            _ => (tok.as_str(), None),
        };
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            if let Some(v) = inline_val {
                return Ok(v.to_string());
            }
            *idx += 1;
            tokens
                .get(*idx)
                .cloned()
                .ok_or_else(|| format!("{name} requires a value"))
        };

        match flag {
            "--attempts" | "-n" => {
                let v = next_val(&mut i, "--attempts")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --attempts `{v}` (expected >= 1)"))?;
                if n == 0 {
                    return Err("--attempts must be >= 1".into());
                }
                attempts = n;
            }
            "--concurrency" => {
                let v = next_val(&mut i, "--concurrency")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --concurrency `{v}` (expected >= 1)"))?;
                if n == 0 {
                    return Err("--concurrency must be >= 1".into());
                }
                concurrency = Some(n);
            }
            "--model-concurrency" => {
                let v = next_val(&mut i, "--model-concurrency")?;
                let n: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --model-concurrency `{v}` (expected >= 1)"))?;
                if n == 0 {
                    return Err("--model-concurrency must be >= 1".into());
                }
                model_concurrency = Some(n);
            }
            "--check" => {
                let v = next_val(&mut i, "--check")?;
                if v.trim().is_empty() {
                    return Err("--check must not be empty".into());
                }
                check = Some(v);
            }
            "--diversity" => {
                let v = next_val(&mut i, "--diversity")?;
                diversity = DiversityMode::parse(&v)?;
            }
            "--wait-all" => {
                wait_all = parse_bool_flag(flag, inline_val)?;
            }
            "--model-judge" => {
                model_judge = parse_bool_flag(flag, inline_val)?;
            }
            "--judge-model" => {
                let v = next_val(&mut i, "--judge-model")?;
                if v.trim().is_empty() {
                    return Err("--judge-model must not be empty".into());
                }
                judge_model = Some(v);
                model_judge = true;
            }
            "--shared-target" => {
                shared_target = parse_bool_flag(flag, inline_val)?;
            }
            "--diff" => {
                let v = next_val(&mut i, "--diff")?;
                let id: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --diff attempt id `{v}`"))?;
                diff_attempt = Some(id);
            }
            "--apply-attempt" => {
                let v = next_val(&mut i, "--apply-attempt")?;
                let id: usize = v
                    .parse()
                    .map_err(|_| format!("invalid --apply-attempt id `{v}`"))?;
                apply_attempt = Some(id);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown /parallel option: {other}"));
            }
            _ => task_parts.push(tok.clone()),
        }
        i += 1;
    }

    let task = task_parts.join(" ");
    if task.trim().is_empty() && diff_attempt.is_none() && apply_attempt.is_none() {
        return Err(
            "usage: /parallel [--attempts N] [--check \"cmd\"] [--wait-all] [--model-judge] <task>"
                .into(),
        );
    }

    Ok(ParsedParallelSlashArgs {
        task,
        attempts,
        concurrency,
        model_concurrency,
        check,
        diversity,
        wait_all,
        model_judge,
        judge_model,
        shared_target,
        diff_attempt,
        apply_attempt,
    })
}

fn split_shell_words(input: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut escaped = false;
    let mut has_token = false;

    for ch in input.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            has_token = true;
            continue;
        }
        match ch {
            '\\' if !in_single => {
                escaped = true;
                has_token = true;
            }
            '\'' if !in_double => {
                in_single = !in_single;
                has_token = true;
            }
            '"' if !in_single => {
                in_double = !in_double;
                has_token = true;
            }
            c if c.is_whitespace() && !in_single && !in_double => {
                if has_token {
                    words.push(std::mem::take(&mut cur));
                    has_token = false;
                }
            }
            c => {
                cur.push(c);
                has_token = true;
            }
        }
    }

    if in_single || in_double {
        return Err("unclosed quote in /parallel arguments".into());
    }
    if escaped {
        cur.push('\\');
    }
    if has_token {
        words.push(cur);
    }
    Ok(words)
}

/// Resolves `--check` or falls back to trusted `.capy/verify.toml`.
pub fn resolve_check_command(
    project_root: &Path,
    explicit_check: Option<&str>,
    trust_override: bool,
) -> anyhow::Result<Option<(CheckCommand, Duration)>> {
    if let Some(raw) = explicit_check {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(exit::UsageError::new("--check command must not be empty").into());
        }
        return Ok(Some((
            CheckCommand::Shell(trimmed.to_string()),
            Duration::from_secs(DEFAULT_CHECK_TIMEOUT_SECS),
        )));
    }

    let verify_path = project_root.join(VERIFY_REL_PATH);
    if !verify_path.is_file() {
        return Ok(None);
    }
    let verify = load_verify_config(&verify_path)?;
    if !trust_override {
        let features_path = project_root.join(FEATURES_REL_PATH);
        let trusted = if features_path.is_file()
            && let Ok(verify_bytes) = std::fs::read(&verify_path)
            && let Ok(features) = load_features(&features_path)
            && let Ok(store) = TrustStore::default_store()
        {
            let hash = project_trust_hash(&verify_bytes, &features);
            store.is_trusted(project_root, &hash).unwrap_or(false)
        } else {
            false
        };
        if !trusted {
            return Ok(None);
        }
    }
    let timeout = Duration::from_secs(verify.timeout_secs.unwrap_or(DEFAULT_CHECK_TIMEOUT_SECS));
    Ok(Some((CheckCommand::Argv(verify.test), timeout)))
}

/// Builds the optional `--model-judge` provider and its optional model price:
/// 1. Explicit `--judge-model` (accepts `provider:model` or `model`)
/// 2. Configured `[roles.evaluator]` model
/// 3. Fallback to the active attempt provider
pub fn resolve_judge_provider(
    app_config: &AppConfig,
    judge_model_override: Option<&str>,
    fallback_provider: Arc<dyn Provider>,
    fallback_price: Option<ModelPrice>,
) -> anyhow::Result<(Arc<dyn Provider>, Option<ModelPrice>)> {
    if let Some(raw) = judge_model_override {
        let (target_provider, model_name) = diagnostics::parse_model_spec(raw);
        if model_name.is_empty() {
            return Err(exit::UsageError::new("--judge-model must not be empty").into());
        }
        let mut cfg = app_config.clone();
        let kind = target_provider.unwrap_or(cfg.provider);
        cfg.provider = kind;
        cfg.providers.get_mut(kind).model = Some(model_name);
        cfg.model = None;
        cfg.validate()?;
        let built = build_provider(&cfg, false)?;
        let catalog = ModelCatalog::load_best();
        let price = cfg.price_for_with_catalog(cfg.provider, built.model(), &catalog);
        return Ok((Arc::from(built), price));
    }

    if app_config.roles.evaluator.model.is_some() || app_config.roles.evaluator.provider.is_some() {
        let (prov, role) = build_provider_for_role(app_config, RoleKind::Evaluator, false)?;
        let catalog = ModelCatalog::load_best();
        let price = app_config.price_for_with_catalog(role.provider, prov.model(), &catalog);
        return Ok((Arc::from(prov), price));
    }

    Ok((fallback_provider, fallback_price))
}

/// Resolves concrete (non-glob) `[permissions].deny_paths` against both `worktree_path`
/// and `main_project_root` so OS sandboxes block `run`/`bash` reads of denied files too.
fn resolve_denied_read_paths(
    worktree_path: &Path,
    main_project_root: &Path,
    deny_paths: &[String],
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for raw in deny_paths {
        let trimmed = raw.trim();
        if trimmed.is_empty()
            || trimmed.contains('*')
            || trimmed.contains('?')
            || trimmed.contains('[')
        {
            continue;
        }
        let p = Path::new(trimmed);
        if p.is_absolute() {
            out.push(p.to_path_buf());
        } else {
            out.push(worktree_path.join(p));
            out.push(main_project_root.join(p));
        }
    }
    out
}

/// Takes a best-effort safety checkpoint (for `/undo`) before applying a winning parallel patch.
pub async fn apply_patch_with_safety_checkpoint(
    cwd: &Path,
    app_config: &AppConfig,
    session_id: Option<&str>,
    patch: &[u8],
) -> Result<(), HarnessError> {
    let mgr = time_travel::checkpoint_manager_for(cwd, app_config);
    let _ = mgr
        .create_safety_checkpoint(session_id.unwrap_or("parallel"))
        .await;
    apply_patch(cwd, patch).await
}

/// Picks the default candidate to offer in interactive confirmation (winner, or best non-empty diff).
pub fn select_default_candidate(outcome: &ParallelRunOutcome) -> Option<&AttemptSummary> {
    outcome.winner().or_else(|| {
        outcome
            .verdict
            .ranked_attempt_ids
            .iter()
            .find_map(|id| outcome.attempts.iter().find(|a| a.attempt_id == *id))
            .filter(|a| !a.diff.patch.is_empty())
    })
}

/// Shared setup parameters for building a parallel run across headless CLI, REPL, and TUI.
pub struct PrepareParallelParams<'a> {
    pub cwd: &'a Path,
    pub app_config: &'a AppConfig,
    pub loaded_prompts: &'a Prompts,
    pub provider: Arc<dyn Provider>,
    pub price: Option<ModelPrice>,
    pub task: String,
    pub attempts: usize,
    pub concurrency: Option<usize>,
    pub model_concurrency: Option<usize>,
    pub explicit_check: Option<&'a str>,
    pub trust_override: bool,
    pub diversity: DiversityMode,
    pub wait_all: bool,
    pub model_judge: bool,
    pub judge_model: Option<&'a str>,
    pub shared_target: bool,
    pub allow_writes: bool,
    pub no_sandbox: bool,
    pub fail_closed_sandbox: bool,
    pub quiet_warnings: bool,
    pub interactive_manual_fallback: bool,
    pub temperature: Option<f32>,
    pub parent_session_id: Option<String>,
    pub seed_history: Vec<Message>,
}

pub struct PreparedParallelRun {
    pub cfg: ParallelConfig,
    pub factory: Arc<CliAttemptFactory>,
    pub judge_provider: Option<Arc<dyn Provider>>,
    pub judge_price: Option<ModelPrice>,
    pub chain_id: String,
}

pub fn prepare_parallel_run(
    params: PrepareParallelParams<'_>,
) -> anyhow::Result<PreparedParallelRun> {
    let resolved_check =
        resolve_check_command(params.cwd, params.explicit_check, params.trust_override)?;
    if !params.interactive_manual_fallback && resolved_check.is_none() && !params.model_judge {
        return Err(exit::UsageError::new(
            "parallel attempts in headless (-p) mode require `--check <cmd>`, \
             a trusted `.capy/verify.toml` (pass `--trust`), or `--model-judge`",
        )
        .into());
    }
    let (check_cmd, check_timeout) = match resolved_check {
        Some((cmd, timeout)) => (Some(cmd), timeout),
        None => (None, Duration::from_secs(DEFAULT_CHECK_TIMEOUT_SECS)),
    };
    let manual_without_check =
        params.interactive_manual_fallback && check_cmd.is_none() && !params.model_judge;
    let concurrency = params
        .concurrency
        .unwrap_or_else(|| default_concurrency(params.provider.name(), params.attempts));
    let model_concurrency = params
        .model_concurrency
        .unwrap_or_else(|| default_model_concurrency(params.provider.name(), params.attempts));

    let (judge_provider, judge_price) = if params.model_judge {
        let (jp, jprice) = resolve_judge_provider(
            params.app_config,
            params.judge_model,
            Arc::clone(&params.provider),
            params.price,
        )?;
        (Some(jp), jprice)
    } else {
        (None, None)
    };

    let chain_id = Uuid::now_v7().to_string();
    let factory = Arc::new(CliAttemptFactory {
        main_project_root: params.cwd.to_path_buf(),
        app_config: params.app_config.clone(),
        loaded_prompts: params.loaded_prompts.clone(),
        provider: params.provider,
        allow_writes: params.allow_writes,
        no_sandbox: params.no_sandbox,
        fail_closed_sandbox: params.fail_closed_sandbox,
        quiet_warnings: params.quiet_warnings,
        chain_id: chain_id.clone(),
        parent_session_id: params.parent_session_id,
    });

    let cfg = ParallelConfig {
        project_dir: params.cwd.to_path_buf(),
        task: params.task,
        attempts: params.attempts,
        concurrency,
        model_concurrency,
        diversity: params.diversity,
        base_temperature: params.temperature,
        max_turns: params.app_config.max_turns,
        check: check_cmd,
        check_timeout,
        stop_on_first_pass: !params.wait_all && !manual_without_check,
        manual_without_check,
        shared_target: params.shared_target,
        price: params.price,
        seed_history: params.seed_history,
    };

    Ok(PreparedParallelRun {
        cfg,
        factory,
        judge_provider,
        judge_price,
        chain_id,
    })
}

/// Factory that constructs an isolated `AttemptEnvironment` inside each temporary worktree.
pub struct CliAttemptFactory {
    pub main_project_root: PathBuf,
    pub app_config: AppConfig,
    pub loaded_prompts: Prompts,
    pub provider: Arc<dyn Provider>,
    pub allow_writes: bool,
    pub no_sandbox: bool,
    pub fail_closed_sandbox: bool,
    pub quiet_warnings: bool,
    pub chain_id: String,
    pub parent_session_id: Option<String>,
}

impl AttemptEnvFactory for CliAttemptFactory {
    fn build(
        &self,
        attempt_id: usize,
        worktree_path: PathBuf,
        build_env: BuildEnvOverrides,
    ) -> AttemptEnvFuture {
        let main_project_root = self.main_project_root.clone();
        let mut app_config = self.app_config.clone();
        if let Some(ref target) = build_env.cargo_target_dir
            && !app_config
                .sandbox
                .extra_writable_paths
                .iter()
                .any(|p| Path::new(p) == target.as_path())
        {
            app_config
                .sandbox
                .extra_writable_paths
                .push(target.display().to_string());
        }
        let loaded_prompts = self.loaded_prompts.clone();
        let provider = Arc::clone(&self.provider);
        let allow_writes = self.allow_writes;
        let no_sandbox = self.no_sandbox;
        let fail_closed_sandbox = self.fail_closed_sandbox;
        let quiet_warnings = self.quiet_warnings;
        let chain_id = self.chain_id.clone();
        let parent_session_id = self.parent_session_id.clone();

        Box::pin(async move {
            let sandbox = init_sandbox_runtime(
                &worktree_path,
                &app_config,
                None,
                no_sandbox,
                fail_closed_sandbox,
                SandboxVerbosity::Silent,
            )
            .map_err(|e| HarnessError::Validation(format!("sandbox init failed: {e:#}")))?;

            let extra_denied = resolve_denied_read_paths(
                &worktree_path,
                &main_project_root,
                &app_config.permissions.deny_paths,
            );
            let sandbox = if extra_denied.is_empty() {
                sandbox
            } else {
                Arc::new(sandbox.with_denied_read_paths(&extra_denied))
            };

            let sandbox_enforcing = !no_sandbox && sandbox.is_enforcing();
            let extra_env = build_env.env_pairs_for(sandbox_enforcing);
            let guard =
                PathGuard::with_extra_denies(&worktree_path, &app_config.permissions.deny_paths)?;

            #[cfg(feature = "codeintel")]
            let codeintel = if app_config.codeintel.enabled {
                let mut ci_cfg = app_config.codeintel.clone();
                // Per-worktree attempts stay lightweight (tree-sitter index + synchronous
                // post-edit refresh) without spawning N parallel language servers or watchers.
                ci_cfg.lsp = false;
                capy_codeintel::CodeIntel::start_if_eligible(
                    &worktree_path,
                    guard.clone(),
                    ci_cfg,
                    false,
                )
                .await
                .ok()
                .flatten()
            } else {
                None
            };
            #[cfg(feature = "codeintel")]
            let post_edit = codeintel.as_ref().map(|ci| ci.post_edit_hook());
            #[cfg(not(feature = "codeintel"))]
            let post_edit = None;

            let mut registry = Registry::new();
            register_builtin_tools(
                &mut registry,
                BuiltinToolsConfig {
                    guard: &guard,
                    prompts: &loaded_prompts,
                    timeout_secs: app_config.timeout_secs,
                    sandbox: Arc::clone(&sandbox),
                    extra_env: &extra_env,
                    post_edit,
                },
                |t| t,
            );
            #[cfg(feature = "codeintel")]
            if let Some(ref ci) = codeintel {
                ci.register_tools(&mut registry, &loaded_prompts, app_config.timeout_secs);
            }

            let (loaded_agents, _) = load_agents_with_notice(&app_config, &guard, quiet_warnings);
            #[cfg(feature = "codeintel")]
            let repo_map_text = crate::render_clamped_repo_map(codeintel.as_deref(), &app_config);
            #[cfg(not(feature = "codeintel"))]
            let repo_map_text: Option<String> = None;
            // Use uniform relative "." instead of the random per-attempt temp worktree path so
            // all attempts share an identical system prompt + AGENTS.md + repo map prefix for KV caching.
            let system_prompt = loaded_prompts.system_with_context(
                ".",
                loaded_agents.as_ref().map(|a| a.text.as_str()),
                repo_map_text.as_deref(),
            );

            let policy = Policy::from_config(&app_config.permissions)
                .with_headless(true)
                .with_allow_writes(allow_writes)
                .with_sandboxed_worktree(sandbox_enforcing);

            let context = build_context_manager(&app_config, &loaded_prompts);

            let chain_meta = SessionChainMeta {
                chain_id,
                parent_session_id,
                role: Some(format!("attempt-{attempt_id}")),
            };
            let session = SessionWriter::create_with_chain(
                &main_project_root,
                provider.model(),
                Some(chain_meta),
            )
            .ok()
            .map(|w| w.with_quiet(quiet_warnings));
            let session_id = session.as_ref().map(|w| w.id().to_string());

            Ok(AttemptEnvironment {
                provider,
                registry,
                policy,
                context,
                system_prompt,
                sandbox: Some(sandbox),
                session,
                session_id,
            })
        })
    }
}

/// Runs `capy -p "<task>" --attempts N ...` end-to-end.
pub async fn run_headless_parallel(
    cwd: &Path,
    app_config: &AppConfig,
    loaded_prompts: &Prompts,
    provider: Arc<dyn Provider>,
    price: Option<ModelPrice>,
    opts: HeadlessParallelOptions,
    emitted_json: &mut bool,
) -> anyhow::Result<u8> {
    let prepared = prepare_parallel_run(PrepareParallelParams {
        cwd,
        app_config,
        loaded_prompts,
        provider: Arc::clone(&provider),
        price,
        task: opts.task.clone(),
        attempts: opts.attempts,
        concurrency: opts.concurrency,
        model_concurrency: opts.model_concurrency,
        explicit_check: opts.check.as_deref(),
        trust_override: opts.trust,
        diversity: opts.diversity,
        wait_all: opts.wait_all,
        model_judge: opts.model_judge,
        judge_model: opts.judge_model.as_deref(),
        shared_target: opts.shared_target,
        allow_writes: opts.allow_writes,
        no_sandbox: opts.no_sandbox,
        fail_closed_sandbox: true,
        quiet_warnings: opts.output_format.is_json(),
        interactive_manual_fallback: false,
        temperature: opts.temperature,
        parent_session_id: None,
        seed_history: opts.seed_history,
    })?;

    let concurrency = prepared.cfg.concurrency;
    let model_concurrency = prepared.cfg.model_concurrency;

    if opts.output_format == headless::OutputFormat::Text
        && provider.name().eq_ignore_ascii_case("ollama")
        && opts.concurrency.is_none()
        && opts.model_concurrency.is_none()
    {
        eprintln!(
            "{DIM}→ parallel attempts: {n} attempts (worktrees={concurrency}, \
             model-concurrency={model_concurrency} for local Ollama single-GPU KV cache; \
             pass --concurrency K --model-concurrency M to override){RESET}",
            n = opts.attempts
        );
    }

    let root_cancel = CancellationToken::new();
    let _sig_guard = AbortOnDrop(spawn_signal_cleanup_watcher(root_cancel.clone()));

    let (progress_tx, mut progress_rx) = mpsc::channel::<ParallelProgressEvent>(128);
    let output_format = opts.output_format;
    let progress_task = tokio::spawn(async move {
        let mut states: BTreeMap<usize, AttemptStage> = BTreeMap::new();
        while let Some(ev) = progress_rx.recv().await {
            if output_format == headless::OutputFormat::StreamJson {
                let _ =
                    headless::write_stream_event(&headless::StreamJsonEvent::ParallelProgress(ev));
            } else if output_format == headless::OutputFormat::Text {
                states.insert(ev.attempt_id, ev.stage);
                let line = format_progress_line(&states);
                eprintln!("{DIM}[{line}]{RESET}");
            }
        }
    });

    if output_format == headless::OutputFormat::StreamJson {
        let _ = headless::write_stream_event(&headless::StreamJsonEvent::SessionStart {
            schema_version: headless::OUTPUT_SCHEMA_VERSION,
            session_id: None,
            provider: provider.name().to_string(),
            model: provider.model().to_string(),
        });
    }

    let outcome = run_parallel_attempts(
        prepared.cfg,
        prepared.factory,
        prepared.judge_provider,
        Some(prepared.chain_id),
        root_cancel,
        Some(progress_tx),
    )
    .await?;

    let _ = progress_task.await;
    drop(_sig_guard);

    let today = today_yyyy_mm_dd();
    let engine_label = provider_kind_name(app_config.provider);
    let go_nogo_row = outcome.telemetry.format_go_nogo_row(
        &today,
        provider.model(),
        engine_label,
        opts.attempts,
        &format!(
            "diversity={}, concurrency={concurrency}/{model_concurrency}",
            opts.diversity.as_str()
        ),
    );

    // Handle patch export & applying the winner behind approval.
    let mut applied = false;
    let mut printed_summary = false;
    let mut apply_error: Option<String> = None;
    let mut patch_path_str: Option<String> = None;

    if let Some(winner) = outcome.winner() {
        if let Some(ref patch_path) = opts.output_patch {
            write_atomic(patch_path, &winner.diff.patch)?;
            patch_path_str = Some(patch_path.display().to_string());
        }

        if opts.apply {
            if !winner.diff.patch.is_empty() {
                match apply_patch_with_safety_checkpoint(
                    cwd,
                    app_config,
                    winner.session_id.as_deref(),
                    &winner.diff.patch,
                )
                .await
                {
                    Ok(()) => applied = true,
                    Err(err) => apply_error = Some(err.to_string()),
                }
            }
        } else if output_format == headless::OutputFormat::Text
            && opts.output_patch.is_none()
            && !winner.diff.patch.is_empty()
            && io::stdin().is_terminal()
            && io::stdout().is_terminal()
        {
            eprintln!("\n{}", outcome.comparison_table());
            eprintln!("\n{DIM}3a telemetry row:\n{go_nogo_row}{RESET}\n");
            printed_summary = true;
            match prompt_apply_diff_tty(cwd, app_config, winner.session_id.as_deref(), winner).await
            {
                Ok(did_apply) => applied = did_apply,
                Err(err) => apply_error = Some(format!("{err:#}")),
            }
        }
    }

    if output_format == headless::OutputFormat::Text {
        if !printed_summary {
            eprintln!("\n{}", outcome.comparison_table());
            eprintln!("\n{DIM}3a telemetry row:\n{go_nogo_row}{RESET}");
        }
        if let Some(ref path) = patch_path_str {
            eprintln!("{DIM}→ wrote winning patch to {path}{RESET}");
        }
        if let Some(ref err) = apply_error {
            eprintln!(
                "{RED}failed applying winning patch: {}{RESET}",
                sanitize_terminal_text(err)
            );
        }
        if let Some(winner) = outcome.winner() {
            if let Some(ref ans) = winner.answer {
                println!("{ans}");
            }
            if applied {
                eprintln!(
                    "{DIM}→ applied attempt #{} (+{}/-{}) to workspace{RESET}",
                    winner.attempt_id, winner.diff_added_lines, winner.diff_removed_lines
                );
            }
        } else if outcome.cancelled_by_user {
            eprintln!("{DIM}[cancelled]{RESET}");
        } else {
            eprintln!("{RED}No attempt passed verification.{RESET}");
        }
    } else {
        let json_result = build_parallel_json_result(ParallelJsonParams {
            provider: provider.name(),
            model: provider.model(),
            outcome: &outcome,
            applied,
            patch_path: patch_path_str,
            go_nogo_row,
            judge_price: prepared.judge_price,
            apply_error: apply_error.clone(),
        });
        match output_format {
            headless::OutputFormat::Json => {
                headless::write_json_result(&json_result)?;
                *emitted_json = true;
            }
            headless::OutputFormat::StreamJson => {
                headless::write_stream_result(json_result)?;
                *emitted_json = true;
            }
            headless::OutputFormat::Text => {}
        }
    }

    if outcome.cancelled_by_user {
        Ok(exit::EXIT_CANCELLED)
    } else if apply_error.is_some() {
        Ok(exit::EXIT_ERROR)
    } else if outcome.winner().is_some() {
        Ok(exit::EXIT_OK)
    } else {
        Ok(exit::EXIT_ERROR)
    }
}

/// Shared read-only context for running interactive `/parallel` in the plain REPL.
pub struct ReplParallelContext<'a> {
    pub cwd: &'a Path,
    pub app_config: &'a AppConfig,
    pub loaded_prompts: &'a Prompts,
    pub provider: Arc<dyn Provider>,
    pub price: Option<ModelPrice>,
    pub allow_writes: bool,
    pub no_sandbox: bool,
    pub temperature: Option<f32>,
}

/// Interactive `/parallel` execution in plain REPL.
pub async fn run_repl_parallel(
    ctx: ReplParallelContext<'_>,
    parsed: ParsedParallelSlashArgs,
    history: &mut Vec<Message>,
    session: Option<&mut SessionWriter>,
    last_outcome: &mut Option<LastParallelRun>,
) -> anyhow::Result<()> {
    let cwd = ctx.cwd;
    let app_config = ctx.app_config;
    let loaded_prompts = ctx.loaded_prompts;
    let provider = ctx.provider;
    let price = ctx.price;
    let allow_writes = ctx.allow_writes;
    let no_sandbox = ctx.no_sandbox;
    let temperature = ctx.temperature;
    // Handle follow-up inspection/apply commands against the previous `/parallel` run.
    if let Some(id) = parsed.diff_attempt {
        let Some(prev) = last_outcome.as_ref() else {
            eprintln!("{RED}no previous /parallel run in this session{RESET}");
            return Ok(());
        };
        if let Some(a) = prev.outcome.attempts.iter().find(|a| a.attempt_id == id) {
            print_diff_preview(a);
        } else {
            eprintln!("{RED}attempt #{id} not found{RESET}");
        }
        return Ok(());
    }
    if let Some(id) = parsed.apply_attempt {
        let Some(prev) = last_outcome.as_ref() else {
            eprintln!("{RED}no previous /parallel run in this session{RESET}");
            return Ok(());
        };
        let Some(a) = prev.outcome.attempts.iter().find(|a| a.attempt_id == id) else {
            eprintln!("{RED}attempt #{id} not found{RESET}");
            return Ok(());
        };
        if a.diff.patch.is_empty() {
            eprintln!("{DIM}attempt #{id} has an empty diff; nothing to apply{RESET}");
            return Ok(());
        }
        let cp_sid = session.as_ref().map(|s| s.id());
        if prompt_apply_diff_tty(cwd, app_config, cp_sid, a).await? {
            append_parallel_summary_to_session(history, session, &prev.task, &prev.outcome, a);
        }
        return Ok(());
    }

    let parent_session_id = session.as_ref().map(|s| s.id().to_string());
    let prepared = prepare_parallel_run(PrepareParallelParams {
        cwd,
        app_config,
        loaded_prompts,
        provider: Arc::clone(&provider),
        price,
        task: parsed.task.clone(),
        attempts: parsed.attempts,
        concurrency: parsed.concurrency,
        model_concurrency: parsed.model_concurrency,
        explicit_check: parsed.check.as_deref(),
        trust_override: false,
        diversity: parsed.diversity,
        wait_all: parsed.wait_all,
        model_judge: parsed.model_judge,
        judge_model: parsed.judge_model.as_deref(),
        shared_target: parsed.shared_target,
        allow_writes,
        no_sandbox,
        fail_closed_sandbox: false,
        quiet_warnings: false,
        interactive_manual_fallback: true,
        temperature,
        parent_session_id,
        seed_history: history.clone(),
    })?;

    let root_cancel = CancellationToken::new();
    let _sig_guard = AbortOnDrop(spawn_signal_cleanup_watcher(root_cancel.clone()));

    let (progress_tx, mut progress_rx) = mpsc::channel::<ParallelProgressEvent>(128);
    let progress_task = tokio::spawn(async move {
        let mut states: BTreeMap<usize, AttemptStage> = BTreeMap::new();
        while let Some(ev) = progress_rx.recv().await {
            states.insert(ev.attempt_id, ev.stage);
            eprintln!("{DIM}[{}]{RESET}", format_progress_line(&states));
        }
    });

    let outcome = run_parallel_attempts(
        prepared.cfg,
        prepared.factory,
        prepared.judge_provider,
        Some(prepared.chain_id),
        root_cancel,
        Some(progress_tx),
    )
    .await?;

    let _ = progress_task.await;
    drop(_sig_guard);

    let today = today_yyyy_mm_dd();
    let row = outcome.telemetry.format_go_nogo_row(
        &today,
        provider.model(),
        provider_kind_name(app_config.provider),
        parsed.attempts,
        &format!("repl /parallel, diversity={}", parsed.diversity.as_str()),
    );
    eprintln!("\n{}", outcome.comparison_table());
    eprintln!("\n{DIM}3a telemetry row:\n{row}{RESET}\n");

    // Store before interactive pick/apply so failed apply still allows `--diff`/`--apply-attempt`.
    let cancelled = outcome.cancelled_by_user;
    *last_outcome = Some(LastParallelRun {
        task: parsed.task.clone(),
        outcome,
    });
    if cancelled {
        eprintln!("{DIM}[cancelled]{RESET}");
        return Ok(());
    }

    let stored = last_outcome.as_ref().expect("just stored");
    let cp_sid = session.as_ref().map(|s| s.id());
    if let Some(applied_attempt) =
        prompt_repl_pick_and_apply(cwd, app_config, cp_sid, &stored.outcome).await?
    {
        append_parallel_summary_to_session(
            history,
            session,
            &stored.task,
            &stored.outcome,
            applied_attempt,
        );
    }
    Ok(())
}

/// Appends a concise `/parallel` summary turn into the active interactive session history & log.
pub fn append_parallel_summary_to_session(
    history: &mut Vec<Message>,
    session: Option<&mut SessionWriter>,
    task: &str,
    outcome: &ParallelRunOutcome,
    applied: &AttemptSummary,
) {
    let user_msg = format!("/parallel ({} attempts): {task}", outcome.attempts.len());
    let answer_snippet = applied
        .answer
        .as_deref()
        .unwrap_or("(applied winning patch)")
        .trim();
    let chain_note = outcome
        .chain_id
        .as_deref()
        .map(|c| format!(" (chain {})", session::short_id_str(c)))
        .unwrap_or_default();
    let assistant_msg = format!(
        "Applied parallel attempt #{} (+{}/-{} lines across {} file(s)){chain_note}.\n\n{answer_snippet}",
        applied.attempt_id,
        applied.diff_added_lines,
        applied.diff_removed_lines,
        applied.changed_files.len(),
    );

    history.push(Message::User(user_msg.clone()));
    history.push(Message::Assistant {
        text: Some(assistant_msg.clone()),
        reasoning: None,
        tool_calls: Vec::new(),
    });
    if let Some(writer) = session {
        writer.append_or_warn(&SessionEvent::UserMessage {
            text: user_msg,
            ts: session::utc_now_rfc3339(),
        });
        writer.append_or_warn(&SessionEvent::AssistantMessage {
            text: Some(assistant_msg),
            reasoning: None,
            tool_calls: Vec::new(),
            ts: session::utc_now_rfc3339(),
        });
    }
}

/// Formats a compact single-line summary of all attempts' current stages.
pub fn format_progress_line(states: &BTreeMap<usize, AttemptStage>) -> String {
    states
        .iter()
        .map(|(id, stage)| {
            let label = match stage {
                AttemptStage::Queued => "queued".to_string(),
                AttemptStage::Starting => "starting".to_string(),
                AttemptStage::RunningTurn { turn } => format!("turn {turn}"),
                AttemptStage::RunningCheck => "checking".to_string(),
                AttemptStage::Finished {
                    status,
                    check_passed: Some(true),
                } => format!("{} PASS", status.as_str()),
                AttemptStage::Finished {
                    status,
                    check_passed: Some(false),
                } => format!("{} FAIL", status.as_str()),
                AttemptStage::Finished {
                    status,
                    check_passed: None,
                } => status.as_str().to_string(),
                AttemptStage::Cancelled => "cancelled".to_string(),
            };
            format!("attempt #{id}: {label}")
        })
        .collect::<Vec<_>>()
        .join(" | ")
}

/// Builds a concise diff preview string suitable for TUI confirmation modals.
#[cfg(feature = "tui")]
pub fn format_diff_preview_body(
    outcome: &ParallelRunOutcome,
    candidate: &AttemptSummary,
    go_nogo_row: &str,
) -> String {
    let mut body = String::new();
    if matches!(
        outcome.verdict.reason,
        WinnerSelectionReason::AllChecksFailed
    ) {
        body.push_str(
            "WARNING: All attempts failed verification! Applying this partial diff is optional.\n\n",
        );
    }
    body.push_str(&outcome.comparison_table());
    body.push_str(&format!(
        "\n\nCandidate: attempt #{} (+{}/-{} lines, {} file(s))\n",
        candidate.attempt_id,
        candidate.diff_added_lines,
        candidate.diff_removed_lines,
        candidate.changed_files.len()
    ));
    if !candidate.changed_files.is_empty() {
        let files: Vec<String> = candidate
            .changed_files
            .iter()
            .map(|f| sanitize_terminal_text(f))
            .collect();
        body.push_str(&format!("Files: {}\n", files.join(", ")));
    }
    body.push_str("\n--- Diff preview ---\n");
    let sanitized_diff = sanitize_terminal_text(&candidate.diff.display_diff);
    let mut shown = String::new();
    for (i, ch) in sanitized_diff.chars().enumerate() {
        if i >= MAX_PREVIEW_DIFF_CHARS {
            shown.push_str("\n... [diff truncated; use `/parallel --diff <id>` for full diff]");
            break;
        }
        shown.push(ch);
    }
    body.push_str(&shown);
    body.push_str(&format!("\n\n3a telemetry row:\n{go_nogo_row}"));
    body
}

struct ParallelJsonParams<'a> {
    provider: &'a str,
    model: &'a str,
    outcome: &'a ParallelRunOutcome,
    applied: bool,
    patch_path: Option<String>,
    go_nogo_row: String,
    judge_price: Option<ModelPrice>,
    apply_error: Option<String>,
}

fn build_parallel_json_result(params: ParallelJsonParams<'_>) -> headless::JsonResult {
    let ParallelJsonParams {
        provider,
        model,
        outcome,
        applied,
        patch_path,
        go_nogo_row,
        judge_price,
        apply_error,
    } = params;
    let winner = outcome.winner();
    let status = if outcome.cancelled_by_user {
        headless::RunStatus::Cancelled
    } else if apply_error.is_some() {
        headless::RunStatus::Error
    } else if winner.is_some() {
        headless::RunStatus::Ok
    } else {
        headless::RunStatus::Error
    };

    let (judge_p, judge_c, judge_calls) = match outcome.verdict.judge_usage {
        Some((p, c)) => (u64::from(p), u64::from(c), 1u32),
        None => (0, 0, 0),
    };
    let total_prompt: u64 = outcome
        .attempts
        .iter()
        .map(|a| a.prompt_tokens)
        .sum::<u64>()
        .saturating_add(judge_p);
    let total_completion: u64 = outcome
        .attempts
        .iter()
        .map(|a| a.completion_tokens)
        .sum::<u64>()
        .saturating_add(judge_c);
    let judge_cost = outcome
        .verdict
        .judge_usage
        .and_then(|(p, c)| judge_price.map(|pr| pr.cost_usd(u64::from(p), u64::from(c))));
    let total_cost: Option<f64> = outcome
        .attempts
        .iter()
        .filter_map(|a| a.cost_usd)
        .chain(judge_cost)
        .reduce(|a, b| a + b);

    let error = if let Some(err) = apply_error {
        Some(err)
    } else if status == headless::RunStatus::Ok {
        None
    } else if outcome.cancelled_by_user {
        Some("cancelled".into())
    } else {
        Some(match &outcome.verdict.reason {
            WinnerSelectionReason::AllChecksFailed => {
                "all parallel attempts failed the verification check".into()
            }
            _ => "no parallel attempt succeeded".into(),
        })
    };

    headless::JsonResult {
        schema_version: headless::OUTPUT_SCHEMA_VERSION,
        status,
        session_id: winner.and_then(|w| w.session_id.clone()),
        provider: provider.to_string(),
        model: model.to_string(),
        answer: winner.and_then(|w| w.answer.clone()),
        turns: winner.map(|w| w.turns).unwrap_or(0),
        tool_calls: Vec::new(),
        usage: headless::UsageRecord {
            prompt_tokens: total_prompt,
            completion_tokens: total_completion,
            model_calls: outcome.telemetry.model_calls.saturating_add(judge_calls),
            cost_usd: total_cost,
            decode_tok_s: None,
        },
        error,
        malformed_kind: None,
        chain_id: outcome.chain_id.clone(),
        resets: 0,
        reorientation_turns: 0,
        reorientation_tokens: 0,
        early_wrap_ups: 0,
        evaluator_enabled: None,
        evaluator_model: None,
        eval_rounds: 0,
        parallel: Some(Box::new(headless::ParallelSummary {
            attempts: outcome.attempts.clone(),
            verdict: outcome.verdict.clone(),
            telemetry: outcome.telemetry.clone(),
            materialized_dirty: outcome.materialized_dirty,
            applied,
            patch_path,
            total_elapsed_ms: outcome.total_elapsed_ms,
            go_nogo_row,
        })),
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub fn today_yyyy_mm_dd() -> String {
    let now = OffsetDateTime::now_utc();
    format!(
        "{:04}-{:02}-{:02}",
        now.year(),
        u8::from(now.month()),
        now.day()
    )
}

fn spawn_signal_cleanup_watcher(cancel: CancellationToken) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        #[cfg(unix)]
        {
            use tokio::signal::unix::{SignalKind, signal};
            let mut sigterm = signal(SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {
                    cancel.cancel();
                }
                _ = async {
                    if let Some(ref mut s) = sigterm {
                        let _ = s.recv().await;
                    } else {
                        std::future::pending::<()>().await;
                    }
                } => {
                    cancel.cancel();
                }
            }
            // If a second Ctrl-C arrives while tasks are winding down, force-reap worktrees.
            let _ = tokio::signal::ctrl_c().await;
            cleanup_all_registered_worktrees();
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
            cancel.cancel();
            let _ = tokio::signal::ctrl_c().await;
            cleanup_all_registered_worktrees();
        }
    })
}

fn print_diff_preview(attempt: &AttemptSummary) {
    eprintln!(
        "\n{DIM}--- Attempt #{} diff (+{}/-{}, {} file(s)) ---{RESET}",
        attempt.attempt_id,
        attempt.diff_added_lines,
        attempt.diff_removed_lines,
        attempt.changed_files.len()
    );
    if attempt.diff.display_diff.is_empty() {
        eprintln!("{DIM}(empty diff){RESET}");
    } else {
        eprintln!("{}", sanitize_terminal_text(&attempt.diff.display_diff));
    }
}

async fn read_stdin_line_async() -> io::Result<Option<String>> {
    tokio::task::spawn_blocking(|| {
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 { Ok(None) } else { Ok(Some(line)) }
    })
    .await
    .map_err(|e| io::Error::other(format!("stdin reader failed: {e}")))?
}

async fn prompt_apply_diff_tty(
    cwd: &Path,
    app_config: &AppConfig,
    session_id: Option<&str>,
    candidate: &AttemptSummary,
) -> anyhow::Result<bool> {
    if candidate.diff.patch.is_empty() {
        eprintln!(
            "{DIM}attempt #{} has an empty diff; nothing to apply{RESET}",
            candidate.attempt_id
        );
        return Ok(false);
    }
    if let Err(err) = check_patch_applies(cwd, &candidate.diff.patch).await {
        eprintln!(
            "{RED}warning: {}{RESET}",
            sanitize_terminal_text(&err.to_string())
        );
    }

    loop {
        eprint!(
            "Apply attempt #{} (+{}/-{}, {} file(s)) to workspace? [y/N/d(iff)] ",
            candidate.attempt_id,
            candidate.diff_added_lines,
            candidate.diff_removed_lines,
            candidate.changed_files.len()
        );
        io::stderr().flush()?;
        let Some(line) = read_stdin_line_async().await? else {
            return Ok(false);
        };
        match line.trim().to_ascii_lowercase().as_str() {
            "y" | "yes" => {
                apply_patch_with_safety_checkpoint(
                    cwd,
                    app_config,
                    session_id,
                    &candidate.diff.patch,
                )
                .await?;
                return Ok(true);
            }
            "d" | "diff" => {
                print_diff_preview(candidate);
            }
            "" | "n" | "no" => return Ok(false),
            _ => eprintln!("{DIM}please enter y, n, or d{RESET}"),
        }
    }
}

async fn prompt_repl_pick_and_apply<'a>(
    cwd: &Path,
    app_config: &AppConfig,
    session_id: Option<&str>,
    outcome: &'a ParallelRunOutcome,
) -> anyhow::Result<Option<&'a AttemptSummary>> {
    let Some(mut selected) = select_default_candidate(outcome) else {
        eprintln!("{DIM}No attempt produced a diff to apply.{RESET}");
        return Ok(None);
    };

    if matches!(
        outcome.verdict.reason,
        WinnerSelectionReason::AllChecksFailed
    ) {
        eprintln!(
            "{RED}Warning: all attempts failed verification. You may still inspect or apply a partial diff.{RESET}"
        );
    }

    loop {
        eprint!(
            "Apply attempt #{} (+{}/-{})? [y/N/d(iff)/<attempt#>] ",
            selected.attempt_id, selected.diff_added_lines, selected.diff_removed_lines
        );
        io::stderr().flush()?;
        let Some(line) = read_stdin_line_async().await? else {
            return Ok(None);
        };
        let trimmed = line.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "y" | "yes" => {
                if selected.diff.patch.is_empty() {
                    eprintln!(
                        "{DIM}attempt #{} has an empty diff{RESET}",
                        selected.attempt_id
                    );
                    return Ok(None);
                }
                apply_patch_with_safety_checkpoint(
                    cwd,
                    app_config,
                    session_id,
                    &selected.diff.patch,
                )
                .await?;
                eprintln!(
                    "{DIM}→ applied attempt #{} (+{}/-{}) to workspace{RESET}",
                    selected.attempt_id, selected.diff_added_lines, selected.diff_removed_lines
                );
                return Ok(Some(selected));
            }
            "d" | "diff" => {
                print_diff_preview(selected);
            }
            "" | "n" | "no" => return Ok(None),
            num => {
                if let Ok(id) = num.trim_start_matches('#').parse::<usize>()
                    && let Some(found) = outcome.attempts.iter().find(|a| a.attempt_id == id)
                {
                    selected = found;
                    print_diff_preview(selected);
                } else {
                    eprintln!("{DIM}enter y, n, d, or an attempt number (e.g. 0, 1){RESET}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_parallel_slash_args_handles_quoted_check_and_flags() {
        let parsed = parse_parallel_slash_args(
            r#"--attempts 4 --concurrency 2 --model-concurrency 1 --check "cargo test --lib" --diversity prompt --wait-all --model-judge --judge-model anthropic:claude-sonnet-4-6 --shared-target fix the parser bug"#,
        )
        .unwrap();
        assert_eq!(parsed.attempts, 4);
        assert_eq!(parsed.concurrency, Some(2));
        assert_eq!(parsed.model_concurrency, Some(1));
        assert_eq!(parsed.check.as_deref(), Some("cargo test --lib"));
        assert_eq!(parsed.diversity, DiversityMode::Prompt);
        assert!(parsed.wait_all);
        assert!(parsed.model_judge);
        assert_eq!(
            parsed.judge_model.as_deref(),
            Some("anthropic:claude-sonnet-4-6")
        );
        assert!(parsed.shared_target);
        assert_eq!(parsed.task, "fix the parser bug");
    }

    #[test]
    fn parse_parallel_slash_args_supports_diff_and_apply_followup() {
        let diff_cmd = parse_parallel_slash_args("--diff 2").unwrap();
        assert_eq!(diff_cmd.diff_attempt, Some(2));
        let apply_cmd = parse_parallel_slash_args("--apply-attempt 1").unwrap();
        assert_eq!(apply_cmd.apply_attempt, Some(1));
    }

    #[test]
    fn parse_parallel_slash_args_rejects_unclosed_quotes_and_zero_attempts() {
        assert!(parse_parallel_slash_args(r#"--check "unclosed fix"#).is_err());
        assert!(parse_parallel_slash_args("--attempts 0 fix bug").is_err());
        assert!(parse_parallel_slash_args("").is_err());
    }

    #[test]
    fn parse_parallel_slash_args_handles_double_dash_and_bool_values() {
        let parsed = parse_parallel_slash_args(
            "--attempts=2 --wait-all=false --model-judge=false --shared-target=false -- fix --weird-flag in task",
        )
        .unwrap();
        assert_eq!(parsed.attempts, 2);
        assert!(!parsed.wait_all);
        assert!(!parsed.model_judge);
        assert!(!parsed.shared_target);
        assert_eq!(parsed.task, "fix --weird-flag in task");
        assert!(parse_parallel_slash_args("--wait-all=maybe fix").is_err());
    }

    #[test]
    fn resolve_judge_provider_overrides_configured_provider_model() {
        let mut cfg = AppConfig {
            provider: capy_core::config::ProviderKind::Ollama,
            ..AppConfig::default()
        };
        cfg.providers.ollama.model = Some("base-model".into());

        let fallback: Arc<dyn Provider> = Arc::from(build_provider(&cfg, false).unwrap());
        let (judge, _) =
            resolve_judge_provider(&cfg, Some("ollama:judge-model-v2"), fallback, None).unwrap();
        assert_eq!(judge.model(), "judge-model-v2");
    }
}

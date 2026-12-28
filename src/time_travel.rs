use crate::diagnostics;
use capy_core::catalog::ModelCatalog;
use capy_core::config::{self, AppConfig, CheckpointsConfig, ModelPrice};
use capy_core::message::Message;
use capy_core::provider::Provider;
use capy_core::session;
use capy_replay::{CheckpointManager, PruneReport, UndoGranularity};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayCmdArgs {
    pub session: Option<String>,
    pub strict: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForkCmdArgs {
    pub session: Option<String>,
    pub at_step: u32,
    pub restore_files: bool,
    pub model: Option<String>,
    pub force: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UndoCmdArgs {
    pub count: usize,
    pub granularity: UndoGranularity,
    pub force: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedoCmdArgs {
    pub force: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointsCmdArgs {
    List { session: Option<String> },
    Gc { older_than: Duration },
}

pub fn parse_replay_args(raw: &str) -> Result<ReplayCmdArgs, String> {
    let mut session = None;
    let mut strict = false;
    for tok in raw.split_whitespace() {
        match tok {
            "--strict" => strict = true,
            flag if flag.starts_with('-') => {
                return Err(format!(
                    "unknown flag `{flag}` · usage: /replay [session] [--strict]"
                ));
            }
            val => {
                if session.is_some() {
                    return Err("usage: /replay [session] [--strict]".into());
                }
                session = Some(val.to_string());
            }
        }
    }
    Ok(ReplayCmdArgs { session, strict })
}

pub fn parse_fork_args(raw: &str) -> Result<ForkCmdArgs, String> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.is_empty() {
        return Err(
            "usage: /fork [session] --at <step> [--no-restore-files] [--model <provider:model>] [--force] (or /fork <step>)"
                .into(),
        );
    }

    let mut session: Option<String> = None;
    let mut at_step: Option<u32> = None;
    let mut restore_files = true;
    let mut model: Option<String> = None;
    let mut force = false;
    let mut positional: Vec<&str> = Vec::new();

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i] {
            "--at" => {
                i += 1;
                let Some(val) = tokens.get(i) else {
                    return Err("missing step number after `--at`".into());
                };
                at_step = Some(
                    val.parse::<u32>()
                        .map_err(|_| format!("invalid step number `{val}` after `--at`"))?,
                );
            }
            "--no-restore-files" => restore_files = false,
            "--restore-files" => restore_files = true,
            "--force" | "-f" => force = true,
            "--model" | "-m" => {
                i += 1;
                let Some(val) = tokens.get(i) else {
                    return Err("missing model name after `--model`".into());
                };
                model = Some((*val).to_string());
            }
            flag if flag.starts_with('-') => {
                return Err(format!(
                    "unknown flag `{flag}` · usage: /fork [session] --at <step> [--no-restore-files] [--model <model>] [--force]"
                ));
            }
            pos => positional.push(pos),
        }
        i += 1;
    }

    match (at_step, positional.as_slice()) {
        (Some(step), []) => at_step = Some(step),
        (Some(step), [sid]) => {
            session = Some((*sid).to_string());
            at_step = Some(step);
        }
        (None, [only]) => {
            at_step = Some(only.parse::<u32>().map_err(|_| {
                format!("expected a step number (e.g. /fork 3) or `--at <step>`, got `{only}`")
            })?);
        }
        (None, [sid, step_str]) => {
            session = Some((*sid).to_string());
            at_step = Some(step_str.parse::<u32>().map_err(|_| {
                format!("expected a step number after session `{sid}`, got `{step_str}`")
            })?);
        }
        _ => {
            return Err(
                "usage: /fork [session] --at <step> [--no-restore-files] [--model <provider:model>] [--force]"
                    .into(),
            );
        }
    }

    Ok(ForkCmdArgs {
        session,
        at_step: at_step.expect("step resolved"),
        restore_files,
        model,
        force,
    })
}

pub fn parse_undo_args(raw: &str) -> Result<UndoCmdArgs, String> {
    let mut count: Option<usize> = None;
    let mut granularity = UndoGranularity::Prompts;
    let mut force = false;
    for tok in raw.split_whitespace() {
        match tok {
            "--steps" | "--step" => granularity = UndoGranularity::Steps,
            "--force" | "-f" => force = true,
            flag if flag.starts_with('-') => {
                return Err(format!(
                    "unknown flag `{flag}` · usage: /undo [n] [--steps] [--force]"
                ));
            }
            val => {
                if count.is_some() {
                    return Err("usage: /undo [n] [--steps] [--force]".into());
                }
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid count `{val}` · usage: /undo [n] [--steps]"))?;
                if parsed == 0 {
                    return Err("count must be >= 1".into());
                }
                count = Some(parsed);
            }
        }
    }
    Ok(UndoCmdArgs {
        count: count.unwrap_or(1),
        granularity,
        force,
    })
}

pub fn parse_redo_args(raw: &str) -> Result<RedoCmdArgs, String> {
    let mut force = false;
    for tok in raw.split_whitespace() {
        match tok {
            "--force" | "-f" => force = true,
            other => {
                return Err(format!(
                    "unexpected argument `{other}` · usage: /redo [--force]"
                ));
            }
        }
    }
    Ok(RedoCmdArgs { force })
}

pub fn parse_checkpoints_args(
    raw: &str,
    default_ttl_days: u32,
) -> Result<CheckpointsCmdArgs, String> {
    let tokens: Vec<&str> = raw.split_whitespace().collect();
    if tokens.is_empty() {
        return Ok(CheckpointsCmdArgs::List { session: None });
    }
    match tokens[0] {
        "list" => {
            if tokens.len() > 2 {
                return Err("usage: /checkpoints [list [session] | gc [--older-than 30d]]".into());
            }
            Ok(CheckpointsCmdArgs::List {
                session: tokens.get(1).map(|s| (*s).to_string()),
            })
        }
        "gc" => {
            let effective_days = if default_ttl_days == 0 {
                config::DEFAULT_CHECKPOINT_TTL_DAYS
            } else {
                default_ttl_days
            };
            let mut older_than = Duration::from_secs(u64::from(effective_days) * 86_400);
            let mut i = 1;
            while i < tokens.len() {
                match tokens[i] {
                    "--older-than" => {
                        i += 1;
                        let Some(val) = tokens.get(i) else {
                            return Err(
                                "missing duration after `--older-than` (e.g. 30d, 12h)".into()
                            );
                        };
                        older_than = parse_gc_duration(val)?;
                    }
                    other => {
                        return Err(format!(
                            "unexpected argument `{other}` · usage: /checkpoints gc [--older-than 30d]"
                        ));
                    }
                }
                i += 1;
            }
            Ok(CheckpointsCmdArgs::Gc { older_than })
        }
        other => {
            if tokens.len() == 1 && !other.starts_with('-') {
                Ok(CheckpointsCmdArgs::List {
                    session: Some(other.to_string()),
                })
            } else {
                Err("usage: /checkpoints [list [session] | gc [--older-than 30d]]".into())
            }
        }
    }
}

pub fn parse_gc_duration(raw: &str) -> Result<Duration, String> {
    let s = raw.trim().to_ascii_lowercase();
    if let Some(days) = s.strip_suffix('d') {
        let n: u64 = days
            .parse()
            .map_err(|_| format!("invalid duration `{raw}` (expected e.g. 30d, 12h, 30m)"))?;
        if n == 0 {
            return Err("duration must be > 0".into());
        }
        return Ok(Duration::from_secs(n.saturating_mul(86_400)));
    }
    config::parse_duration_human(&s)
}

pub fn data_dir_or_fallback() -> PathBuf {
    config::user_data_dir().unwrap_or_else(|| std::env::temp_dir().join("capy"))
}

pub fn checkpoint_manager_for(cwd: &Path, cfg: &AppConfig) -> CheckpointManager {
    CheckpointManager::new(cwd, data_dir_or_fallback(), cfg.checkpoints)
}

/// Resolves a target session JSONL path from an optional session prefix/name, the
/// active session path, or (when `fallback_latest` is true) the latest project session.
pub fn resolve_target_session_path(
    cwd: &Path,
    spec: Option<&str>,
    active_path: Option<&Path>,
    fallback_latest: bool,
    cmd_label: &str,
) -> Result<PathBuf, String> {
    match spec {
        Some(q) => session::resolve_id(cwd, q).map_err(|err| format!("{cmd_label}: {err:#}")),
        None => match active_path {
            Some(p) => Ok(p.to_path_buf()),
            None if fallback_latest => session::find_latest(cwd)
                .map(|(p, _)| p)
                .map_err(|err| format!("{cmd_label}: {err:#}")),
            None => Err(format!(
                "{cmd_label}: no active session (pass a session ID or run a prompt first)"
            )),
        },
    }
}

pub struct PreparedForkModel {
    pub config: AppConfig,
    pub provider: Box<dyn Provider>,
    pub price: Option<ModelPrice>,
    pub model_name: String,
}

/// Validates and builds the candidate provider for `/fork --model <spec>` *before*
/// mutating workspace files or creating a forked JSONL transcript.
pub fn prepare_fork_model(
    app_config: &AppConfig,
    model_spec: &str,
) -> Result<PreparedForkModel, String> {
    let (target_provider, target_model) = diagnostics::parse_model_spec(model_spec);
    let next_kind = target_provider.unwrap_or(app_config.provider);
    let mut candidate = app_config.clone();
    candidate.provider = next_kind;
    candidate.providers.get_mut(next_kind).model = Some(target_model);
    candidate
        .validate()
        .map_err(|e| format!("/fork --model: {e}"))?;
    let new_provider =
        crate::build_provider(&candidate, false).map_err(|e| format!("/fork --model: {e:#}"))?;
    let catalog = ModelCatalog::load_best();
    let price =
        candidate.price_for_with_catalog(candidate.provider, new_provider.model(), &catalog);
    let model_name = new_provider.model().to_string();
    Ok(PreparedForkModel {
        config: candidate,
        provider: new_provider,
        price,
        model_name,
    })
}

pub fn rebuild_history_from_loaded(
    system_prompt: &str,
    loaded: &session::LoadedSession,
) -> Vec<Message> {
    let mut msgs = vec![Message::System(system_prompt.to_string())];
    msgs.extend(loaded.messages.iter().cloned());
    msgs
}

pub fn format_prune_summary(pruned: &PruneReport) -> String {
    format!(
        "pruned {} git checkpoint ref(s) and {} CoW snapshot(s)",
        pruned.removed_git_refs, pruned.removed_cow_dirs
    )
}

/// Spawns lightweight non-blocking startup TTL pruning for expired checkpoints.
pub fn spawn_startup_checkpoint_gc(cwd: PathBuf, checkpoints_cfg: CheckpointsConfig) {
    if checkpoints_cfg.ttl_days == 0 {
        return;
    }
    let mgr = CheckpointManager::new(cwd, data_dir_or_fallback(), checkpoints_cfg);
    tokio::spawn(async move {
        let _ = mgr.prune_expired_default().await;
    });
}

pub async fn format_checkpoints_report(
    cwd: &Path,
    mgr: &CheckpointManager,
    active_session_path: Option<&Path>,
    session_filter: Option<&str>,
) -> anyhow::Result<String> {
    let target_path = match session_filter {
        Some(spec) => Some(session::resolve_id(cwd, spec)?),
        None => active_session_path.map(Path::to_path_buf),
    };

    let mut lines = Vec::new();
    if let Some(path) = target_path {
        let loaded = session::load_session(&path)?;
        lines.push(format!(
            "Checkpoints for session {} (active step {}, redo depth {}, backend={}):",
            session::short_id_str(&loaded.id),
            loaded.active_step,
            loaded.redo_depth,
            mgr.config().backend.as_str()
        ));
        if loaded.checkpoints.is_empty() {
            lines.push(
                "  (no checkpoints recorded yet — created lazily before first file edit)".into(),
            );
        } else {
            for cp in &loaded.checkpoints {
                let loc = cp
                    .git_ref
                    .as_deref()
                    .map(ToString::to_string)
                    .or_else(|| cp.cow_path.as_ref().map(|p| p.display().to_string()))
                    .unwrap_or_else(|| "-".into());
                let ext = if cp.external_tools.is_empty() {
                    String::new()
                } else {
                    format!("  [external: {}]", cp.external_tools.join(", "))
                };
                lines.push(format!("  step {:>2}  {loc}{ext}", cp.step));
            }
        }
    } else {
        let stored = mgr.list_stored(None).await?;
        lines.push(format!(
            "Stored checkpoints for project ({} total, backend={}):",
            stored.len(),
            mgr.config().backend.as_str()
        ));
        if stored.is_empty() {
            lines.push("  (none)".into());
        } else {
            for entry in stored.iter().take(30) {
                lines.push(format!(
                    "  {}  step/label {:<16}  {}",
                    session::short_id_str(&entry.session_id),
                    entry.label,
                    entry.target.display_label()
                ));
            }
            if stored.len() > 30 {
                lines.push(format!("  ... and {} more", stored.len() - 30));
            }
        }
    }
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_time_travel_slash_args() {
        assert_eq!(
            parse_replay_args("").unwrap(),
            ReplayCmdArgs {
                session: None,
                strict: false
            }
        );
        assert_eq!(
            parse_replay_args("abc123 --strict").unwrap(),
            ReplayCmdArgs {
                session: Some("abc123".into()),
                strict: true
            }
        );

        assert_eq!(
            parse_fork_args("5").unwrap(),
            ForkCmdArgs {
                session: None,
                at_step: 5,
                restore_files: true,
                model: None,
                force: false
            }
        );
        assert_eq!(
            parse_fork_args(
                "sess1 --at 3 --no-restore-files --model anthropic:claude-sonnet --force"
            )
            .unwrap(),
            ForkCmdArgs {
                session: Some("sess1".into()),
                at_step: 3,
                restore_files: false,
                model: Some("anthropic:claude-sonnet".into()),
                force: true
            }
        );

        assert_eq!(
            parse_undo_args("").unwrap(),
            UndoCmdArgs {
                count: 1,
                granularity: UndoGranularity::Prompts,
                force: false
            }
        );
        assert_eq!(
            parse_undo_args("3 --steps --force").unwrap(),
            UndoCmdArgs {
                count: 3,
                granularity: UndoGranularity::Steps,
                force: true
            }
        );

        assert_eq!(
            parse_checkpoints_args("gc --older-than 14d", 30).unwrap(),
            CheckpointsCmdArgs::Gc {
                older_than: Duration::from_secs(14 * 86_400)
            }
        );
        // When default_ttl_days == 0 (auto-GC disabled), manual `/checkpoints gc` falls back to 30d, not 1d.
        assert_eq!(
            parse_checkpoints_args("gc", 0).unwrap(),
            CheckpointsCmdArgs::Gc {
                older_than: Duration::from_secs(
                    u64::from(config::DEFAULT_CHECKPOINT_TTL_DAYS) * 86_400
                )
            }
        );

        assert_eq!(parse_redo_args("").unwrap(), RedoCmdArgs { force: false });
        assert_eq!(
            parse_redo_args("--force").unwrap(),
            RedoCmdArgs { force: true }
        );
        assert!(parse_redo_args("2").is_err());

        // `prepare_fork_model` rejects invalid model names before any fork mutation runs.
        let cfg = AppConfig::default();
        assert!(prepare_fork_model(&cfg, "ollama:../evil").is_err());
    }
}

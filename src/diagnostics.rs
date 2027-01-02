use capy_core::catalog::ModelCatalog;
use capy_core::config::{self, AppConfig, ModelPrice, ProviderKind};
use capy_core::config_store::user_config_path;
use capy_core::context::{ContextManager, ContextStatus};
use capy_core::credentials::{self, KeyStatus};
use capy_core::message::Message;
use capy_core::policy::Policy;
use capy_core::project_prefs::{self, ProjectPrefs};
use capy_core::provider::{ChatOptions, Provider};
use capy_core::session::{self, SessionEvent, SessionWriter, TokenTotals};
use capy_core::text::sanitize_terminal_text;
use capy_core::tool::ToolSpec;
use capy_providers::discovery;
#[cfg(feature = "tui")]
use std::collections::HashMap;
use std::path::Path;

#[cfg(feature = "tui")]
use capy_tui::{ModelSwitchSnapshot, SessionListItem};

pub use capy_core::config::parse_model_spec;

/// Formats `/usage` consistently across REPL and TUI.
pub fn format_usage_summary(
    usage: &TokenTotals,
    price: Option<ModelPrice>,
    status: &ContextStatus,
) -> String {
    if usage.model_calls == 0 {
        format!(
            "no model calls yet · context: ~{} / {} tokens ({}%)",
            status.estimated_tokens,
            status.context_window,
            status.pct_of_window()
        )
    } else {
        format!(
            "{} · context: ~{} / {} tokens ({}%)",
            usage.format_with_price(price),
            status.estimated_tokens,
            status.context_window,
            status.pct_of_window()
        )
    }
}

/// Summarizes configured MCP servers and how many tools each loaded.
pub fn mcp_server_summaries(app_config: &AppConfig, tool_names: &[String]) -> Vec<String> {
    app_config
        .mcp_servers
        .keys()
        .map(|name| {
            let prefix = format!("mcp__{name}__");
            let count = tool_names.iter().filter(|t| t.starts_with(&prefix)).count();
            format!("{name} ({count} tools)")
        })
        .collect()
}

/// Formats `.capy/features.json` as plain text with terminal escape sanitization.
pub fn format_features_plain(list: &capy_harness::features::FeatureList) -> String {
    let passed = list.features.iter().filter(|f| f.passes()).count();
    let mut lines = vec![format!(
        "project `{}`: {passed}/{} features passing",
        sanitize_terminal_text(&list.project),
        list.features.len()
    )];
    for f in &list.features {
        let mark = if f.passes() { "✓" } else { "○" };
        lines.push(format!(
            "  {mark} {} (P{}) — {}",
            sanitize_terminal_text(f.id.as_ref()),
            f.priority,
            sanitize_terminal_text(&f.description)
        ));
    }
    lines.join("\n")
}

/// Builds a compact multi-line `/config` report showing effective merged values and active layers.
pub fn format_config_report(
    cwd: &Path,
    explicit_config_path: Option<&Path>,
    app_config: &AppConfig,
    active_model: &str,
    active_endpoint: &str,
) -> String {
    let user_path = explicit_config_path
        .map(Path::to_path_buf)
        .or_else(user_config_path);
    let project_cfg = cwd.join(".capy").join("config.toml");
    let folder_prefs = project_prefs::prefs_path_for(cwd);
    let catalog = ModelCatalog::load_best();
    let price_str = app_config
        .price_for_with_catalog(app_config.provider, active_model, &catalog)
        .map(|p| {
            format!(
                "${:.2} in / ${:.2} out per 1M",
                p.input_per_million, p.output_per_million
            )
        })
        .unwrap_or_else(|| "unpriced".into());

    let effective_window = app_config
        .resolve_profile_with_catalog(app_config.provider, active_model, None, &catalog)
        .context_window;

    let mut lines = vec![
        format!(
            "Active: {} · {} @ {}",
            app_config.provider.as_str(),
            sanitize_terminal_text(active_model),
            sanitize_terminal_text(active_endpoint)
        ),
        format!(
            "Theme: {} · Pricing: {price_str} · Catalog: {}",
            app_config.theme.display_name(),
            catalog.age_label()
        ),
        format!(
            "Limits: max_turns={}, timeout={}s, context_window={}, compact={}%, max_resets={}",
            app_config.max_turns,
            app_config.timeout_secs,
            effective_window,
            app_config.compact_threshold_pct,
            app_config.max_resets
        ),
        format!(
            "CodeIntel: enabled={} (min_files={}) · repo_map={} ({} tok) · lsp={} (timeout={}ms, {} <= {})",
            app_config.codeintel.enabled,
            app_config.codeintel.min_files,
            app_config.codeintel.repo_map,
            app_config.codeintel.repo_map_tokens,
            app_config.codeintel.lsp,
            app_config.codeintel.lsp_timeout_ms,
            app_config.codeintel.diagnostic_severity.as_str(),
            app_config.codeintel.max_diagnostics
        ),
        "Config layers:".into(),
    ];

    if let Some(p) = user_path {
        let state = if p.is_file() { "loaded" } else { "not created" };
        lines.push(format!("  user:         {} ({state})", p.display()));
    }
    lines.push(format!(
        "  project:      {} ({})",
        project_cfg.display(),
        if project_cfg.is_file() {
            "loaded"
        } else {
            "absent"
        }
    ));
    if let Some(p) = folder_prefs {
        let state = if explicit_config_path.is_some() {
            "skipped (--config)"
        } else if p.is_file() {
            "loaded"
        } else {
            "none"
        };
        lines.push(format!("  folder prefs: {} ({state})", p.display()));
    }
    lines.join("\n")
}

/// Runs `/doctor` checks (Ollama reachability, cloud API keys, OS sandbox, MCP, catalog).
pub async fn run_doctor_report(
    cwd: &Path,
    explicit_config_path: Option<&Path>,
    app_config: &AppConfig,
    sandbox_backend: &str,
    mcp_summary: &[String],
) -> String {
    let catalog = ModelCatalog::load_best();
    let ollama_ep = app_config.resolved_endpoint_for(ProviderKind::Ollama);
    let ollama_check =
        match discovery::test_provider_connection(ProviderKind::Ollama, ollama_ep, None, &catalog)
            .await
        {
            Ok(msg) => format!("OK ({})", sanitize_terminal_text(&msg)),
            Err(err) => format!("unreachable ({})", sanitize_terminal_text(&err)),
        };

    let mut lines = vec![
        "capy doctor:".to_string(),
        format!(
            "  ollama ({}): {ollama_check}",
            sanitize_terminal_text(ollama_ep)
        ),
    ];

    if cfg!(feature = "capy-infer")
        || app_config.provider == ProviderKind::CapyInfer
        || app_config.providers.capy_infer.endpoint.is_some()
    {
        let ci_ep = app_config.resolved_endpoint_for(ProviderKind::CapyInfer);
        let ci_check = match discovery::test_provider_connection(
            ProviderKind::CapyInfer,
            ci_ep,
            None,
            &catalog,
        )
        .await
        {
            Ok(msg) => format!("OK ({})", sanitize_terminal_text(&msg)),
            Err(err) => format!("unreachable ({})", sanitize_terminal_text(&err)),
        };
        lines.push(format!(
            "  capy-infer ({}): {ci_check}",
            sanitize_terminal_text(ci_ep)
        ));
    }

    for kind in [
        ProviderKind::Anthropic,
        ProviderKind::OpenAi,
        ProviderKind::Gemini,
    ] {
        let status = credentials::api_key_status(kind);
        let badge = match status {
            KeyStatus::FromEnv(var) => format!("OK (set via ${var})"),
            KeyStatus::FromFile => "OK (saved in 0600 credentials.toml)".into(),
            KeyStatus::Missing(var) => format!("not set (export {var}=... or /setup)"),
            KeyStatus::NotRequired => "OK".into(),
        };
        lines.push(format!("  {:<10}: {badge}", kind.as_str()));
    }

    lines.push(format!("  sandbox   : {sandbox_backend}"));
    lines.push(format!(
        "  catalog   : {} ({} models)",
        catalog.age_label(),
        catalog.models.len()
    ));

    let cfg_check = match config::load(cwd, explicit_config_path) {
        Ok(loaded) => match loaded.config.validate() {
            Ok(()) => "OK".into(),
            Err(e) => format!("invalid ({e})"),
        },
        Err(e) => format!("error ({e})"),
    };
    lines.push(format!("  config    : {cfg_check}"));

    if mcp_summary.is_empty() {
        lines.push("  mcp       : none configured".into());
    } else {
        lines.push(format!("  mcp       : {}", mcp_summary.join("; ")));
    }
    lines.push(format!(
        "  codeintel : {}",
        format_doctor_codeintel(app_config)
    ));
    lines.join("\n")
}

fn format_doctor_codeintel(app_config: &AppConfig) -> String {
    #[cfg(not(feature = "codeintel"))]
    {
        let _ = app_config;
        "disabled in this build (rebuild with `--features codeintel`)".into()
    }
    #[cfg(feature = "codeintel")]
    {
        if !app_config.codeintel.enabled {
            return "disabled (`[codeintel] enabled = false`)".into();
        }
        let detected: Vec<String> = capy_codeintel::Language::ALL
            .iter()
            .copied()
            .filter_map(|lang| {
                capy_codeintel::detect_server_for(lang)
                    .map(|spec| format!("{}: {}", lang.as_str(), spec.program))
            })
            .collect();
        if !app_config.codeintel.lsp {
            return "enabled (tree-sitter only; lsp off)".into();
        }
        if detected.is_empty() {
            "enabled (tree-sitter; no LSP servers found on PATH)".into()
        } else {
            format!("enabled (LSP on PATH: {})", detected.join(", "))
        }
    }
}

/// Formats `/mcp` report showing configured & connected MCP servers and log directory.
pub fn format_mcp_report(app_config: &AppConfig, tool_names: &[String]) -> String {
    let log_dir = config::user_data_dir()
        .unwrap_or_else(|| std::env::temp_dir().join("capy"))
        .join("logs");
    if app_config.mcp_servers.is_empty() {
        return "No MCP servers configured. Open /setup → 9:MCP to add one.".into();
    }
    let mut lines = vec![format!(
        "MCP servers ({} configured, logs in {}):",
        app_config.mcp_servers.len(),
        log_dir.display()
    )];
    for (name, srv) in &app_config.mcp_servers {
        let prefix = format!("mcp__{name}__");
        let tools: Vec<&str> = tool_names
            .iter()
            .filter(|t| t.starts_with(&prefix))
            .map(String::as_str)
            .collect();
        let cmd = if let Some(url) = srv.trimmed_url() {
            url.to_string()
        } else if srv.args.is_empty() {
            srv.command.clone()
        } else {
            format!("{} {}", srv.command, srv.args.join(" "))
        };
        lines.push(format!(
            "  {name}: `{cmd}` · {} tool(s) loaded · log: mcp-{name}.log",
            tools.len()
        ));
    }
    lines.join("\n")
}

/// Formats `/sandbox` report showing active backend and sandbox config rules.
pub fn format_sandbox_report(app_config: &AppConfig, sandbox_backend: &str) -> String {
    let sb = &app_config.sandbox;
    let mut lines = vec![
        format!("OS Sandbox: {sandbox_backend}"),
        format!(
            "  enabled: {} · network: {}",
            if sb.enabled { "on" } else { "off" },
            if sb.network {
                "allowed"
            } else {
                "blocked (default)"
            }
        ),
    ];
    if !sb.allow_network_for.is_empty() {
        let rules: Vec<String> = sb.allow_network_for.iter().map(|r| r.join(" ")).collect();
        lines.push(format!("  allow_network_for: {}", rules.join("; ")));
    }
    if !sb.extra_writable_paths.is_empty() {
        lines.push(format!(
            "  extra_writable_paths: {}",
            sb.extra_writable_paths.join(", ")
        ));
    }
    if !sb.extra_readable_paths.is_empty() {
        lines.push(format!(
            "  extra_readable_paths: {}",
            sb.extra_readable_paths.join(", ")
        ));
    }
    lines.join("\n")
}

/// Formats `/permissions` report showing configured rules and in-session approvals.
pub fn format_permissions_report(policy: &Policy) -> String {
    let r = policy.rules();
    let fmt_argv = |v: &[Vec<String>]| -> String {
        if v.is_empty() {
            "(none)".into()
        } else {
            v.iter().map(|a| a.join(" ")).collect::<Vec<_>>().join("; ")
        }
    };
    let fmt_list = |v: &[String]| -> String {
        if v.is_empty() {
            "(none)".into()
        } else {
            v.join(", ")
        }
    };
    let session_approvals = policy.session_approvals();
    let mut lines = vec![
        format!(
            "Permissions (allow_writes: {}):",
            if policy.allow_writes() {
                "on"
            } else {
                "off (asks)"
            }
        ),
        format!("  allow_run  : {}", fmt_argv(&r.allow_run)),
        format!("  deny_run   : {}", fmt_argv(&r.deny_run)),
        format!("  allow_bash : {}", fmt_list(&r.allow_bash)),
        format!("  deny_bash  : {}", fmt_list(&r.deny_bash)),
        format!("  deny_tools : {}", fmt_list(&r.deny_tools)),
        format!("  deny_paths : {}", fmt_list(&r.deny_paths)),
        format!("  session [a]: {}", fmt_list(&session_approvals)),
    ];
    lines.push("Edit persistent rules in /setup → 8:Perms.".into());
    lines.join("\n")
}

/// Persists a live `/model` switch (folder-scoped by default, or global when `global = true`)
/// and returns a human-readable confirmation note.
pub fn persist_model_switch(
    cwd: &Path,
    explicit_config_path: Option<&Path>,
    provider: ProviderKind,
    model: &str,
    global: bool,
) -> anyhow::Result<String> {
    if explicit_config_path.is_none() {
        let prefs = ProjectPrefs {
            provider: Some(provider),
            model: Some(model.to_string()),
            updated_at: None,
        };
        project_prefs::save_for_project(cwd, &prefs)?;
    }

    if global {
        let baseline = match config::load(cwd, explicit_config_path) {
            Ok(loaded) => loaded.user_config,
            Err(_) => AppConfig::default(),
        };
        let mut updated = baseline.clone();
        updated.provider = provider;
        updated.providers.get_mut(provider).model = Some(model.to_string());
        let (path, _) =
            capy_core::config_store::save_user_config(explicit_config_path, &baseline, &updated)?;
        if explicit_config_path.is_some() {
            Ok(format!(
                "switched to {}:{} (saved in {})",
                provider.as_str(),
                model,
                path.display()
            ))
        } else {
            Ok(format!(
                "switched to {}:{} (saved for this folder & globally in {})",
                provider.as_str(),
                model,
                path.display()
            ))
        }
    } else if explicit_config_path.is_some() {
        Ok(format!(
            "switched to {}:{} (session only while --config is active; history kept)",
            provider.as_str(),
            model
        ))
    } else {
        Ok(format!(
            "switched to {}:{} (saved for this folder; history kept)",
            provider.as_str(),
            model
        ))
    }
}

/// Performs on-demand Stage 1 + Stage 2 context compaction for `/compact`.
pub async fn compact_now(
    provider: &dyn Provider,
    context: &mut ContextManager,
    history: &mut Vec<Message>,
    session: Option<&mut SessionWriter>,
    specs: &[ToolSpec],
    usage_tx: Option<&tokio::sync::mpsc::Sender<capy_core::agent::AgentEvent>>,
) -> anyhow::Result<String> {
    let mut session = session;
    let before = context.status(history, specs);

    let mut notes = Vec::new();
    let reasoning_report = context.compact_stage1_reasoning(history, 1);
    if reasoning_report.elided_count > 0 {
        if let Some(writer) = session.as_deref_mut() {
            writer.append_or_warn(&SessionEvent::CompactionStage1 {
                elided_count: reasoning_report.elided_count,
                kept_recent: 1,
                reasoning_only: true,
                ts: session::utc_now_rfc3339(),
            });
        }
        notes.push(format!(
            "stage 1a elided {} old reasoning/prose block(s) (~{} bytes)",
            reasoning_report.elided_count, reasoning_report.bytes_freed
        ));
    }

    let stage1 = context.compact_stage1(history);
    if stage1.elided_count > 0 {
        if let Some(writer) = session.as_deref_mut() {
            writer.append_or_warn(&SessionEvent::CompactionStage1 {
                elided_count: stage1.elided_count,
                kept_recent: capy_core::context::DEFAULT_STAGE1_KEEP_GROUPS,
                reasoning_only: false,
                ts: session::utc_now_rfc3339(),
            });
        }
        notes.push(format!(
            "stage 1 elided {} tool output(s) (~{} bytes)",
            stage1.elided_count, stage1.bytes_freed
        ));
    }

    if let Some(plan) =
        capy_core::context::plan_stage2(history, context.stage2_target_tail_tokens())
    {
        let middle_tokens =
            capy_core::context::estimate_messages_tokens(&history[plan.middle_range.clone()]);
        let transcript = capy_core::context::format_for_summary(
            &history[plan.middle_range.clone()],
            context.stage2_max_summary_input_bytes(),
        );
        let summary_msgs = vec![
            Message::System(context.compact_prompt().to_string()),
            Message::User(transcript),
        ];
        let reply = provider
            .chat_stream(&summary_msgs, &[], ChatOptions::default(), None)
            .await?;
        if let Some((prompt_tokens, completion_tokens)) = reply.usage {
            if let Some(writer) = session.as_deref_mut() {
                writer.append_or_warn(&SessionEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    ts: session::utc_now_rfc3339(),
                });
            }
            if let Some(tx) = usage_tx {
                let decode_ms = reply
                    .timing
                    .map(|t| t.effective_decode_ms())
                    .filter(|&ms| ms > 0);
                let _ = tx
                    .send(capy_core::agent::AgentEvent::Usage {
                        prompt_tokens,
                        completion_tokens,
                        cached_tokens: reply.cached_tokens,
                        cost_usd: reply.cost_usd,
                        decode_ms,
                    })
                    .await;
            }
        }
        let summary = reply.text.unwrap_or_default().trim().to_string();
        if !summary.is_empty() {
            let summary_tokens = capy_core::context::estimate_message_tokens(&Message::Assistant {
                text: Some(summary.clone()),
                reasoning: None,
                tool_calls: Vec::new(),
            });
            if summary_tokens >= middle_tokens {
                notes.push("stage 2 skipped (summary was not smaller than original)".to_string());
            } else {
                let kept_tail = capy_core::context::apply_stage2(history, &plan, &summary);
                context.invalidate_anchor();
                if let Some(writer) = session {
                    writer.append_or_warn(&SessionEvent::Compaction {
                        summary,
                        kept_tail,
                        ts: session::utc_now_rfc3339(),
                    });
                }
                notes.push(format!(
                    "stage 2 summarized older turns (kept {kept_tail} recent message(s))"
                ));
            }
        }
    }

    let after = context.status(history, specs);
    if notes.is_empty() {
        Ok(format!(
            "nothing to compact yet (~{} / {} tokens, {}%)",
            after.estimated_tokens,
            after.context_window,
            after.pct_of_window()
        ))
    } else {
        Ok(format!(
            "compacted: {} (~{} → ~{} tokens, {}%)",
            notes.join("; "),
            before.estimated_tokens,
            after.estimated_tokens,
            after.pct_of_window()
        ))
    }
}

/// Formats `/sessions chain <id>` output cleanly.
pub fn format_session_chain(cwd: &Path, chain_prefix: &str) -> anyhow::Result<String> {
    let chain = session::list_chain(cwd, chain_prefix)?;
    let chain_id = chain
        .first()
        .and_then(|s| s.chain_id.as_deref())
        .unwrap_or(chain_prefix);
    let mut lines = vec![format!(
        "Chain {} ({} session(s), oldest → newest):",
        session::short_id_str(chain_id),
        chain.len()
    )];
    for (idx, s) in chain.iter().enumerate() {
        let model = sanitize_terminal_text(s.model.as_deref().unwrap_or("-"));
        let label = s
            .name
            .as_deref()
            .map(|n| format!("[{}]", sanitize_terminal_text(n)))
            .or_else(|| s.first_prompt.as_deref().map(sanitize_terminal_text))
            .unwrap_or_else(|| "(empty)".into());
        let role = s
            .role
            .as_deref()
            .map(|r| format!(" [{}]", sanitize_terminal_text(r)))
            .unwrap_or_default();
        lines.push(format!(
            "  #{:<2} {}  {:>2}t  {}{role}  {label}",
            idx + 1,
            session::short_id_str(&s.id),
            s.turns,
            model
        ));
    }
    Ok(lines.join("\n"))
}

#[cfg(feature = "tui")]
pub fn build_model_switch_snapshot(
    app_config: &AppConfig,
    active_model: &str,
) -> ModelSwitchSnapshot {
    let configured_models = [
        app_config.providers.ollama.model.clone(),
        app_config.providers.anthropic.model.clone(),
        app_config.providers.openai.model.clone(),
        app_config.providers.gemini.model.clone(),
        app_config.providers.capy_infer.model.clone(),
    ];
    ModelSwitchSnapshot {
        active_provider: app_config.provider,
        active_model: active_model.to_string(),
        catalog: ModelCatalog::load_best(),
        configured_models,
    }
}

#[cfg(feature = "tui")]
pub fn list_session_items(cwd: &Path) -> anyhow::Result<Vec<SessionListItem>> {
    let (sessions, _) = session::list(cwd)?;
    let mut chain_members: HashMap<&str, Vec<&str>> = HashMap::new();
    for s in &sessions {
        if let Some(cid) = s.chain_id.as_deref() {
            chain_members.entry(cid).or_default().push(&s.id);
        }
    }
    for members in chain_members.values_mut() {
        members.sort_unstable();
    }

    Ok(sessions
        .iter()
        .map(|s| {
            let mut badges = Vec::new();
            if let Some(cid) = s.chain_id.as_deref()
                && let Some(members) = chain_members.get(cid)
                && let Some(pos) = members.iter().position(|id| *id == s.id.as_str())
            {
                badges.push(format!(
                    "[chain {} {}/{}]",
                    session::short_id_str(cid),
                    pos + 1,
                    members.len()
                ));
            }
            if let Some(origin) = &s.forked_from {
                badges.push(format!(
                    "[forked from {}@s{}]",
                    session::short_id_str(&origin.session_id),
                    origin.step
                ));
            }
            let chain_badge = (!badges.is_empty()).then(|| badges.join(" "));
            SessionListItem {
                id: s.id.clone(),
                short_id: session::short_id_str(&s.id).to_string(),
                name: s.name.clone(),
                first_prompt: s.first_prompt.clone(),
                model: s.model.clone(),
                turns: s.turns,
                chain_badge,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn parse_model_spec_distinguishes_provider_prefixes_from_ollama_tags() {
        assert_eq!(
            parse_model_spec("anthropic:claude-sonnet-4-6"),
            (Some(ProviderKind::Anthropic), "claude-sonnet-4-6".into())
        );
        assert_eq!(parse_model_spec("qwen3:8b"), (None, "qwen3:8b".into()));
        assert_eq!(
            parse_model_spec("google:gemini-2.5-pro"),
            (Some(ProviderKind::Gemini), "gemini-2.5-pro".into())
        );
    }

    #[test]
    fn config_report_uses_catalog_context_window_and_persist_skips_folder_under_explicit_config() {
        let dir = TempDir::new().unwrap();
        let cfg_path = dir.path().join("custom.toml");
        std::fs::write(&cfg_path, "provider = \"anthropic\"\n").unwrap();

        let mut cfg = AppConfig {
            provider: ProviderKind::Anthropic,
            ..AppConfig::default()
        };
        cfg.providers.anthropic.model = Some("claude-sonnet-4-6".into());

        let report = format_config_report(
            dir.path(),
            Some(&cfg_path),
            &cfg,
            "claude-sonnet-4-6",
            "https://api.anthropic.com/v1",
        );
        let catalog = ModelCatalog::load_best();
        let expected_ctx = cfg
            .resolve_profile_with_catalog(
                ProviderKind::Anthropic,
                "claude-sonnet-4-6",
                None,
                &catalog,
            )
            .context_window;
        assert!(
            expected_ctx > config::DEFAULT_CONTEXT_WINDOW,
            "expected catalog context window ({expected_ctx}) > default"
        );
        assert!(
            report.contains(&format!("context_window={expected_ctx}")),
            "{report}"
        );

        let msg = persist_model_switch(
            dir.path(),
            Some(&cfg_path),
            ProviderKind::OpenAi,
            "gpt-4o",
            false,
        )
        .unwrap();
        assert!(msg.contains("session only"), "{msg}");

        let global_msg = persist_model_switch(
            dir.path(),
            Some(&cfg_path),
            ProviderKind::OpenAi,
            "gpt-4o",
            true,
        )
        .unwrap();
        assert!(global_msg.contains("custom.toml"), "{global_msg}");
        let on_disk = std::fs::read_to_string(&cfg_path).unwrap();
        assert!(on_disk.contains("gpt-4o"), "{on_disk}");
    }
}

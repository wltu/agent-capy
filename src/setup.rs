use crate::cli::{DIM, RESET};
use capy_core::catalog::{DEFAULT_CATALOG_TTL_SECS, ModelCatalog, is_cache_stale};
use capy_core::config::{self, AppConfig, ProviderKind};
use capy_core::config_store::save_user_config;
#[cfg(feature = "tui")]
use capy_core::config_store::user_config_path;
use capy_core::credentials::{self, Credentials, env_var_for};
use capy_core::text::sanitize_terminal_text;
use capy_providers::discovery;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode};
use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

#[cfg(feature = "tui")]
use capy_tui::{ProbeApiKey, SetupDiscoveredModel, SetupSnapshot};

/// Spawns a non-blocking daily background refresh of `https://models.dev/api.json`
/// when the local catalog cache is missing or older than 24 hours.
pub fn spawn_daily_catalog_refresh() {
    if !is_cache_stale(Duration::from_secs(DEFAULT_CATALOG_TTL_SECS)) {
        return;
    }
    tokio::spawn(async {
        let _ = discovery::refresh_models_dev_catalog().await;
    });
}

/// Checks which provider API key environment variables are currently set.
#[cfg(feature = "tui")]
pub fn probe_env_keys() -> [bool; 5] {
    let has = |kind: ProviderKind| -> bool {
        env_var_for(kind)
            .and_then(|var| std::env::var(var).ok())
            .is_some_and(|v| !v.trim().is_empty())
    };
    [
        false,
        has(ProviderKind::Anthropic),
        has(ProviderKind::OpenAi),
        has(ProviderKind::Gemini),
        false,
    ]
}

#[cfg(feature = "tui")]
pub fn build_setup_snapshot(
    first_run: bool,
    explicit_config_path: Option<&Path>,
    prefill_provider: Option<ProviderKind>,
    cwd: &Path,
    sandbox_backend: String,
) -> anyhow::Result<SetupSnapshot> {
    let loaded = config::load(cwd, explicit_config_path)?;
    let mut cfg = loaded.user_config;
    if let Some(p) = prefill_provider {
        cfg.provider = p;
    }
    let creds = credentials::load_default()?;
    let cfg_path = explicit_config_path
        .map(Path::to_path_buf)
        .or_else(user_config_path)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/.config/capy/config.toml".into());
    let creds_path = credentials::credentials_path()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "~/.config/capy/credentials.toml".into());

    Ok(SetupSnapshot {
        first_run,
        config_path: cfg_path,
        credentials_path: creds_path,
        config: cfg,
        credentials: creds,
        env_keys: probe_env_keys(),
        catalog: ModelCatalog::load_best(),
        sandbox_backend,
    })
}

/// Saves `updated` user config (comment-preserving via `toml_edit`) and `credentials`
/// (mode `0600` separate file) when modified.
pub fn save_setup(
    explicit_config_path: Option<&Path>,
    cwd: &Path,
    updated: &AppConfig,
    creds: &Credentials,
) -> anyhow::Result<(PathBuf, Option<PathBuf>, AppConfig)> {
    let baseline = match config::load(cwd, explicit_config_path) {
        Ok(loaded) => loaded.user_config,
        Err(_) => AppConfig::default(),
    };
    let (cfg_path, validated) = save_user_config(explicit_config_path, &baseline, updated)?;

    let existing_creds = credentials::load_default()?;
    let saved_creds_path = if creds != &existing_creds {
        Some(credentials::save_default(creds)?)
    } else {
        None
    };

    Ok((cfg_path, saved_creds_path, validated))
}

#[cfg(feature = "tui")]
pub async fn discover_models_for_setup(
    provider: ProviderKind,
    endpoint: &str,
    api_key: &ProbeApiKey,
) -> Result<Vec<SetupDiscoveredModel>, String> {
    let resolved_key = effective_key_for_probe(provider, probe_key_override(api_key));
    let catalog = ModelCatalog::load_best();
    let found =
        discovery::discover_models(provider, endpoint, resolved_key.as_deref(), &catalog).await?;
    Ok(found
        .into_iter()
        .map(|m| SetupDiscoveredModel {
            id: m.id,
            context_window: m.context_window,
            price: m.price,
        })
        .collect())
}

#[cfg(feature = "tui")]
pub async fn test_provider_for_setup(
    provider: ProviderKind,
    endpoint: &str,
    api_key: &ProbeApiKey,
) -> String {
    let resolved_key = effective_key_for_probe(provider, probe_key_override(api_key));
    let catalog = ModelCatalog::load_best();
    match discovery::test_provider_connection(provider, endpoint, resolved_key.as_deref(), &catalog)
        .await
    {
        Ok(ok) => ok,
        Err(err) => err,
    }
}

#[cfg(feature = "tui")]
fn probe_key_override(key: &ProbeApiKey) -> Option<Option<&str>> {
    match key {
        ProbeApiKey::Draft(opt) => Some(opt.as_deref()),
        ProbeApiKey::Stored => None,
    }
}

/// Resolves the API key for a connectivity/discovery probe.
/// - `draft_override == Some(Some(k))` uses the non-empty draft key (env var still wins).
/// - `draft_override == Some(None)` means the user explicitly cleared the draft key, so
///   it does NOT fall back to a previously saved key in `credentials.toml`.
/// - `draft_override == None` resolves normally (env var > `credentials.toml`).
fn effective_key_for_probe(
    provider: ProviderKind,
    draft_override: Option<Option<&str>>,
) -> Option<String> {
    if let Some(env_var) = env_var_for(provider)
        && let Ok(val) = std::env::var(env_var)
        && !val.trim().is_empty()
    {
        return Some(val.trim().to_string());
    }
    match draft_override {
        Some(Some(ov)) => {
            let trimmed = ov.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Some(None) => None,
        None => credentials::resolve_api_key(provider).map(|(k, _)| k),
    }
}

struct RawModeGuard;

impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
    }
}

/// Reads an API key without echoing cleartext when stdin is a terminal (prints `*` per char).
/// Returns `Ok(None)` on Ctrl-C / Ctrl-D / EOF.
fn read_secret_line() -> io::Result<Option<String>> {
    if !io::stdin().is_terminal() {
        let mut line = String::new();
        if io::stdin().read_line(&mut line)? == 0 {
            return Ok(None);
        }
        return Ok(Some(line.trim().to_string()));
    }

    enable_raw_mode()?;
    let _guard = RawModeGuard;
    let mut buf = String::new();
    let mut stderr = io::stderr();
    loop {
        if let Event::Key(KeyEvent {
            code,
            modifiers,
            kind,
            ..
        }) = event::read()?
        {
            if kind == KeyEventKind::Release {
                continue;
            }
            match code {
                KeyCode::Enter => {
                    let _ = write!(stderr, "\r\n");
                    let _ = stderr.flush();
                    return Ok(Some(buf.trim().to_string()));
                }
                KeyCode::Esc => {
                    let _ = write!(stderr, "\r\n");
                    let _ = stderr.flush();
                    return Ok(None);
                }
                KeyCode::Char('c' | 'C' | 'd' | 'D')
                    if modifiers.contains(KeyModifiers::CONTROL) =>
                {
                    let _ = write!(stderr, "\r\n");
                    let _ = stderr.flush();
                    return Ok(None);
                }
                KeyCode::Backspace => {
                    if buf.pop().is_some() {
                        let _ = write!(stderr, "\x08 \x08");
                        let _ = stderr.flush();
                    }
                }
                KeyCode::Char(c) if !modifiers.contains(KeyModifiers::CONTROL) => {
                    buf.push(c);
                    let _ = write!(stderr, "*");
                    let _ = stderr.flush();
                }
                _ => {}
            }
        }
    }
}

/// Concise plain-terminal setup fallback used when `--no-tui` is active on first run
/// or when `/setup` is invoked inside the plain `reedline` REPL.
pub async fn run_plain_terminal_setup(
    explicit_config_path: Option<&Path>,
    prefill_provider: Option<ProviderKind>,
    cwd: &Path,
) -> anyhow::Result<bool> {
    let loaded = config::load(cwd, explicit_config_path).ok();
    let baseline = loaded
        .as_ref()
        .map(|l| l.user_config.clone())
        .unwrap_or_default();
    let mut updated = baseline.clone();
    if let Some(p) = prefill_provider {
        updated.provider = p;
    }
    let mut creds = credentials::load_default()?;
    let catalog = ModelCatalog::load_best();

    eprintln!("\n{DIM}── capy setup (plain terminal) ──{RESET}");
    eprintln!("Choose default provider:");
    for (idx, kind) in ProviderKind::ALL.iter().enumerate() {
        let marker = if *kind == updated.provider { "*" } else { " " };
        eprintln!("  [{}] {marker} {}", idx + 1, kind.display_name());
    }
    eprint!(
        "Provider [1-5, Enter keeps {}]: ",
        updated.provider.as_str()
    );
    let _ = io::stderr().flush();
    let mut line = String::new();
    if io::stdin().read_line(&mut line)? == 0 {
        return Ok(false);
    }
    let trimmed = line.trim();
    if !trimmed.is_empty() {
        updated.provider = match trimmed {
            "1" | "ollama" => ProviderKind::Ollama,
            "2" | "anthropic" => ProviderKind::Anthropic,
            "3" | "openai" => ProviderKind::OpenAi,
            "4" | "gemini" => ProviderKind::Gemini,
            "5" | "capy-infer" | "capy_infer" => ProviderKind::CapyInfer,
            other => {
                eprintln!("Unknown provider `{other}`; setup cancelled.");
                return Ok(false);
            }
        };
    }

    let kind = updated.provider;
    let mut endpoint = updated.resolved_endpoint_for(kind).to_string();
    if kind.is_local() {
        eprint!(
            "{} endpoint [Enter keeps {endpoint}]: ",
            kind.display_name()
        );
        let _ = io::stderr().flush();
        line.clear();
        if io::stdin().read_line(&mut line)? == 0 {
            return Ok(false);
        }
        if !line.trim().is_empty() {
            endpoint = line.trim().to_string();
            updated.providers.get_mut(kind).endpoint = Some(endpoint.clone());
        }
    } else {
        let status = credentials::api_key_status(kind);
        eprintln!("API key status: {}", status.label());
        eprint!(
            "API key for {} (saved to mode-0600 credentials.toml; Enter to keep existing): ",
            kind.as_str()
        );
        let _ = io::stderr().flush();
        let Some(secret) = read_secret_line()? else {
            return Ok(false);
        };
        if !secret.is_empty() {
            creds.set(kind, Some(secret));
        }
    }

    // Try live discovery for helpful suggestions.
    let probe_key = effective_key_for_probe(kind, Some(creds.get(kind)));
    let suggestions: Vec<String> =
        match discovery::discover_models(kind, &endpoint, probe_key.as_deref(), &catalog).await {
            Ok(found) if !found.is_empty() => found.into_iter().take(8).map(|m| m.id).collect(),
            _ => catalog
                .models_for(kind)
                .into_iter()
                .take(8)
                .map(|m| m.id.clone())
                .collect(),
        };
    if !suggestions.is_empty() {
        eprintln!("Suggested models:");
        for (idx, id) in suggestions.iter().enumerate() {
            eprintln!("  [{}] {}", idx + 1, sanitize_terminal_text(id));
        }
    }
    let default_model = updated
        .providers
        .get(kind)
        .model
        .clone()
        .or_else(|| suggestions.first().cloned())
        .unwrap_or_default();
    if default_model.is_empty() {
        eprint!("Model name: ");
    } else {
        eprint!(
            "Model name or number [Enter keeps {}]: ",
            sanitize_terminal_text(&default_model)
        );
    }
    let _ = io::stderr().flush();
    line.clear();
    if io::stdin().read_line(&mut line)? == 0 {
        return Ok(false);
    }
    let chosen_model = if line.trim().is_empty() {
        default_model
    } else if let Ok(n) = line.trim().parse::<usize>()
        && n >= 1
        && n <= suggestions.len()
    {
        suggestions[n - 1].clone()
    } else {
        line.trim().to_string()
    };
    if chosen_model.trim().is_empty() {
        eprintln!("Model cannot be empty; setup cancelled.");
        return Ok(false);
    }
    updated.providers.get_mut(kind).model = Some(chosen_model);

    let (cfg_path, creds_path, validated) =
        save_setup(explicit_config_path, cwd, &updated, &creds)?;
    eprintln!(
        "{DIM}→ saved {} (provider: {}, model: {}){RESET}",
        cfg_path.display(),
        validated.provider.as_str(),
        sanitize_terminal_text(validated.resolved_model().unwrap_or("-"))
    );
    if let Some(cp) = creds_path {
        eprintln!("{DIM}→ saved {} (mode 0600){RESET}", cp.display());
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_key_for_probe_does_not_revive_cleared_draft_key() {
        // Explicit `Some(None)` means the user cleared the key in `/setup`; it must NOT
        // fall back to reading a previously saved key from credentials.toml.
        if std::env::var("ANTHROPIC_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .is_none()
        {
            assert_eq!(
                effective_key_for_probe(ProviderKind::Anthropic, Some(None)),
                None
            );
        }
        assert_eq!(
            effective_key_for_probe(ProviderKind::Ollama, Some(Some("ignored"))),
            Some("ignored".into())
        );
        assert_eq!(
            effective_key_for_probe(ProviderKind::Ollama, Some(Some("   "))),
            None
        );
    }
}

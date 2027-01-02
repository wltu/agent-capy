pub mod eval;
pub mod exit;
pub mod headless;

use capy_core::{config, context, provider};
#[cfg(feature = "anthropic")]
use capy_providers::anthropic;
#[cfg(feature = "capy-infer")]
use capy_providers::capy_infer;
#[cfg(feature = "gemini")]
use capy_providers::gemini;
use capy_providers::ollama;
#[cfg(feature = "openai")]
use capy_providers::openai;

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CliCodeIntelMode {
    Off,
    Treesitter,
    Full,
}

impl CliCodeIntelMode {
    pub fn to_partial_config(self) -> config::PartialCodeIntelConfig {
        match self {
            Self::Off => config::PartialCodeIntelConfig {
                enabled: Some(false),
                repo_map: Some(false),
                lsp: Some(false),
                ..config::PartialCodeIntelConfig::default()
            },
            Self::Treesitter => config::PartialCodeIntelConfig {
                enabled: Some(true),
                repo_map: Some(true),
                lsp: Some(false),
                min_files: Some(0),
                ..config::PartialCodeIntelConfig::default()
            },
            Self::Full => config::PartialCodeIntelConfig {
                enabled: Some(true),
                repo_map: Some(true),
                lsp: Some(true),
                min_files: Some(0),
                ..config::PartialCodeIntelConfig::default()
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CliContextStrategy {
    Compact,
    Reset,
}

impl From<CliContextStrategy> for context::ContextStrategy {
    fn from(value: CliContextStrategy) -> Self {
        match value {
            CliContextStrategy::Compact => Self::Compact,
            CliContextStrategy::Reset => Self::Reset,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum CliProvider {
    Ollama,
    Anthropic,
    #[value(name = "openai")]
    OpenAi,
    Gemini,
    #[value(name = "capy-infer")]
    CapyInfer,
}

impl From<CliProvider> for config::ProviderKind {
    fn from(value: CliProvider) -> Self {
        match value {
            CliProvider::Ollama => Self::Ollama,
            CliProvider::Anthropic => Self::Anthropic,
            CliProvider::OpenAi => Self::OpenAi,
            CliProvider::Gemini => Self::Gemini,
            CliProvider::CapyInfer => Self::CapyInfer,
        }
    }
}

impl From<config::ProviderKind> for CliProvider {
    fn from(value: config::ProviderKind) -> Self {
        match value {
            config::ProviderKind::Ollama => Self::Ollama,
            config::ProviderKind::Anthropic => Self::Anthropic,
            config::ProviderKind::OpenAi => Self::OpenAi,
            config::ProviderKind::Gemini => Self::Gemini,
            config::ProviderKind::CapyInfer => Self::CapyInfer,
        }
    }
}

pub fn parse_temperature(raw: &str) -> Result<f32, String> {
    let val: f32 = raw.parse().map_err(|_| {
        format!("invalid temperature `{raw}` (expected a number between 0.0 and 2.0)")
    })?;
    if !val.is_finite() || !(0.0..=2.0).contains(&val) {
        return Err(format!(
            "temperature must be between 0.0 and 2.0, got {val}"
        ));
    }
    Ok(val)
}

pub fn provider_kind_name(kind: config::ProviderKind) -> &'static str {
    match kind {
        config::ProviderKind::Ollama => "ollama",
        config::ProviderKind::Anthropic => "anthropic",
        config::ProviderKind::OpenAi => "openai",
        config::ProviderKind::Gemini => "gemini",
        config::ProviderKind::CapyInfer => "capy-infer",
    }
}

pub fn apply_tuning_overlay(
    overlay: &capy_eval::overlay::TuningOverlay,
    source_path: Option<&std::path::Path>,
    prompts: &mut capy_core::prompts::Prompts,
    app_config: &mut config::AppConfig,
) -> anyhow::Result<()> {
    overlay
        .validate()
        .map_err(|e| exit::UsageError::new(e.to_string()))?;
    if let Some(sys) = &overlay.system_prompt_addendum {
        prompts.append_system(sys);
    }
    if let Some(cmp) = &overlay.compact_prompt_addendum {
        prompts.append_compact(cmp);
    }
    for (name, tool_ov) in &overlay.tools {
        if let Some(add) = &tool_ov.addendum {
            prompts.append_tool(name, add)?;
        } else if let Some(rep) = &tool_ov.replace {
            prompts.replace_tool(name, rep)?;
        }
    }
    if let Some(pct) = overlay.compact_threshold_pct {
        app_config.compact_threshold_pct = pct;
    }
    if let Some(pct) = overlay.reset_threshold_pct {
        app_config.overlay_reset_threshold_pct = Some(pct);
    }
    if let Some(path) = source_path {
        prompts.record_override(path.to_path_buf());
    }
    Ok(())
}

pub fn build_provider(
    app_config: &config::AppConfig,
    dry_run: bool,
) -> anyhow::Result<Box<dyn provider::Provider>> {
    let model = app_config
        .resolved_model()
        .expect("validate() ensures model is set")
        .to_string();
    let endpoint = app_config.resolved_endpoint();
    let max_tokens = app_config.resolved_max_tokens();
    build_provider_from_parts(app_config.provider, endpoint, model, max_tokens, dry_run)
}

pub fn build_provider_for_role(
    app_config: &config::AppConfig,
    role: config::RoleKind,
    dry_run: bool,
) -> anyhow::Result<(Box<dyn provider::Provider>, config::ResolvedRoleConfig)> {
    let resolved = app_config.resolve_role(role);
    let provider = build_provider_from_parts(
        resolved.provider,
        &resolved.endpoint,
        resolved.model.clone(),
        resolved.max_tokens,
        dry_run,
    )?;
    Ok((provider, resolved))
}

fn build_provider_from_parts(
    provider_kind: config::ProviderKind,
    endpoint: &str,
    model: String,
    max_tokens: u32,
    dry_run: bool,
) -> anyhow::Result<Box<dyn provider::Provider>> {
    match provider_kind {
        config::ProviderKind::Ollama => Ok(Box::new(ollama::OllamaProvider::new(endpoint, model))),
        #[cfg(feature = "openai")]
        config::ProviderKind::OpenAi => {
            let api_key = if dry_run {
                openai::api_key_from_env().unwrap_or_default()
            } else {
                openai::api_key_from_env()?
            };
            Ok(Box::new(openai::OpenAiProvider::new(
                endpoint,
                model,
                api_key,
                Some(max_tokens),
            )))
        }
        #[cfg(not(feature = "openai"))]
        config::ProviderKind::OpenAi => {
            let _ = (endpoint, model, max_tokens, dry_run);
            Err(exit::UsageError::new(
                "this capy binary was built without the `openai` feature; \
                 rebuild with `--features openai`",
            )
            .into())
        }
        #[cfg(feature = "anthropic")]
        config::ProviderKind::Anthropic => {
            let api_key = if dry_run {
                anthropic::api_key_from_env().unwrap_or_default()
            } else {
                anthropic::api_key_from_env()?
            };
            Ok(Box::new(anthropic::AnthropicProvider::new(
                endpoint, model, api_key, max_tokens,
            )))
        }
        #[cfg(not(feature = "anthropic"))]
        config::ProviderKind::Anthropic => {
            let _ = (endpoint, model, max_tokens, dry_run);
            Err(exit::UsageError::new(
                "this capy binary was built without the `anthropic` feature; \
                 rebuild with `--features anthropic`",
            )
            .into())
        }
        #[cfg(feature = "gemini")]
        config::ProviderKind::Gemini => {
            let api_key = if dry_run {
                gemini::api_key_from_env().unwrap_or_default()
            } else {
                gemini::api_key_from_env()?
            };
            Ok(Box::new(gemini::GeminiProvider::new(
                endpoint, model, api_key, max_tokens,
            )))
        }
        #[cfg(not(feature = "gemini"))]
        config::ProviderKind::Gemini => {
            let _ = (endpoint, model, max_tokens, dry_run);
            Err(exit::UsageError::new(
                "this capy binary was built without the `gemini` feature; \
                 rebuild with `--features gemini`",
            )
            .into())
        }
        #[cfg(feature = "capy-infer")]
        config::ProviderKind::CapyInfer => Ok(Box::new(capy_infer::CapyInferProvider::new(
            endpoint,
            model,
            Some(max_tokens),
        ))),
        #[cfg(not(feature = "capy-infer"))]
        config::ProviderKind::CapyInfer => {
            let _ = (endpoint, model, max_tokens, dry_run);
            Err(exit::UsageError::new(
                "this capy binary was built without the `capy-infer` feature; \
                 rebuild with `--features capy-infer`",
            )
            .into())
        }
    }
}

#[cfg(test)]
mod overlay_tests {
    use super::*;
    use capy_eval::overlay::TuningOverlay;
    use std::path::Path;

    #[test]
    fn apply_tuning_overlay_updates_prompts_and_thresholds_without_touching_policy_or_sandbox() {
        let raw = r#"
system_prompt_addendum = "Verify edge cases carefully before finishing."
compact_prompt_addendum = "Keep failing test names verbatim."
compact_threshold_pct = 72
reset_threshold_pct = 54

[tools.edit_file]
addendum = "Always include 2 context lines around old_string."

[tools.run]
replace = "Execute command directly (timeout {timeout}s, cap {limit_kb} KB)."
"#;
        let ov = TuningOverlay::parse_toml(raw).unwrap();
        let mut prompts = capy_core::prompts::Prompts::builtin();
        let mut app_cfg = config::AppConfig::default();
        let orig_perms = app_cfg.permissions.clone();
        let orig_sandbox = app_cfg.sandbox.clone();
        let orig_sys = prompts.system("/repo");

        apply_tuning_overlay(&ov, Some(Path::new("ov.toml")), &mut prompts, &mut app_cfg).unwrap();

        // System prompt is appended, preserving core safety/tool instructions
        let new_sys = prompts.system("/repo");
        assert!(new_sys.starts_with(&orig_sys));
        assert!(new_sys.contains("Verify edge cases carefully"));
        assert!(
            prompts
                .compact()
                .contains("Keep failing test names verbatim.")
        );
        assert!(prompts.tool("edit_file", 30).contains("2 context lines"));
        assert_eq!(
            prompts.tool("run", 45),
            format!(
                "Execute command directly (timeout 45s, cap {} KB).",
                capy_core::tool::limits::READ_LIMIT / 1000
            )
        );
        assert_eq!(app_cfg.compact_threshold_pct, 72);
        assert_eq!(app_cfg.resolve_profile("qwen3:8b").reset_threshold_pct, 54);
        assert_eq!(app_cfg.permissions, orig_perms);
        assert_eq!(app_cfg.sandbox, orig_sandbox);
    }
}

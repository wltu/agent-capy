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
                ..config::PartialCodeIntelConfig::default()
            },
            Self::Full => config::PartialCodeIntelConfig {
                enabled: Some(true),
                repo_map: Some(true),
                lsp: Some(true),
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

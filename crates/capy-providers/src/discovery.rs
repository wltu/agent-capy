#[cfg(test)]
use capy_core::catalog::CatalogSource;
use capy_core::catalog::{ModelCatalog, save_raw_cache};
use capy_core::config::{ModelPrice, ProviderKind};
use serde_json::Value;
use std::sync::OnceLock;
use std::time::Duration;
#[cfg(test)]
use std::time::{SystemTime, UNIX_EPOCH};

pub const MODELS_DEV_URL: &str = "https://models.dev/api.json";

const DISCOVERY_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
const DISCOVERY_READ_TIMEOUT: Duration = Duration::from_secs(10);
const DISCOVERY_TOTAL_TIMEOUT: Duration = Duration::from_secs(15);
const CATALOG_TOTAL_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_CATALOG_BYTES: usize = 8 * 1024 * 1024;
const MAX_DISCOVERY_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq)]
pub struct DiscoveredModel {
    pub id: String,
    pub name: String,
    pub context_window: Option<u32>,
    pub price: Option<ModelPrice>,
}

fn shared_discovery_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(DISCOVERY_CONNECT_TIMEOUT)
            .read_timeout(DISCOVERY_READ_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .expect("discovery reqwest client config must be valid")
    })
}

async fn read_bounded_string(
    mut response: reqwest::Response,
    limit: usize,
) -> Result<String, String> {
    let mut buf = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("failed reading response body: {e}"))?
    {
        if buf.len().saturating_add(chunk.len()) > limit {
            return Err(format!("response exceeded {limit} byte safety cap"));
        }
        buf.extend_from_slice(&chunk);
    }
    String::from_utf8(buf).map_err(|e| format!("response body was not valid UTF-8: {e}"))
}

/// Fetches `https://models.dev/api.json`, validates it, and persists it to the
/// local user catalog cache (`$XDG_DATA_HOME/capy/catalog.json`).
pub async fn refresh_models_dev_catalog() -> Result<ModelCatalog, String> {
    let raw = fetch_models_dev_raw(MODELS_DEV_URL).await?;
    save_raw_cache(&raw)
}

#[cfg(test)]
async fn fetch_models_dev_catalog_from(url: &str) -> Result<ModelCatalog, String> {
    let raw = fetch_models_dev_raw(url).await?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .ok();
    ModelCatalog::from_models_dev_json(&raw, CatalogSource::Live, now)
}

async fn fetch_models_dev_raw(url: &str) -> Result<String, String> {
    let resp = shared_discovery_client()
        .get(url)
        .timeout(CATALOG_TOTAL_TIMEOUT)
        .send()
        .await
        .map_err(|e| format!("failed to reach {url}: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let snippet = crate::read_error_snippet(resp).await;
        return Err(format!("catalog fetch returned HTTP {status}: {snippet}"));
    }
    read_bounded_string(resp, MAX_CATALOG_BYTES).await
}

/// Derives the Ollama native base URL (e.g. `http://localhost:11434`) from an
/// OpenAI-compatible endpoint such as `http://localhost:11434/v1`.
pub fn ollama_base_url(endpoint: &str) -> String {
    let trimmed = endpoint.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/')
        .to_string()
}

/// Queries live available models from `kind` at `endpoint`.
/// Enriches discovered models with pricing/context metadata from `catalog` when available.
pub async fn discover_models(
    kind: ProviderKind,
    endpoint: &str,
    api_key: Option<&str>,
    catalog: &ModelCatalog,
) -> Result<Vec<DiscoveredModel>, String> {
    let mut models = match kind {
        ProviderKind::Ollama => discover_ollama_models(endpoint).await?,
        ProviderKind::CapyInfer => {
            #[cfg(feature = "capy-infer")]
            {
                discover_capy_infer_models(endpoint).await?
            }
            #[cfg(not(feature = "capy-infer"))]
            {
                let _ = endpoint;
                return Err("binary was built without the `capy-infer` feature".into());
            }
        }
        ProviderKind::Anthropic => {
            #[cfg(feature = "anthropic")]
            {
                let key = api_key
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "ANTHROPIC_API_KEY is not set".to_string())?;
                discover_anthropic_models(endpoint, key).await?
            }
            #[cfg(not(feature = "anthropic"))]
            {
                let _ = (endpoint, api_key);
                return Err("binary was built without the `anthropic` feature".into());
            }
        }
        ProviderKind::OpenAi => {
            #[cfg(feature = "openai")]
            {
                let key = api_key
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "OPENAI_API_KEY is not set".to_string())?;
                discover_openai_models(endpoint, key).await?
            }
            #[cfg(not(feature = "openai"))]
            {
                let _ = (endpoint, api_key);
                return Err("binary was built without the `openai` feature".into());
            }
        }
        ProviderKind::Gemini => {
            #[cfg(feature = "gemini")]
            {
                let key = api_key
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| "GEMINI_API_KEY is not set".to_string())?;
                discover_gemini_models(endpoint, key).await?
            }
            #[cfg(not(feature = "gemini"))]
            {
                let _ = (endpoint, api_key);
                return Err("binary was built without the `gemini` feature".into());
            }
        }
    };

    for m in &mut models {
        if let Some(cat) = catalog.find(kind, &m.id) {
            if m.context_window.is_none() {
                m.context_window = cat.context_window;
            }
            if m.price.is_none() {
                m.price = cat.price;
            }
            if m.name == m.id && !cat.name.is_empty() {
                m.name = cat.name.clone();
            }
        }
    }
    Ok(models)
}

/// Runs a lightweight connectivity/auth check against `kind` and returns a concise
/// human-readable status string for `/setup`.
pub async fn test_provider_connection(
    kind: ProviderKind,
    endpoint: &str,
    api_key: Option<&str>,
    catalog: &ModelCatalog,
) -> Result<String, String> {
    let models = discover_models(kind, endpoint, api_key, catalog).await?;
    let count = models.len();
    let word = if count == 1 { "model" } else { "models" };
    Ok(format!("connected — {count} {word} available"))
}

#[cfg(feature = "capy-infer")]
async fn discover_capy_infer_models(endpoint: &str) -> Result<Vec<DiscoveredModel>, String> {
    let trimmed = endpoint.trim();
    if crate::capy_infer::is_http_endpoint(trimmed) {
        let base = crate::capy_infer::normalize_http_v1_base(trimmed);
        let url = format!("{base}/models");
        let resp = shared_discovery_client()
            .get(&url)
            .timeout(DISCOVERY_TOTAL_TIMEOUT)
            .send()
            .await
            .map_err(|e| {
                format!(
                    "capy-infer unreachable at {base}: {e} (is `capy-infer serve --http ...` running?)"
                )
            })?;
        let status = resp.status();
        if !status.is_success() {
            let snippet = crate::read_error_snippet(resp).await;
            return Err(format!("capy-infer returned HTTP {status}: {snippet}"));
        }
        let body = read_bounded_string(resp, MAX_DISCOVERY_BYTES).await?;
        let json: Value = serde_json::from_str(&body)
            .map_err(|e| format!("invalid capy-infer /v1/models JSON: {e}"))?;
        let mut out = Vec::new();
        if let Some(arr) = json.get("data").and_then(Value::as_array) {
            for item in arr {
                let Some(id) = item
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                else {
                    continue;
                };
                out.push(DiscoveredModel {
                    id: id.to_string(),
                    name: format!("{id} (local MLX)"),
                    context_window: Some(32_768),
                    price: None,
                });
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        return Ok(out);
    }

    let stripped = trimmed.strip_prefix("unix://").unwrap_or(trimmed).trim();
    let sock = if stripped.is_empty() {
        crate::capy_infer::DEFAULT_SOCKET_PATH
    } else {
        stripped
    };
    #[cfg(unix)]
    {
        tokio::time::timeout(
            DISCOVERY_CONNECT_TIMEOUT,
            tokio::net::UnixStream::connect(sock),
        )
        .await
        .map_err(|_| format!("capy-infer socket timed out at {sock}"))?
        .map_err(|e| {
            format!("capy-infer socket unreachable at {sock}: {e} (is `capy-infer serve` running?)")
        })?;
        Ok(vec![DiscoveredModel {
            id: "muse-glimmer-1.5-4bit".to_string(),
            name: "muse-glimmer-1.5-4bit (local MLX)".to_string(),
            context_window: Some(32_768),
            price: None,
        }])
    }
    #[cfg(not(unix))]
    {
        Err(format!(
            "capy-infer Unix socket `{sock}` is only supported on Unix/macOS"
        ))
    }
}

async fn discover_ollama_models(endpoint: &str) -> Result<Vec<DiscoveredModel>, String> {
    let base = ollama_base_url(endpoint);
    let url = format!("{base}/api/tags");
    let resp = shared_discovery_client()
        .get(&url)
        .timeout(DISCOVERY_TOTAL_TIMEOUT)
        .send()
        .await
        .map_err(|e| format!("Ollama unreachable at {base}: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let snippet = crate::read_error_snippet(resp).await;
        return Err(format!("Ollama returned HTTP {status}: {snippet}"));
    }
    let body = read_bounded_string(resp, MAX_DISCOVERY_BYTES).await?;
    let json: Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid Ollama /api/tags JSON: {e}"))?;
    let mut out = Vec::new();
    if let Some(arr) = json.get("models").and_then(Value::as_array) {
        for item in arr {
            let Some(name) = item.get("name").and_then(Value::as_str) else {
                continue;
            };
            let id = name.trim();
            if id.is_empty() {
                continue;
            }
            out.push(DiscoveredModel {
                id: id.to_string(),
                name: id.to_string(),
                context_window: None,
                price: None,
            });
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

#[cfg(feature = "anthropic")]
async fn discover_anthropic_models(
    endpoint: &str,
    api_key: &str,
) -> Result<Vec<DiscoveredModel>, String> {
    let url = format!("{}/models", endpoint.trim().trim_end_matches('/'));
    let resp = shared_discovery_client()
        .get(&url)
        .timeout(DISCOVERY_TOTAL_TIMEOUT)
        .header("x-api-key", api_key)
        .header("anthropic-version", crate::anthropic::ANTHROPIC_VERSION)
        .send()
        .await
        .map_err(|e| format!("failed to reach Anthropic: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let snippet = crate::read_error_snippet(resp).await;
        return Err(format!("Anthropic returned HTTP {status}: {snippet}"));
    }
    let body = read_bounded_string(resp, MAX_DISCOVERY_BYTES).await?;
    let json: Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid Anthropic /models JSON: {e}"))?;
    let mut out = Vec::new();
    if let Some(arr) = json.get("data").and_then(Value::as_array) {
        for item in arr {
            let Some(id) = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let name = item
                .get("display_name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(id);
            out.push(DiscoveredModel {
                id: id.to_string(),
                name: name.to_string(),
                context_window: None,
                price: None,
            });
        }
    }
    Ok(out)
}

#[cfg(feature = "openai")]
async fn discover_openai_models(
    endpoint: &str,
    api_key: &str,
) -> Result<Vec<DiscoveredModel>, String> {
    let url = format!("{}/models", endpoint.trim().trim_end_matches('/'));
    let resp = shared_discovery_client()
        .get(&url)
        .timeout(DISCOVERY_TOTAL_TIMEOUT)
        .bearer_auth(api_key)
        .send()
        .await
        .map_err(|e| format!("failed to reach OpenAI: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let snippet = crate::read_error_snippet(resp).await;
        return Err(format!("OpenAI returned HTTP {status}: {snippet}"));
    }
    let body = read_bounded_string(resp, MAX_DISCOVERY_BYTES).await?;
    let json: Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid OpenAI /models JSON: {e}"))?;
    let official_openai = is_official_openai_endpoint(endpoint);
    let mut out = Vec::new();
    if let Some(arr) = json.get("data").and_then(Value::as_array) {
        for item in arr {
            let Some(id) = item
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            if !is_likely_openai_chat_model(id, official_openai) {
                continue;
            }
            out.push(DiscoveredModel {
                id: id.to_string(),
                name: id.to_string(),
                context_window: None,
                price: None,
            });
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

#[cfg(feature = "openai")]
fn is_official_openai_endpoint(endpoint: &str) -> bool {
    let host = endpoint
        .trim()
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(endpoint)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("");
    host.eq_ignore_ascii_case("api.openai.com")
}

#[cfg(feature = "openai")]
fn is_likely_openai_chat_model(id: &str, official_openai: bool) -> bool {
    let lower = id.to_ascii_lowercase();
    let excluded = [
        "embedding",
        "whisper",
        "tts",
        "dall-e",
        "moderation",
        "audio",
        "realtime",
        "transcribe",
        "image",
        "sora",
        "babbage",
        "davinci",
    ];
    if excluded.iter().any(|bad| lower.contains(bad)) {
        return false;
    }
    if !official_openai {
        return true;
    }
    lower.starts_with("gpt-")
        || lower.starts_with("o1")
        || lower.starts_with("o3")
        || lower.starts_with("o4")
        || lower.starts_with("chatgpt-")
        || lower.starts_with("codex")
        || lower.starts_with("ft:gpt-")
}

#[cfg(feature = "gemini")]
async fn discover_gemini_models(
    endpoint: &str,
    api_key: &str,
) -> Result<Vec<DiscoveredModel>, String> {
    let url = format!("{}/models", endpoint.trim().trim_end_matches('/'));
    let resp = shared_discovery_client()
        .get(&url)
        .timeout(DISCOVERY_TOTAL_TIMEOUT)
        .header("x-goog-api-key", api_key)
        .send()
        .await
        .map_err(|e| format!("failed to reach Gemini: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let snippet = crate::read_error_snippet(resp).await;
        return Err(format!("Gemini returned HTTP {status}: {snippet}"));
    }
    let body = read_bounded_string(resp, MAX_DISCOVERY_BYTES).await?;
    let json: Value =
        serde_json::from_str(&body).map_err(|e| format!("invalid Gemini /models JSON: {e}"))?;
    let mut out = Vec::new();
    if let Some(arr) = json.get("models").and_then(Value::as_array) {
        for item in arr {
            let supports_generate = item
                .get("supportedGenerationMethods")
                .and_then(Value::as_array)
                .is_none_or(|methods| {
                    methods
                        .iter()
                        .any(|m| m.as_str() == Some("generateContent"))
                });
            if !supports_generate {
                continue;
            }
            let Some(raw_name) = item.get("name").and_then(Value::as_str) else {
                continue;
            };
            let id = raw_name.strip_prefix("models/").unwrap_or(raw_name).trim();
            if id.is_empty() || !id.contains("gemini") {
                continue;
            }
            let display = item
                .get("displayName")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(id);
            let context_window = item
                .get("inputTokenLimit")
                .and_then(Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .filter(|&v| v >= 1_024);
            out.push(DiscoveredModel {
                id: id.to_string(),
                name: display.to_string(),
                context_window,
                price: None,
            });
        }
    }
    out.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[cfg(any(feature = "anthropic", feature = "openai", feature = "gemini"))]
    use wiremock::matchers::header;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[test]
    fn derives_ollama_base_url_from_v1_endpoint() {
        assert_eq!(
            ollama_base_url("http://localhost:11434/v1"),
            "http://localhost:11434"
        );
        assert_eq!(
            ollama_base_url("http://localhost:11434/v1/"),
            "http://localhost:11434"
        );
        assert_eq!(
            ollama_base_url("http://127.0.0.1:11434"),
            "http://127.0.0.1:11434"
        );
    }

    #[tokio::test]
    async fn discovers_ollama_models() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api/tags"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [
                    { "name": "qwen3.8-27b" },
                    { "name": "llama3.2:latest" }
                ]
            })))
            .mount(&server)
            .await;

        let endpoint = format!("{}/v1", server.uri());
        let catalog = ModelCatalog::bundled();
        let models = discover_models(ProviderKind::Ollama, &endpoint, None, &catalog)
            .await
            .unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "llama3.2:latest");
        assert_eq!(models[1].id, "qwen3.8-27b");
    }

    #[cfg(feature = "openai")]
    #[test]
    fn openai_filter_keeps_compatible_endpoints_and_excludes_non_chat() {
        assert!(is_official_openai_endpoint("https://api.openai.com/v1"));
        assert!(!is_official_openai_endpoint("https://openrouter.ai/api/v1"));

        // Official OpenAI keeps chat & fine-tunes, drops embeddings/whisper/arbitrary IDs.
        assert!(is_likely_openai_chat_model("gpt-4o", true));
        assert!(is_likely_openai_chat_model("ft:gpt-4o:my-org", true));
        assert!(!is_likely_openai_chat_model("text-embedding-3-large", true));
        assert!(!is_likely_openai_chat_model("deepseek-chat", true));

        // OpenAI-compatible endpoints (OpenRouter, DeepSeek, vLLM) keep non-excluded chat models.
        assert!(is_likely_openai_chat_model("deepseek-chat", false));
        assert!(is_likely_openai_chat_model(
            "anthropic/claude-3.7-sonnet",
            false
        ));
        assert!(!is_likely_openai_chat_model("whisper-1", false));
    }

    #[tokio::test]
    async fn missing_api_key_fails_before_network_call() {
        let catalog = ModelCatalog::bundled();
        for kind in [
            ProviderKind::Anthropic,
            ProviderKind::OpenAi,
            ProviderKind::Gemini,
        ] {
            let err = discover_models(kind, "http://127.0.0.1:1/v1", Some("   "), &catalog)
                .await
                .unwrap_err();
            assert!(
                err.contains("API_KEY") || err.contains("without the"),
                "unexpected error for {kind:?}: {err}"
            );
        }
    }

    #[cfg(feature = "openai")]
    #[tokio::test]
    async fn discovery_blocks_redirects_and_reports_http_or_json_errors() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/redirect/models"))
            .respond_with(
                ResponseTemplate::new(302).insert_header("location", "https://evil.example"),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/auth/models"))
            .respond_with(ResponseTemplate::new(401).set_body_string("bad key"))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/badjson/models"))
            .respond_with(ResponseTemplate::new(200).set_body_string("{not json"))
            .mount(&server)
            .await;

        let catalog = ModelCatalog::bundled();
        let err_redir = discover_models(
            ProviderKind::OpenAi,
            &format!("{}/redirect", server.uri()),
            Some("sk-test"),
            &catalog,
        )
        .await
        .unwrap_err();
        assert!(err_redir.contains("302"), "{err_redir}");

        let err_auth = discover_models(
            ProviderKind::OpenAi,
            &format!("{}/auth", server.uri()),
            Some("sk-test"),
            &catalog,
        )
        .await
        .unwrap_err();
        assert!(err_auth.contains("401"), "{err_auth}");

        let err_json = discover_models(
            ProviderKind::OpenAi,
            &format!("{}/badjson", server.uri()),
            Some("sk-test"),
            &catalog,
        )
        .await
        .unwrap_err();
        assert!(err_json.contains("JSON"), "{err_json}");
    }

    #[tokio::test]
    async fn fetches_models_dev_catalog_from_mock_server() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/api.json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "anthropic": {
                    "models": {
                        "claude-sonnet-4-6": {
                            "name": "Claude Sonnet 4.6",
                            "cost": { "input": 3.0, "output": 15.0 },
                            "limit": { "context": 200000, "output": 64000 }
                        }
                    }
                }
            })))
            .mount(&server)
            .await;

        let url = format!("{}/api.json", server.uri());
        let cat = fetch_models_dev_catalog_from(&url).await.unwrap();
        assert_eq!(cat.source, CatalogSource::Live);
        assert_eq!(
            cat.context_window_for(ProviderKind::Anthropic, "claude-sonnet-4-6"),
            Some(200_000)
        );
    }

    #[cfg(feature = "anthropic")]
    #[tokio::test]
    async fn discovers_anthropic_models_and_enriches_from_catalog() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("x-api-key", "sk-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    { "id": "claude-sonnet-4-6", "display_name": "Claude Sonnet 4.6" }
                ]
            })))
            .mount(&server)
            .await;

        let endpoint = format!("{}/v1", server.uri());
        let catalog = ModelCatalog::bundled();
        let models = discover_models(
            ProviderKind::Anthropic,
            &endpoint,
            Some("sk-test"),
            &catalog,
        )
        .await
        .unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "claude-sonnet-4-6");
        assert_eq!(models[0].context_window, Some(200_000));
        assert!(models[0].price.is_some());
    }

    #[cfg(feature = "openai")]
    #[tokio::test]
    async fn discovers_openai_models_and_filters_non_chat() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .and(header("authorization", "Bearer sk-oa"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [
                    { "id": "gpt-4o" },
                    { "id": "text-embedding-3-large" },
                    { "id": "whisper-1" },
                    { "id": "o3" }
                ]
            })))
            .mount(&server)
            .await;

        let endpoint = format!("{}/v1", server.uri());
        let catalog = ModelCatalog::bundled();
        let models = discover_models(ProviderKind::OpenAi, &endpoint, Some("sk-oa"), &catalog)
            .await
            .unwrap();
        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, vec!["gpt-4o", "o3"]);
        assert_eq!(models[0].context_window, Some(128_000));
    }

    #[cfg(feature = "gemini")]
    #[tokio::test]
    async fn discovers_gemini_models_with_token_limits() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1beta/models"))
            .and(header("x-goog-api-key", "AIza-test"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "models": [
                    {
                        "name": "models/gemini-2.5-pro",
                        "displayName": "Gemini 2.5 Pro",
                        "inputTokenLimit": 1048576,
                        "supportedGenerationMethods": ["generateContent"]
                    },
                    {
                        "name": "models/embedding-001",
                        "displayName": "Embedding",
                        "supportedGenerationMethods": ["embedContent"]
                    }
                ]
            })))
            .mount(&server)
            .await;

        let endpoint = format!("{}/v1beta", server.uri());
        let catalog = ModelCatalog::bundled();
        let models = discover_models(ProviderKind::Gemini, &endpoint, Some("AIza-test"), &catalog)
            .await
            .unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "gemini-2.5-pro");
        assert_eq!(models[0].context_window, Some(1_048_576));
    }

    #[cfg(feature = "capy-infer")]
    #[tokio::test]
    async fn capy_infer_discovery_supports_http_and_uds() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(path("/v1/models"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "object": "list",
                "data": [{ "id": "muse-glimmer-1.5-4bit", "owned_by": "capy-infer" }]
            })))
            .mount(&server)
            .await;

        let catalog = ModelCatalog::bundled();
        for endpoint in [
            server.uri(),
            format!("{}/v1", server.uri()),
            format!("{}/v1/chat/completions", server.uri()),
        ] {
            let models = discover_models(ProviderKind::CapyInfer, &endpoint, None, &catalog)
                .await
                .unwrap();
            assert_eq!(models.len(), 1);
            assert_eq!(models[0].id, "muse-glimmer-1.5-4bit");
        }

        #[cfg(unix)]
        {
            let dir = tempfile::tempdir().unwrap();
            let sock = dir.path().join("discover.sock");
            let _listener = tokio::net::UnixListener::bind(&sock).unwrap();
            let ep = format!("unix://{}", sock.display());
            let models = discover_models(ProviderKind::CapyInfer, &ep, None, &catalog)
                .await
                .unwrap();
            assert_eq!(models.len(), 1);
        }
    }
}

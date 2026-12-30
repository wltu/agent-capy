#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "capy-infer")]
pub mod capy_infer;
pub mod discovery;
#[cfg(feature = "gemini")]
pub mod gemini;
pub mod ollama;
#[cfg(feature = "openai")]
pub mod openai;
mod openai_compat;
pub mod sse;

#[cfg(test)]
pub(crate) mod testutil;

const SNIPPET_LIMIT: usize = 200;
const ERROR_BODY_READ_LIMIT: usize = 4_096;
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(300);

/// Builds a `reqwest::Client` with bounded timeouts, redirects disabled, and a
/// bundled WebPKI root CA fallback for minimal containers lacking `/etc/ssl/certs`.
pub(crate) fn build_http_client(
    connect_timeout: std::time::Duration,
    read_timeout: std::time::Duration,
) -> reqwest::Client {
    let base = || {
        reqwest::Client::builder()
            .connect_timeout(connect_timeout)
            .read_timeout(read_timeout)
            .redirect(reqwest::redirect::Policy::none())
    };
    base()
        .build()
        .or_else(|_| {
            let certs = webpki_root_certs::TLS_SERVER_ROOT_CERTS
                .iter()
                .filter_map(|der| reqwest::Certificate::from_der(der.as_ref()).ok());
            base().tls_certs_only(certs).build()
        })
        .expect("default reqwest client configuration is valid")
}

/// Returns a process-shared `reqwest::Client` with bounded connect and per-chunk read timeouts
/// and redirects disabled so custom API key headers (`x-api-key`, `x-goog-api-key`)
/// can never be forwarded to another host or downgraded to HTTP.
pub(crate) fn http_client() -> reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT
        .get_or_init(|| build_http_client(CONNECT_TIMEOUT, READ_TIMEOUT))
        .clone()
}

/// Returns true iff `url`'s authority host (ignoring `userinfo@`, `:port`, path, and query)
/// is `api.openai.com`.
pub(crate) fn is_official_openai_host(url: &str) -> bool {
    let trimmed = url.trim();
    let authority = trimmed
        .split_once("://")
        .map(|(_, rest)| rest)
        .unwrap_or(trimmed)
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("");
    let host_port = authority
        .rsplit_once('@')
        .map(|(_, hp)| hp)
        .unwrap_or(authority);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("api.openai.com")
}

/// Parses a JSON tool-arguments string into a JSON object, falling back to `{}` on invalid
/// or non-object payloads.
#[cfg(any(feature = "anthropic", feature = "gemini"))]
pub(crate) fn parse_json_object_or_empty(raw: &str) -> serde_json::Value {
    match serde_json::from_str::<serde_json::Value>(raw) {
        Ok(serde_json::Value::Object(map)) => serde_json::Value::Object(map),
        _ => serde_json::json!({}),
    }
}

/// Reads at most `ERROR_BODY_READ_LIMIT` bytes from an error response so huge
/// proxy/server error pages cannot OOM the client before truncation.
pub(crate) async fn read_error_snippet(mut response: reqwest::Response) -> String {
    let mut buf = Vec::new();
    while buf.len() < ERROR_BODY_READ_LIMIT {
        match response.chunk().await {
            Ok(Some(chunk)) => {
                let remaining = ERROR_BODY_READ_LIMIT - buf.len();
                let take = chunk.len().min(remaining);
                buf.extend_from_slice(&chunk[..take]);
                if chunk.len() > remaining {
                    break;
                }
            }
            Ok(None) | Err(_) => break,
        }
    }
    snippet(&String::from_utf8_lossy(&buf))
}

#[cfg(any(
    feature = "anthropic",
    feature = "gemini",
    all(feature = "capy-infer", unix)
))]
pub(crate) async fn emit_sink(
    sink: &Option<tokio::sync::mpsc::Sender<capy_core::provider::StreamEvent>>,
    event: capy_core::provider::StreamEvent,
) -> bool {
    match sink {
        Some(tx) => tx.send(event).await.is_ok(),
        None => true,
    }
}

/// Truncates HTTP/SSE error bodies to a safe UTF-8 prefix for diagnostics.
pub(crate) fn snippet(body: &str) -> String {
    let body = body.trim();
    if body.len() <= SNIPPET_LIMIT {
        return body.to_string();
    }
    let cut = body.floor_char_boundary(SNIPPET_LIMIT);
    format!("{}… [first {cut} of {} bytes]", &body[..cut], body.len())
}

#[cfg(any(feature = "openai", feature = "anthropic", feature = "gemini"))]
pub(crate) fn api_key_from_value(
    env_var: &'static str,
    val: Option<String>,
) -> Result<String, capy_core::provider::ProviderError> {
    match val {
        Some(key) if !key.trim().is_empty() => Ok(key.trim().to_string()),
        _ => Err(capy_core::provider::ProviderError::MissingApiKey { env_var }),
    }
}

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

pub(crate) const MAX_TRANSIENT_RETRIES: u32 = 4;
pub(crate) const DEFAULT_RETRY_BASE_DELAY: std::time::Duration = std::time::Duration::from_secs(1);
pub(crate) const MAX_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(30);

pub(crate) fn parse_retry_after(
    headers: &reqwest::header::HeaderMap,
) -> Option<std::time::Duration> {
    let raw = headers
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim();
    let secs: u64 = raw.parse().ok()?;
    Some(std::time::Duration::from_secs(secs).min(MAX_RETRY_DELAY))
}

fn has_no_committed_output(progress: capy_core::provider::StreamProgress) -> bool {
    progress.text_bytes == 0 && progress.tool_calls == 0
}

fn is_loopback_endpoint(url: &str) -> bool {
    let Some(rest) = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
    else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = authority.rsplit('@').next().unwrap_or(authority);
    let host = if let Some(bracketed) = host_port.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    host.eq_ignore_ascii_case("localhost") || host == "127.0.0.1" || host == "::1"
}

fn has_connection_refused(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut cur: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(e) = cur {
        if let Some(io_err) = e.downcast_ref::<std::io::Error>()
            && io_err.kind() == std::io::ErrorKind::ConnectionRefused
        {
            return true;
        }
        cur = e.source();
    }
    false
}

pub(crate) fn is_transient_error(err: &capy_core::provider::ProviderError, url: &str) -> bool {
    use capy_core::provider::ProviderError;
    match err {
        ProviderError::Unreachable { source, .. } => {
            if let Some(req_err) = source.downcast_ref::<reqwest::Error>() {
                if req_err.is_builder() {
                    return false;
                }
                if is_loopback_endpoint(url) && has_connection_refused(req_err) {
                    return false;
                }
            }
            true
        }
        ProviderError::StreamRead { progress, .. } | ProviderError::StreamDropped { progress } => {
            has_no_committed_output(*progress)
        }
        ProviderError::HttpStatus { status, .. } => {
            *status == 408 || *status == 429 || (500..=599).contains(status)
        }
        ProviderError::StreamApiError { kind, progress, .. } => {
            if !has_no_committed_output(*progress) {
                return false;
            }
            let low = kind.to_ascii_lowercase();
            matches!(
                low.as_str(),
                "408"
                    | "429"
                    | "500"
                    | "502"
                    | "503"
                    | "504"
                    | "529"
                    | "rate_limit"
                    | "rate_limit_exceeded"
                    | "resource_exhausted"
                    | "server_error"
                    | "unavailable"
                    | "overloaded"
                    | "overloaded_error"
                    | "timeout"
            )
        }
        _ => false,
    }
}

pub(crate) fn backoff_delay(
    base: std::time::Duration,
    attempt: u32,
    retry_after: Option<std::time::Duration>,
) -> std::time::Duration {
    let exp = base.saturating_mul(1u32.checked_shl(attempt).unwrap_or(u32::MAX));
    let capped = exp.min(MAX_RETRY_DELAY);
    let jitter_max_ms = (capped.as_millis() / 4) as u64;
    let jitter_ms = if jitter_max_ms > 0 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.subsec_nanos() as u64);
        nanos % (jitter_max_ms + 1)
    } else {
        0
    };
    let with_jitter = (capped + std::time::Duration::from_millis(jitter_ms)).min(MAX_RETRY_DELAY);
    retry_after.map_or(with_jitter, |ra| ra.max(with_jitter).min(MAX_RETRY_DELAY))
}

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

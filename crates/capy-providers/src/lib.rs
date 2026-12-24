#[cfg(feature = "anthropic")]
pub mod anthropic;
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
const CONNECT_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);
const READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// Builds a shared `reqwest::Client` with bounded connect and per-chunk read timeouts
/// so stalled sockets fail instead of hanging headless runs indefinitely.
pub(crate) fn http_client() -> reqwest::Client {
    reqwest::Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .read_timeout(READ_TIMEOUT)
        .build()
        .expect("default reqwest client configuration is valid")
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

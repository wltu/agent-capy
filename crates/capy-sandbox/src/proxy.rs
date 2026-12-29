//! SSRF-safe HTTP `CONNECT` and plain-HTTP egress allowlist proxy.
//!
//! Enforces:
//! - Strict host allowlist matching (exact hostname or `*.domain.tld`) loaded solely
//!   from user `[sandbox].allowed_hosts`.
//! - Strict port allowlist (`[443, 80]` by default).
//! - Rejection of raw IP literals and `localhost` / `*.localhost`.
//! - Single DNS resolution inside the proxy, rejecting the request if **any** resolved
//!   IPv4/IPv6 address (including IPv4-mapped IPv6 `::ffff:...`) is non-globally-routable
//!   (loopback, RFC1918, cloud metadata `169.254.0.0/16`, CGNAT, ULA, link-local, etc.),
//!   and connecting directly to the validated `SocketAddr` to eliminate DNS rebinding.
//! - Tamper-resistant append-only JSONL audit logging of every allowed and denied host.
//! - Both localhost TCP (`127.0.0.1:<port>`, used by macOS Seatbelt) and Unix domain socket
//!   (used by Linux network namespaces and MicroVM `vsock` bridges).

use bytes::Bytes;
use capy_core::config::user_data_dir;
use capy_core::sandbox::SandboxError;
use http::{Method, Request, Response, StatusCode, Uri};
use http_body_util::{BodyExt, Empty, Full, combinators::BoxBody};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, watch};

type ProxyBody = BoxBody<Bytes, hyper::Error>;

const MAX_CONCURRENT_PROXY_CONNS: usize = 64;
const MAX_IN_MEMORY_AUDIT_ENTRIES: usize = 2_048;
const MAX_AUDIT_HOST_BYTES: usize = 255;
const UPSTREAM_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const HEADER_READ_TIMEOUT: Duration = Duration::from_secs(15);
const TUNNEL_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const ACCEPT_ERR_BACKOFF: Duration = Duration::from_millis(50);

#[derive(Debug, Clone)]
struct TestHostOverride {
    addrs: Vec<SocketAddr>,
    allow_loopback: bool,
}

/// Single audit record written for every proxy decision.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyAuditEntry {
    pub timestamp: String,
    pub method: String,
    pub host: String,
    pub port: u16,
    pub resolved_ips: Vec<String>,
    pub decision: String,
    pub reason: String,
}

/// Configuration for `EgressProxy`.
#[derive(Debug, Clone)]
pub struct EgressProxyConfig {
    pub allowed_hosts: Vec<String>,
    pub allowed_ports: Vec<u16>,
    /// Optional path to an append-only JSONL audit log file outside the workspace.
    pub audit_log_path: Option<PathBuf>,
    /// Programmatic-only host->SocketAddr overrides for local hermetic tests.
    /// Never populated from user or project config.
    test_host_overrides: HashMap<String, TestHostOverride>,
}

impl EgressProxyConfig {
    pub fn new(allowed_hosts: Vec<String>, allowed_ports: Vec<u16>) -> Self {
        let audit_log_path = default_audit_log_path();
        Self {
            allowed_hosts,
            allowed_ports,
            audit_log_path,
            test_host_overrides: HashMap::new(),
        }
    }

    pub fn with_audit_log_path(mut self, path: Option<PathBuf>) -> Self {
        self.audit_log_path = path;
        self
    }

    /// Registers a deterministic test DNS override for `host` (allowing loopback only for
    /// that explicitly mapped mock upstream so hermetic tests can verify `CONNECT` without
    /// touching the public internet).
    pub fn with_test_upstream(mut self, host: impl Into<String>, addr: SocketAddr) -> Self {
        let normalized = normalize_host(&host.into()).unwrap_or_default();
        self.test_host_overrides.insert(
            normalized,
            TestHostOverride {
                addrs: vec![addr],
                allow_loopback: true,
            },
        );
        self
    }

    /// Registers a deterministic test DNS response (subject to full SSRF checks, useful for
    /// testing DNS-rebinding and private/metadata IP rejection without real DNS).
    pub fn with_test_dns_records(mut self, host: impl Into<String>, ips: Vec<IpAddr>) -> Self {
        let normalized = normalize_host(&host.into()).unwrap_or_default();
        let addrs = ips.into_iter().map(|ip| SocketAddr::new(ip, 0)).collect();
        self.test_host_overrides.insert(
            normalized,
            TestHostOverride {
                addrs,
                allow_loopback: false,
            },
        );
        self
    }
}

/// Returns the default user-scoped audit log path (`~/.local/share/capy/audit/egress.jsonl`),
/// kept strictly outside the sandboxed workspace.
pub fn default_audit_log_path() -> Option<PathBuf> {
    user_data_dir().map(|d| d.join("audit").join("egress.jsonl"))
}

/// Standard proxy environment variables injected into sandboxed child processes.
pub fn proxy_env_vars(proxy_url: &str) -> Vec<(String, String)> {
    capy_core::sandbox::proxy_env_vars(proxy_url)
}

/// Normalized host allowlist matcher supporting exact domains and `*.domain.tld` suffixes.
#[derive(Debug, Clone)]
pub struct HostAllowlist {
    exact: Vec<String>,
    wildcard_suffixes: Vec<String>,
}

impl HostAllowlist {
    pub fn new(patterns: &[String]) -> Self {
        let mut exact = Vec::new();
        let mut wildcard_suffixes = Vec::new();
        for raw in patterns {
            let trimmed = raw.trim();
            if let Some(rest) = trimmed.strip_prefix("*.") {
                if let Some(norm) = normalize_host(rest)
                    && norm.contains('.')
                {
                    wildcard_suffixes.push(norm);
                }
            } else if let Some(norm) = normalize_host(trimmed) {
                exact.push(norm);
            }
        }
        Self {
            exact,
            wildcard_suffixes,
        }
    }

    /// Returns true if normalized `host` matches an exact entry or `*.suffix`.
    /// Note: `*.crates.io` matches `static.crates.io` and `a.b.crates.io`, NOT `crates.io`
    /// itself and NEVER `evil-crates.io`.
    pub fn matches(&self, normalized_host: &str) -> bool {
        if self.exact.iter().any(|h| h == normalized_host) {
            return true;
        }
        for suffix in &self.wildcard_suffixes {
            if normalized_host.len() > suffix.len()
                && normalized_host.ends_with(suffix.as_str())
                && normalized_host.as_bytes()[normalized_host.len() - suffix.len() - 1] == b'.'
            {
                return true;
            }
        }
        false
    }
}

/// Normalizes a hostname (lowercase, trim trailing `.`, accept only valid DNS host
/// characters or IP literals so `@`, `?`, `#`, or whitespace cannot sneak past matching).
pub fn normalize_host(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
    let stripped = trimmed.trim_end_matches('.');
    if stripped.is_empty() || stripped.len() > 253 {
        return None;
    }
    if stripped.parse::<IpAddr>().is_ok() {
        return Some(stripped.to_ascii_lowercase());
    }
    if stripped.contains('@')
        || stripped.contains('?')
        || stripped.contains('#')
        || stripped.contains(':')
        || stripped.contains('/')
    {
        return None;
    }
    for label in stripped.split('.') {
        if label.is_empty()
            || label.len() > 63
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            return None;
        }
    }
    Some(stripped.to_ascii_lowercase())
}

/// Returns true iff `ip` is a public, globally routable unicast address.
///
/// Rejects loopback, RFC1918, link-local / cloud metadata (`169.254.0.0/16`), CGNAT
/// (`100.64.0.0/10`), unspecified (`0.0.0.0/8`, `::`), broadcast, multicast, reserved /
/// documentation / benchmarking ranges, IPv6 ULA (`fc00::/7`), IPv6 link-local (`fe80::/10`),
/// and IPv4-mapped IPv6 (`::ffff:x.y.z.w`) pointing to any blocked IPv4 range.
pub fn is_globally_routable_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_globally_routable_v4(v4),
        IpAddr::V6(v6) => is_globally_routable_v6(v6),
    }
}

fn is_globally_routable_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _d] = ip.octets();
    // 0.0.0.0/8 ("this network" / unspecified)
    if a == 0 {
        return false;
    }
    // 10.0.0.0/8 (RFC1918)
    if a == 10 {
        return false;
    }
    // 100.64.0.0/10 (RFC6598 CGNAT / shared address space)
    if a == 100 && (64..=127).contains(&b) {
        return false;
    }
    // 127.0.0.0/8 (loopback)
    if a == 127 {
        return false;
    }
    // 169.254.0.0/16 (link-local & cloud metadata 169.254.169.254)
    if a == 169 && b == 254 {
        return false;
    }
    // 172.16.0.0/12 (RFC1918)
    if a == 172 && (16..=31).contains(&b) {
        return false;
    }
    // 192.0.0.0/24 (IETF protocol assignments)
    if a == 192 && b == 0 && c == 0 {
        return false;
    }
    // 192.0.2.0/24 (TEST-NET-1)
    if a == 192 && b == 0 && c == 2 {
        return false;
    }
    // 192.168.0.0/16 (RFC1918)
    if a == 192 && b == 168 {
        return false;
    }
    // 198.18.0.0/15 (benchmarking)
    if a == 198 && (b == 18 || b == 19) {
        return false;
    }
    // 198.51.100.0/24 (TEST-NET-2)
    if a == 198 && b == 51 && c == 100 {
        return false;
    }
    // 203.0.113.0/24 (TEST-NET-3)
    if a == 203 && b == 0 && c == 113 {
        return false;
    }
    // 224.0.0.0/4 (multicast) and 240.0.0.0/4 (reserved + 255.255.255.255 broadcast)
    if a >= 224 {
        return false;
    }
    true
}

fn is_globally_routable_v6(ip: Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_globally_routable_v4(mapped);
    }
    let segs = ip.segments();
    // Only permit native IPv6 inside IANA global unicast `2000::/3`.
    // This rejects unspecified `::`, loopback `::1`, NAT64 `64:ff9b::/96` & `64:ff9b:1::/48`,
    // SIIT `::ffff:0:0/96`, discard `100::/64`, ULA `fc00::/7`, link-local `fe80::/10`,
    // site-local `fec0::/10`, and multicast `ff00::/8`.
    if (segs[0] & 0xe000) != 0x2000 {
        return false;
    }
    // Reject IETF protocol assignments `2001::/23` (covers Teredo `2001::/32`,
    // benchmarking `2001:2::/48`, ORCHID, etc.).
    if segs[0] == 0x2001 && (segs[1] & 0xfe00) == 0x0000 {
        return false;
    }
    // Documentation `2001:db8::/32`
    if segs[0] == 0x2001 && segs[1] == 0x0db8 {
        return false;
    }
    // 6to4 `2002::/16` (embeds arbitrary IPv4 addresses)
    if segs[0] == 0x2002 {
        return false;
    }
    // Documentation `3fff::/20` (RFC 9637)
    if segs[0] == 0x3fff && (segs[1] & 0xf000) == 0x0000 {
        return false;
    }
    true
}

struct ProxyState {
    allowlist: HostAllowlist,
    allowed_ports: Vec<u16>,
    audit_log_path: Option<PathBuf>,
    audit_entries: Mutex<VecDeque<ProxyAuditEntry>>,
    test_host_overrides: HashMap<String, TestHostOverride>,
    conn_limit: Arc<Semaphore>,
}

fn truncate_audit_field(raw: &str) -> String {
    if raw.len() <= MAX_AUDIT_HOST_BYTES {
        return raw.to_string();
    }
    let end = raw.floor_char_boundary(MAX_AUDIT_HOST_BYTES);
    format!("{}...", &raw[..end])
}

impl ProxyState {
    fn from_config(cfg: EgressProxyConfig) -> Self {
        Self {
            allowlist: HostAllowlist::new(&cfg.allowed_hosts),
            allowed_ports: cfg.allowed_ports,
            audit_log_path: cfg.audit_log_path,
            audit_entries: Mutex::new(VecDeque::new()),
            test_host_overrides: cfg.test_host_overrides,
            conn_limit: Arc::new(Semaphore::new(MAX_CONCURRENT_PROXY_CONNS)),
        }
    }

    async fn record_audit(
        &self,
        method: &str,
        host: &str,
        port: u16,
        resolved_ips: Vec<String>,
        decision: &str,
        reason: impl Into<String>,
    ) {
        let timestamp = OffsetDateTime::now_utc()
            .format(&Rfc3339)
            .unwrap_or_else(|_| "1970-01-01T00:00:00Z".into());
        let entry = ProxyAuditEntry {
            timestamp,
            method: truncate_audit_field(method),
            host: truncate_audit_field(host),
            port,
            resolved_ips,
            decision: decision.to_string(),
            reason: truncate_audit_field(&reason.into()),
        };

        if let Some(path) = self.audit_log_path.clone()
            && let Ok(line) = serde_json::to_string(&entry)
        {
            let _ = tokio::task::spawn_blocking(move || {
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let mut opts = OpenOptions::new();
                opts.create(true).append(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    opts.mode(0o600);
                }
                if let Ok(mut file) = opts.open(&path) {
                    let _ = writeln!(file, "{line}");
                }
            })
            .await;
        }

        if let Ok(mut entries) = self.audit_entries.lock() {
            if entries.len() >= MAX_IN_MEMORY_AUDIT_ENTRIES {
                entries.pop_front();
            }
            entries.push_back(entry);
        }
    }

    /// Validates host, port, and single-shot DNS resolution against the allowlist and SSRF
    /// blocklist, returning verified upstream `SocketAddr`s to connect to directly.
    async fn resolve_and_validate(
        &self,
        method: &str,
        raw_host: &str,
        port: u16,
    ) -> Result<(String, Vec<SocketAddr>), String> {
        let Some(host) = normalize_host(raw_host) else {
            let reason = "invalid hostname".to_string();
            self.record_audit(method, raw_host, port, vec![], "deny", &reason)
                .await;
            return Err(reason);
        };

        if host.parse::<IpAddr>().is_ok() {
            let reason = "raw IP literals are denied".to_string();
            self.record_audit(method, &host, port, vec![host.clone()], "deny", &reason)
                .await;
            return Err(reason);
        }

        if host == "localhost" || host.ends_with(".localhost") {
            let reason = "localhost is denied".to_string();
            self.record_audit(method, &host, port, vec![], "deny", &reason)
                .await;
            return Err(reason);
        }

        if !self.allowed_ports.contains(&port) {
            let reason = format!("port {port} is not allowlisted");
            self.record_audit(method, &host, port, vec![], "deny", &reason)
                .await;
            return Err(reason);
        }

        if !self.allowlist.matches(&host) {
            let reason = "host is not in [sandbox].allowed_hosts".to_string();
            self.record_audit(method, &host, port, vec![], "deny", &reason)
                .await;
            return Err(reason);
        }

        // Resolve once (or use explicit per-host test override).
        let (addrs, is_test_mock_upstream) =
            if let Some(overridden) = self.test_host_overrides.get(&host) {
                let mapped: Vec<SocketAddr> = overridden
                    .addrs
                    .iter()
                    .map(|sa| {
                        let p = if sa.port() == 0 { port } else { sa.port() };
                        SocketAddr::new(sa.ip(), p)
                    })
                    .collect();
                (mapped, overridden.allow_loopback)
            } else {
                match tokio::net::lookup_host((host.as_str(), port)).await {
                    Ok(iter) => (iter.collect::<Vec<_>>(), false),
                    Err(e) => {
                        let reason = format!("DNS resolution failed: {e}");
                        self.record_audit(method, &host, port, vec![], "deny", &reason)
                            .await;
                        return Err(reason);
                    }
                }
            };

        if addrs.is_empty() {
            let reason = "DNS resolution returned no addresses".to_string();
            self.record_audit(method, &host, port, vec![], "deny", &reason)
                .await;
            return Err(reason);
        }

        let ip_strings: Vec<String> = addrs.iter().map(|sa| sa.ip().to_string()).collect();

        // Check EVERY resolved IP (prevents DNS rebinding / mixed public+private A records).
        for sa in &addrs {
            let ip = sa.ip();
            if is_test_mock_upstream && ip.is_loopback() && sa.port() != 0 {
                continue;
            }
            if !is_globally_routable_ip(ip) {
                let reason = format!("SSRF blocked non-public resolved IP {ip}");
                self.record_audit(method, &host, port, ip_strings, "deny", &reason)
                    .await;
                return Err(reason);
            }
        }

        self.record_audit(method, &host, port, ip_strings, "allow", "allowlisted")
            .await;
        Ok((host, addrs))
    }
}

/// Running egress proxy server handle. Gracefully stops accepting connections when dropped.
pub struct EgressProxy {
    local_tcp_addr: Option<SocketAddr>,
    #[cfg(unix)]
    uds_path: Option<PathBuf>,
    #[cfg(unix)]
    _uds_dir: Option<tempfile::TempDir>,
    state: Arc<ProxyState>,
    shutdown_tx: watch::Sender<bool>,
    _bg_thread: Option<std::thread::JoinHandle<()>>,
}

impl std::fmt::Debug for EgressProxy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EgressProxy")
            .field("local_tcp_addr", &self.local_tcp_addr)
            .finish()
    }
}

async fn run_tcp_accept_loop(
    listener: TcpListener,
    state: Arc<ProxyState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                let (stream, _peer) = match accepted {
                    Ok(pair) => pair,
                    Err(_) => {
                        tokio::time::sleep(ACCEPT_ERR_BACKOFF).await;
                        continue;
                    }
                };
                let Ok(permit) = Arc::clone(&state.conn_limit).try_acquire_owned() else {
                    drop(stream);
                    continue;
                };
                let state_conn = Arc::clone(&state);
                let permit = Arc::new(permit);
                tokio::spawn(async move {
                    serve_connection(stream, state_conn, permit).await;
                });
            }
        }
    }
}

#[cfg(unix)]
async fn run_uds_accept_loop(
    listener: tokio::net::UnixListener,
    state: Arc<ProxyState>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                let (stream, _addr) = match accepted {
                    Ok(pair) => pair,
                    Err(_) => {
                        tokio::time::sleep(ACCEPT_ERR_BACKOFF).await;
                        continue;
                    }
                };
                let Ok(permit) = Arc::clone(&state.conn_limit).try_acquire_owned() else {
                    drop(stream);
                    continue;
                };
                let state_conn = Arc::clone(&state);
                let permit = Arc::new(permit);
                tokio::spawn(async move {
                    serve_connection(stream, state_conn, permit).await;
                });
            }
        }
    }
}

impl EgressProxy {
    /// Starts the proxy synchronously on `127.0.0.1:0`, attaching to the active Tokio runtime
    /// when present or spawning a lightweight single-threaded Tokio runtime otherwise.
    pub fn start_tcp_sync(config: EgressProxyConfig) -> Result<Self, SandboxError> {
        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| {
            SandboxError::Unavailable(format!("failed to bind egress proxy on loopback: {e}"))
        })?;
        std_listener.set_nonblocking(true).map_err(|e| {
            SandboxError::Unavailable(format!("failed to set egress proxy nonblocking: {e}"))
        })?;
        let local_addr = std_listener.local_addr().map_err(|e| {
            SandboxError::Unavailable(format!("failed to read egress proxy addr: {e}"))
        })?;

        let state = Arc::new(ProxyState::from_config(config));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let state_bg = Arc::clone(&state);

        let bg_thread = if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let _guard = handle.enter();
            let listener = TcpListener::from_std(std_listener).map_err(|e| {
                SandboxError::Unavailable(format!("failed to adopt egress proxy listener: {e}"))
            })?;
            handle.spawn(run_tcp_accept_loop(listener, state_bg, shutdown_rx));
            None
        } else {
            let handle = std::thread::Builder::new()
                .name("capy-egress-proxy".into())
                .spawn(move || {
                    if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                    {
                        rt.block_on(async move {
                            if let Ok(listener) = TcpListener::from_std(std_listener) {
                                run_tcp_accept_loop(listener, state_bg, shutdown_rx).await;
                            }
                        });
                    }
                })
                .map_err(|e| {
                    SandboxError::Unavailable(format!("failed to spawn egress proxy thread: {e}"))
                })?;
            Some(handle)
        };

        Ok(Self {
            local_tcp_addr: Some(local_addr),
            #[cfg(unix)]
            uds_path: None,
            #[cfg(unix)]
            _uds_dir: None,
            state,
            shutdown_tx,
            _bg_thread: bg_thread,
        })
    }

    /// Starts the proxy bound to `127.0.0.1:0` (ephemeral loopback port).
    pub async fn start_tcp(config: EgressProxyConfig) -> Result<Self, SandboxError> {
        Self::start_tcp_sync(config)
    }

    /// Starts the proxy synchronously on a Unix domain socket (`0o600`), attaching to the
    /// active Tokio runtime when present or a lightweight background runtime otherwise.
    #[cfg(unix)]
    pub fn start_uds_sync(
        socket_path: PathBuf,
        config: EgressProxyConfig,
    ) -> Result<Self, SandboxError> {
        Self::start_uds_in_dir_sync(socket_path, None, config)
    }

    /// Starts the proxy synchronously inside an atomic private (`0o700`) temporary directory
    /// under `/tmp` (keeping the socket path short for macOS/Linux `sun_path` limits while
    /// preventing multi-user `/tmp` squatting or bind-to-chmod races).
    #[cfg(unix)]
    pub fn start_uds_ephemeral_sync(config: EgressProxyConfig) -> Result<Self, SandboxError> {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::Builder::new()
            .prefix("capy-p-")
            .permissions(std::fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")
            .map_err(|e| {
                SandboxError::Unavailable(format!("failed to create private proxy socket dir: {e}"))
            })?;
        let socket_path = dir.path().join("p.sock");
        Self::start_uds_in_dir_sync(socket_path, Some(dir), config)
    }

    /// Async wrapper around [`Self::start_uds_ephemeral_sync`].
    #[cfg(unix)]
    pub async fn start_uds_ephemeral(config: EgressProxyConfig) -> Result<Self, SandboxError> {
        Self::start_uds_ephemeral_sync(config)
    }

    #[cfg(unix)]
    fn start_uds_in_dir_sync(
        socket_path: PathBuf,
        uds_dir: Option<tempfile::TempDir>,
        config: EgressProxyConfig,
    ) -> Result<Self, SandboxError> {
        use std::os::unix::fs::PermissionsExt;

        if socket_path.exists() {
            let _ = std::fs::remove_file(&socket_path);
        }
        if let Some(parent) = socket_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                SandboxError::Unavailable(format!(
                    "failed to create proxy socket dir `{}`: {e}",
                    parent.display()
                ))
            })?;
        }
        let std_listener = std::os::unix::net::UnixListener::bind(&socket_path).map_err(|e| {
            SandboxError::Unavailable(format!(
                "failed to bind egress proxy UDS `{}`: {e}",
                socket_path.display()
            ))
        })?;
        std_listener.set_nonblocking(true).map_err(|e| {
            SandboxError::Unavailable(format!("failed to set UDS proxy nonblocking: {e}"))
        })?;
        let _ = std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600));

        let state = Arc::new(ProxyState::from_config(config));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let state_bg = Arc::clone(&state);

        let bg_thread = if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let _guard = handle.enter();
            let listener = tokio::net::UnixListener::from_std(std_listener).map_err(|e| {
                SandboxError::Unavailable(format!("failed to adopt UDS proxy listener: {e}"))
            })?;
            handle.spawn(run_uds_accept_loop(listener, state_bg, shutdown_rx));
            None
        } else {
            let handle = std::thread::Builder::new()
                .name("capy-egress-proxy-uds".into())
                .spawn(move || {
                    if let Ok(rt) = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                    {
                        rt.block_on(async move {
                            if let Ok(listener) = tokio::net::UnixListener::from_std(std_listener) {
                                run_uds_accept_loop(listener, state_bg, shutdown_rx).await;
                            }
                        });
                    }
                })
                .map_err(|e| {
                    SandboxError::Unavailable(format!(
                        "failed to spawn UDS egress proxy thread: {e}"
                    ))
                })?;
            Some(handle)
        };

        Ok(Self {
            local_tcp_addr: None,
            uds_path: Some(socket_path),
            _uds_dir: uds_dir,
            state,
            shutdown_tx,
            _bg_thread: bg_thread,
        })
    }

    /// Starts the proxy bound to a Unix domain socket (`0o600`), used by Linux NetNS and
    /// MicroVM `vsock` proxy bridges.
    #[cfg(unix)]
    pub async fn start_uds(
        socket_path: PathBuf,
        config: EgressProxyConfig,
    ) -> Result<Self, SandboxError> {
        Self::start_uds_sync(socket_path, config)
    }

    /// Local TCP socket address if started with `start_tcp`.
    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.local_tcp_addr
    }

    /// Unix domain socket path if started with `start_uds`.
    #[cfg(unix)]
    pub fn uds_path(&self) -> Option<&Path> {
        self.uds_path.as_deref()
    }

    /// Snapshot of all audit decisions recorded by this proxy instance.
    pub fn audit_entries(&self) -> Vec<ProxyAuditEntry> {
        self.state
            .audit_entries
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }
}

impl Drop for EgressProxy {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        #[cfg(unix)]
        if let Some(path) = &self.uds_path {
            let _ = std::fs::remove_file(path);
        }
    }
}

async fn connect_first_validated(addrs: &[SocketAddr]) -> std::io::Result<TcpStream> {
    let mut last_err = None;
    for &addr in addrs {
        match tokio::time::timeout(UPSTREAM_CONNECT_TIMEOUT, TcpStream::connect(addr)).await {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(e)) => last_err = Some(e),
            Err(_) => {
                last_err = Some(std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    format!("upstream connect to {addr} timed out"),
                ));
            }
        }
    }
    Err(last_err
        .unwrap_or_else(|| std::io::Error::other("no validated upstream addresses to connect")))
}

async fn serve_connection<S>(
    stream: S,
    state: Arc<ProxyState>,
    permit: Arc<tokio::sync::OwnedSemaphorePermit>,
) where
    S: AsyncRead + AsyncWrite + Unpin + Send + 'static,
{
    let io = TokioIo::new(stream);
    let service = service_fn(move |req: Request<Incoming>| {
        let state = Arc::clone(&state);
        let permit = Arc::clone(&permit);
        async move { handle_proxy_request(req, state, permit).await }
    });
    let _ = http1::Builder::new()
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(HEADER_READ_TIMEOUT)
        .preserve_header_case(true)
        .title_case_headers(true)
        .serve_connection(io, service)
        .with_upgrades()
        .await;
}

async fn handle_proxy_request(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
    permit: Arc<tokio::sync::OwnedSemaphorePermit>,
) -> Result<Response<ProxyBody>, std::convert::Infallible> {
    if req.method() == Method::CONNECT {
        return Ok(handle_connect(req, state, permit).await);
    }
    Ok(handle_plain_http(req, state).await)
}

async fn handle_connect(
    req: Request<Incoming>,
    state: Arc<ProxyState>,
    permit: Arc<tokio::sync::OwnedSemaphorePermit>,
) -> Response<ProxyBody> {
    let authority = req
        .uri()
        .authority()
        .map(|a| a.as_str().to_string())
        .unwrap_or_else(|| req.uri().to_string());
    let Some((host, port)) = parse_host_port(&authority, 443) else {
        state
            .record_audit(
                "CONNECT",
                &authority,
                0,
                vec![],
                "deny",
                "invalid authority",
            )
            .await;
        return text_response(StatusCode::BAD_REQUEST, "invalid CONNECT authority");
    };

    let (_validated_host, target_addrs) =
        match state.resolve_and_validate("CONNECT", &host, port).await {
            Ok(res) => res,
            Err(reason) => {
                return text_response(StatusCode::FORBIDDEN, format!("egress denied: {reason}"));
            }
        };

    let upstream = match connect_first_validated(&target_addrs).await {
        Ok(s) => s,
        Err(e) => {
            return text_response(
                StatusCode::BAD_GATEWAY,
                format!("upstream connect failed: {e}"),
            );
        }
    };

    tokio::spawn(async move {
        let _tunnel_permit = permit;
        if let Ok(Ok(upgraded)) =
            tokio::time::timeout(HEADER_READ_TIMEOUT, hyper::upgrade::on(req)).await
        {
            let mut client_io = TokioIo::new(upgraded);
            let mut server_io = upstream;
            let _ = tokio::time::timeout(
                TUNNEL_IDLE_TIMEOUT,
                tokio::io::copy_bidirectional(&mut client_io, &mut server_io),
            )
            .await;
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .body(empty_body())
        .unwrap_or_else(|_| text_response(StatusCode::INTERNAL_SERVER_ERROR, "response error"))
}

async fn handle_plain_http(
    mut req: Request<Incoming>,
    state: Arc<ProxyState>,
) -> Response<ProxyBody> {
    let method_str = req.method().as_str().to_string();
    // Plain-HTTP forwarding only permits `http://` (or origin-form with `Host:`).
    if let Some(scheme) = req.uri().scheme_str()
        && !scheme.eq_ignore_ascii_case("http")
    {
        state
            .record_audit(
                &method_str,
                &req.uri().to_string(),
                0,
                vec![],
                "deny",
                format!("unsupported plain-HTTP scheme `{scheme}`"),
            )
            .await;
        return text_response(
            StatusCode::BAD_REQUEST,
            "plain-HTTP proxy only supports http:// URIs (use CONNECT for TLS)",
        );
    }

    let (host, port) = match extract_http_host_port(&req) {
        Some(hp) => hp,
        None => {
            state
                .record_audit(
                    &method_str,
                    &req.uri().to_string(),
                    0,
                    vec![],
                    "deny",
                    "missing host",
                )
                .await;
            return text_response(StatusCode::BAD_REQUEST, "missing target host");
        }
    };

    // Reject requests whose Host header disagrees with the URI authority (prevents CDN
    // virtual-host allowlist bypasses like `GET http://allowed.tld/ + Host: evil.tld`).
    if let Some(hdr_val) = req.headers().get(http::header::HOST) {
        let Ok(hdr_str) = hdr_val.to_str() else {
            return text_response(StatusCode::BAD_REQUEST, "invalid Host header");
        };
        let Some((hdr_host, hdr_port)) = parse_host_port(hdr_str, 80) else {
            return text_response(StatusCode::BAD_REQUEST, "invalid Host header");
        };
        let norm_uri = normalize_host(&host);
        let norm_hdr = normalize_host(&hdr_host);
        if norm_uri.is_none() || norm_uri != norm_hdr || hdr_port != port {
            state
                .record_audit(
                    &method_str,
                    &host,
                    port,
                    vec![],
                    "deny",
                    "Host header mismatch with URI authority",
                )
                .await;
            return text_response(
                StatusCode::BAD_REQUEST,
                "Host header does not match request URI authority",
            );
        }
    }

    let (validated_host, target_addrs) =
        match state.resolve_and_validate(&method_str, &host, port).await {
            Ok(res) => res,
            Err(reason) => {
                return text_response(StatusCode::FORBIDDEN, format!("egress denied: {reason}"));
            }
        };

    let upstream = match connect_first_validated(&target_addrs).await {
        Ok(s) => s,
        Err(e) => {
            return text_response(
                StatusCode::BAD_GATEWAY,
                format!("upstream connect failed: {e}"),
            );
        }
    };

    // Rewrite absolute-form URI (`http://host/path?q`) to origin-form (`/path?q`).
    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    if let Ok(origin_uri) = path_and_query.parse::<Uri>() {
        *req.uri_mut() = origin_uri;
    }
    for hop in [
        "proxy-connection",
        "proxy-authorization",
        "connection",
        "upgrade",
    ] {
        req.headers_mut().remove(hop);
    }
    let host_hdr = if port == 80 {
        validated_host
    } else {
        format!("{validated_host}:{port}")
    };
    if let Ok(val) = http::header::HeaderValue::from_str(&host_hdr) {
        req.headers_mut().insert(http::header::HOST, val);
    }

    let io = TokioIo::new(upstream);
    let (mut sender, conn) = match hyper::client::conn::http1::handshake(io).await {
        Ok(pair) => pair,
        Err(e) => {
            return text_response(
                StatusCode::BAD_GATEWAY,
                format!("upstream handshake failed: {e}"),
            );
        }
    };
    tokio::spawn(async move {
        let _ = conn.await;
    });

    match tokio::time::timeout(TUNNEL_IDLE_TIMEOUT, sender.send_request(req)).await {
        Ok(Ok(resp)) => resp.map(|b| b.boxed()),
        Ok(Err(e)) => text_response(
            StatusCode::BAD_GATEWAY,
            format!("upstream request failed: {e}"),
        ),
        Err(_) => text_response(StatusCode::GATEWAY_TIMEOUT, "upstream request timed out"),
    }
}

fn extract_http_host_port(req: &Request<Incoming>) -> Option<(String, u16)> {
    if let Some(host) = req.uri().host() {
        let port = req.uri().port_u16().unwrap_or(80);
        return Some((host.to_string(), port));
    }
    let host_hdr = req.headers().get(http::header::HOST)?.to_str().ok()?;
    parse_host_port(host_hdr, 80)
}

fn parse_host_port(authority: &str, default_port: u16) -> Option<(String, u16)> {
    let trimmed = authority.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Bracketed IPv6 literal (`[::1]:443` or `[::1]`)
    if let Some(rest) = trimmed.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        let after = &rest[end + 1..];
        let port = if let Some(p_str) = after.strip_prefix(':') {
            p_str.parse::<u16>().ok()?
        } else if after.is_empty() {
            default_port
        } else {
            return None;
        };
        return Some((host.to_string(), port));
    }
    if let Some((h, p_str)) = trimmed.rsplit_once(':') {
        // Bare IPv6 without brackets has multiple colons; reject as host without port splitting.
        if h.contains(':') {
            return Some((trimmed.to_string(), default_port));
        }
        let port = p_str.parse::<u16>().ok()?;
        if h.is_empty() {
            return None;
        }
        return Some((h.to_string(), port));
    }
    Some((trimmed.to_string(), default_port))
}

fn empty_body() -> ProxyBody {
    Empty::<Bytes>::new()
        .map_err(|never| match never {})
        .boxed()
}

fn text_response(status: StatusCode, msg: impl Into<String>) -> Response<ProxyBody> {
    let body = Full::new(Bytes::from(msg.into()))
        .map_err(|never| match never {})
        .boxed();
    Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, "text/plain; charset=utf-8")
        .body(body)
        .expect("static response builder")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn host_allowlist_matches_exact_and_subdomains_without_suffix_confusion() {
        let list = HostAllowlist::new(&["crates.io".into(), "*.pypi.org".into()]);
        assert!(list.matches("crates.io"));
        assert!(!list.matches("static.crates.io"));
        assert!(!list.matches("evilcrates.io"));

        assert!(list.matches("files.pypi.org"));
        assert!(list.matches("a.b.pypi.org"));
        assert!(!list.matches("pypi.org"));
        assert!(!list.matches("evilpypi.org"));
    }

    #[test]
    fn ssrf_ip_classifier_blocks_private_loopback_metadata_and_mapped_ipv6() {
        let blocked = [
            "0.0.0.0",
            "10.0.0.1",
            "100.64.0.1",
            "127.0.0.1",
            "127.255.255.254",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.254",
            "192.168.1.1",
            "224.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "ff02::1",
            "2001:db8::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.5",
            "64:ff9b::169.254.169.254",
            "64:ff9b:1::10.0.0.1",
            "::ffff:0:127.0.0.1",
            "2002:7f00:1::1",
            "2001:0::1",
            "2001:2::1",
            "3fff::1",
        ];
        for raw in blocked {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(!is_globally_routable_ip(ip), "{raw} must be blocked");
        }

        // Strict normalize_host rejects userinfo/query/fragment injection.
        assert!(normalize_host("evil.com@a.crates.io").is_none());
        assert!(normalize_host("crates.io?x=1").is_none());
        assert!(normalize_host("crates.io#frag").is_none());

        let public = [
            "1.1.1.1",
            "8.8.8.8",
            "93.184.216.34",
            "2606:4700:4700::1111",
            "::ffff:93.184.216.34",
        ];
        for raw in public {
            let ip: IpAddr = raw.parse().unwrap();
            assert!(is_globally_routable_ip(ip), "{raw} should be public");
        }
    }

    async fn send_raw_http(addr: SocketAddr, req_bytes: &[u8]) -> String {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(req_bytes).await.unwrap();
        let mut buf = vec![0u8; 4096];
        let n = s.read(&mut buf).await.unwrap();
        String::from_utf8_lossy(&buf[..n]).to_string()
    }

    #[tokio::test]
    async fn connect_allows_allowlisted_upstream_and_blocks_ssrf_raw_ip_and_unlisted() {
        // Start a tiny echo upstream server on loopback.
        let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut s, _)) = upstream.accept().await {
                let mut buf = [0u8; 64];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let _ = s.write_all(&buf[..n]).await;
            }
        });

        let tmp = tempfile::TempDir::new().unwrap();
        let audit_path = tmp.path().join("egress.jsonl");

        let cfg = EgressProxyConfig::new(
            vec![
                "crates.io".into(),
                "rebind.example".into(),
                "meta.example".into(),
            ],
            vec![443, 80],
        )
        .with_audit_log_path(Some(audit_path.clone()))
        .with_test_upstream("crates.io", upstream_addr)
        // Mixed public + cloud metadata IP simulates DNS rebinding attack.
        .with_test_dns_records(
            "rebind.example",
            vec![
                "93.184.216.34".parse().unwrap(),
                "169.254.169.254".parse().unwrap(),
            ],
        )
        .with_test_dns_records("meta.example", vec!["::ffff:127.0.0.1".parse().unwrap()]);

        let proxy = EgressProxy::start_tcp(cfg).await.unwrap();
        let proxy_addr = proxy.local_addr().unwrap();

        // 1. Allowlisted host succeeds through CONNECT tunnel and echoes bytes end-to-end.
        let mut stream = TcpStream::connect(proxy_addr).await.unwrap();
        stream
            .write_all(b"CONNECT crates.io:443 HTTP/1.1\r\nHost: crates.io:443\r\n\r\n")
            .await
            .unwrap();
        let mut header_buf = [0u8; 256];
        let n = stream.read(&mut header_buf).await.unwrap();
        let resp_head = String::from_utf8_lossy(&header_buf[..n]);
        assert!(resp_head.starts_with("HTTP/1.1 200"), "got: {resp_head}");
        stream.write_all(b"hello-through-tunnel").await.unwrap();
        let mut echo = [0u8; 64];
        let en = stream.read(&mut echo).await.unwrap();
        assert_eq!(&echo[..en], b"hello-through-tunnel");

        // 2. Unallowlisted host -> 403 Forbidden.
        let denied_host = send_raw_http(
            proxy_addr,
            b"CONNECT evil.example:443 HTTP/1.1\r\nHost: evil.example:443\r\n\r\n",
        )
        .await;
        assert!(denied_host.contains("403 Forbidden"), "{denied_host}");

        // 3. Raw IP literals (loopback & cloud metadata) -> 403 Forbidden.
        for ip_target in ["127.0.0.1:443", "169.254.169.254:80", "[::1]:443"] {
            let raw_req = format!("CONNECT {ip_target} HTTP/1.1\r\nHost: {ip_target}\r\n\r\n");
            let resp = send_raw_http(proxy_addr, raw_req.as_bytes()).await;
            assert!(
                resp.contains("403 Forbidden"),
                "expected 403 for {ip_target}, got: {resp}"
            );
        }

        // 4. Disallowed port on allowlisted host -> 403 Forbidden.
        let denied_port = send_raw_http(
            proxy_addr,
            b"CONNECT crates.io:22 HTTP/1.1\r\nHost: crates.io:22\r\n\r\n",
        )
        .await;
        assert!(denied_port.contains("403 Forbidden"), "{denied_port}");

        // 5. DNS rebinding (mixed public + 169.254.169.254) and ::ffff:127.0.0.1 -> 403 Forbidden.
        let rebind_resp = send_raw_http(
            proxy_addr,
            b"CONNECT rebind.example:443 HTTP/1.1\r\nHost: rebind.example:443\r\n\r\n",
        )
        .await;
        assert!(rebind_resp.contains("403 Forbidden"), "{rebind_resp}");
        assert!(rebind_resp.contains("SSRF"), "{rebind_resp}");

        let mapped_resp = send_raw_http(
            proxy_addr,
            b"CONNECT meta.example:443 HTTP/1.1\r\nHost: meta.example:443\r\n\r\n",
        )
        .await;
        assert!(mapped_resp.contains("403 Forbidden"), "{mapped_resp}");

        // 6. Audit log persisted every decision to disk as JSONL.
        let entries = proxy.audit_entries();
        assert_eq!(entries.len(), 8);
        assert_eq!(entries[0].decision, "allow");
        assert_eq!(entries[0].host, "crates.io");
        assert!(entries[1..].iter().all(|e| e.decision == "deny"));

        let disk_lines: Vec<String> = std::fs::read_to_string(&audit_path)
            .unwrap()
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(disk_lines.len(), 8);
    }

    #[tokio::test]
    async fn plain_http_get_forwards_allowlisted_host_and_rejects_unlisted() {
        // Minimal HTTP/1.1 mock upstream.
        let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut s, _)) = upstream.accept().await {
                let mut buf = [0u8; 1024];
                let _ = s.read(&mut buf).await;
                let resp = "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\npong";
                let _ = s.write_all(resp.as_bytes()).await;
            }
        });

        let cfg = EgressProxyConfig::new(vec!["pypi.org".into()], vec![80])
            .with_audit_log_path(None)
            .with_test_upstream("pypi.org", upstream_addr);
        let proxy = EgressProxy::start_tcp(cfg).await.unwrap();
        let proxy_addr = proxy.local_addr().unwrap();

        let ok = send_raw_http(
            proxy_addr,
            b"GET http://pypi.org/simple/ HTTP/1.1\r\nHost: pypi.org\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(ok.contains("200 OK"), "{ok}");
        assert!(ok.contains("pong"), "{ok}");

        let denied = send_raw_http(
            proxy_addr,
            b"GET http://169.254.169.254/latest/meta-data/ HTTP/1.1\r\nHost: 169.254.169.254\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(denied.contains("403 Forbidden"), "{denied}");

        // Host header mismatch (CDN virtual-host allowlist bypass) must return 400.
        let host_mismatch = send_raw_http(
            proxy_addr,
            b"GET http://pypi.org/simple/ HTTP/1.1\r\nHost: attacker.fastly.net\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(host_mismatch.contains("400 Bad Request"), "{host_mismatch}");

        // Non-http scheme in plain HTTP forwarding must return 400.
        let bad_scheme = send_raw_http(
            proxy_addr,
            b"GET https://pypi.org/simple/ HTTP/1.1\r\nHost: pypi.org\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(bad_scheme.contains("400 Bad Request"), "{bad_scheme}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn uds_proxy_enforces_allowlist_over_unix_socket() {
        let tmp = tempfile::TempDir::new().unwrap();
        let sock_path = tmp.path().join("egress.sock");
        let cfg =
            EgressProxyConfig::new(vec!["crates.io".into()], vec![443]).with_audit_log_path(None);
        let _proxy = EgressProxy::start_uds(sock_path.clone(), cfg)
            .await
            .unwrap();

        let mut stream = tokio::net::UnixStream::connect(&sock_path).await.unwrap();
        stream
            .write_all(b"CONNECT evil.example:443 HTTP/1.1\r\nHost: evil.example:443\r\n\r\n")
            .await
            .unwrap();
        let mut buf = [0u8; 512];
        let n = stream.read(&mut buf).await.unwrap();
        let resp = String::from_utf8_lossy(&buf[..n]);
        assert!(resp.contains("403 Forbidden"), "{resp}");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn uds_ephemeral_proxy_uses_private_dir_and_connect_holds_permit() {
        use std::os::unix::fs::PermissionsExt;

        // 1. Ephemeral UDS proxy creates a mode-0700 parent dir and mode-0600 socket, cleaned on drop.
        let cfg =
            EgressProxyConfig::new(vec!["crates.io".into()], vec![443]).with_audit_log_path(None);
        let proxy = EgressProxy::start_uds_ephemeral(cfg).await.unwrap();
        let sock = proxy.uds_path().unwrap().to_path_buf();
        let parent = sock.parent().unwrap().to_path_buf();
        assert_eq!(
            std::fs::metadata(&parent).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777,
            0o600
        );
        drop(proxy);
        assert!(
            !parent.exists(),
            "private UDS dir should be removed on drop"
        );

        // 2. Active CONNECT tunnel holds a concurrency permit until closed.
        let upstream = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream.local_addr().unwrap();
        let _upstream_task = tokio::spawn(async move {
            if let Ok((mut s, _)) = upstream.accept().await {
                let mut b = [0u8; 16];
                let _ = s.read(&mut b).await;
            }
        });

        let cfg = EgressProxyConfig::new(vec!["crates.io".into()], vec![443])
            .with_audit_log_path(None)
            .with_test_upstream("crates.io", upstream_addr);
        let proxy = EgressProxy::start_tcp(cfg).await.unwrap();
        let addr = proxy.local_addr().unwrap();
        assert_eq!(
            proxy.state.conn_limit.available_permits(),
            MAX_CONCURRENT_PROXY_CONNS
        );

        let mut client = TcpStream::connect(addr).await.unwrap();
        client
            .write_all(b"CONNECT crates.io:443 HTTP/1.1\r\nHost: crates.io:443\r\n\r\n")
            .await
            .unwrap();
        let mut resp = [0u8; 128];
        let n = client.read(&mut resp).await.unwrap();
        assert!(String::from_utf8_lossy(&resp[..n]).contains("200 OK"));

        // Even after HTTP upgrade completes, the permit must remain acquired while tunnel is open.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            proxy.state.conn_limit.available_permits(),
            MAX_CONCURRENT_PROXY_CONNS - 1
        );

        drop(client);
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while proxy.state.conn_limit.available_permits() != MAX_CONCURRENT_PROXY_CONNS {
            assert!(
                tokio::time::Instant::now() < deadline,
                "CONNECT permit leaked"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

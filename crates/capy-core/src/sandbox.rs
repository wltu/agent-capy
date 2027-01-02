use crate::config::{
    DEFAULT_SANDBOX_ALLOWED_PORTS, DEFAULT_SANDBOX_CPU_QUOTA_PCT, DEFAULT_SANDBOX_MAX_FILE_SIZE_MB,
    DEFAULT_SANDBOX_MAX_PIDS, DEFAULT_SANDBOX_MEMORY_MB, IsolationMode, SandboxConfig,
};
use crate::policy::match_argv_prefix;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;
use thiserror::Error;

/// Default subpaths inside `project_root` that sandboxed commands can read but never modify.
pub const DEFAULT_READ_ONLY_SUBPATHS: &[&str] = &[".git", ".capy"];

/// Sensitive home-directory paths denied for reads unless explicitly allowed via
/// `[sandbox].extra_readable_paths`.
pub const DEFAULT_DENIED_READ_HOME_SUBPATHS: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    ".cargo/credentials",
    ".cargo/credentials.toml",
    ".config/capy/credentials.toml",
];

#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("OS sandbox unavailable: {0}")]
    Unavailable(String),
    #[error("invalid sandbox policy: {0}")]
    InvalidPolicy(String),
}

/// Startup status of the OS sandbox layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxStatus {
    /// OS sandbox is active and enforcing restrictions.
    Active {
        backend: &'static str,
        detail: String,
        warnings: Vec<String>,
    },
    /// OS sandbox could not initialize; fell back to permission prompts only.
    Fallback { reason: String },
    /// Explicitly disabled by user config (`[sandbox] enabled = false`) or `--no-sandbox`.
    Disabled { reason: String },
}

impl SandboxStatus {
    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active { .. })
    }

    /// Dimmed startup info line (respects `-p` / quiet banners).
    pub fn startup_line(&self) -> Option<String> {
        match self {
            Self::Active {
                backend, detail, ..
            } => Some(format!("sandbox: {backend} ({detail})")),
            Self::Fallback { .. } | Self::Disabled { .. } => None,
        }
    }

    /// High-visibility stderr warnings that must never be silenced.
    pub fn warnings(&self) -> Vec<String> {
        match self {
            Self::Active { warnings, .. } => warnings.clone(),
            Self::Fallback { reason } => vec![format!(
                "OS sandbox unavailable ({reason}); falling back to permission prompts only"
            )],
            Self::Disabled { reason } => {
                vec![format!(
                    "OS sandbox disabled ({reason}); running commands without kernel isolation"
                )]
            }
        }
    }
}

/// Resource limits applied to sandboxed commands (`cgroups v2` on Linux, `rlimit` fallback).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceLimits {
    pub memory_mb: Option<u64>,
    pub max_pids: Option<u32>,
    pub cpu_quota_pct: Option<u32>,
    pub max_file_size_mb: Option<u64>,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            memory_mb: Some(DEFAULT_SANDBOX_MEMORY_MB),
            max_pids: Some(DEFAULT_SANDBOX_MAX_PIDS),
            cpu_quota_pct: Some(DEFAULT_SANDBOX_CPU_QUOTA_PCT),
            max_file_size_mb: Some(DEFAULT_SANDBOX_MAX_FILE_SIZE_MB),
        }
    }
}

/// Verified isolation capabilities active for the current runtime.
///
/// Used by `--yolo` to verify strong isolation without silent degradation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IsolationCapabilities {
    /// Kernel filesystem isolation is enforcing (Seatbelt, Landlock, or MicroVM).
    pub filesystem_sandbox: bool,
    /// Outbound network is kernel-enforced (offline, NetNS+Proxy, Seatbelt-proxy-only, or MicroVM).
    pub egress_enforced: bool,
    /// Commands operate on a throwaway CoW or MicroVM workspace leaving the real checkout untouched.
    pub cow_workspace: bool,
    /// Kernel-enforced memory/PID/CPU isolation is active (Linux cgroups v2 or MicroVM).
    pub resource_limits_enforced: bool,
    /// Hardware-virtualized microVM is active (Firecracker or Apple Virtualization.framework).
    pub microvm: bool,
}

impl IsolationCapabilities {
    /// Returns true if isolation meets the bar for unattended `capy run --yolo`.
    ///
    /// Requires either an active MicroVM or the full Linux stack (filesystem sandbox +
    /// kernel-enforced egress + throwaway CoW workspace + kernel resource limits).
    pub fn supports_yolo(&self) -> bool {
        self.microvm
            || (self.filesystem_sandbox
                && self.egress_enforced
                && self.cow_workspace
                && self.resource_limits_enforced)
    }

    /// Human-readable list of isolation layers missing for `--yolo`.
    pub fn missing_for_yolo(&self) -> Vec<&'static str> {
        if self.supports_yolo() {
            return Vec::new();
        }
        let mut missing = Vec::new();
        if !self.filesystem_sandbox {
            missing.push("kernel filesystem sandbox (Seatbelt/Landlock/MicroVM)");
        }
        if !self.egress_enforced {
            missing.push("kernel-enforced network/egress isolation");
        }
        if !self.cow_workspace {
            missing.push("throwaway CoW or MicroVM workspace");
        }
        if !self.resource_limits_enforced {
            missing.push("kernel resource limits (Linux cgroups v2 or MicroVM)");
        }
        missing
    }
}

/// Kernel isolation policy applied to a single sandboxed child process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// Canonicalized project root. Commands may write inside this tree except `read_only_subpaths`.
    pub project_root: PathBuf,
    /// User-configured additional writable directories outside `project_root`.
    pub writable_paths: Vec<PathBuf>,
    /// Trusted built-in language toolchain cache directories (e.g. `~/.cargo`, `~/.cache/go-build`).
    /// On Linux Landlock, missing cache directories may be created before opening a `PathFd` so
    /// compilers succeed on fresh machines without opening all of `$HOME` or `~/.cache`.
    pub trusted_cache_paths: Vec<PathBuf>,
    /// Canonicalized (or normalized) paths inside `project_root` kept read-only (`.git`, `.capy`).
    pub read_only_subpaths: Vec<PathBuf>,
    /// Sensitive paths explicitly denied for reading (macOS Seatbelt).
    pub denied_read_paths: Vec<PathBuf>,
    /// User-configured extra readable paths (also overrides overlapping `denied_read_paths`).
    pub extra_readable_paths: Vec<PathBuf>,
    /// Whether unrestricted outbound/inbound IP networking is allowed (`false` by default).
    pub allow_network: bool,
    /// Hostnames permitted via the egress allowlist proxy (exact or `*.domain.tld`).
    pub allowed_hosts: Vec<String>,
    /// TCP ports permitted by the egress allowlist proxy (defaults to `[443, 80]`).
    pub allowed_ports: Vec<u16>,
    /// Optional localhost proxy port (`127.0.0.1:<port>`) permitted when `allowed_hosts` is active.
    pub proxy_localhost_port: Option<u16>,
    /// Optional Unix domain socket path for host egress proxy (Linux NetNS).
    pub proxy_uds_path: Option<PathBuf>,
    /// Resource limits enforced on child processes.
    pub resource_limits: ResourceLimits,
    /// Requested isolation tier.
    pub isolation_mode: IsolationMode,
    /// Optional per-command private scratch directory exposed via `TMPDIR`.
    pub temp_dir: Option<PathBuf>,
}

impl SandboxPolicy {
    /// Constructs a baseline policy confined to `project_root` with `.git` and `.capy`
    /// read-only, sensitive home dirs read-denied, and network off.
    pub fn for_project(project_root: &Path) -> Result<Self, SandboxError> {
        let canonical_root = canonicalize_or_normalize(project_root).map_err(|e| {
            SandboxError::InvalidPolicy(format!(
                "failed to resolve project root `{}`: {e}",
                project_root.display()
            ))
        })?;
        if !canonical_root.is_dir() {
            return Err(SandboxError::InvalidPolicy(format!(
                "project root `{}` is not a directory",
                canonical_root.display()
            )));
        }

        let read_only_subpaths = DEFAULT_READ_ONLY_SUBPATHS
            .iter()
            .map(|rel| canonical_root.join(rel))
            .collect();

        let denied_read_paths = user_home_dir()
            .map(|home| default_denied_read_paths(&home))
            .unwrap_or_default();

        Ok(Self {
            project_root: canonical_root,
            writable_paths: Vec::new(),
            trusted_cache_paths: Vec::new(),
            read_only_subpaths,
            denied_read_paths,
            extra_readable_paths: Vec::new(),
            allow_network: false,
            allowed_hosts: Vec::new(),
            allowed_ports: DEFAULT_SANDBOX_ALLOWED_PORTS.to_vec(),
            proxy_localhost_port: None,
            proxy_uds_path: None,
            resource_limits: ResourceLimits::default(),
            isolation_mode: IsolationMode::Auto,
            temp_dir: None,
        })
    }

    /// Builds a policy from user `[sandbox]` config and an optional detected/configured language.
    pub fn from_config(
        project_root: &Path,
        config: &SandboxConfig,
        language: Option<&str>,
    ) -> Result<Self, SandboxError> {
        let mut policy = Self::for_project(project_root)?;
        policy.allow_network = config.network;
        policy.allowed_hosts = config.allowed_hosts.clone();
        policy.allowed_ports = config.allowed_ports.clone();
        policy.resource_limits = ResourceLimits {
            memory_mb: config.memory_mb,
            max_pids: config.max_pids,
            cpu_quota_pct: config.cpu_quota_pct,
            max_file_size_mb: config.max_file_size_mb,
        };
        policy.isolation_mode = config.isolation_mode;

        let home = user_home_dir();
        if let (Some(lang), Some(home_dir)) = (language, home.as_deref()) {
            for cache in trusted_language_caches(lang, home_dir) {
                push_unique_path(&mut policy.trusted_cache_paths, cache);
            }
        }

        for raw in &config.extra_writable_paths {
            let expanded = expand_user_path(raw, home.as_deref());
            push_unique_path(&mut policy.writable_paths, expanded);
        }

        for raw in &config.extra_readable_paths {
            let expanded = expand_user_path(raw, home.as_deref());
            push_unique_path(&mut policy.extra_readable_paths, expanded);
        }

        // If user explicitly granted read access to a sensitive dir itself (e.g. ~/.aws),
        // remove that exact entry from the default read-deny list. Do NOT match parent
        // prefixes (e.g. `~` must not silently disable ~/.ssh / ~/.aws / ~/.gnupg denies).
        // Narrow subpaths inside a denied dir (e.g. ~/.ssh/known_hosts) stay in
        // `extra_readable_paths` so backends re-allow only that subpath after denies.
        if !policy.extra_readable_paths.is_empty() {
            policy.denied_read_paths.retain(|denied| {
                !policy
                    .extra_readable_paths
                    .iter()
                    .any(|allowed| denied == allowed)
            });
        }

        Ok(policy)
    }

    pub fn with_allow_network(&self, allow_network: bool) -> Self {
        let mut cloned = self.clone();
        cloned.allow_network = allow_network;
        cloned
    }

    pub fn with_temp_dir(&self, temp_dir: PathBuf) -> Self {
        let mut cloned = self.clone();
        let resolved = canonicalize_or_normalize(&temp_dir).unwrap_or(temp_dir);
        cloned.temp_dir = Some(resolved);
        cloned
    }

    pub fn with_proxy_localhost_port(&self, port: Option<u16>) -> Self {
        let mut cloned = self.clone();
        cloned.proxy_localhost_port = port;
        cloned
    }

    pub fn with_proxy_uds_path(&self, path: Option<PathBuf>) -> Self {
        let mut cloned = self.clone();
        cloned.proxy_uds_path = path;
        cloned
    }

    /// Whether egress traffic should route through the allowlist proxy (rather than offline or unrestricted).
    pub fn uses_egress_proxy(&self) -> bool {
        !self.allow_network && !self.allowed_hosts.is_empty()
    }

    /// All writable paths outside `project_root`, including trusted caches and per-command `temp_dir`.
    pub fn effective_writable_paths(&self) -> Vec<PathBuf> {
        let mut paths = self.trusted_cache_paths.clone();
        for p in &self.writable_paths {
            push_unique_path(&mut paths, p.clone());
        }
        if let Some(tmp) = &self.temp_dir {
            push_unique_path(&mut paths, tmp.clone());
        }
        paths
    }
}

/// Structured request for backends that execute commands directly (e.g. MicroVMs over `vsock`).
#[derive(Debug, Clone)]
pub struct SandboxExecRequest {
    pub program: String,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    pub timeout: Duration,
    pub policy: SandboxPolicy,
    pub env_overrides: Vec<(String, String)>,
}

/// Raw execution result returned by direct-execution sandbox backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxExecOutput {
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: bool,
}

pub type SandboxExecFuture<'a> =
    Pin<Box<dyn Future<Output = Result<SandboxExecOutput, SandboxError>> + Send + 'a>>;

/// OS-level or hardware-virtualized process isolation backend.
pub trait Sandbox: Send + Sync {
    /// Human-readable backend identifier (e.g. `"macOS Seatbelt"`, `"Linux Landlock"`, `"Firecracker microVM"`).
    fn name(&self) -> &'static str;

    /// Whether this implementation enforces kernel/hypervisor restrictions (false for `PassThroughSandbox`).
    fn is_enforcing(&self) -> bool {
        true
    }

    /// Builds a `tokio::process::Command` that runs `program` with `args` inside `policy`.
    ///
    /// Returning a fresh `Command` accommodates both macOS (`/usr/bin/sandbox-exec ... -- program args`)
    /// and Linux (`Command::new(program).args(args)` + `pre_exec` Landlock restriction).
    fn wrap_command(
        &self,
        program: &str,
        args: &[String],
        policy: &SandboxPolicy,
    ) -> Result<tokio::process::Command, SandboxError>;

    /// Optional direct async execution path for backends that do not spawn a local host
    /// subprocess per command (e.g. Firecracker or Apple `Virtualization.framework` over `vsock`,
    /// or cgroup-managed execution). Returning `None` falls back to `wrap_command`.
    fn execute_direct<'a>(&'a self, _req: SandboxExecRequest) -> Option<SandboxExecFuture<'a>> {
        None
    }
}

/// No-op sandbox used when sandboxing is disabled, unavailable (fallback), or in unit tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct PassThroughSandbox;

impl Sandbox for PassThroughSandbox {
    fn name(&self) -> &'static str {
        "none"
    }

    fn is_enforcing(&self) -> bool {
        false
    }

    fn wrap_command(
        &self,
        program: &str,
        args: &[String],
        _policy: &SandboxPolicy,
    ) -> Result<tokio::process::Command, SandboxError> {
        let mut cmd = tokio::process::Command::new(program);
        cmd.args(args);
        Ok(cmd)
    }
}

/// Shared runtime handle combining the active `Sandbox` backend, base `SandboxPolicy`,
/// per-command network allowlist, verified isolation capabilities, and startup diagnostics.
#[derive(Clone)]
pub struct SandboxRuntime {
    sandbox: Arc<dyn Sandbox>,
    base_policy: SandboxPolicy,
    allow_network_for: Vec<Vec<String>>,
    status: SandboxStatus,
    capabilities: IsolationCapabilities,
}

impl std::fmt::Debug for SandboxRuntime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxRuntime")
            .field("backend", &self.sandbox.name())
            .field("enforcing", &self.sandbox.is_enforcing())
            .field("status", &self.status)
            .field("capabilities", &self.capabilities)
            .field("base_policy", &self.base_policy)
            .field("allow_network_for", &self.allow_network_for)
            .finish()
    }
}

impl SandboxRuntime {
    pub fn new(
        sandbox: Arc<dyn Sandbox>,
        base_policy: SandboxPolicy,
        allow_network_for: Vec<Vec<String>>,
        status: SandboxStatus,
    ) -> Self {
        let capabilities = IsolationCapabilities {
            filesystem_sandbox: sandbox.is_enforcing() && status.is_active(),
            egress_enforced: sandbox.is_enforcing()
                && status.is_active()
                && !base_policy.allow_network,
            cow_workspace: false,
            resource_limits_enforced: false,
            microvm: false,
        };
        Self {
            sandbox,
            base_policy,
            allow_network_for,
            status,
            capabilities,
        }
    }

    pub fn with_capabilities(mut self, capabilities: IsolationCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    pub fn capabilities(&self) -> &IsolationCapabilities {
        &self.capabilities
    }

    /// Creates a non-enforcing pass-through runtime for tests or explicit fallback/disabled states.
    pub fn passthrough(project_root: &Path, status: SandboxStatus) -> Result<Self, SandboxError> {
        let policy = SandboxPolicy::for_project(project_root)?;
        Ok(Self {
            sandbox: Arc::new(PassThroughSandbox),
            base_policy: policy,
            allow_network_for: Vec::new(),
            status,
            capabilities: IsolationCapabilities::default(),
        })
    }

    pub fn sandbox(&self) -> &dyn Sandbox {
        self.sandbox.as_ref()
    }

    pub fn base_policy(&self) -> &SandboxPolicy {
        &self.base_policy
    }

    pub fn status(&self) -> &SandboxStatus {
        &self.status
    }

    pub fn is_enforcing(&self) -> bool {
        self.sandbox.is_enforcing()
    }

    /// Returns a copy of this runtime with its base policy rebuilt for `language`
    /// (for example after `capy run` planning writes `.capy/verify.toml` in a fresh repo),
    /// preserving proxy endpoints and any extra `denied_read_paths`.
    pub fn with_language(
        &self,
        config: &SandboxConfig,
        language: Option<&str>,
    ) -> Result<Self, SandboxError> {
        let mut base_policy =
            SandboxPolicy::from_config(&self.base_policy.project_root, config, language)?;
        base_policy.proxy_localhost_port = self.base_policy.proxy_localhost_port;
        base_policy.proxy_uds_path = self.base_policy.proxy_uds_path.clone();
        for denied in &self.base_policy.denied_read_paths {
            push_unique_path(&mut base_policy.denied_read_paths, denied.clone());
        }
        Ok(Self {
            sandbox: Arc::clone(&self.sandbox),
            base_policy,
            allow_network_for: self.allow_network_for.clone(),
            status: self.status.clone(),
            capabilities: self.capabilities.clone(),
        })
    }

    /// Returns a copy of this runtime with additional paths denied for reading
    /// (for example `[permissions].deny_paths` under sandboxed parallel worktrees).
    pub fn with_denied_read_paths(&self, extra_denied: &[PathBuf]) -> Self {
        let mut base_policy = self.base_policy.clone();
        for path in extra_denied {
            let resolved = canonicalize_or_normalize(path).unwrap_or_else(|_| path.clone());
            push_unique_path(&mut base_policy.denied_read_paths, resolved);
        }
        Self {
            sandbox: Arc::clone(&self.sandbox),
            base_policy,
            allow_network_for: self.allow_network_for.clone(),
            status: self.status.clone(),
            capabilities: self.capabilities.clone(),
        }
    }

    /// Computes the effective policy for a specific command invocation.
    ///
    /// `allow_network_rules` must be `true` only for structured argv commands (`run` and verify
    /// checks) and `false` for freeform `bash` strings so shell chaining cannot bypass rules.
    ///
    /// When `allowed_hosts` is configured and unrestricted `allow_network` is false, commands
    /// matching `allow_network_for` remain routed through the allowlist proxy rather than
    /// opening raw outbound sockets.
    pub fn policy_for_command(
        &self,
        program: &str,
        args: &[String],
        allow_network_rules: bool,
    ) -> SandboxPolicy {
        if self.base_policy.allow_network
            || self.base_policy.uses_egress_proxy()
            || !allow_network_rules
        {
            return self.base_policy.clone();
        }
        let mut argv = Vec::with_capacity(args.len() + 1);
        argv.push(program.to_string());
        argv.extend(args.iter().cloned());

        let allowed = self
            .allow_network_for
            .iter()
            .any(|pattern| match_argv_prefix(pattern, &argv));

        self.base_policy.with_allow_network(allowed)
    }

    /// Updates the loopback TCP proxy port on this runtime's base policy.
    pub fn with_proxy_localhost_port(mut self, port: Option<u16>) -> Self {
        self.base_policy.proxy_localhost_port = port;
        self
    }

    /// Updates the host Unix-domain-socket proxy path on this runtime's base policy.
    pub fn with_proxy_uds_path(mut self, path: Option<PathBuf>) -> Self {
        self.base_policy.proxy_uds_path = path;
        self
    }
}

/// Standard proxy environment variables injected into sandboxed child processes.
pub fn proxy_env_vars(proxy_url: &str) -> Vec<(String, String)> {
    vec![
        ("HTTP_PROXY".into(), proxy_url.to_string()),
        ("HTTPS_PROXY".into(), proxy_url.to_string()),
        ("ALL_PROXY".into(), proxy_url.to_string()),
        ("http_proxy".into(), proxy_url.to_string()),
        ("https_proxy".into(), proxy_url.to_string()),
        ("all_proxy".into(), proxy_url.to_string()),
        ("NO_PROXY".into(), String::new()),
        ("no_proxy".into(), String::new()),
    ]
}

/// Returns the trusted built-in external cache directories for a known language identifier.
///
/// External caches are intentionally derived from a trusted allowlist (and user env vars)
/// rather than `.capy/verify.toml` paths so untrusted repositories cannot request write
/// access to sensitive directories like `~/.ssh`.
pub fn trusted_language_caches(language: &str, home: &Path) -> Vec<PathBuf> {
    let mut caches = Vec::new();
    let canonical_home = canonicalize_or_normalize(home).unwrap_or_else(|_| home.to_path_buf());
    let mut add = |p: PathBuf| {
        if !is_sensitive_path(&p, &canonical_home) {
            let resolved = canonicalize_or_normalize(&p).unwrap_or(p);
            push_unique_path(&mut caches, resolved);
        }
    };

    match language.to_ascii_lowercase().as_str() {
        "rust" => {
            // Never grant write access to all of `$CARGO_HOME`: `$CARGO_HOME/bin` is on `$PATH`
            // and `$CARGO_HOME/config.toml` supports `rustc-wrapper`/`linker` hooks. Confine
            // Cargo writes strictly to its cache directories and package-cache lock files.
            let cargo_home =
                env_path("CARGO_HOME").unwrap_or_else(|| canonical_home.join(".cargo"));
            add(cargo_home.join("registry"));
            add(cargo_home.join("git"));
            add(cargo_home.join(".package-cache"));
            add(cargo_home.join(".package-cache-mutate"));
        }
        "go" => {
            if let Some(gomodcache) = env_path("GOMODCACHE") {
                add(gomodcache);
            } else if let Some(gopath) = env_path("GOPATH") {
                add(gopath.join("pkg"));
            } else {
                add(canonical_home.join("go").join("pkg"));
            }

            if let Some(gocache) = env_path("GOCACHE") {
                add(gocache);
            } else {
                #[cfg(target_os = "macos")]
                add(canonical_home
                    .join("Library")
                    .join("Caches")
                    .join("go-build"));
                add(canonical_home.join(".cache").join("go-build"));
            }
        }
        "python" => {
            #[cfg(target_os = "macos")]
            add(canonical_home.join("Library").join("Caches").join("pip"));
            add(canonical_home.join(".cache").join("pip"));
            add(canonical_home.join(".cache").join("uv"));
        }
        "node" | "javascript" | "typescript" => {
            add(canonical_home.join(".npm"));
            add(canonical_home.join(".cache").join("npm"));
            add(canonical_home.join(".cache").join("yarn"));
        }
        "cpp" | "c" | "c++" => {
            #[cfg(target_os = "macos")]
            add(canonical_home.join("Library").join("Caches").join("ccache"));
            add(canonical_home.join(".cache").join("ccache"));
        }
        _ => {}
    }

    caches
}

pub fn default_denied_read_paths(home: &Path) -> Vec<PathBuf> {
    let canonical_home = canonicalize_or_normalize(home).unwrap_or_else(|_| home.to_path_buf());
    let mut paths: Vec<PathBuf> = DEFAULT_DENIED_READ_HOME_SUBPATHS
        .iter()
        .map(|rel| {
            let p = canonical_home.join(rel);
            canonicalize_or_normalize(&p).unwrap_or(p)
        })
        .collect();
    if let Some(creds) = crate::credentials::credentials_path() {
        let resolved = canonicalize_or_normalize(&creds).unwrap_or(creds);
        if !paths.contains(&resolved) {
            paths.push(resolved);
        }
    }
    paths
}

fn is_sensitive_path(path: &Path, home: &Path) -> bool {
    let resolved = canonicalize_or_normalize(path).unwrap_or_else(|_| path.to_path_buf());
    for sensitive in default_denied_read_paths(home) {
        if resolved == sensitive
            || resolved.starts_with(&sensitive)
            || sensitive.starts_with(&resolved)
        {
            return true;
        }
    }
    false
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

pub fn user_home_dir() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|d| d.home_dir().to_path_buf())
}

/// Expands a leading `~` or `~/` using `home`, then canonicalizes if the path exists
/// (or canonicalizes the deepest existing ancestor so macOS `/tmp` -> `/private/tmp` holds).
pub fn expand_user_path(raw: &str, home: Option<&Path>) -> PathBuf {
    let trimmed = raw.trim();
    let expanded = if trimmed == "~" {
        home.map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(trimmed))
    } else if let Some(rest) = trimmed.strip_prefix("~/") {
        home.map(|h| h.join(rest))
            .unwrap_or_else(|| PathBuf::from(trimmed))
    } else {
        PathBuf::from(trimmed)
    };
    canonicalize_or_normalize(&expanded).unwrap_or(expanded)
}

/// Canonicalizes `path` if it exists; otherwise canonicalizes the nearest existing ancestor
/// and appends the remaining components so symlinks like `/tmp` -> `/private/tmp` and
/// `/var` -> `/private/var` are always resolved even for not-yet-created paths.
pub fn canonicalize_or_normalize(path: &Path) -> std::io::Result<PathBuf> {
    if let Ok(canon) = std::fs::canonicalize(path) {
        return Ok(canon);
    }

    let raw_abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let abs = lexically_normalize(&raw_abs);
    if let Ok(canon) = std::fs::canonicalize(&abs) {
        return Ok(canon);
    }

    let mut tail = Vec::new();
    let mut cur = abs.as_path();
    while !cur.exists() {
        let Some(name) = cur.file_name() else {
            return Ok(abs);
        };
        tail.push(name.to_os_string());
        let Some(parent) = cur.parent() else {
            return Ok(abs);
        };
        cur = parent;
    }

    let mut base = std::fs::canonicalize(cur)?;
    for comp in tail.into_iter().rev() {
        base.push(comp);
    }
    Ok(base)
}

fn lexically_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn push_unique_path(paths: &mut Vec<PathBuf>, candidate: PathBuf) {
    if !paths.contains(&candidate) {
        paths.push(candidate);
    }
}

/// Returns true iff `ip` is a public, globally routable unicast address.
///
/// Rejects loopback, RFC1918, link-local / cloud metadata (`169.254.0.0/16`), CGNAT
/// (`100.64.0.0/10`), unspecified (`0.0.0.0/8`, `::`), broadcast, multicast, reserved /
/// documentation / benchmarking ranges, IETF protocol assignments (`192.0.0.0/24`, `2001::/23`),
/// IPv6 ULA (`fc00::/7`), IPv6 link-local (`fe80::/10`), and IPv4-mapped IPv6 (`::ffff:x.y.z.w`)
/// pointing to any blocked IPv4 range.
pub fn is_globally_routable_ip(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => is_globally_routable_v4(v4),
        std::net::IpAddr::V6(v6) => is_globally_routable_v6(v6),
    }
}

fn is_globally_routable_v4(ip: std::net::Ipv4Addr) -> bool {
    let [a, b, c, _d] = ip.octets();
    if a == 0 || a == 10 || a == 127 || a >= 224 {
        return false;
    }
    if a == 100 && (64..=127).contains(&b) {
        return false;
    }
    if a == 169 && b == 254 {
        return false;
    }
    if a == 172 && (16..=31).contains(&b) {
        return false;
    }
    if a == 192 && b == 0 && (c == 0 || c == 2) {
        return false;
    }
    if a == 192 && b == 168 {
        return false;
    }
    if a == 198 && (b == 18 || b == 19) {
        return false;
    }
    if a == 198 && b == 51 && c == 100 {
        return false;
    }
    if a == 203 && b == 0 && c == 113 {
        return false;
    }
    true
}

fn is_globally_routable_v6(ip: std::net::Ipv6Addr) -> bool {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return is_globally_routable_v4(mapped);
    }
    let segs = ip.segments();
    if (segs[0] & 0xe000) != 0x2000 {
        return false;
    }
    if segs[0] == 0x2001 && (segs[1] & 0xfe00) == 0x0000 {
        return false;
    }
    if segs[0] == 0x2001 && segs[1] == 0x0db8 {
        return false;
    }
    if segs[0] == 0x2002 {
        return false;
    }
    // Documentation `3fff::/20` (RFC 9637)
    if segs[0] == 0x3fff && (segs[1] & 0xf000) == 0x0000 {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;

    #[test]
    fn for_project_canonicalizes_root_and_protects_git_and_capy() {
        let dir = TempDir::new("sandbox_policy");
        let canon = dir.root.canonicalize().unwrap();
        let policy = SandboxPolicy::for_project(&dir.root).unwrap();
        assert_eq!(policy.project_root, canon);
        assert!(!policy.allow_network);
        assert!(policy.read_only_subpaths.contains(&canon.join(".git")));
        assert!(policy.read_only_subpaths.contains(&canon.join(".capy")));
    }

    #[test]
    fn from_config_applies_extra_paths_and_overrides_denied_reads() {
        let dir = TempDir::new("sandbox_from_cfg");
        let extra_w = dir.root.join("extra_w");
        std::fs::create_dir_all(&extra_w).unwrap();
        let extra_w_canon = extra_w.canonicalize().unwrap();

        let cfg = SandboxConfig {
            enabled: true,
            network: false,
            allow_network_for: vec![vec!["cargo".into(), "fetch".into()]],
            extra_writable_paths: vec![extra_w.display().to_string()],
            extra_readable_paths: vec!["~/.aws".into()],
            ..SandboxConfig::default()
        };
        let policy = SandboxPolicy::from_config(&dir.root, &cfg, Some("rust")).unwrap();
        assert!(policy.writable_paths.contains(&extra_w_canon));
        assert!(
            !policy.denied_read_paths.iter().any(|p| p.ends_with(".aws")),
            "explicit extra_readable_paths should clear ~/.aws from denied_read_paths: {:?}",
            policy.denied_read_paths
        );
    }

    #[test]
    fn policy_for_command_matches_allow_network_for_only_when_structured() {
        let dir = TempDir::new("sandbox_net_rules");
        let policy = SandboxPolicy::for_project(&dir.root).unwrap();
        let runtime = SandboxRuntime::new(
            Arc::new(PassThroughSandbox),
            policy,
            vec![
                vec!["cargo".into(), "fetch".into()],
                vec!["npm".into(), "install".into(), "*".into()],
            ],
            SandboxStatus::Active {
                backend: "test",
                detail: "network off".into(),
                warnings: vec![],
            },
        );

        // Structured `run` matching prefix (with or without extra flags)
        assert!(
            runtime
                .policy_for_command("cargo", &["fetch".into()], true)
                .allow_network
        );
        assert!(
            runtime
                .policy_for_command("cargo", &["fetch".into(), "--locked".into()], true)
                .allow_network
        );
        assert!(
            runtime
                .policy_for_command("npm", &["install".into(), "lodash".into()], true)
                .allow_network
        );
        // Non-matching structured command stays offline
        assert!(
            !runtime
                .policy_for_command("cargo", &["test".into()], true)
                .allow_network
        );
        // Freeform bash never matches allow_network_for
        assert!(
            !runtime
                .policy_for_command("cargo", &["fetch".into()], false)
                .allow_network
        );
    }

    #[test]
    fn from_config_parent_extra_readable_does_not_clear_credential_denies() {
        let dir = TempDir::new("sandbox_parent_read");
        let cfg = SandboxConfig {
            extra_readable_paths: vec!["~".into(), "~/.ssh/known_hosts".into()],
            ..SandboxConfig::default()
        };
        let policy = SandboxPolicy::from_config(&dir.root, &cfg, None).unwrap();
        assert!(
            policy.denied_read_paths.iter().any(|p| p.ends_with(".ssh")),
            "parent `~` or child `~/.ssh/known_hosts` must not drop ~/.ssh from denied_read_paths: {:?}",
            policy.denied_read_paths
        );
        assert!(
            policy.denied_read_paths.iter().any(|p| p.ends_with(".aws")),
            "parent `~` must not drop ~/.aws from denied_read_paths"
        );
        assert!(
            policy
                .denied_read_paths
                .iter()
                .any(|p| p.ends_with(".gnupg")),
            "parent `~` must not drop ~/.gnupg from denied_read_paths"
        );
        assert!(
            policy
                .extra_readable_paths
                .iter()
                .any(|p| p.ends_with("known_hosts"))
        );
    }

    #[test]
    fn runtime_with_language_refreshes_trusted_caches() {
        let dir = TempDir::new("sandbox_with_lang");
        let cfg = SandboxConfig::default();
        let initial = SandboxPolicy::from_config(&dir.root, &cfg, None).unwrap();
        assert!(initial.trusted_cache_paths.is_empty());

        let rt = SandboxRuntime::new(
            Arc::new(PassThroughSandbox),
            initial,
            vec![vec!["go".into(), "mod".into()]],
            SandboxStatus::Active {
                backend: "test",
                detail: "network off".into(),
                warnings: vec![],
            },
        );
        let updated = rt.with_language(&cfg, Some("go")).unwrap();
        assert!(
            !updated.base_policy().trusted_cache_paths.is_empty(),
            "with_language should populate Go cache paths"
        );
        assert!(
            updated
                .policy_for_command("go", &["mod".into(), "download".into()], true)
                .allow_network
        );
    }

    #[test]
    fn trusted_language_caches_returns_expected_paths() {
        let dir = TempDir::new("sandbox_caches");
        let rust = trusted_language_caches("rust", &dir.root);
        assert!(rust.iter().any(|p| p.ends_with("registry")));
        assert!(rust.iter().any(|p| p.ends_with("git")));
        assert!(
            !rust.iter().any(|p| p.ends_with(".cargo")),
            "must not grant write access to entire ~/.cargo: {rust:?}"
        );
        assert!(
            !rust.iter().any(|p| p.ends_with("bin")),
            "must not grant write access to ~/.cargo/bin: {rust:?}"
        );

        let go = trusted_language_caches("go", &dir.root);
        assert!(!go.is_empty());

        let py = trusted_language_caches("python", &dir.root);
        assert!(py.iter().any(|p| p.ends_with("pip")));

        let node = trusted_language_caches("node", &dir.root);
        assert!(node.iter().any(|p| p.ends_with(".npm")));

        assert!(trusted_language_caches("unknown", &dir.root).is_empty());
    }

    #[test]
    fn status_warnings_and_startup_line_behave_as_designed() {
        let active = SandboxStatus::Active {
            backend: "macOS Seatbelt",
            detail: "network off".into(),
            warnings: vec![],
        };
        assert_eq!(
            active.startup_line().as_deref(),
            Some("sandbox: macOS Seatbelt (network off)")
        );
        assert!(active.warnings().is_empty());

        let fallback = SandboxStatus::Fallback {
            reason: "sandbox-exec missing".into(),
        };
        assert_eq!(fallback.startup_line(), None);
        assert_eq!(fallback.warnings().len(), 1);
        assert!(fallback.warnings()[0].contains("sandbox-exec missing"));

        let disabled = SandboxStatus::Disabled {
            reason: "--no-sandbox".into(),
        };
        assert_eq!(disabled.startup_line(), None);
        assert!(disabled.warnings()[0].contains("--no-sandbox"));
    }

    #[test]
    fn canonicalize_or_normalize_resolves_nonexistent_children() {
        let dir = TempDir::new("sandbox_canon");
        let canon = dir.root.canonicalize().unwrap();
        let future = dir.root.join("does").join("not").join("exist");
        let resolved = canonicalize_or_normalize(&future).unwrap();
        assert_eq!(resolved, canon.join("does/not/exist"));

        // Non-existent path containing `..` must collapse lexically and still canonicalize ancestors.
        let dotdot = dir.root.join("missing").join("..").join(".ssh");
        let resolved_dotdot = canonicalize_or_normalize(&dotdot).unwrap();
        assert_eq!(resolved_dotdot, canon.join(".ssh"));
        assert!(is_sensitive_path(&dotdot, &canon));

        // Broad ancestor like `$HOME` covering `~/.ssh` must also be flagged as sensitive.
        assert!(is_sensitive_path(&canon, &canon));

        // `~/.config/capy/credentials.toml` must be denied and flagged as sensitive.
        let creds = canon.join(".config/capy/credentials.toml");
        assert!(default_denied_read_paths(&canon).contains(&creds));
        assert!(is_sensitive_path(&creds, &canon));
    }

    #[test]
    fn allowed_hosts_forces_proxy_even_when_allow_network_for_matches() {
        let dir = TempDir::new("sandbox_proxy_routing");
        let cfg = SandboxConfig {
            allowed_hosts: vec!["crates.io".into()],
            allow_network_for: vec![vec!["cargo".into(), "fetch".into()]],
            ..SandboxConfig::default()
        };
        let policy = SandboxPolicy::from_config(&dir.root, &cfg, Some("rust")).unwrap();
        assert!(policy.uses_egress_proxy());
        let rt = SandboxRuntime::new(
            Arc::new(PassThroughSandbox),
            policy,
            cfg.allow_network_for.clone(),
            SandboxStatus::Disabled {
                reason: "test".into(),
            },
        );
        let eff = rt.policy_for_command("cargo", &["fetch".into()], true);
        assert!(
            !eff.allow_network,
            "allow_network_for must not bypass allowlist proxy when allowed_hosts is configured"
        );
        assert!(eff.uses_egress_proxy());
    }

    #[test]
    fn isolation_capabilities_gate_yolo_strictly() {
        let macos_cow = IsolationCapabilities {
            filesystem_sandbox: true,
            egress_enforced: true,
            cow_workspace: true,
            resource_limits_enforced: false,
            microvm: false,
        };
        assert!(!macos_cow.supports_yolo());
        assert_eq!(macos_cow.missing_for_yolo().len(), 1);

        let linux_full = IsolationCapabilities {
            resource_limits_enforced: true,
            ..macos_cow
        };
        assert!(linux_full.supports_yolo());
        assert!(linux_full.missing_for_yolo().is_empty());

        let microvm = IsolationCapabilities {
            microvm: true,
            ..IsolationCapabilities::default()
        };
        assert!(microvm.supports_yolo());
    }
}

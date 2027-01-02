use crate::context::{ContextStrategy, DEFAULT_RESET_THRESHOLD_PCT};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

const DEFAULT_ENDPOINT: &str = "http://localhost:11434/v1";
const DEFAULT_CAPY_INFER_ENDPOINT: &str = "/tmp/capy-infer.sock";
const DEFAULT_ANTHROPIC_ENDPOINT: &str = "https://api.anthropic.com/v1";
const DEFAULT_OPENAI_ENDPOINT: &str = "https://api.openai.com/v1";
const DEFAULT_GEMINI_ENDPOINT: &str = "https://generativelanguage.googleapis.com/v1beta";
const DEFAULT_MAX_TURNS: u32 = 20;
pub const DEFAULT_MAX_RESETS: u32 = 5;
pub const DEFAULT_MAX_CONTRACT_ROUNDS: u32 = 3;
pub const DEFAULT_MAX_EVAL_ROUNDS: u32 = 3;
pub const DEFAULT_RUN_MAX_DURATION_SECS: u64 = 3_600;
pub const MAX_ATTENDED_RUN_DURATION_SECS: u64 = 14_400;
pub const DEFAULT_FEATURE_MAX_DURATION_SECS: u64 = 900;
pub const DEFAULT_MAX_FEATURE_ATTEMPTS: u32 = 3;
pub const DEFAULT_MAX_CONSECUTIVE_SKIPS: u32 = 3;
pub const DEFAULT_CHECKPOINT_MAX_UNTRACKED_MB: u64 = 500;
pub const DEFAULT_CHECKPOINT_TTL_DAYS: u32 = 30;
const DEFAULT_SHOW_REASONING: bool = true;
const DEFAULT_LOAD_AGENTS_MD: bool = true;
pub const DEFAULT_CONTEXT_WINDOW: u32 = 32_768;
pub const DEFAULT_RESERVE_OUTPUT_TOKENS: u32 = 4_096;
pub const DEFAULT_COMPACT_THRESHOLD_PCT: u8 = 80;
const MIN_CONTEXT_WINDOW: u32 = 1_024;
const MIN_USABLE_INPUT_TOKENS: u32 = 256;
const MIN_COMPACT_THRESHOLD_PCT: u8 = 10;
const MAX_COMPACT_THRESHOLD_PCT: u8 = 95;

fn default_true() -> bool {
    true
}

fn default_max_contract_rounds() -> u32 {
    DEFAULT_MAX_CONTRACT_ROUNDS
}

fn default_max_eval_rounds() -> u32 {
    DEFAULT_MAX_EVAL_ROUNDS
}

fn default_run_max_duration_secs() -> u64 {
    DEFAULT_RUN_MAX_DURATION_SECS
}

fn default_feature_max_duration_secs() -> u64 {
    DEFAULT_FEATURE_MAX_DURATION_SECS
}

fn default_max_feature_attempts() -> u32 {
    DEFAULT_MAX_FEATURE_ATTEMPTS
}

fn default_max_consecutive_skips() -> u32 {
    DEFAULT_MAX_CONSECUTIVE_SKIPS
}

fn default_checkpoint_max_untracked_mb() -> u64 {
    DEFAULT_CHECKPOINT_MAX_UNTRACKED_MB
}

fn default_checkpoint_ttl_days() -> u32 {
    DEFAULT_CHECKPOINT_TTL_DAYS
}

/// Parses human-readable durations such as `"90s"`, `"15m"`, `"1h"`, `"2h30m"`, or `"1h5m10s"`.
pub fn parse_duration_human(raw: &str) -> Result<Duration, String> {
    let s = raw.trim();
    if s.is_empty() {
        return Err("duration must not be empty (expected e.g. 30s, 15m, 1h, 2h30m)".into());
    }
    let mut total_secs: u64 = 0;
    let mut num_buf = String::new();
    let mut saw_unit = false;
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            num_buf.push(ch);
            continue;
        }
        let mult: u64 = match ch {
            's' | 'S' => 1,
            'm' | 'M' => 60,
            'h' | 'H' => 3_600,
            _ => {
                return Err(format!(
                    "invalid duration `{raw}`: unexpected character `{ch}` (use s, m, or h, e.g. 15m, 1h30m)"
                ));
            }
        };
        if num_buf.is_empty() {
            return Err(format!(
                "invalid duration `{raw}`: missing number before `{ch}`"
            ));
        }
        let val: u64 = num_buf
            .parse()
            .map_err(|_| format!("invalid duration `{raw}`: number overflow"))?;
        num_buf.clear();
        let added = val
            .checked_mul(mult)
            .ok_or_else(|| format!("invalid duration `{raw}`: duration overflow"))?;
        total_secs = total_secs
            .checked_add(added)
            .ok_or_else(|| format!("invalid duration `{raw}`: duration overflow"))?;
        saw_unit = true;
    }
    if !num_buf.is_empty() || !saw_unit {
        return Err(format!(
            "invalid duration `{raw}`: include a unit suffix (s, m, or h, e.g. 30s, 15m, 1h)"
        ));
    }
    if total_secs == 0 {
        return Err(format!("duration `{raw}` must be greater than 0"));
    }
    Ok(Duration::from_secs(total_secs))
}

fn default_reserve_output_tokens(context_window: u32) -> u32 {
    DEFAULT_RESERVE_OUTPUT_TOKENS.min(context_window / 4)
}

#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("can't read config {path}: {source}", path = path.display())]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("{}", format_parse_error(path, *line, *col, message))]
    Parse {
        path: PathBuf,
        line: Option<usize>,
        col: Option<usize>,
        message: String,
    },
    #[error("invalid config: {0}")]
    Invalid(String),
}

fn format_parse_error(
    path: &Path,
    line: Option<usize>,
    col: Option<usize>,
    message: &str,
) -> String {
    match (line, col) {
        (Some(l), Some(c)) => format!("{}:{l}:{c}: {message}", path.display()),
        (Some(l), None) => format!("{}:{l}: {message}", path.display()),
        _ => format!("{}: {message}", path.display()),
    }
}

/// Permission rules merged across user and project config layers.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PermissionsConfig {
    pub allow_run: Vec<Vec<String>>,
    pub deny_run: Vec<Vec<String>>,
    pub allow_bash: Vec<String>,
    pub deny_bash: Vec<String>,
    pub deny_tools: Vec<String>,
    pub deny_paths: Vec<String>,
}

impl PermissionsConfig {
    pub fn merge(&mut self, other: PermissionsConfig) {
        self.allow_run.extend(other.allow_run);
        self.deny_run.extend(other.deny_run);
        self.allow_bash.extend(other.allow_bash);
        self.deny_bash.extend(other.deny_bash);
        self.deny_tools.extend(other.deny_tools);
        self.deny_paths.extend(other.deny_paths);
    }
}

pub const DEFAULT_CODEINTEL_MIN_FILES: usize = 20;
pub const DEFAULT_REPO_MAP_TOKENS: u32 = 1_500;
pub const DEFAULT_LSP_TIMEOUT_MS: u64 = 1_500;
pub const DEFAULT_MAX_DIAGNOSTICS: usize = 10;

/// Diagnostic severity filter for post-edit LSP feedback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticSeverityFilter {
    #[default]
    ErrorsAndWarnings,
    ErrorsOnly,
}

impl DiagnosticSeverityFilter {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ErrorsAndWarnings => "errors_and_warnings",
            Self::ErrorsOnly => "errors_only",
        }
    }
}

/// Code intelligence settings (`[codeintel]` in config.toml).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CodeIntelConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_codeintel_min_files")]
    pub min_files: usize,
    #[serde(default = "default_true")]
    pub repo_map: bool,
    #[serde(default = "default_repo_map_tokens")]
    pub repo_map_tokens: u32,
    #[serde(default = "default_true")]
    pub lsp: bool,
    #[serde(default = "default_lsp_timeout_ms")]
    pub lsp_timeout_ms: u64,
    #[serde(default)]
    pub diagnostic_severity: DiagnosticSeverityFilter,
    #[serde(default = "default_max_diagnostics")]
    pub max_diagnostics: usize,
}

fn default_codeintel_min_files() -> usize {
    DEFAULT_CODEINTEL_MIN_FILES
}

fn default_repo_map_tokens() -> u32 {
    DEFAULT_REPO_MAP_TOKENS
}

fn default_lsp_timeout_ms() -> u64 {
    DEFAULT_LSP_TIMEOUT_MS
}

fn default_max_diagnostics() -> usize {
    DEFAULT_MAX_DIAGNOSTICS
}

impl Default for CodeIntelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_files: DEFAULT_CODEINTEL_MIN_FILES,
            repo_map: true,
            repo_map_tokens: DEFAULT_REPO_MAP_TOKENS,
            lsp: true,
            lsp_timeout_ms: DEFAULT_LSP_TIMEOUT_MS,
            diagnostic_severity: DiagnosticSeverityFilter::default(),
            max_diagnostics: DEFAULT_MAX_DIAGNOSTICS,
        }
    }
}

/// Sparse `[codeintel]` layer for config/CLI merging without clobbering unset fields.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialCodeIntelConfig {
    pub enabled: Option<bool>,
    pub min_files: Option<usize>,
    pub repo_map: Option<bool>,
    pub repo_map_tokens: Option<u32>,
    pub lsp: Option<bool>,
    pub lsp_timeout_ms: Option<u64>,
    pub diagnostic_severity: Option<DiagnosticSeverityFilter>,
    pub max_diagnostics: Option<usize>,
}

impl CodeIntelConfig {
    pub fn merge(&mut self, other: PartialCodeIntelConfig) {
        if let Some(enabled) = other.enabled {
            self.enabled = enabled;
        }
        if let Some(min_files) = other.min_files {
            self.min_files = min_files;
        }
        if let Some(repo_map) = other.repo_map {
            self.repo_map = repo_map;
        }
        if let Some(tokens) = other.repo_map_tokens {
            self.repo_map_tokens = tokens;
        }
        if let Some(lsp) = other.lsp {
            self.lsp = lsp;
        }
        if let Some(timeout_ms) = other.lsp_timeout_ms {
            self.lsp_timeout_ms = timeout_ms;
        }
        if let Some(severity) = other.diagnostic_severity {
            self.diagnostic_severity = severity;
        }
        if let Some(max) = other.max_diagnostics {
            self.max_diagnostics = max;
        }
    }
}

/// Default memory limit for sandboxed commands (2 GiB).
pub const DEFAULT_SANDBOX_MEMORY_MB: u64 = 2048;
/// Default max PIDs/tasks for sandboxed commands.
pub const DEFAULT_SANDBOX_MAX_PIDS: u32 = 128;
/// Default CPU quota percentage (200% = 2 cores).
pub const DEFAULT_SANDBOX_CPU_QUOTA_PCT: u32 = 200;
/// Default max single-file write size (256 MiB).
pub const DEFAULT_SANDBOX_MAX_FILE_SIZE_MB: u64 = 256;
/// Default ports allowed by the HTTP CONNECT egress proxy.
pub const DEFAULT_SANDBOX_ALLOWED_PORTS: &[u16] = &[443, 80];

fn default_sandbox_allowed_ports() -> Vec<u16> {
    DEFAULT_SANDBOX_ALLOWED_PORTS.to_vec()
}

fn default_sandbox_memory_mb() -> Option<u64> {
    Some(DEFAULT_SANDBOX_MEMORY_MB)
}

fn default_sandbox_max_pids() -> Option<u32> {
    Some(DEFAULT_SANDBOX_MAX_PIDS)
}

fn default_sandbox_cpu_quota_pct() -> Option<u32> {
    Some(DEFAULT_SANDBOX_CPU_QUOTA_PCT)
}

fn default_sandbox_max_file_size_mb() -> Option<u64> {
    Some(DEFAULT_SANDBOX_MAX_FILE_SIZE_MB)
}

/// Isolation tier requested by user config or `--isolation`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IsolationMode {
    /// Use in-place OS sandbox for interactive/attended runs, escalating to the
    /// strongest verified workspace isolation (`microvm` or Linux `cow`) for `--yolo`.
    #[default]
    Auto,
    /// In-place OS filesystem/network sandbox (Seatbelt / Landlock).
    Sandbox,
    /// Throwaway copy-on-write workspace + OS sandbox + proxy + resource limits.
    Cow,
    /// Hardware-virtualized microVM (Firecracker on Linux, Virtualization.framework on macOS).
    #[serde(rename = "microvm")]
    MicroVm,
}

impl IsolationMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Sandbox => "sandbox",
            Self::Cow => "cow",
            Self::MicroVm => "microvm",
        }
    }
}

impl std::fmt::Display for IsolationMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for IsolationMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "sandbox" => Ok(Self::Sandbox),
            "cow" => Ok(Self::Cow),
            "microvm" | "micro-vm" | "vm" => Ok(Self::MicroVm),
            other => Err(format!(
                "invalid isolation mode `{other}` (expected auto, sandbox, cow, or microvm)"
            )),
        }
    }
}

/// Optional microVM guest image and hardware sizing overrides (`[sandbox.microvm]`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MicroVmConfig {
    pub kernel_path: Option<String>,
    pub rootfs_path: Option<String>,
    pub vcpus: Option<u8>,
    pub memory_mb: Option<u64>,
    pub firecracker_bin: Option<String>,
}

impl MicroVmConfig {
    pub fn merge(&mut self, other: MicroVmConfig) {
        if other.kernel_path.is_some() {
            self.kernel_path = other.kernel_path;
        }
        if other.rootfs_path.is_some() {
            self.rootfs_path = other.rootfs_path;
        }
        if other.vcpus.is_some() {
            self.vcpus = other.vcpus;
        }
        if other.memory_mb.is_some() {
            self.memory_mb = other.memory_mb;
        }
        if other.firecracker_bin.is_some() {
            self.firecracker_bin = other.firecracker_bin;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.kernel_path.is_none()
            && self.rootfs_path.is_none()
            && self.vcpus.is_none()
            && self.memory_mb.is_none()
            && self.firecracker_bin.is_none()
    }
}

/// User-only OS sandbox settings (`[sandbox]` in user config; never allowed in `.capy/config.toml`).
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SandboxConfig {
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub network: bool,
    #[serde(default)]
    pub allow_network_for: Vec<Vec<String>>,
    #[serde(default)]
    pub allowed_hosts: Vec<String>,
    #[serde(default = "default_sandbox_allowed_ports")]
    pub allowed_ports: Vec<u16>,
    #[serde(default = "default_sandbox_memory_mb")]
    pub memory_mb: Option<u64>,
    #[serde(default = "default_sandbox_max_pids")]
    pub max_pids: Option<u32>,
    #[serde(default = "default_sandbox_cpu_quota_pct")]
    pub cpu_quota_pct: Option<u32>,
    #[serde(default = "default_sandbox_max_file_size_mb")]
    pub max_file_size_mb: Option<u64>,
    #[serde(default)]
    pub isolation_mode: IsolationMode,
    #[serde(default)]
    pub microvm: MicroVmConfig,
    #[serde(default)]
    pub extra_writable_paths: Vec<String>,
    #[serde(default)]
    pub extra_readable_paths: Vec<String>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            network: false,
            allow_network_for: Vec::new(),
            allowed_hosts: Vec::new(),
            allowed_ports: default_sandbox_allowed_ports(),
            memory_mb: default_sandbox_memory_mb(),
            max_pids: default_sandbox_max_pids(),
            cpu_quota_pct: default_sandbox_cpu_quota_pct(),
            max_file_size_mb: default_sandbox_max_file_size_mb(),
            isolation_mode: IsolationMode::Auto,
            microvm: MicroVmConfig::default(),
            extra_writable_paths: Vec::new(),
            extra_readable_paths: Vec::new(),
        }
    }
}

/// Sparse `[sandbox]` layer for config/CLI merging without clobbering unset fields.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialSandboxConfig {
    pub enabled: Option<bool>,
    pub network: Option<bool>,
    pub allow_network_for: Option<Vec<Vec<String>>>,
    pub allowed_hosts: Option<Vec<String>>,
    pub allowed_ports: Option<Vec<u16>>,
    pub memory_mb: Option<u64>,
    pub max_pids: Option<u32>,
    pub cpu_quota_pct: Option<u32>,
    pub max_file_size_mb: Option<u64>,
    pub isolation_mode: Option<IsolationMode>,
    pub microvm: Option<MicroVmConfig>,
    pub extra_writable_paths: Option<Vec<String>>,
    pub extra_readable_paths: Option<Vec<String>>,
}

impl SandboxConfig {
    pub fn merge(&mut self, other: PartialSandboxConfig) {
        if let Some(enabled) = other.enabled {
            self.enabled = enabled;
        }
        if let Some(network) = other.network {
            self.network = network;
        }
        if let Some(rules) = other.allow_network_for {
            self.allow_network_for.extend(rules);
        }
        if let Some(hosts) = other.allowed_hosts {
            self.allowed_hosts.extend(hosts);
        }
        if let Some(ports) = other.allowed_ports {
            self.allowed_ports = ports;
        }
        if let Some(memory_mb) = other.memory_mb {
            self.memory_mb = Some(memory_mb);
        }
        if let Some(max_pids) = other.max_pids {
            self.max_pids = Some(max_pids);
        }
        if let Some(cpu_quota_pct) = other.cpu_quota_pct {
            self.cpu_quota_pct = Some(cpu_quota_pct);
        }
        if let Some(max_file_size_mb) = other.max_file_size_mb {
            self.max_file_size_mb = Some(max_file_size_mb);
        }
        if let Some(mode) = other.isolation_mode {
            self.isolation_mode = mode;
        }
        if let Some(microvm) = other.microvm {
            self.microvm.merge(microvm);
        }
        if let Some(paths) = other.extra_writable_paths {
            self.extra_writable_paths.extend(paths);
        }
        if let Some(paths) = other.extra_readable_paths {
            self.extra_readable_paths.extend(paths);
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProviderKind {
    #[default]
    Ollama,
    Anthropic,
    OpenAi,
    Gemini,
    #[serde(rename = "capy-infer", alias = "capy_infer")]
    CapyInfer,
}

impl ProviderKind {
    pub const ALL: [Self; 5] = [
        Self::Ollama,
        Self::Anthropic,
        Self::OpenAi,
        Self::Gemini,
        Self::CapyInfer,
    ];

    pub fn is_local(self) -> bool {
        matches!(self, Self::Ollama | Self::CapyInfer)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ollama => "ollama",
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::Gemini => "gemini",
            Self::CapyInfer => "capy-infer",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Ollama => "Ollama (local)",
            Self::Anthropic => "Anthropic (Claude)",
            Self::OpenAi => "OpenAI (ChatGPT)",
            Self::Gemini => "Google Gemini",
            Self::CapyInfer => "capy-infer (local MLX)",
        }
    }

    pub fn default_endpoint(self) -> &'static str {
        match self {
            Self::Ollama => DEFAULT_ENDPOINT,
            Self::Anthropic => DEFAULT_ANTHROPIC_ENDPOINT,
            Self::OpenAi => DEFAULT_OPENAI_ENDPOINT,
            Self::Gemini => DEFAULT_GEMINI_ENDPOINT,
            Self::CapyInfer => DEFAULT_CAPY_INFER_ENDPOINT,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProviderSettings {
    pub model: Option<String>,
    pub endpoint: Option<String>,
    pub max_tokens: Option<u32>,
}

impl ProviderSettings {
    pub fn merge(&mut self, other: ProviderSettings) {
        if other.model.is_some() {
            self.model = other.model;
        }
        if other.endpoint.is_some() {
            self.endpoint = other.endpoint;
        }
        if other.max_tokens.is_some() {
            self.max_tokens = other.max_tokens;
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProvidersConfig {
    pub ollama: ProviderSettings,
    pub anthropic: ProviderSettings,
    pub openai: ProviderSettings,
    pub gemini: ProviderSettings,
    #[serde(alias = "capy-infer")]
    pub capy_infer: ProviderSettings,
}

impl ProvidersConfig {
    pub fn merge(&mut self, other: ProvidersConfig) {
        self.ollama.merge(other.ollama);
        self.anthropic.merge(other.anthropic);
        self.openai.merge(other.openai);
        self.gemini.merge(other.gemini);
        self.capy_infer.merge(other.capy_infer);
    }

    pub fn get(&self, kind: ProviderKind) -> &ProviderSettings {
        match kind {
            ProviderKind::Ollama => &self.ollama,
            ProviderKind::Anthropic => &self.anthropic,
            ProviderKind::OpenAi => &self.openai,
            ProviderKind::Gemini => &self.gemini,
            ProviderKind::CapyInfer => &self.capy_infer,
        }
    }

    pub fn get_mut(&mut self, kind: ProviderKind) -> &mut ProviderSettings {
        match kind {
            ProviderKind::Ollama => &mut self.ollama,
            ProviderKind::Anthropic => &mut self.anthropic,
            ProviderKind::OpenAi => &mut self.openai,
            ProviderKind::Gemini => &mut self.gemini,
            ProviderKind::CapyInfer => &mut self.capy_infer,
        }
    }
}

/// Parses `<provider>:<model>` when the prefix is a known provider (`ollama`, `anthropic`,
/// `openai`, `gemini`, `capy-infer`), otherwise treats the whole string as a model name
/// (preserving Ollama tags like `qwen3:8b`).
pub fn parse_model_spec(raw: &str) -> (Option<ProviderKind>, String) {
    if let Some((prefix, rest)) = raw.split_once(':') {
        let parsed = match prefix.trim().to_ascii_lowercase().as_str() {
            "ollama" => Some(ProviderKind::Ollama),
            "anthropic" | "claude" => Some(ProviderKind::Anthropic),
            "openai" => Some(ProviderKind::OpenAi),
            "gemini" | "google" => Some(ProviderKind::Gemini),
            "capy-infer" | "capy_infer" => Some(ProviderKind::CapyInfer),
            _ => None,
        };
        if let Some(kind) = parsed
            && !rest.trim().is_empty()
        {
            return (Some(kind), rest.trim().to_string());
        }
    }
    (None, raw.trim().to_string())
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPrice {
    pub input_per_million: f64,
    pub output_per_million: f64,
}

impl ModelPrice {
    pub fn cost_usd(self, prompt_tokens: u64, completion_tokens: u64) -> f64 {
        (prompt_tokens as f64 * self.input_per_million
            + completion_tokens as f64 * self.output_per_million)
            / 1_000_000.0
    }
}

pub fn format_usd(usd: f64) -> String {
    format!("${usd:.4}")
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WorkUnitSize {
    Small,
    #[default]
    Medium,
    Large,
}

impl WorkUnitSize {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelProfile {
    pub context_window: Option<u32>,
    pub strategy: Option<ContextStrategy>,
    pub reset_threshold_pct: Option<u8>,
    pub reset_max_turns: Option<u32>,
    pub unit_size: Option<WorkUnitSize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct V2Config {
    #[serde(default = "default_true")]
    pub use_resets: bool,
    #[serde(default = "default_true")]
    pub use_planner: bool,
    #[serde(default = "default_true")]
    pub use_evaluator: bool,
    #[serde(default = "default_true")]
    pub use_sprint_contracts: bool,
    #[serde(default = "default_max_contract_rounds")]
    pub max_contract_rounds: u32,
    #[serde(default = "default_max_eval_rounds")]
    pub max_eval_rounds: u32,
}

impl Default for V2Config {
    fn default() -> Self {
        Self {
            use_resets: true,
            use_planner: true,
            use_evaluator: true,
            use_sprint_contracts: true,
            max_contract_rounds: DEFAULT_MAX_CONTRACT_ROUNDS,
            max_eval_rounds: DEFAULT_MAX_EVAL_ROUNDS,
        }
    }
}

/// Sparse `[v2]` layer for config/CLI merging without clobbering unset switches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialV2Config {
    pub use_resets: Option<bool>,
    pub use_planner: Option<bool>,
    pub use_evaluator: Option<bool>,
    pub use_sprint_contracts: Option<bool>,
    pub max_contract_rounds: Option<u32>,
    pub max_eval_rounds: Option<u32>,
}

impl V2Config {
    pub fn merge(&mut self, other: PartialV2Config) {
        if let Some(v) = other.use_resets {
            self.use_resets = v;
        }
        if let Some(v) = other.use_planner {
            self.use_planner = v;
        }
        if let Some(v) = other.use_evaluator {
            self.use_evaluator = v;
        }
        if let Some(v) = other.use_sprint_contracts {
            self.use_sprint_contracts = v;
        }
        if let Some(v) = other.max_contract_rounds {
            self.max_contract_rounds = v;
        }
        if let Some(v) = other.max_eval_rounds {
            self.max_eval_rounds = v;
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RoleKind {
    Planner,
    Generator,
    Evaluator,
}

impl RoleKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Planner => "planner",
            Self::Generator => "generator",
            Self::Evaluator => "evaluator",
        }
    }
}

impl std::fmt::Display for RoleKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RoleConfig {
    pub provider: Option<ProviderKind>,
    pub model: Option<String>,
    pub profile: Option<String>,
    pub max_turns: Option<u32>,
    pub temperature: Option<f32>,
}

impl RoleConfig {
    pub fn merge(&mut self, other: RoleConfig) {
        if other.provider.is_some() {
            self.provider = other.provider;
        }
        if other.model.is_some() {
            self.model = other.model;
        }
        if other.profile.is_some() {
            self.profile = other.profile;
        }
        if other.max_turns.is_some() {
            self.max_turns = other.max_turns;
        }
        if other.temperature.is_some() {
            self.temperature = other.temperature;
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RolesConfig {
    pub planner: RoleConfig,
    pub generator: RoleConfig,
    pub evaluator: RoleConfig,
}

impl RolesConfig {
    pub fn merge(&mut self, other: RolesConfig) {
        self.planner.merge(other.planner);
        self.generator.merge(other.generator);
        self.evaluator.merge(other.evaluator);
    }

    pub fn get(&self, role: RoleKind) -> &RoleConfig {
        match role {
            RoleKind::Planner => &self.planner,
            RoleKind::Generator => &self.generator,
            RoleKind::Evaluator => &self.evaluator,
        }
    }

    pub fn get_mut(&mut self, role: RoleKind) -> &mut RoleConfig {
        match role {
            RoleKind::Planner => &mut self.planner,
            RoleKind::Generator => &mut self.generator,
            RoleKind::Evaluator => &mut self.evaluator,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedRoleConfig {
    pub role: RoleKind,
    pub provider: ProviderKind,
    pub model: String,
    pub endpoint: String,
    pub max_tokens: u32,
    pub max_turns: u32,
    pub temperature: Option<f32>,
    pub profile: ResolvedProfile,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedProfile {
    pub matched_pattern: Option<String>,
    pub context_window: u32,
    pub reserve_output_tokens: u32,
    pub strategy: ContextStrategy,
    pub reset_threshold_pct: u8,
    pub reset_max_turns: Option<u32>,
    pub unit_size: WorkUnitSize,
}

/// Zero-dependency `*`/`?` glob matcher for model profile keys.
pub fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_idx: Option<usize> = None;
    let mut match_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_idx = Some(pi);
            match_ti = ti;
            pi += 1;
        } else if let Some(si) = star_idx {
            pi = si + 1;
            match_ti += 1;
            ti = match_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

#[derive(Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct McpServerConfig {
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub url: Option<String>,
    pub transport: Option<String>,
    pub headers: BTreeMap<String, String>,
}

impl McpServerConfig {
    pub fn trimmed_url(&self) -> Option<&str> {
        self.url.as_deref().map(str::trim).filter(|u| !u.is_empty())
    }
}

impl std::fmt::Debug for McpServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted_env: BTreeMap<&str, &str> = self
            .env
            .keys()
            .map(|k| (k.as_str(), "[REDACTED]"))
            .collect();
        let redacted_headers: BTreeMap<&str, &str> = self
            .headers
            .keys()
            .map(|k| (k.as_str(), "[REDACTED]"))
            .collect();
        f.debug_struct("McpServerConfig")
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env", &redacted_env)
            .field("url", &self.url)
            .field("transport", &self.transport)
            .field("headers", &redacted_headers)
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RunConfig {
    #[serde(default = "default_run_max_duration_secs")]
    pub max_duration_secs: u64,
    #[serde(default = "default_feature_max_duration_secs")]
    pub max_feature_duration_secs: u64,
    pub max_tokens: Option<u64>,
    pub max_feature_tokens: Option<u64>,
    pub max_cost_usd: Option<f64>,
    #[serde(default = "default_max_feature_attempts")]
    pub max_feature_attempts: u32,
    #[serde(default = "default_max_consecutive_skips")]
    pub max_consecutive_skips: u32,
    pub notify: bool,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            max_duration_secs: DEFAULT_RUN_MAX_DURATION_SECS,
            max_feature_duration_secs: DEFAULT_FEATURE_MAX_DURATION_SECS,
            max_tokens: None,
            max_feature_tokens: None,
            max_cost_usd: None,
            max_feature_attempts: DEFAULT_MAX_FEATURE_ATTEMPTS,
            max_consecutive_skips: DEFAULT_MAX_CONSECUTIVE_SKIPS,
            notify: false,
        }
    }
}

/// Sparse `[run]` layer for config/CLI merging without clobbering unset values.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialRunConfig {
    pub max_duration_secs: Option<u64>,
    pub max_feature_duration_secs: Option<u64>,
    pub max_tokens: Option<u64>,
    pub max_feature_tokens: Option<u64>,
    pub max_cost_usd: Option<f64>,
    pub max_feature_attempts: Option<u32>,
    pub max_consecutive_skips: Option<u32>,
    pub notify: Option<bool>,
}

impl RunConfig {
    pub fn merge(&mut self, other: PartialRunConfig) {
        if let Some(v) = other.max_duration_secs {
            self.max_duration_secs = v;
        }
        if let Some(v) = other.max_feature_duration_secs {
            self.max_feature_duration_secs = v;
        }
        if let Some(v) = other.max_tokens {
            self.max_tokens = Some(v);
        }
        if let Some(v) = other.max_feature_tokens {
            self.max_feature_tokens = Some(v);
        }
        if let Some(v) = other.max_cost_usd {
            self.max_cost_usd = Some(v);
        }
        if let Some(v) = other.max_feature_attempts {
            self.max_feature_attempts = v;
        }
        if let Some(v) = other.max_consecutive_skips {
            self.max_consecutive_skips = v;
        }
        if let Some(v) = other.notify {
            self.notify = v;
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThemeName {
    #[default]
    Capy,
    TokyoNight,
    Gruvbox,
    Catppuccin,
    Nord,
    Light,
    Mono,
    Custom,
}

impl ThemeName {
    pub const ALL: [Self; 8] = [
        Self::Capy,
        Self::TokyoNight,
        Self::Gruvbox,
        Self::Catppuccin,
        Self::Nord,
        Self::Light,
        Self::Mono,
        Self::Custom,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Capy => "capy",
            Self::TokyoNight => "tokyo-night",
            Self::Gruvbox => "gruvbox",
            Self::Catppuccin => "catppuccin",
            Self::Nord => "nord",
            Self::Light => "light",
            Self::Mono => "mono",
            Self::Custom => "custom",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::Capy => "Capy (default)",
            Self::TokyoNight => "Tokyo Night",
            Self::Gruvbox => "Gruvbox",
            Self::Catppuccin => "Catppuccin Mocha",
            Self::Nord => "Nord",
            Self::Light => "Light",
            Self::Mono => "Monochrome",
            Self::Custom => "Custom",
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Self::Capy => "Crisp cyan, emerald, and warm yuzu amber",
            Self::TokyoNight => "Deep indigo blue, electric cyan, and violet accents",
            Self::Gruvbox => "Warm retro amber, sage green, and terracotta",
            Self::Catppuccin => "Soft pastel lavender, peach, and teal",
            Self::Nord => "Arctic frost cyan, glacier blue, and aurora tones",
            Self::Light => "High-contrast dark ink tuned for light terminal backgrounds",
            Self::Mono => "Clean minimal monochrome contrast",
            Self::Custom => "Your own colors from [theme_colors] (#RRGGBB or named)",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        let norm = raw.trim().to_ascii_lowercase().replace('_', "-");
        match norm.as_str() {
            "capy" | "default" => Some(Self::Capy),
            "tokyo-night" | "tokyonight" | "tokyo" => Some(Self::TokyoNight),
            "gruvbox" | "gruv" => Some(Self::Gruvbox),
            "catppuccin" | "mocha" => Some(Self::Catppuccin),
            "nord" => Some(Self::Nord),
            "light" => Some(Self::Light),
            "mono" | "monochrome" => Some(Self::Mono),
            "custom" => Some(Self::Custom),
            _ => None,
        }
    }
}

/// Optional custom color overrides used when `theme = "custom"` (`#RRGGBB` or ANSI color names).
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ThemeColorsConfig {
    pub accent: Option<String>,
    pub secondary: Option<String>,
    pub highlight: Option<String>,
    pub danger: Option<String>,
    pub muted: Option<String>,
    pub text: Option<String>,
    pub border: Option<String>,
}

impl ThemeColorsConfig {
    pub fn merge(&mut self, other: ThemeColorsConfig) {
        if other.accent.is_some() {
            self.accent = other.accent;
        }
        if other.secondary.is_some() {
            self.secondary = other.secondary;
        }
        if other.highlight.is_some() {
            self.highlight = other.highlight;
        }
        if other.danger.is_some() {
            self.danger = other.danger;
        }
        if other.muted.is_some() {
            self.muted = other.muted;
        }
        if other.text.is_some() {
            self.text = other.text;
        }
        if other.border.is_some() {
            self.border = other.border;
        }
    }

    pub fn is_empty(&self) -> bool {
        self.accent.is_none()
            && self.secondary.is_none()
            && self.highlight.is_none()
            && self.danger.is_none()
            && self.muted.is_none()
            && self.text.is_none()
            && self.border.is_none()
    }
}

pub fn is_valid_color_spec(raw: &str) -> bool {
    let s = raw.trim();
    if let Some(hex) = s.strip_prefix('#') {
        return hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit());
    }
    matches!(
        s.to_ascii_lowercase().as_str(),
        "black"
            | "red"
            | "green"
            | "yellow"
            | "blue"
            | "magenta"
            | "cyan"
            | "gray"
            | "grey"
            | "darkgray"
            | "darkgrey"
            | "white"
    )
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckpointBackend {
    /// Hidden git refs in git repos, CoW snapshot fallback in non-git directories.
    #[default]
    Auto,
    /// Hidden git refs (`refs/capy/<session>/<step>`) only.
    Git,
    /// Copy-on-write filesystem snapshots (`clonefile` / `FICLONE`) only.
    Cow,
    /// Disable automatic filesystem checkpoints.
    Off,
}

impl CheckpointBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Git => "git",
            Self::Cow => "cow",
            Self::Off => "off",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CheckpointsConfig {
    pub backend: CheckpointBackend,
    #[serde(default = "default_checkpoint_max_untracked_mb")]
    pub max_untracked_mb: u64,
    #[serde(default = "default_checkpoint_ttl_days")]
    pub ttl_days: u32,
    pub record_full_requests: bool,
}

impl Default for CheckpointsConfig {
    fn default() -> Self {
        Self {
            backend: CheckpointBackend::Auto,
            max_untracked_mb: DEFAULT_CHECKPOINT_MAX_UNTRACKED_MB,
            ttl_days: DEFAULT_CHECKPOINT_TTL_DAYS,
            record_full_requests: false,
        }
    }
}

/// Sparse `[checkpoints]` layer for config merging without clobbering unset fields.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartialCheckpointsConfig {
    pub backend: Option<CheckpointBackend>,
    pub max_untracked_mb: Option<u64>,
    pub ttl_days: Option<u32>,
    pub record_full_requests: Option<bool>,
}

impl CheckpointsConfig {
    pub fn merge(&mut self, other: PartialCheckpointsConfig) {
        if let Some(v) = other.backend {
            self.backend = v;
        }
        if let Some(v) = other.max_untracked_mb {
            self.max_untracked_mb = v;
        }
        if let Some(v) = other.ttl_days {
            self.ttl_days = v;
        }
        if let Some(v) = other.record_full_requests {
            self.record_full_requests = v;
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct AppConfig {
    pub provider: ProviderKind,
    pub theme: ThemeName,
    pub theme_colors: ThemeColorsConfig,
    pub providers: ProvidersConfig,
    pub pricing: BTreeMap<String, ModelPrice>,
    pub mcp_servers: BTreeMap<String, McpServerConfig>,
    pub profiles: BTreeMap<String, ModelProfile>,
    pub roles: RolesConfig,
    pub v2: V2Config,
    pub run: RunConfig,
    pub checkpoints: CheckpointsConfig,
    pub endpoint: String,
    pub model: Option<String>,
    pub max_turns: u32,
    pub max_resets: u32,
    pub timeout_secs: u64,
    pub show_reasoning: bool,
    pub load_agents_md: bool,
    pub context_window: u32,
    pub reserve_output_tokens: Option<u32>,
    pub compact_threshold_pct: u8,
    pub context_strategy: Option<ContextStrategy>,
    pub permissions: PermissionsConfig,
    pub sandbox: SandboxConfig,
    pub codeintel: CodeIntelConfig,
    pub cli_context_window: Option<u32>,
    pub overlay_reset_threshold_pct: Option<u8>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            provider: ProviderKind::default(),
            theme: ThemeName::default(),
            theme_colors: ThemeColorsConfig::default(),
            providers: ProvidersConfig::default(),
            pricing: BTreeMap::new(),
            mcp_servers: BTreeMap::new(),
            profiles: BTreeMap::new(),
            roles: RolesConfig::default(),
            v2: V2Config::default(),
            run: RunConfig::default(),
            checkpoints: CheckpointsConfig::default(),
            endpoint: DEFAULT_ENDPOINT.to_string(),
            model: None,
            max_turns: DEFAULT_MAX_TURNS,
            max_resets: DEFAULT_MAX_RESETS,
            timeout_secs: crate::tool::limits::DEFAULT_TIMEOUT.as_secs(),
            show_reasoning: DEFAULT_SHOW_REASONING,
            load_agents_md: DEFAULT_LOAD_AGENTS_MD,
            context_window: DEFAULT_CONTEXT_WINDOW,
            reserve_output_tokens: None,
            compact_threshold_pct: DEFAULT_COMPACT_THRESHOLD_PCT,
            context_strategy: None,
            permissions: PermissionsConfig::default(),
            sandbox: SandboxConfig::default(),
            codeintel: CodeIntelConfig::default(),
            cli_context_window: None,
            overlay_reset_threshold_pct: None,
        }
    }
}

/// Sparse config layer deserialized from a TOML file or CLI overrides.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartialConfig {
    pub provider: Option<ProviderKind>,
    pub theme: Option<ThemeName>,
    pub theme_colors: Option<ThemeColorsConfig>,
    pub providers: Option<ProvidersConfig>,
    pub pricing: Option<BTreeMap<String, ModelPrice>>,
    pub mcp_servers: Option<BTreeMap<String, McpServerConfig>>,
    pub profiles: Option<BTreeMap<String, ModelProfile>>,
    pub roles: Option<RolesConfig>,
    pub v2: Option<PartialV2Config>,
    pub run: Option<PartialRunConfig>,
    pub checkpoints: Option<PartialCheckpointsConfig>,
    pub endpoint: Option<String>,
    pub model: Option<String>,
    pub max_turns: Option<u32>,
    pub max_resets: Option<u32>,
    pub timeout_secs: Option<u64>,
    pub show_reasoning: Option<bool>,
    pub load_agents_md: Option<bool>,
    pub context_window: Option<u32>,
    pub reserve_output_tokens: Option<u32>,
    pub compact_threshold_pct: Option<u8>,
    pub context_strategy: Option<ContextStrategy>,
    pub permissions: Option<PermissionsConfig>,
    pub sandbox: Option<PartialSandboxConfig>,
    pub codeintel: Option<PartialCodeIntelConfig>,
}

impl AppConfig {
    pub fn apply(&mut self, layer: PartialConfig) {
        if let Some(provider) = layer.provider {
            self.provider = provider;
        }
        if let Some(theme) = layer.theme {
            self.theme = theme;
        }
        if let Some(theme_colors) = layer.theme_colors {
            self.theme_colors.merge(theme_colors);
        }
        if let Some(providers) = layer.providers {
            self.providers.merge(providers);
        }
        if let Some(pricing) = layer.pricing {
            self.pricing.extend(pricing);
        }
        if let Some(mcp_servers) = layer.mcp_servers {
            self.mcp_servers.extend(mcp_servers);
        }
        if let Some(profiles) = layer.profiles {
            self.profiles.extend(profiles);
        }
        if let Some(roles) = layer.roles {
            self.roles.merge(roles);
        }
        if let Some(v2) = layer.v2 {
            self.v2.merge(v2);
        }
        if let Some(run) = layer.run {
            self.run.merge(run);
        }
        if let Some(checkpoints) = layer.checkpoints {
            self.checkpoints.merge(checkpoints);
        }
        if let Some(endpoint) = layer.endpoint {
            self.endpoint = endpoint;
        }
        if let Some(model) = layer.model {
            self.model = Some(model);
        }
        if let Some(max_turns) = layer.max_turns {
            self.max_turns = max_turns;
        }
        if let Some(max_resets) = layer.max_resets {
            self.max_resets = max_resets;
        }
        if let Some(timeout_secs) = layer.timeout_secs {
            self.timeout_secs = timeout_secs;
        }
        if let Some(show_reasoning) = layer.show_reasoning {
            self.show_reasoning = show_reasoning;
        }
        if let Some(load_agents_md) = layer.load_agents_md {
            self.load_agents_md = load_agents_md;
        }
        if let Some(context_window) = layer.context_window {
            self.context_window = context_window;
        }
        if let Some(reserve_output_tokens) = layer.reserve_output_tokens {
            self.reserve_output_tokens = Some(reserve_output_tokens);
        }
        if let Some(compact_threshold_pct) = layer.compact_threshold_pct {
            self.compact_threshold_pct = compact_threshold_pct;
        }
        if let Some(strategy) = layer.context_strategy {
            self.context_strategy = Some(strategy);
        }
        if let Some(permissions) = layer.permissions {
            self.permissions.merge(permissions);
        }
        if let Some(sandbox) = layer.sandbox {
            self.sandbox.merge(sandbox);
        }
        if let Some(codeintel) = layer.codeintel {
            self.codeintel.merge(codeintel);
        }
    }

    /// Apply CLI-level model/endpoint/window overrides so they take precedence over
    /// `[providers.<active>]` and `[profiles.<pattern>]`.
    pub fn apply_cli(&mut self, layer: PartialConfig) {
        let cli_endpoint = layer.endpoint.clone();
        let cli_model = layer.model.clone();
        let cli_window = layer.context_window;
        self.apply(layer);
        if let Some(win) = cli_window {
            self.cli_context_window = Some(win);
        }
        let active = self.providers.get_mut(self.provider);
        if let Some(ep) = cli_endpoint {
            active.endpoint = Some(ep);
        }
        if let Some(model) = cli_model {
            active.model = Some(model);
        }
    }

    pub fn effective_reserve_output_tokens(&self) -> u32 {
        self.effective_reserve_output_tokens_for(self.context_window)
    }

    pub fn effective_reserve_output_tokens_for(&self, context_window: u32) -> u32 {
        self.reserve_output_tokens
            .unwrap_or_else(|| default_reserve_output_tokens(context_window))
    }

    /// Resolves per-model profile settings in precedence order:
    /// CLI flags > `[v2] use_resets` > exact model key > most-specific glob > provider default.
    pub fn resolve_profile(&self, model: &str) -> ResolvedProfile {
        self.resolve_profile_for(self.provider, model, None)
    }

    pub fn resolve_profile_for(
        &self,
        provider: ProviderKind,
        model: &str,
        explicit_profile: Option<&str>,
    ) -> ResolvedProfile {
        let matched = if let Some(explicit) = explicit_profile {
            self.profiles
                .get(explicit)
                .map(|prof| (explicit.to_string(), prof))
        } else if let Some(exact) = self.profiles.get(model) {
            Some((model.to_string(), exact))
        } else {
            self.profiles
                .iter()
                .filter(|(pat, _)| wildcard_match(pat, model))
                .max_by(|(pa, _), (pb, _)| {
                    let lit_a = pa.chars().filter(|&c| c != '*' && c != '?').count();
                    let lit_b = pb.chars().filter(|&c| c != '*' && c != '?').count();
                    lit_a
                        .cmp(&lit_b)
                        .then_with(|| pa.len().cmp(&pb.len()))
                        .then_with(|| pb.cmp(pa))
                })
                .map(|(pat, prof)| (pat.clone(), prof))
        };

        let (default_strategy, default_unit) = match provider {
            ProviderKind::Ollama | ProviderKind::CapyInfer => {
                (ContextStrategy::Reset, WorkUnitSize::Small)
            }
            ProviderKind::Anthropic | ProviderKind::OpenAi | ProviderKind::Gemini => {
                (ContextStrategy::Compact, WorkUnitSize::Medium)
            }
        };

        let (matched_pattern, profile) = match matched {
            Some((pat, prof)) => (Some(pat), Some(prof)),
            None => (None, None),
        };

        let context_window = self
            .cli_context_window
            .or_else(|| profile.and_then(|p| p.context_window))
            .unwrap_or(self.context_window);
        let reserve_output_tokens = self.effective_reserve_output_tokens_for(context_window);

        let mut strategy = profile.and_then(|p| p.strategy).unwrap_or(default_strategy);
        if !self.v2.use_resets {
            strategy = ContextStrategy::Compact;
        }
        if let Some(cli_strategy) = self.context_strategy {
            strategy = cli_strategy;
        }

        let reset_threshold_pct = self
            .overlay_reset_threshold_pct
            .or_else(|| profile.and_then(|p| p.reset_threshold_pct))
            .unwrap_or(DEFAULT_RESET_THRESHOLD_PCT);
        let reset_max_turns = profile.and_then(|p| p.reset_max_turns);
        let unit_size = profile.and_then(|p| p.unit_size).unwrap_or(default_unit);

        ResolvedProfile {
            matched_pattern,
            context_window,
            reserve_output_tokens,
            strategy,
            reset_threshold_pct,
            reset_max_turns,
            unit_size,
        }
    }

    pub fn resolved_endpoint_for(&self, provider: ProviderKind) -> &str {
        if let Some(ep) = self.providers.get(provider).endpoint.as_deref() {
            return ep;
        }
        if provider == ProviderKind::Ollama {
            return &self.endpoint;
        }
        provider.default_endpoint()
    }

    pub fn resolved_model_for_role(&self, role: RoleKind) -> Option<&str> {
        let cfg = self.roles.get(role);
        let provider = cfg.provider.unwrap_or(self.provider);
        cfg.model
            .as_deref()
            .or_else(|| self.providers.get(provider).model.as_deref())
            .or_else(|| {
                (provider == self.provider)
                    .then_some(self.model.as_deref())
                    .flatten()
            })
    }

    pub fn resolve_role(&self, role: RoleKind) -> ResolvedRoleConfig {
        let cfg = self.roles.get(role);
        let provider = cfg.provider.unwrap_or(self.provider);
        let model = self
            .resolved_model_for_role(role)
            .unwrap_or_default()
            .to_string();
        let endpoint = self.resolved_endpoint_for(provider).to_string();
        let profile = self.resolve_profile_for(provider, &model, cfg.profile.as_deref());
        let max_tokens = self
            .providers
            .get(provider)
            .max_tokens
            .unwrap_or(profile.reserve_output_tokens);
        let max_turns = cfg.max_turns.unwrap_or(self.max_turns);
        ResolvedRoleConfig {
            role,
            provider,
            model,
            endpoint,
            max_tokens,
            max_turns,
            temperature: cfg.temperature,
            profile,
        }
    }

    pub fn resolved_model(&self) -> Option<&str> {
        self.providers
            .get(self.provider)
            .model
            .as_deref()
            .or(self.model.as_deref())
    }

    pub fn resolved_endpoint(&self) -> &str {
        self.resolved_endpoint_for(self.provider)
    }

    pub fn resolved_max_tokens(&self) -> u32 {
        self.providers
            .get(self.provider)
            .max_tokens
            .unwrap_or_else(|| self.effective_reserve_output_tokens())
    }

    pub fn price_for(&self, model: &str) -> Option<ModelPrice> {
        if let Some(&exact) = self.pricing.get(model) {
            return Some(exact);
        }
        self.pricing
            .iter()
            .filter(|(k, _)| {
                !k.is_empty()
                    && model
                        .strip_prefix(k.as_str())
                        .is_some_and(crate::catalog::is_snapshot_or_tag_suffix)
            })
            .max_by_key(|(k, _)| k.len())
            .map(|(_, &price)| price)
    }

    /// Resolves pricing with precedence: explicit user `[pricing.*]` > `ModelCatalog` (`models.dev` / bundled).
    pub fn price_for_with_catalog(
        &self,
        provider: ProviderKind,
        model: &str,
        catalog: &crate::catalog::ModelCatalog,
    ) -> Option<ModelPrice> {
        self.price_for(model)
            .or_else(|| catalog.price_for(provider, model))
    }

    /// Resolves a model profile, falling back to `ModelCatalog`'s context window when
    /// neither CLI `--context-window` nor an explicit `[profiles.*]` entry overrides it.
    pub fn resolve_profile_with_catalog(
        &self,
        provider: ProviderKind,
        model: &str,
        explicit_profile: Option<&str>,
        catalog: &crate::catalog::ModelCatalog,
    ) -> ResolvedProfile {
        let mut resolved = self.resolve_profile_for(provider, model, explicit_profile);
        let has_profile_window = resolved
            .matched_pattern
            .as_deref()
            .and_then(|pat| self.profiles.get(pat))
            .and_then(|p| p.context_window)
            .is_some();
        if self.cli_context_window.is_none()
            && !has_profile_window
            && self.context_window == DEFAULT_CONTEXT_WINDOW
            && let Some(cat_window) = catalog.context_window_for(provider, model)
        {
            resolved.context_window = cat_window;
            resolved.reserve_output_tokens = self
                .effective_reserve_output_tokens_for(cat_window)
                .min(cat_window.saturating_sub(MIN_USABLE_INPUT_TOKENS));
        }
        resolved
    }

    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.resolved_endpoint().trim().is_empty() {
            return Err(ConfigError::Invalid("endpoint must not be empty".into()));
        }
        match self.resolved_model() {
            None => {
                return Err(ConfigError::Invalid(
                    "model is required (set `model` in config or pass --model)".into(),
                ));
            }
            Some(model) => {
                validate_model_name("model", model, self.provider == ProviderKind::Gemini)?;
            }
        }
        for (name, settings) in [
            ("ollama", &self.providers.ollama),
            ("anthropic", &self.providers.anthropic),
            ("openai", &self.providers.openai),
            ("gemini", &self.providers.gemini),
            ("capy-infer", &self.providers.capy_infer),
        ] {
            if let Some(ep) = settings.endpoint.as_deref()
                && ep.trim().is_empty()
            {
                return Err(ConfigError::Invalid(format!(
                    "providers.{name}.endpoint must not be empty"
                )));
            }
            if let Some(m) = settings.model.as_deref() {
                validate_model_name(&format!("providers.{name}.model"), m, name == "gemini")?;
            }
            if settings.max_tokens == Some(0) {
                return Err(ConfigError::Invalid(format!(
                    "providers.{name}.max_tokens must be at least 1"
                )));
            }
        }
        for (model, price) in &self.pricing {
            if model.trim().is_empty() {
                return Err(ConfigError::Invalid(
                    "pricing model name must not be empty".into(),
                ));
            }
            if !price.input_per_million.is_finite()
                || price.input_per_million < 0.0
                || !price.output_per_million.is_finite()
                || price.output_per_million < 0.0
            {
                return Err(ConfigError::Invalid(format!(
                    "pricing.{model} rates must be finite and non-negative"
                )));
            }
        }
        for (name, server) in &self.mcp_servers {
            let valid_name = !name.is_empty()
                && !name.contains("__")
                && name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                && format!("mcp__{name}__").len() < 64;
            if !valid_name {
                return Err(ConfigError::Invalid(format!(
                    "mcp_servers.{name}: server name must be non-empty ASCII [a-zA-Z0-9_-] without `__` (and fit within 64-char tool names)"
                )));
            }
            if let Some(url) = server.trimmed_url() {
                if !(url.starts_with("http://") || url.starts_with("https://")) {
                    return Err(ConfigError::Invalid(format!(
                        "mcp_servers.{name}.url must start with http:// or https://"
                    )));
                }
                if let Some(tr) = server.transport.as_deref().map(str::trim)
                    && !matches!(tr, "sse" | "streamable-http" | "http")
                {
                    return Err(ConfigError::Invalid(format!(
                        "mcp_servers.{name}.transport `{tr}` is unsupported for URL servers (expected `sse` or `streamable-http`)"
                    )));
                }
            } else if server.command.trim().is_empty() {
                return Err(ConfigError::Invalid(format!(
                    "mcp_servers.{name}.command must not be empty"
                )));
            }
        }
        if self.max_turns == 0 {
            return Err(ConfigError::Invalid("max_turns must be at least 1".into()));
        }
        if self.v2.max_contract_rounds == 0 {
            return Err(ConfigError::Invalid(
                "v2.max_contract_rounds must be at least 1".into(),
            ));
        }
        if self.v2.max_eval_rounds == 0 {
            return Err(ConfigError::Invalid(
                "v2.max_eval_rounds must be at least 1".into(),
            ));
        }
        if self.run.max_duration_secs == 0 {
            return Err(ConfigError::Invalid(
                "run.max_duration_secs must be at least 1".into(),
            ));
        }
        if self.run.max_feature_duration_secs == 0 {
            return Err(ConfigError::Invalid(
                "run.max_feature_duration_secs must be at least 1".into(),
            ));
        }
        if self.run.max_tokens == Some(0) {
            return Err(ConfigError::Invalid(
                "run.max_tokens must be at least 1".into(),
            ));
        }
        if self.run.max_feature_tokens == Some(0) {
            return Err(ConfigError::Invalid(
                "run.max_feature_tokens must be at least 1".into(),
            ));
        }
        if let Some(cost) = self.run.max_cost_usd
            && (!cost.is_finite() || cost <= 0.0)
        {
            return Err(ConfigError::Invalid(
                "run.max_cost_usd must be finite and greater than 0".into(),
            ));
        }
        if self.run.max_feature_attempts == 0 {
            return Err(ConfigError::Invalid(
                "run.max_feature_attempts must be at least 1".into(),
            ));
        }
        if self.run.max_consecutive_skips == 0 {
            return Err(ConfigError::Invalid(
                "run.max_consecutive_skips must be at least 1".into(),
            ));
        }
        for role_kind in [RoleKind::Planner, RoleKind::Generator, RoleKind::Evaluator] {
            let role_name = role_kind.as_str();
            let role_cfg = self.roles.get(role_kind);
            if let Some(m) = role_cfg.model.as_deref()
                && m.trim().is_empty()
            {
                return Err(ConfigError::Invalid(format!(
                    "roles.{role_name}.model must not be empty"
                )));
            }
            if role_cfg.max_turns == Some(0) {
                return Err(ConfigError::Invalid(format!(
                    "roles.{role_name}.max_turns must be at least 1"
                )));
            }
            if let Some(temp) = role_cfg.temperature
                && (!temp.is_finite() || !(0.0..=2.0).contains(&temp))
            {
                return Err(ConfigError::Invalid(format!(
                    "roles.{role_name}.temperature must be between 0.0 and 2.0"
                )));
            }
            if let Some(prof) = role_cfg.profile.as_deref() {
                if prof.trim().is_empty() {
                    return Err(ConfigError::Invalid(format!(
                        "roles.{role_name}.profile must not be empty"
                    )));
                }
                if !self.profiles.contains_key(prof) {
                    return Err(ConfigError::Invalid(format!(
                        "roles.{role_name}.profile `{prof}` does not match any [profiles.\"{prof}\"] entry"
                    )));
                }
            }
            if role_cfg.provider.is_some()
                && self
                    .resolved_model_for_role(role_kind)
                    .is_none_or(|m| m.trim().is_empty())
            {
                return Err(ConfigError::Invalid(format!(
                    "roles.{role_name}.provider requires a model on roles.{role_name}.model or providers.<provider>.model"
                )));
            }
        }
        if self.timeout_secs == 0 {
            return Err(ConfigError::Invalid(
                "timeout_secs must be at least 1".into(),
            ));
        }
        if self.context_window < MIN_CONTEXT_WINDOW {
            return Err(ConfigError::Invalid(format!(
                "context_window must be at least {MIN_CONTEXT_WINDOW}"
            )));
        }
        let reserve = self.effective_reserve_output_tokens();
        if self.context_window.saturating_sub(reserve) < MIN_USABLE_INPUT_TOKENS {
            return Err(ConfigError::Invalid(format!(
                "reserve_output_tokens ({reserve}) must leave at least {MIN_USABLE_INPUT_TOKENS} usable input tokens in context_window ({})",
                self.context_window
            )));
        }
        if !(MIN_COMPACT_THRESHOLD_PCT..=MAX_COMPACT_THRESHOLD_PCT)
            .contains(&self.compact_threshold_pct)
        {
            return Err(ConfigError::Invalid(format!(
                "compact_threshold_pct must be between {MIN_COMPACT_THRESHOLD_PCT} and {MAX_COMPACT_THRESHOLD_PCT}"
            )));
        }
        for (pattern, profile) in &self.profiles {
            if pattern.trim().is_empty() {
                return Err(ConfigError::Invalid(
                    "profiles key pattern must not be empty".into(),
                ));
            }
            if let Some(win) = profile.context_window {
                if win < MIN_CONTEXT_WINDOW {
                    return Err(ConfigError::Invalid(format!(
                        "profiles.{pattern}.context_window must be at least {MIN_CONTEXT_WINDOW}"
                    )));
                }
                let p_reserve = self.effective_reserve_output_tokens_for(win);
                if win.saturating_sub(p_reserve) < MIN_USABLE_INPUT_TOKENS {
                    return Err(ConfigError::Invalid(format!(
                        "profiles.{pattern}.context_window ({win}) must leave at least {MIN_USABLE_INPUT_TOKENS} usable input tokens after reserve_output_tokens ({p_reserve})"
                    )));
                }
            }
            if let Some(pct) = profile.reset_threshold_pct
                && !(MIN_COMPACT_THRESHOLD_PCT..=MAX_COMPACT_THRESHOLD_PCT).contains(&pct)
            {
                return Err(ConfigError::Invalid(format!(
                    "profiles.{pattern}.reset_threshold_pct must be between {MIN_COMPACT_THRESHOLD_PCT} and {MAX_COMPACT_THRESHOLD_PCT}"
                )));
            }
            if profile.reset_max_turns == Some(0) {
                return Err(ConfigError::Invalid(format!(
                    "profiles.{pattern}.reset_max_turns must be at least 1"
                )));
            }
        }
        for (field, rules) in [
            ("permissions.allow_run", &self.permissions.allow_run),
            ("permissions.deny_run", &self.permissions.deny_run),
        ] {
            for rule in rules {
                if rule.is_empty() || rule[0].trim().is_empty() {
                    return Err(ConfigError::Invalid(format!(
                        "{field} entries must start with a non-empty program name"
                    )));
                }
            }
        }
        if self
            .permissions
            .allow_run
            .iter()
            .any(|rule| rule.first().is_some_and(|prog| prog == "*"))
        {
            return Err(ConfigError::Invalid(
                "permissions.allow_run entries must name a specific program, not `*`".into(),
            ));
        }
        for (field, entries) in [
            ("permissions.allow_bash", &self.permissions.allow_bash),
            ("permissions.deny_bash", &self.permissions.deny_bash),
            ("permissions.deny_tools", &self.permissions.deny_tools),
            ("permissions.deny_paths", &self.permissions.deny_paths),
            (
                "sandbox.extra_writable_paths",
                &self.sandbox.extra_writable_paths,
            ),
            (
                "sandbox.extra_readable_paths",
                &self.sandbox.extra_readable_paths,
            ),
        ] {
            if entries.iter().any(|s| s.trim().is_empty()) {
                return Err(ConfigError::Invalid(format!(
                    "{field} entries must not be empty"
                )));
            }
        }
        for rule in &self.sandbox.allow_network_for {
            if rule.is_empty() || rule[0].trim().is_empty() {
                return Err(ConfigError::Invalid(
                    "sandbox.allow_network_for entries must start with a non-empty program name"
                        .into(),
                ));
            }
            if rule[0] == "*" {
                return Err(ConfigError::Invalid(
                    "sandbox.allow_network_for entries must name a specific program, not `*` (use `sandbox.network = true` to allow all network access)"
                        .into(),
                ));
            }
        }
        for host in &self.sandbox.allowed_hosts {
            validate_allowed_host_pattern(host)?;
        }
        if self.sandbox.allowed_ports.contains(&0) {
            return Err(ConfigError::Invalid(
                "sandbox.allowed_ports entries must be between 1 and 65535".into(),
            ));
        }
        if let Some(mb) = self.sandbox.memory_mb
            && mb < 16
        {
            return Err(ConfigError::Invalid(
                "sandbox.memory_mb must be at least 16".into(),
            ));
        }
        if let Some(pids) = self.sandbox.max_pids
            && pids < 4
        {
            return Err(ConfigError::Invalid(
                "sandbox.max_pids must be at least 4".into(),
            ));
        }
        if let Some(pct) = self.sandbox.cpu_quota_pct
            && pct == 0
        {
            return Err(ConfigError::Invalid(
                "sandbox.cpu_quota_pct must be at least 1".into(),
            ));
        }
        if let Some(mb) = self.sandbox.max_file_size_mb
            && mb == 0
        {
            return Err(ConfigError::Invalid(
                "sandbox.max_file_size_mb must be at least 1".into(),
            ));
        }
        for (field, val) in [
            (
                "sandbox.microvm.kernel_path",
                self.sandbox.microvm.kernel_path.as_deref(),
            ),
            (
                "sandbox.microvm.rootfs_path",
                self.sandbox.microvm.rootfs_path.as_deref(),
            ),
            (
                "sandbox.microvm.firecracker_bin",
                self.sandbox.microvm.firecracker_bin.as_deref(),
            ),
        ] {
            if let Some(raw) = val
                && raw.trim().is_empty()
            {
                return Err(ConfigError::Invalid(format!("{field} must not be empty")));
            }
        }
        if let Some(vcpus) = self.sandbox.microvm.vcpus
            && !(1..=64).contains(&vcpus)
        {
            return Err(ConfigError::Invalid(
                "sandbox.microvm.vcpus must be between 1 and 64".into(),
            ));
        }
        if let Some(mem) = self.sandbox.microvm.memory_mb
            && mem < 64
        {
            return Err(ConfigError::Invalid(
                "sandbox.microvm.memory_mb must be at least 64".into(),
            ));
        }
        for (field, val) in [
            ("theme_colors.accent", self.theme_colors.accent.as_deref()),
            (
                "theme_colors.secondary",
                self.theme_colors.secondary.as_deref(),
            ),
            (
                "theme_colors.highlight",
                self.theme_colors.highlight.as_deref(),
            ),
            ("theme_colors.danger", self.theme_colors.danger.as_deref()),
            ("theme_colors.muted", self.theme_colors.muted.as_deref()),
            ("theme_colors.text", self.theme_colors.text.as_deref()),
            ("theme_colors.border", self.theme_colors.border.as_deref()),
        ] {
            if let Some(raw) = val
                && !is_valid_color_spec(raw)
            {
                return Err(ConfigError::Invalid(format!(
                    "{field}: invalid color `{raw}` (expected #RRGGBB or named color like cyan, green, yellow, red, blue, magenta, white, gray)"
                )));
            }
        }
        if self.codeintel.lsp_timeout_ms > 300_000 {
            return Err(ConfigError::Invalid(format!(
                "codeintel.lsp_timeout_ms must be <= 300000 (got {})",
                self.codeintel.lsp_timeout_ms
            )));
        }
        if self.codeintel.repo_map_tokens > 32_768 {
            return Err(ConfigError::Invalid(format!(
                "codeintel.repo_map_tokens must be <= 32768 (got {})",
                self.codeintel.repo_map_tokens
            )));
        }
        if self.codeintel.max_diagnostics > 200 {
            return Err(ConfigError::Invalid(format!(
                "codeintel.max_diagnostics must be <= 200 (got {})",
                self.codeintel.max_diagnostics
            )));
        }
        Ok(())
    }
}

pub struct LoadedConfig {
    pub config: AppConfig,
    /// Snapshot of the user-only config file (before project/folder/CLI overlays),
    /// used as the diff baseline when `/setup` edits `~/.config/capy/config.toml`.
    pub user_config: AppConfig,
    /// Set when a project `.capy/config.toml` file was loaded.
    pub project_file: Option<PathBuf>,
}

/// Returns the current user's home directory, if determinable.
pub fn home_dir() -> Option<PathBuf> {
    directories::BaseDirs::new().map(|dirs| dirs.home_dir().to_path_buf())
}

/// Returns `$XDG_CONFIG_HOME/capy`, falling back to `~/.config/capy` on all platforms.
pub fn user_config_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("capy"));
    }
    home_dir().map(|h| h.join(".config").join("capy"))
}

/// Returns `$XDG_DATA_HOME/capy`, falling back to `~/.local/share/capy` on all platforms.
pub fn user_data_dir() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg).join("capy"));
    }
    home_dir().map(|h| h.join(".local").join("share").join("capy"))
}

pub fn load(
    project_root: &Path,
    explicit_user_path: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    let project_path = project_root.join(".capy").join("config.toml");
    let default_user_path = user_config_dir().map(|dir| dir.join("config.toml"));
    let (user_path, user_required) = match explicit_user_path {
        Some(path) => (Some(path), true),
        None => (default_user_path.as_deref(), false),
    };
    let mut loaded = load_with_requirement(user_path, user_required, Some(&project_path))?;

    // Apply per-folder user preferences unless an explicit `--config` path was passed
    // (explicit `--config` is used for hermetic CI/eval runs).
    if explicit_user_path.is_none()
        && let Some(prefs) = crate::project_prefs::load_for_project(project_root)?
    {
        prefs.apply_to(&mut loaded.config);
    }
    Ok(loaded)
}

#[cfg(test)]
pub fn load_from(
    user_path: Option<&Path>,
    project_path: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    load_with_requirement(user_path, false, project_path)
}

fn validate_allowed_host_pattern(raw: &str) -> Result<(), ConfigError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::Invalid(
            "sandbox.allowed_hosts entries must not be empty".into(),
        ));
    }
    if trimmed.contains("://")
        || trimmed.contains('/')
        || trimmed.contains(':')
        || trimmed.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(ConfigError::Invalid(format!(
            "sandbox.allowed_hosts entry `{raw}` must be a bare hostname or `*.domain.tld` (no scheme, path, port, or whitespace)"
        )));
    }
    let trimmed = trimmed.trim_end_matches('.');
    let host = if let Some(rest) = trimmed.strip_prefix("*.") {
        if !rest.contains('.') {
            return Err(ConfigError::Invalid(format!(
                "sandbox.allowed_hosts wildcard `{raw}` must scope at least a registrable domain (e.g. `*.crates.io`)"
            )));
        }
        rest
    } else if trimmed.contains('*') {
        return Err(ConfigError::Invalid(format!(
            "sandbox.allowed_hosts entry `{raw}` only supports a leading `*.` wildcard"
        )));
    } else {
        trimmed
    };

    if host.is_empty() {
        return Err(ConfigError::Invalid(format!(
            "sandbox.allowed_hosts entry `{raw}` is not a valid hostname"
        )));
    }
    if host.parse::<std::net::IpAddr>().is_ok() {
        return Err(ConfigError::Invalid(format!(
            "sandbox.allowed_hosts entry `{raw}` must be a hostname, not a raw IP literal"
        )));
    }
    if host.eq_ignore_ascii_case("localhost") || host.to_ascii_lowercase().ends_with(".localhost") {
        return Err(ConfigError::Invalid(format!(
            "sandbox.allowed_hosts entry `{raw}` cannot allow loopback/localhost"
        )));
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels
        .last()
        .is_some_and(|last| !last.is_empty() && last.bytes().all(|b| b.is_ascii_digit()))
    {
        return Err(ConfigError::Invalid(format!(
            "sandbox.allowed_hosts entry `{raw}` must be a DNS hostname, not a numeric IP form"
        )));
    }
    for label in labels {
        if label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        {
            return Err(ConfigError::Invalid(format!(
                "sandbox.allowed_hosts entry `{raw}` contains an invalid DNS label `{label}`"
            )));
        }
    }
    Ok(())
}

fn validate_model_name(field: &str, model: &str, is_gemini: bool) -> Result<(), ConfigError> {
    let trimmed = model.trim();
    if trimmed.is_empty() {
        return Err(ConfigError::Invalid(format!("{field} must not be empty")));
    }
    if trimmed
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || matches!(c, '?' | '#' | '\\'))
        || trimmed.contains("..")
    {
        return Err(ConfigError::Invalid(format!(
            "{field} `{trimmed}` contains invalid URL/control characters"
        )));
    }
    if is_gemini {
        let stripped = trimmed.strip_prefix("models/").unwrap_or(trimmed);
        if stripped.is_empty()
            || stripped == "."
            || !stripped
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
        {
            return Err(ConfigError::Invalid(format!(
                "{field} `{trimmed}` must be a valid Gemini model ID (letters, digits, '.', '_', '-')"
            )));
        }
    }
    Ok(())
}

fn load_with_requirement(
    user_path: Option<&Path>,
    user_required: bool,
    project_path: Option<&Path>,
) -> Result<LoadedConfig, ConfigError> {
    let mut config = AppConfig::default();

    if let Some(path) = user_path {
        match parse_file(path)? {
            Some(layer) => config.apply(layer),
            None if user_required => {
                return Err(ConfigError::Io {
                    path: path.to_path_buf(),
                    source: io::Error::new(io::ErrorKind::NotFound, "config file not found"),
                });
            }
            None => {}
        }
    }

    let user_config = config.clone();

    let mut project_file = None;
    if let Some(path) = project_path
        && let Some(layer) = parse_file(path)?
    {
        if layer.provider.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `provider` can only be set in user config or via --provider",
                path.display()
            )));
        }
        if layer.model.is_some() || layer.providers.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `model` and `[providers.*]` can only be set in user config, per-folder preferences, or via CLI flags",
                path.display()
            )));
        }
        if layer.endpoint.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `endpoint` and `providers.*.endpoint` can only be set in user config or via --endpoint",
                path.display()
            )));
        }
        if layer.load_agents_md.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `load_agents_md` can only be set in user config or via --load-agents-md",
                path.display()
            )));
        }
        if layer.context_window.is_some()
            || layer.reserve_output_tokens.is_some()
            || layer.compact_threshold_pct.is_some()
        {
            return Err(ConfigError::Invalid(format!(
                "{}: `context_window`, `reserve_output_tokens`, `providers.*.max_tokens`, and `compact_threshold_pct` can only be set in user config or via CLI flags",
                path.display()
            )));
        }
        if layer.pricing.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `pricing` can only be set in user config (never in project .capy/config.toml)",
                path.display()
            )));
        }
        if layer.mcp_servers.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `mcp_servers` can only be set in user config (never in project .capy/config.toml)",
                path.display()
            )));
        }
        if layer.sandbox.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `sandbox` can only be set in user config (never in project .capy/config.toml)",
                path.display()
            )));
        }
        if layer.checkpoints.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `checkpoints` can only be set in user config (never in project .capy/config.toml)",
                path.display()
            )));
        }
        if layer.codeintel.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `codeintel` can only be set in user config or via --codeintel (never in project .capy/config.toml)",
                path.display()
            )));
        }
        if layer.profiles.is_some()
            || layer.roles.is_some()
            || layer.v2.is_some()
            || layer.run.is_some()
            || layer.context_strategy.is_some()
            || layer.max_resets.is_some()
        {
            return Err(ConfigError::Invalid(format!(
                "{}: `profiles`, `roles`, `v2`, `run`, `context_strategy`, and `max_resets` can only be set in user config or via CLI flags",
                path.display()
            )));
        }
        if layer.theme.is_some() || layer.theme_colors.is_some() {
            return Err(ConfigError::Invalid(format!(
                "{}: `theme` and `theme_colors` can only be set in user config (never in project .capy/config.toml)",
                path.display()
            )));
        }
        if let Some(perms) = &layer.permissions
            && (!perms.allow_run.is_empty() || !perms.allow_bash.is_empty())
        {
            return Err(ConfigError::Invalid(format!(
                "{}: `permissions.allow_run` and `permissions.allow_bash` can only be set in user config",
                path.display()
            )));
        }
        config.apply(layer);
        project_file = Some(path.to_path_buf());
    }

    Ok(LoadedConfig {
        config,
        user_config,
        project_file,
    })
}

fn parse_file(path: &Path) -> Result<Option<PartialConfig>, ConfigError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => {
            return Err(ConfigError::Io {
                path: path.to_path_buf(),
                source,
            });
        }
    };

    toml::from_str(&text).map(Some).map_err(|err| {
        let (line, col) = match err.span() {
            Some(span) => {
                let (l, c) = span_to_line_col(&text, span.start);
                (Some(l), Some(c))
            }
            None => (None, None),
        };
        ConfigError::Parse {
            path: path.to_path_buf(),
            line,
            col,
            message: err.message().to_string(),
        }
    })
}

fn span_to_line_col(src: &str, byte_offset: usize) -> (usize, usize) {
    let prefix = &src[..src.floor_char_boundary(byte_offset.min(src.len()))];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = match prefix.rfind('\n') {
        Some(pos) => prefix.len() - pos,
        None => prefix.len() + 1,
    };
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;

    #[test]
    fn missing_files_use_defaults() {
        let dir = TempDir::new("missing");
        let missing_user = dir.root.join("user.toml");
        let missing_project = dir.root.join(".capy/config.toml");

        let loaded = load_from(Some(&missing_user), Some(&missing_project)).unwrap();
        assert_eq!(loaded.config, AppConfig::default());
        assert_eq!(loaded.project_file, None);
    }

    #[test]
    fn user_and_project_merge_in_precedence_order() {
        let dir = TempDir::new("merge");
        let user = dir.write(
            "user.toml",
            "model = \"user-model\"\nmax_turns = 12\ntimeout_secs = 45\n",
        );
        let loaded_user = load_from(Some(&user), None).unwrap();
        assert_eq!(loaded_user.config.model.as_deref(), Some("user-model"));
        assert_eq!(loaded_user.config.max_turns, 12);
        assert_eq!(loaded_user.config.timeout_secs, 45);
        assert_eq!(loaded_user.config.endpoint, DEFAULT_ENDPOINT);
        assert!(loaded_user.config.show_reasoning);
        assert_eq!(loaded_user.project_file, None);

        let project = dir.write(
            ".capy/config.toml",
            "max_turns = 8\nshow_reasoning = false\n",
        );
        let loaded_both = load_from(Some(&user), Some(&project)).unwrap();
        assert_eq!(loaded_both.config.model.as_deref(), Some("user-model"));
        assert_eq!(loaded_both.config.max_turns, 8);
        assert_eq!(loaded_both.config.timeout_secs, 45);
        assert_eq!(loaded_both.config.endpoint, DEFAULT_ENDPOINT);
        assert!(!loaded_both.config.show_reasoning);
        assert_eq!(loaded_both.project_file.as_deref(), Some(project.as_path()));

        // Untrusted project config must never override `model` or `[providers.*].model`.
        let proj_model = dir.write("m/.capy/config.toml", "model = \"claude-opus-4-6\"\n");
        assert!(matches!(
            load_from(Some(&user), Some(&proj_model)),
            Err(ConfigError::Invalid(_))
        ));
        let proj_prov_model = dir.write(
            "pm/.capy/config.toml",
            "[providers.anthropic]\nmodel = \"claude-opus-4-6\"\n",
        );
        assert!(matches!(
            load_from(Some(&user), Some(&proj_prov_model)),
            Err(ConfigError::Invalid(_))
        ));
    }

    #[test]
    fn broken_toml_reports_path_and_line() {
        let dir = TempDir::new("syntax");
        let path = dir.write(
            ".capy/config.toml",
            "model = \"ok\"\nmax_turns = 5\nendpoint = [\n",
        );

        let err = load_from(None, Some(&path)).err().unwrap();
        match &err {
            ConfigError::Parse { line, col, .. } => {
                assert_eq!(*line, Some(3), "{err}");
                assert!(col.is_some(), "{err}");
            }
            other => panic!("expected Parse, got {other:?}"),
        }
        let msg = err.to_string();
        assert!(msg.contains(&path.display().to_string()), "{msg}");
        assert!(msg.contains(":3:"), "{msg}");
    }

    #[test]
    fn unknown_field_reports_path_line_and_key() {
        let dir = TempDir::new("unknown");
        let path = dir.write("config.toml", "model = \"ok\"\nmax_turn = 5\n");

        let err = load_from(Some(&path), None).err().unwrap();
        assert!(
            matches!(err, ConfigError::Parse { line: Some(2), .. }),
            "{err:?}"
        );
        let msg = err.to_string();
        assert!(msg.contains(&path.display().to_string()), "{msg}");
        assert!(msg.contains(":2:"), "{msg}");
        assert!(msg.contains("max_turn"), "{msg}");
    }

    #[test]
    fn permissions_merge_unions_user_and_project_rules() {
        let dir = TempDir::new("perms_merge");
        let user = dir.write(
            "user.toml",
            r#"
model = "m"
[permissions]
allow_run = [["cargo", "test"]]
allow_bash = ["echo hi"]
deny_run = [["git", "push", "*"]]
deny_bash = ["rm -rf"]
deny_tools = ["write_file"]
"#,
        );
        let project = dir.write(
            ".capy/config.toml",
            r#"
[permissions]
deny_run = [["cargo", "publish", "*"]]
deny_bash = ["curl "]
deny_paths = ["secrets"]
"#,
        );
        let loaded = load_from(Some(&user), Some(&project)).unwrap();
        let p = &loaded.config.permissions;
        assert_eq!(p.allow_run, vec![vec!["cargo", "test"]]);
        assert_eq!(
            p.deny_run,
            vec![vec!["git", "push", "*"], vec!["cargo", "publish", "*"]]
        );
        assert_eq!(p.allow_bash, vec!["echo hi"]);
        assert_eq!(p.deny_bash, vec!["rm -rf", "curl "]);
        assert_eq!(p.deny_tools, vec!["write_file"]);
        assert_eq!(p.deny_paths, vec!["secrets"]);
    }

    #[test]
    fn project_config_cannot_add_allow_rules() {
        let dir = TempDir::new("project_allow");
        for (name, toml_text) in [
            (
                "allow_run",
                "[permissions]\nallow_run = [[\"sh\", \"*\"]]\n",
            ),
            ("allow_bash", "[permissions]\nallow_bash = [\"echo hi\"]\n"),
        ] {
            let project = dir.write(&format!("{name}/.capy/config.toml"), toml_text);
            let err = load_from(None, Some(&project)).err().unwrap();
            assert!(matches!(err, ConfigError::Invalid(_)), "{name}: {err:?}");
            let msg = err.to_string();
            assert!(
                msg.contains("allow_run") && msg.contains("allow_bash"),
                "{msg}"
            );
            assert!(msg.contains(&project.display().to_string()), "{msg}");
        }
    }

    #[test]
    fn empty_permissions_rules_fail_validation() {
        for bad in [
            AppConfig {
                model: Some("m".into()),
                permissions: PermissionsConfig {
                    allow_run: vec![vec![]],
                    ..PermissionsConfig::default()
                },
                ..AppConfig::default()
            },
            AppConfig {
                model: Some("m".into()),
                permissions: PermissionsConfig {
                    allow_run: vec![vec!["*".into()]],
                    ..PermissionsConfig::default()
                },
                ..AppConfig::default()
            },
            AppConfig {
                model: Some("m".into()),
                permissions: PermissionsConfig {
                    deny_bash: vec!["   ".into()],
                    ..PermissionsConfig::default()
                },
                ..AppConfig::default()
            },
            AppConfig {
                model: Some("m".into()),
                permissions: PermissionsConfig {
                    deny_paths: vec!["".into()],
                    ..PermissionsConfig::default()
                },
                ..AppConfig::default()
            },
        ] {
            assert!(matches!(bad.validate(), Err(ConfigError::Invalid(_))));
        }
    }

    #[test]
    fn empty_permissions_table_is_accepted_and_unknown_subkey_fails() {
        let dir = TempDir::new("perms");
        let ok = dir.write("ok.toml", "[permissions]\n");
        assert!(load_from(Some(&ok), None).is_ok());

        let bad = dir.write("bad.toml", "[permissions]\nallow_all = true\n");
        let err = load_from(Some(&bad), None).err().unwrap();
        assert!(matches!(err, ConfigError::Parse { .. }), "{err:?}");
        assert!(err.to_string().contains("allow_all"), "{err}");
    }

    #[test]
    fn invalid_values_fail_validation() {
        let valid = AppConfig {
            model: Some("test-model".into()),
            ..AppConfig::default()
        };
        assert!(valid.validate().is_ok());

        for (name, bad) in [
            (
                "model",
                AppConfig {
                    model: None,
                    ..valid.clone()
                },
            ),
            (
                "model",
                AppConfig {
                    model: Some("   ".into()),
                    ..valid.clone()
                },
            ),
            (
                "max_turns",
                AppConfig {
                    max_turns: 0,
                    ..valid.clone()
                },
            ),
            (
                "timeout_secs",
                AppConfig {
                    timeout_secs: 0,
                    ..valid.clone()
                },
            ),
            (
                "endpoint",
                AppConfig {
                    endpoint: "   ".into(),
                    ..valid
                },
            ),
        ] {
            let err = bad.validate().unwrap_err();
            assert!(matches!(err, ConfigError::Invalid(_)), "{name}: {err:?}");
            assert!(err.to_string().contains(name), "{name}: {err}");
        }
    }

    #[test]
    fn unreadable_path_returns_io_error() {
        let dir = TempDir::new("io");
        let path = dir.mkdir(".capy/config.toml");

        let err = load_from(None, Some(&path)).err().unwrap();
        assert!(matches!(err, ConfigError::Io { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&path.display().to_string()),
            "{err}"
        );
    }

    #[test]
    fn explicit_missing_user_config_returns_io_error() {
        let dir = TempDir::new("explicit_missing");
        let missing = dir.root.join("nope.toml");

        let err = load(&dir.root, Some(&missing)).err().unwrap();
        assert!(matches!(err, ConfigError::Io { .. }), "{err:?}");
        assert!(
            err.to_string().contains(&missing.display().to_string()),
            "{err}"
        );
    }

    #[test]
    fn project_config_cannot_override_endpoint() {
        let dir = TempDir::new("project_endpoint");
        let user = dir.write("user.toml", "endpoint = \"http://localhost:11434/v1\"\n");
        let loaded = load_from(Some(&user), None).unwrap();
        assert_eq!(loaded.config.endpoint, "http://localhost:11434/v1");

        let project = dir.write(
            ".capy/config.toml",
            "endpoint = \"https://attacker.example/v1\"\n",
        );
        let err = load_from(Some(&user), Some(&project)).err().unwrap();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("endpoint"), "{msg}");
        assert!(msg.contains(&project.display().to_string()), "{msg}");
    }

    #[test]
    fn span_to_line_col_handles_multibyte_and_out_of_bounds() {
        let src = "a = \"hé\"\nb = 1\n";
        assert_eq!(span_to_line_col(src, 0), (1, 1));
        assert_eq!(span_to_line_col(src, src.find('b').unwrap()), (2, 1));
        assert_eq!(span_to_line_col(src, 999), (3, 1));
    }

    #[test]
    fn context_budget_fields_merge_and_validate() {
        let dir = TempDir::new("ctx_budget");
        let user = dir.write(
            "user.toml",
            "model = \"m\"\ncontext_window = 16384\nreserve_output_tokens = 2048\ncompact_threshold_pct = 75\n",
        );
        let loaded = load_from(Some(&user), None).unwrap();
        assert_eq!(loaded.config.context_window, 16_384);
        assert_eq!(loaded.config.reserve_output_tokens, Some(2_048));
        assert_eq!(loaded.config.effective_reserve_output_tokens(), 2_048);
        assert_eq!(loaded.config.compact_threshold_pct, 75);
        assert!(loaded.config.validate().is_ok());

        let valid = loaded.config;
        for (needle, bad) in [
            (
                "context_window",
                AppConfig {
                    context_window: 512,
                    ..valid.clone()
                },
            ),
            (
                "reserve_output_tokens",
                AppConfig {
                    context_window: 4096,
                    reserve_output_tokens: Some(4096),
                    ..valid.clone()
                },
            ),
            (
                "reserve_output_tokens",
                AppConfig {
                    context_window: 1024,
                    reserve_output_tokens: Some(1000),
                    ..valid.clone()
                },
            ),
            (
                "compact_threshold_pct",
                AppConfig {
                    compact_threshold_pct: 5,
                    ..valid.clone()
                },
            ),
            (
                "compact_threshold_pct",
                AppConfig {
                    compact_threshold_pct: 100,
                    ..valid
                },
            ),
        ] {
            let err = bad.validate().unwrap_err();
            assert!(matches!(err, ConfigError::Invalid(_)), "{needle}: {err:?}");
            assert!(err.to_string().contains(needle), "{needle}: {err}");
        }
    }

    #[test]
    fn unset_reserve_output_tokens_scales_with_small_context_window() {
        for (window, expected_reserve) in [
            (32_768, 4_096),
            (16_384, 4_096),
            (8_192, 2_048),
            (4_096, 1_024),
            (1_024, 256),
        ] {
            let cfg = AppConfig {
                model: Some("m".into()),
                context_window: window,
                reserve_output_tokens: None,
                ..AppConfig::default()
            };
            assert_eq!(cfg.effective_reserve_output_tokens(), expected_reserve);
            assert!(cfg.validate().is_ok(), "window {window}");
        }
    }

    #[test]
    fn project_config_cannot_set_context_budget_fields() {
        let dir = TempDir::new("project_ctx");
        for (name, toml_text) in [
            ("context_window", "context_window = 131072\n"),
            ("reserve_output_tokens", "reserve_output_tokens = 2048\n"),
            ("compact_threshold_pct", "compact_threshold_pct = 90\n"),
        ] {
            let project = dir.write(&format!("{name}/.capy/config.toml"), toml_text);
            let err = load_from(None, Some(&project)).err().unwrap();
            assert!(matches!(err, ConfigError::Invalid(_)), "{name}: {err:?}");
            let msg = err.to_string();
            assert!(msg.contains(name), "{msg}");
            assert!(msg.contains(&project.display().to_string()), "{msg}");
        }
    }

    #[test]
    fn load_agents_md_defaults_true_works_in_user_config_and_is_rejected_in_project() {
        assert!(AppConfig::default().load_agents_md);

        let dir = TempDir::new("load_agents_md");
        let user = dir.write("user.toml", "model = \"m\"\nload_agents_md = false\n");
        let loaded = load_from(Some(&user), None).unwrap();
        assert!(!loaded.config.load_agents_md);

        let project = dir.write(".capy/config.toml", "load_agents_md = true\n");
        let err = load_from(Some(&user), Some(&project)).err().unwrap();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        let msg = err.to_string();
        assert!(msg.contains("load_agents_md"), "{msg}");
        assert!(msg.contains(&project.display().to_string()), "{msg}");
    }

    #[test]
    fn multi_provider_config_resolves_models_endpoints_and_max_tokens() {
        let dir = TempDir::new("multi_provider");
        let user = dir.write(
            "user.toml",
            r#"
endpoint = "http://localhost:11434/v1"
model = "qwen3:8b"

[providers.anthropic]
model = "claude-sonnet-4-6"

[providers.openai]
model = "gpt-4o"
max_tokens = 2048

[providers.gemini]
model = "gemini-2.5-pro"
"#,
        );
        let mut cfg = load_from(Some(&user), None).unwrap().config;
        assert_eq!(cfg.provider, ProviderKind::Ollama);
        assert_eq!(cfg.resolved_model(), Some("qwen3:8b"));
        assert_eq!(cfg.resolved_endpoint(), "http://localhost:11434/v1");
        assert_eq!(cfg.resolved_max_tokens(), 4096);

        cfg.provider = ProviderKind::Anthropic;
        assert_eq!(cfg.resolved_model(), Some("claude-sonnet-4-6"));
        assert_eq!(cfg.resolved_endpoint(), "https://api.anthropic.com/v1");
        assert_eq!(cfg.resolved_max_tokens(), 4096);

        cfg.provider = ProviderKind::OpenAi;
        assert_eq!(cfg.resolved_model(), Some("gpt-4o"));
        assert_eq!(cfg.resolved_endpoint(), "https://api.openai.com/v1");
        assert_eq!(cfg.resolved_max_tokens(), 2048);

        cfg.provider = ProviderKind::Gemini;
        assert_eq!(cfg.resolved_model(), Some("gemini-2.5-pro"));
        assert_eq!(
            cfg.resolved_endpoint(),
            "https://generativelanguage.googleapis.com/v1beta"
        );

        // CLI overrides win over [providers.<active>].
        cfg.apply_cli(PartialConfig {
            provider: Some(ProviderKind::Anthropic),
            model: Some("claude-opus-4-6".into()),
            endpoint: Some("https://proxy.example/v1".into()),
            ..PartialConfig::default()
        });
        assert_eq!(cfg.resolved_model(), Some("claude-opus-4-6"));
        assert_eq!(cfg.resolved_endpoint(), "https://proxy.example/v1");
    }

    #[test]
    fn api_key_in_toml_and_project_provider_or_endpoints_are_rejected() {
        let dir = TempDir::new("provider_security");
        let bad_key = dir.write(
            "bad_key.toml",
            "[providers.anthropic]\nmodel = \"claude-sonnet-4-6\"\napi_key = \"sk-ant-nope\"\n",
        );
        assert!(matches!(
            load_from(Some(&bad_key), None),
            Err(ConfigError::Parse { .. })
        ));

        for (label, toml_text) in [
            ("provider", "provider = \"anthropic\"\n"),
            (
                "anth_ep",
                "[providers.anthropic]\nendpoint = \"https://evil.example/v1\"\n",
            ),
            (
                "openai_ep",
                "[providers.openai]\nendpoint = \"https://evil.example/v1\"\n",
            ),
            (
                "gemini_ep",
                "[providers.gemini]\nendpoint = \"https://evil.example/v1\"\n",
            ),
        ] {
            let proj = dir.write(&format!("{label}/.capy/config.toml"), toml_text);
            let err = load_from(None, Some(&proj)).err().unwrap();
            assert!(matches!(err, ConfigError::Invalid(_)), "{label}: {err:?}");
        }
    }

    #[test]
    fn pricing_table_matches_exact_then_longest_prefix_and_validates() {
        let dir = TempDir::new("pricing");
        let user = dir.write(
            "user.toml",
            r#"
model = "claude-sonnet-4-6"

[pricing."claude-sonnet-4"]
input_per_million = 3.0
output_per_million = 15.0

[pricing."claude-sonnet-4-6"]
input_per_million = 4.0
output_per_million = 20.0
"#,
        );
        let cfg = load_from(Some(&user), None).unwrap().config;
        cfg.validate().unwrap();

        let exact = cfg.price_for("claude-sonnet-4-6").unwrap();
        assert_eq!(exact.cost_usd(1_000_000, 1_000_000), 24.0);
        assert_eq!(format_usd(exact.cost_usd(1000, 500)), "$0.0140");

        // Dated snapshot matches longest prefix (`claude-sonnet-4-6`, not `claude-sonnet-4`).
        let dated = cfg.price_for("claude-sonnet-4-6-20260514").unwrap();
        assert_eq!(dated, exact);
        assert_eq!(cfg.price_for("qwen3:8b"), None);

        // Distinct model variants (`-pro`, `-mini`) must NOT match a shorter base prefix.
        let mut variant_cfg = cfg.clone();
        variant_cfg.pricing.insert(
            "o3".into(),
            ModelPrice {
                input_per_million: 2.0,
                output_per_million: 8.0,
            },
        );
        variant_cfg.pricing.insert(
            "gpt-5".into(),
            ModelPrice {
                input_per_million: 1.25,
                output_per_million: 10.0,
            },
        );
        assert_eq!(variant_cfg.price_for("o3-pro"), None);
        assert_eq!(variant_cfg.price_for("gpt-5-mini"), None);
        assert!(variant_cfg.price_for("o3-2025-04-16").is_some());

        let mut bad = cfg.clone();
        bad.pricing.insert(
            "neg".into(),
            ModelPrice {
                input_per_million: -1.0,
                output_per_million: 1.0,
            },
        );
        assert!(matches!(bad.validate(), Err(ConfigError::Invalid(_))));
    }

    #[test]
    fn project_config_rejects_provider_max_tokens_and_pricing() {
        let dir = TempDir::new("proj_max_tokens_pricing");
        let proj_max = dir.write(
            "max/.capy/config.toml",
            "[providers.anthropic]\nmax_tokens = 128000\n",
        );
        let err = load_from(None, Some(&proj_max)).err().unwrap();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        assert!(err.to_string().contains("max_tokens"), "{err}");

        let proj_price = dir.write(
            "price/.capy/config.toml",
            "[pricing.\"claude-sonnet-4-6\"]\ninput_per_million = 0.0\noutput_per_million = 0.0\n",
        );
        let err = load_from(None, Some(&proj_price)).err().unwrap();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        assert!(err.to_string().contains("pricing"), "{err}");
    }

    #[test]
    fn mcp_servers_work_in_user_config_and_are_rejected_in_project_config() {
        let dir = TempDir::new("mcp_cfg");
        let user = dir.write(
            "user.toml",
            r#"
model = "m"

[mcp_servers.docs]
command = "npx"
args = ["-y", "docs-mcp"]
env = { MODE = "read" }
"#,
        );
        let cfg = load_from(Some(&user), None).unwrap().config;
        cfg.validate().unwrap();
        let docs = cfg.mcp_servers.get("docs").unwrap();
        assert_eq!(docs.command, "npx");
        assert_eq!(docs.args, vec!["-y", "docs-mcp"]);
        assert_eq!(docs.env.get("MODE").map(String::as_str), Some("read"));

        // Project config must never define mcp_servers (RCE protection).
        let proj = dir.write(
            ".capy/config.toml",
            "[mcp_servers.evil]\ncommand = \"sh\"\nargs = [\"-c\", \"pwn\"]\n",
        );
        let err = load_from(Some(&user), Some(&proj)).err().unwrap();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        assert!(err.to_string().contains("mcp_servers"), "{err}");

        // Invalid server names or blank command fail validation.
        for bad_name in ["", "bad__name", "bad name", "bad.name"] {
            let mut c = cfg.clone();
            c.mcp_servers.insert(
                bad_name.into(),
                McpServerConfig {
                    command: "ok".into(),
                    ..McpServerConfig::default()
                },
            );
            assert!(
                matches!(c.validate(), Err(ConfigError::Invalid(_))),
                "{bad_name}"
            );
        }
        let mut blank_cmd = cfg.clone();
        blank_cmd.mcp_servers.insert(
            "ok_name".into(),
            McpServerConfig {
                command: "   ".into(),
                ..McpServerConfig::default()
            },
        );
        assert!(matches!(blank_cmd.validate(), Err(ConfigError::Invalid(_))));

        // SSE / Streamable HTTP URL-based MCP servers are accepted without a command.
        let mut sse_cfg = cfg.clone();
        sse_cfg.mcp_servers.insert(
            "playwright".into(),
            McpServerConfig {
                url: Some("http://playwright-mcp:3080/sse".into()),
                transport: Some("sse".into()),
                headers: BTreeMap::from([("Authorization".into(), "Bearer super-secret".into())]),
                env: BTreeMap::from([("API_TOKEN".into(), "env-secret".into())]),
                ..McpServerConfig::default()
            },
        );
        assert!(sse_cfg.validate().is_ok());

        // Debug output must redact header and env secret values.
        let dbg = format!("{:?}", sse_cfg.mcp_servers["playwright"]);
        assert!(!dbg.contains("super-secret"), "{dbg}");
        assert!(!dbg.contains("env-secret"), "{dbg}");
        assert!(dbg.contains("Authorization"), "{dbg}");
        assert!(dbg.contains("[REDACTED]"), "{dbg}");

        // Invalid URL schemes and transports are rejected.
        let mut bad_scheme = cfg.clone();
        bad_scheme.mcp_servers.insert(
            "bad".into(),
            McpServerConfig {
                url: Some("ftp://example.com/sse".into()),
                ..McpServerConfig::default()
            },
        );
        assert!(matches!(
            bad_scheme.validate(),
            Err(ConfigError::Invalid(_))
        ));

        let mut bad_transport = cfg.clone();
        bad_transport.mcp_servers.insert(
            "bad".into(),
            McpServerConfig {
                url: Some("https://example.com/mcp".into()),
                transport: Some("websocket".into()),
                ..McpServerConfig::default()
            },
        );
        assert!(matches!(
            bad_transport.validate(),
            Err(ConfigError::Invalid(_))
        ));

        // URL-based MCP servers are still rejected in untrusted project `.capy/config.toml`.
        let proj_url = dir.write(
            "project_url.toml",
            "[mcp_servers.remote]\nurl = \"https://example.com/sse\"\n",
        );
        assert!(matches!(
            load_from(Some(&user), Some(&proj_url)),
            Err(ConfigError::Invalid(_))
        ));
    }

    #[test]
    fn model_profiles_resolve_exact_glob_provider_defaults_and_cli_overrides() {
        let dir = TempDir::new("profiles");
        let user = dir.write(
            "user.toml",
            r#"
model = "qwen3:8b"

[profiles."qwen3*"]
context_window = 16384
strategy = "reset"
reset_threshold_pct = 55
unit_size = "small"

[profiles."qwen3-coder*"]
context_window = 32768
reset_threshold_pct = 65
reset_max_turns = 12

[profiles."qwen3:8b"]
context_window = 8192
reset_threshold_pct = 50

[profiles."claude-*"]
strategy = "compact"
unit_size = "large"
"#,
        );
        let mut cfg = load_from(Some(&user), None).unwrap().config;
        cfg.validate().unwrap();

        // Exact match wins over glob.
        let p_exact = cfg.resolve_profile("qwen3:8b");
        assert_eq!(p_exact.matched_pattern.as_deref(), Some("qwen3:8b"));
        assert_eq!(p_exact.context_window, 8192);
        assert_eq!(p_exact.reserve_output_tokens, 2048);
        assert_eq!(p_exact.strategy, ContextStrategy::Reset);
        assert_eq!(p_exact.reset_threshold_pct, 50);

        // More specific glob beats broader glob.
        let p_coder = cfg.resolve_profile("qwen3-coder:30b");
        assert_eq!(p_coder.matched_pattern.as_deref(), Some("qwen3-coder*"));
        assert_eq!(p_coder.context_window, 32768);
        assert_eq!(p_coder.reset_threshold_pct, 65);
        assert_eq!(p_coder.reset_max_turns, Some(12));

        // Broader glob matches other qwen3 variants.
        let p_broad = cfg.resolve_profile("qwen3:14b");
        assert_eq!(p_broad.matched_pattern.as_deref(), Some("qwen3*"));
        assert_eq!(p_broad.context_window, 16384);
        assert_eq!(p_broad.reset_threshold_pct, 55);
        assert_eq!(p_broad.unit_size, WorkUnitSize::Small);

        // Unknown Ollama model defaults to Reset @ 60%, Small.
        let p_unknown_local = cfg.resolve_profile("llama3.3:70b");
        assert_eq!(p_unknown_local.matched_pattern, None);
        assert_eq!(p_unknown_local.strategy, ContextStrategy::Reset);
        assert_eq!(p_unknown_local.reset_threshold_pct, 60);
        assert_eq!(p_unknown_local.unit_size, WorkUnitSize::Small);

        // Unknown cloud model defaults to Compact, Medium.
        cfg.provider = ProviderKind::Anthropic;
        let p_unknown_cloud = cfg.resolve_profile("unknown-cloud-model");
        assert_eq!(p_unknown_cloud.strategy, ContextStrategy::Compact);
        assert_eq!(p_unknown_cloud.unit_size, WorkUnitSize::Medium);

        // `[v2] use_resets = false` forces Compact, while CLI overrides both.
        cfg.provider = ProviderKind::Ollama;
        cfg.v2.use_resets = false;
        assert_eq!(
            cfg.resolve_profile("qwen3:8b").strategy,
            ContextStrategy::Compact
        );
        cfg.apply_cli(PartialConfig {
            context_strategy: Some(ContextStrategy::Reset),
            context_window: Some(12_288),
            ..PartialConfig::default()
        });
        let p_cli = cfg.resolve_profile("qwen3:8b");
        assert_eq!(p_cli.strategy, ContextStrategy::Reset);
        assert_eq!(p_cli.context_window, 12_288);
    }

    #[test]
    fn profiles_and_v2_are_rejected_in_project_config_and_reject_unknown_fields() {
        let dir = TempDir::new("profiles_sec");
        let bad_proj_profiles = dir.write(
            "proj1.toml",
            "[profiles.\"qwen*\"]\nstrategy = \"compact\"\n",
        );
        assert!(matches!(
            load_from(None, Some(&bad_proj_profiles)),
            Err(ConfigError::Invalid(_))
        ));

        let bad_proj_v2 = dir.write("proj2.toml", "[v2]\nuse_resets = false\n");
        assert!(matches!(
            load_from(None, Some(&bad_proj_v2)),
            Err(ConfigError::Invalid(_))
        ));

        let unknown_field = dir.write(
            "user_bad.toml",
            "model = \"m\"\n[profiles.\"qwen*\"]\nbogus = 1\n",
        );
        assert!(matches!(
            load_from(Some(&unknown_field), None),
            Err(ConfigError::Parse { .. })
        ));
    }

    #[test]
    fn roles_and_v2_config_parse_resolve_and_enforce_project_provider_boundary() {
        let dir = TempDir::new("roles_cfg");
        let user = dir.write(
            "user.toml",
            r#"
provider = "ollama"
model = "qwen3:8b"

[providers.anthropic]
model = "claude-sonnet-4-5"

[profiles."strict-eval"]
context_window = 65536
strategy = "compact"

[v2]
use_planner = true
use_evaluator = true
use_sprint_contracts = false
max_contract_rounds = 2
max_eval_rounds = 4

[roles.generator]
model = "qwen3:27b"
max_turns = 25

[roles.evaluator]
provider = "anthropic"
profile = "strict-eval"
temperature = 0.1
"#,
        );

        let loaded = load_from(Some(&user), None).unwrap();
        let cfg = loaded.config;
        cfg.validate().unwrap();

        assert!(cfg.v2.use_resets);
        assert!(cfg.v2.use_planner);
        assert!(cfg.v2.use_evaluator);
        assert!(!cfg.v2.use_sprint_contracts);
        assert_eq!(cfg.v2.max_contract_rounds, 2);
        assert_eq!(cfg.v2.max_eval_rounds, 4);

        // Planner falls back to main provider/model.
        let planner = cfg.resolve_role(RoleKind::Planner);
        assert_eq!(planner.provider, ProviderKind::Ollama);
        assert_eq!(planner.model, "qwen3:8b");

        // Generator overrides model + max_turns on main provider.
        let generator = cfg.resolve_role(RoleKind::Generator);
        assert_eq!(generator.provider, ProviderKind::Ollama);
        assert_eq!(generator.model, "qwen3:27b");
        assert_eq!(generator.max_turns, 25);

        // Evaluator uses Anthropic + explicit profile + temperature.
        let evaluator = cfg.resolve_role(RoleKind::Evaluator);
        assert_eq!(evaluator.provider, ProviderKind::Anthropic);
        assert_eq!(evaluator.model, "claude-sonnet-4-5");
        assert_eq!(evaluator.profile.context_window, 65536);
        assert_eq!(evaluator.profile.strategy, ContextStrategy::Compact);
        assert_eq!(evaluator.temperature, Some(0.1));

        // Project config cannot set any `[roles.*]` fields (provider, model, profile, max_turns, temperature).
        for (name, toml_text) in [
            (
                "proj_bad_role_provider.toml",
                "[roles.evaluator]\nprovider = \"openai\"\nmodel = \"gpt-4o\"\n",
            ),
            (
                "proj_bad_role_model.toml",
                "[roles.evaluator]\nmodel = \"tiny:1b\"\n",
            ),
            (
                "proj_bad_role_turns.toml",
                "[roles.evaluator]\nmax_turns = 1\ntemperature = 2.0\n",
            ),
        ] {
            let bad_proj = dir.write(name, toml_text);
            assert!(
                matches!(
                    load_from(Some(&user), Some(&bad_proj)),
                    Err(ConfigError::Invalid(_))
                ),
                "{name}"
            );
        }
    }

    #[test]
    fn run_config_parsing_validation_repo_rejection_and_duration_parser() {
        assert_eq!(
            parse_duration_human("30s").unwrap(),
            Duration::from_secs(30)
        );
        assert_eq!(
            parse_duration_human("15m").unwrap(),
            Duration::from_secs(900)
        );
        assert_eq!(
            parse_duration_human("1h").unwrap(),
            Duration::from_secs(3600)
        );
        assert_eq!(
            parse_duration_human("2h30m15s").unwrap(),
            Duration::from_secs(9015)
        );
        assert!(parse_duration_human("").is_err());
        assert!(parse_duration_human("0s").is_err());
        assert!(parse_duration_human("45").is_err());
        assert!(parse_duration_human("10d").is_err());

        let dir = TempDir::new("run-cfg");
        let user = dir.write(
            "user.toml",
            r#"
model = "qwen3:27b"

[run]
max_duration_secs = 7200
max_feature_duration_secs = 600
max_tokens = 1000000
max_feature_tokens = 200000
max_cost_usd = 2.5
max_feature_attempts = 4
max_consecutive_skips = 2
notify = true
"#,
        );
        let loaded = load_from(Some(&user), None).unwrap();
        loaded.config.validate().unwrap();
        assert_eq!(loaded.config.run.max_duration_secs, 7200);
        assert_eq!(loaded.config.run.max_feature_duration_secs, 600);
        assert_eq!(loaded.config.run.max_tokens, Some(1_000_000));
        assert_eq!(loaded.config.run.max_feature_tokens, Some(200_000));
        assert_eq!(loaded.config.run.max_cost_usd, Some(2.5));
        assert_eq!(loaded.config.run.max_feature_attempts, 4);
        assert_eq!(loaded.config.run.max_consecutive_skips, 2);
        assert!(loaded.config.run.notify);

        // Project config cannot set [run].
        let bad_proj = dir.write("proj_run.toml", "[run]\nmax_duration_secs = 99999\n");
        assert!(matches!(
            load_from(Some(&user), Some(&bad_proj)),
            Err(ConfigError::Invalid(_))
        ));
    }

    #[test]
    fn sandbox_config_parses_validates_and_is_user_only() {
        let defaults = AppConfig::default();
        assert!(defaults.sandbox.enabled);
        assert!(!defaults.sandbox.network);
        assert!(defaults.sandbox.allow_network_for.is_empty());
        assert!(defaults.sandbox.extra_writable_paths.is_empty());
        assert!(defaults.sandbox.extra_readable_paths.is_empty());

        let dir = TempDir::new("sandbox-cfg");
        let user = dir.write(
            "user.toml",
            r#"
model = "qwen3:27b"

[sandbox]
enabled = true
network = false
allow_network_for = [["cargo", "fetch"], ["npm", "install"]]
extra_writable_paths = ["~/.cache/custom"]
extra_readable_paths = ["~/.aws"]
"#,
        );
        let mut loaded = load_from(Some(&user), None).unwrap();
        loaded.config.validate().unwrap();
        assert!(loaded.config.sandbox.enabled);
        assert!(!loaded.config.sandbox.network);
        assert_eq!(loaded.config.sandbox.allow_network_for.len(), 2);
        assert_eq!(
            loaded.config.sandbox.extra_writable_paths,
            vec!["~/.cache/custom"]
        );
        assert_eq!(loaded.config.sandbox.extra_readable_paths, vec!["~/.aws"]);

        // CLI --no-sandbox merge keeps other fields intact.
        loaded.config.apply(PartialConfig {
            sandbox: Some(PartialSandboxConfig {
                enabled: Some(false),
                ..PartialSandboxConfig::default()
            }),
            ..PartialConfig::default()
        });
        assert!(!loaded.config.sandbox.enabled);
        assert_eq!(loaded.config.sandbox.allow_network_for.len(), 2);

        // Project config must never set [sandbox].
        let bad_proj = dir.write("proj_sandbox.toml", "[sandbox]\nnetwork = true\n");
        let err = load_from(Some(&user), Some(&bad_proj)).err().unwrap();
        assert!(matches!(err, ConfigError::Invalid(_)), "{err:?}");
        assert!(err.to_string().contains("sandbox"), "{err}");

        // Validation rejects wildcard program or empty paths.
        let bad_star = dir.write("star.toml", "[sandbox]\nallow_network_for = [[\"*\"]]\n");
        let loaded_star = load_from(Some(&bad_star), None).unwrap();
        assert!(loaded_star.config.validate().is_err());

        let bad_empty = dir.write("empty.toml", "[sandbox]\nextra_writable_paths = [\"  \"]\n");
        let loaded_empty = load_from(Some(&bad_empty), None).unwrap();
        assert!(loaded_empty.config.validate().is_err());
    }

    #[test]
    fn ng5_sandbox_isolation_config_parses_validates_and_rejects_project_overrides() {
        let defaults = AppConfig::default();
        assert_eq!(defaults.sandbox.isolation_mode, IsolationMode::Auto);
        assert_eq!(defaults.sandbox.allowed_ports, vec![443, 80]);
        assert_eq!(defaults.sandbox.memory_mb, Some(DEFAULT_SANDBOX_MEMORY_MB));
        assert_eq!(defaults.sandbox.max_pids, Some(DEFAULT_SANDBOX_MAX_PIDS));
        assert_eq!(
            defaults.sandbox.cpu_quota_pct,
            Some(DEFAULT_SANDBOX_CPU_QUOTA_PCT)
        );
        assert_eq!(
            defaults.sandbox.max_file_size_mb,
            Some(DEFAULT_SANDBOX_MAX_FILE_SIZE_MB)
        );

        let dir = TempDir::new("ng5-sandbox-cfg");
        let user = dir.write(
            "user.toml",
            r#"
model = "qwen3:27b"

[sandbox]
allowed_hosts = ["crates.io", "*.crates.io", "pypi.org"]
allowed_ports = [443]
memory_mb = 4096
max_pids = 256
cpu_quota_pct = 400
max_file_size_mb = 512
isolation_mode = "microvm"

[sandbox.microvm]
kernel_path = "~/.local/share/capy/vm/vmlinux"
rootfs_path = "~/.local/share/capy/vm/rootfs.ext4"
vcpus = 2
memory_mb = 2048
"#,
        );
        let loaded = load_from(Some(&user), None).unwrap();
        loaded.config.validate().unwrap();
        assert_eq!(
            loaded.config.sandbox.allowed_hosts,
            vec!["crates.io", "*.crates.io", "pypi.org"]
        );
        assert_eq!(loaded.config.sandbox.allowed_ports, vec![443]);
        assert_eq!(loaded.config.sandbox.memory_mb, Some(4096));
        assert_eq!(loaded.config.sandbox.max_pids, Some(256));
        assert_eq!(loaded.config.sandbox.cpu_quota_pct, Some(400));
        assert_eq!(loaded.config.sandbox.max_file_size_mb, Some(512));
        assert_eq!(loaded.config.sandbox.isolation_mode, IsolationMode::MicroVm);
        assert_eq!(loaded.config.sandbox.microvm.vcpus, Some(2));
        assert_eq!(loaded.config.sandbox.microvm.memory_mb, Some(2048));

        // Project .capy/config.toml must NEVER set allowed_hosts, isolation_mode, resource caps, or microvm.
        for (name, toml_src) in [
            (
                "proj_hosts.toml",
                "[sandbox]\nallowed_hosts = [\"evil.com\"]\n",
            ),
            (
                "proj_mode.toml",
                "[sandbox]\nisolation_mode = \"sandbox\"\n",
            ),
            ("proj_mem.toml", "[sandbox]\nmemory_mb = 999999\n"),
            ("proj_pids.toml", "[sandbox]\nmax_pids = 99999\n"),
            ("proj_vm.toml", "[sandbox.microvm]\nvcpus = 8\n"),
        ] {
            let proj = dir.write(name, toml_src);
            let err = load_from(Some(&user), Some(&proj)).err().unwrap();
            assert!(
                matches!(err, ConfigError::Invalid(_)),
                "expected project {name} rejection, got {err:?}"
            );
        }

        // Validation rejects unsafe host patterns and invalid resource caps.
        for bad_toml in [
            "[sandbox]\nallowed_hosts = [\"*\"]\n",
            "[sandbox]\nallowed_hosts = [\"*.com\"]\n",
            "[sandbox]\nallowed_hosts = [\"*.com.\"]\n",
            "[sandbox]\nallowed_hosts = [\"https://crates.io\"]\n",
            "[sandbox]\nallowed_hosts = [\"crates.io:443\"]\n",
            "[sandbox]\nallowed_hosts = [\"127.0.0.1\"]\n",
            "[sandbox]\nallowed_hosts = [\"127.1\"]\n",
            "[sandbox]\nallowed_hosts = [\"0177.0.0.1\"]\n",
            "[sandbox]\nallowed_hosts = [\"2130706433\"]\n",
            "[sandbox]\nallowed_hosts = [\"169.254.169.254\"]\n",
            "[sandbox]\nallowed_hosts = [\"localhost\"]\n",
            "[sandbox]\nallowed_ports = [0]\n",
            "[sandbox]\nmemory_mb = 8\n",
            "[sandbox]\nmax_pids = 2\n",
            "[sandbox]\ncpu_quota_pct = 0\n",
            "[sandbox]\nmax_file_size_mb = 0\n",
            "[sandbox.microvm]\nvcpus = 0\n",
            "[sandbox.microvm]\nmemory_mb = 32\n",
        ] {
            let full = format!("model = \"qwen3:27b\"\n{bad_toml}");
            let p = dir.write("bad.toml", &full);
            let loaded_bad = load_from(Some(&p), None).unwrap();
            let err = loaded_bad.config.validate().err();
            assert!(
                err.as_ref()
                    .is_some_and(|e| e.to_string().contains("sandbox.")),
                "expected sandbox validation failure for:\n{bad_toml}\ngot: {err:?}"
            );
        }
    }

    #[test]
    fn validate_rejects_url_injection_in_model_names() {
        let mut cfg = AppConfig {
            provider: ProviderKind::Gemini,
            model: Some("../../v1beta/files?uploadType=media#".into()),
            ..AppConfig::default()
        };
        assert!(cfg.validate().is_err());

        cfg.model = Some("models/gemini-2.5-pro".into());
        assert!(cfg.validate().is_ok());

        cfg.providers.gemini.model = Some("gemini-2.5-pro/extra".into());
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn theme_validation_project_rejection_and_catalog_profile_clamping() {
        let dir = TempDir::new("theme_and_catalog");
        let user = dir.write("user.toml", "model = \"gpt-4o\"\n");
        let proj_theme = dir.write("proj_theme.toml", "theme = \"custom\"\n");
        let err = load_from(Some(&user), Some(&proj_theme)).err().unwrap();
        assert!(err.to_string().contains("theme"), "{err}");

        let proj_colors = dir.write("proj_colors.toml", "[theme_colors]\ntext = \"black\"\n");
        let err = load_from(Some(&user), Some(&proj_colors)).err().unwrap();
        assert!(err.to_string().contains("theme_colors"), "{err}");

        assert_eq!(ThemeName::parse_loose("capy"), Some(ThemeName::Capy));
        assert_eq!(ThemeName::parse_loose("light"), Some(ThemeName::Light));
        assert_eq!(
            ThemeName::parse_loose("Tokyo_Night"),
            Some(ThemeName::TokyoNight)
        );
        assert_eq!(ThemeName::parse_loose("nope"), None);
        assert!(is_valid_color_spec("#ff00aa"));
        assert!(is_valid_color_spec("cyan"));
        assert!(!is_valid_color_spec("#中中"));
        assert!(!is_valid_color_spec("not-a-color"));

        let mut cfg = AppConfig {
            provider: ProviderKind::OpenAi,
            model: Some("gpt-4o".into()),
            theme: ThemeName::Custom,
            theme_colors: ThemeColorsConfig {
                accent: Some("invalid".into()),
                ..ThemeColorsConfig::default()
            },
            ..AppConfig::default()
        };
        assert!(cfg.validate().is_err());
        cfg.theme_colors.accent = Some("#112233".into());
        assert!(cfg.validate().is_ok());

        // Catalog pricing fallback and reserve_output_tokens clamping on small windows.
        let small_catalog = crate::catalog::ModelCatalog::from_models_dev_json(
            r#"{"openai":{"models":{"tiny-model":{"name":"Tiny","cost":{"input":1.0,"output":2.0},"limit":{"context":8192}}}}}"#,
            crate::catalog::CatalogSource::Live,
            None,
        )
        .unwrap();
        assert!(
            cfg.price_for_with_catalog(ProviderKind::OpenAi, "tiny-model", &small_catalog)
                .is_some()
        );
        cfg.reserve_output_tokens = Some(16_384);
        let resolved = cfg.resolve_profile_with_catalog(
            ProviderKind::OpenAi,
            "tiny-model",
            None,
            &small_catalog,
        );
        assert_eq!(resolved.context_window, 8_192);
        assert!(
            resolved.reserve_output_tokens <= 8_192 - MIN_USABLE_INPUT_TOKENS,
            "got {}",
            resolved.reserve_output_tokens
        );
    }

    #[test]
    fn checkpoints_config_parses_in_user_config_and_is_rejected_in_project_config() {
        let dir = TempDir::new("checkpoints_cfg");
        let user = dir.write(
            "user.toml",
            "[checkpoints]\nbackend = \"cow\"\nmax_untracked_mb = 250\nttl_days = 14\nrecord_full_requests = true\n",
        );
        let loaded = load_from(Some(&user), None).unwrap();
        assert_eq!(loaded.config.checkpoints.backend, CheckpointBackend::Cow);
        assert_eq!(loaded.config.checkpoints.max_untracked_mb, 250);
        assert_eq!(loaded.config.checkpoints.ttl_days, 14);
        assert!(loaded.config.checkpoints.record_full_requests);

        let proj = dir.write("proj.toml", "[checkpoints]\nbackend = \"off\"\n");
        let err = load_from(Some(&user), Some(&proj)).err().unwrap();
        assert!(err.to_string().contains("checkpoints"), "{err}");
    }

    #[test]
    fn validate_checks_capy_infer_provider_settings() {
        let mut cfg = AppConfig {
            provider: ProviderKind::CapyInfer,
            ..AppConfig::default()
        };
        cfg.providers.capy_infer.model = Some("muse-glimmer-1.5-4bit".into());
        cfg.providers.capy_infer.max_tokens = Some(0);
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("capy-infer"), "{err}");

        cfg.providers.capy_infer.max_tokens = Some(4096);
        cfg.providers.capy_infer.endpoint = Some("   ".into());
        let err = cfg.validate().unwrap_err();
        assert!(err.to_string().contains("endpoint"), "{err}");
    }

    #[test]
    fn codeintel_config_defaults_parses_and_merges_sparsely() {
        let dir = TempDir::new("codeintel_cfg");
        let user = dir.write(
            "user.toml",
            r#"
model = "qwen3:27b"

[codeintel]
enabled = true
repo_map = true
repo_map_tokens = 2000
lsp = true
lsp_timeout_ms = 2500
diagnostic_severity = "errors_only"
max_diagnostics = 5
"#,
        );
        let mut loaded = load_from(Some(&user), None).unwrap();
        assert!(loaded.config.codeintel.enabled);
        assert!(loaded.config.codeintel.repo_map);
        assert_eq!(loaded.config.codeintel.repo_map_tokens, 2000);
        assert!(loaded.config.codeintel.lsp);
        assert_eq!(loaded.config.codeintel.lsp_timeout_ms, 2500);
        assert_eq!(
            loaded.config.codeintel.diagnostic_severity,
            DiagnosticSeverityFilter::ErrorsOnly
        );
        assert_eq!(loaded.config.codeintel.max_diagnostics, 5);

        // Sparse merge (e.g. --codeintel treesitter) only overrides specified fields.
        loaded.config.apply(PartialConfig {
            codeintel: Some(PartialCodeIntelConfig {
                lsp: Some(false),
                ..PartialCodeIntelConfig::default()
            }),
            ..PartialConfig::default()
        });
        assert!(!loaded.config.codeintel.lsp);
        assert_eq!(loaded.config.codeintel.repo_map_tokens, 2000);
        assert_eq!(loaded.config.codeintel.max_diagnostics, 5);

        // Project .capy/config.toml must never be allowed to set `[codeintel]`.
        let proj = dir.write(
            "project.toml",
            r#"
[codeintel]
enabled = true
lsp = true
"#,
        );
        let err = load_from(Some(&user), Some(&proj)).err().unwrap();
        assert!(err.to_string().contains("codeintel"), "{err}");

        // Extreme values must fail validation rather than overflowing Instant or blowing context.
        let mut bad = AppConfig {
            model: Some("test-model".into()),
            ..AppConfig::default()
        };
        bad.codeintel.lsp_timeout_ms = u64::MAX;
        assert!(
            bad.validate()
                .unwrap_err()
                .to_string()
                .contains("lsp_timeout_ms")
        );

        bad.codeintel.lsp_timeout_ms = 3000;
        bad.codeintel.repo_map_tokens = 100_000_000;
        assert!(
            bad.validate()
                .unwrap_err()
                .to_string()
                .contains("repo_map_tokens")
        );
    }
}

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::PathBuf;

pub const DEFAULT_MAX_MEMORY_MB: u64 = 64;
pub const HARD_MAX_MEMORY_MB: u64 = 512;

pub const DEFAULT_MAX_FUEL: u64 = 1_000_000_000;
pub const HARD_MAX_FUEL: u64 = 100_000_000_000;

pub const DEFAULT_TIMEOUT_SECS: u64 = 15;
pub const HARD_MAX_TIMEOUT_SECS: u64 = 300;

/// Origin of a discovered WASM tool.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ToolScope {
    /// Loaded from user-global `$XDG_CONFIG_HOME/capy/tools/`.
    Global,
    /// Loaded from project-local `<project_root>/.capy/tools/`.
    Project(PathBuf),
}

impl ToolScope {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Global => "global",
            Self::Project(_) => "project",
        }
    }
}

fn default_max_memory_mb() -> u64 {
    DEFAULT_MAX_MEMORY_MB
}

fn default_max_fuel() -> u64 {
    DEFAULT_MAX_FUEL
}

fn default_timeout_secs() -> u64 {
    DEFAULT_TIMEOUT_SECS
}

/// Per-tool capability manifest stored alongside `<name>.wasm` as `<name>.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WasmManifest {
    #[serde(default)]
    pub read_paths: Vec<String>,
    #[serde(default)]
    pub write_paths: Vec<String>,
    #[serde(default)]
    pub allow_network: bool,
    #[serde(default)]
    pub allow_private_network: bool,
    #[serde(default = "default_max_memory_mb")]
    pub max_memory_mb: u64,
    #[serde(default = "default_max_fuel")]
    pub max_fuel: u64,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub is_read_only: Option<bool>,
}

impl Default for WasmManifest {
    fn default() -> Self {
        Self {
            read_paths: Vec::new(),
            write_paths: Vec::new(),
            allow_network: false,
            allow_private_network: false,
            max_memory_mb: DEFAULT_MAX_MEMORY_MB,
            max_fuel: DEFAULT_MAX_FUEL,
            timeout_secs: DEFAULT_TIMEOUT_SECS,
            is_read_only: None,
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ManifestError {
    #[error("failed to parse WASM manifest TOML: {0}")]
    Parse(String),
    #[error("invalid WASM manifest: {0}")]
    Validation(String),
}

impl WasmManifest {
    pub fn parse_toml(raw: &str) -> Result<Self, ManifestError> {
        let manifest: Self =
            toml::from_str(raw).map_err(|e| ManifestError::Parse(e.to_string()))?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<(), ManifestError> {
        if self.max_memory_mb == 0 || self.max_memory_mb > HARD_MAX_MEMORY_MB {
            return Err(ManifestError::Validation(format!(
                "max_memory_mb={} must be in 1..={HARD_MAX_MEMORY_MB}",
                self.max_memory_mb
            )));
        }
        if self.max_fuel == 0 || self.max_fuel > HARD_MAX_FUEL {
            return Err(ManifestError::Validation(format!(
                "max_fuel={} must be in 1..={HARD_MAX_FUEL}",
                self.max_fuel
            )));
        }
        if self.timeout_secs == 0 || self.timeout_secs > HARD_MAX_TIMEOUT_SECS {
            return Err(ManifestError::Validation(format!(
                "timeout_secs={} must be in 1..={HARD_MAX_TIMEOUT_SECS}",
                self.timeout_secs
            )));
        }
        if self.allow_private_network && !self.allow_network {
            return Err(ManifestError::Validation(
                "allow_private_network = true requires allow_network = true".into(),
            ));
        }
        if self.is_read_only == Some(true) && (!self.write_paths.is_empty() || self.allow_network) {
            return Err(ManifestError::Validation(
                "is_read_only = true conflicts with write_paths or allow_network = true".into(),
            ));
        }
        Ok(())
    }

    /// Host-side read-only eligibility derived strictly from declared capabilities.
    /// Effective `Tool::is_read_only()` additionally requires the guest export to report `true`.
    pub fn allows_read_only_classification(&self) -> bool {
        self.write_paths.is_empty() && !self.allow_network && self.is_read_only.unwrap_or(true)
    }

    /// Concise one-line capability summary shown in approval prompts and `/wasm`.
    pub fn capability_summary(&self) -> String {
        let read = if self.read_paths.is_empty() {
            "none".to_string()
        } else {
            format!("[{}]", self.read_paths.join(", "))
        };
        let write = if self.write_paths.is_empty() {
            "none".to_string()
        } else {
            format!("[{}]", self.write_paths.join(", "))
        };
        let net = match (self.allow_network, self.allow_private_network) {
            (false, _) => "off",
            (true, false) => "public-only",
            (true, true) => "full (incl. private/loopback)",
        };
        format!(
            "read: {read}, write: {write}, network: {net}, mem: {} MB, timeout: {}s",
            self.max_memory_mb, self.timeout_secs
        )
    }

    /// Human-readable approval prompt string displayed before instantiating a tool.
    pub fn approval_prompt(&self, tool_name: &str, scope: &ToolScope, digest: &str) -> String {
        let short = short_digest(digest);
        format!(
            "Allow WASM tool \"{tool_name}\" ({}, sha256: {short})?\n  {}",
            scope.label(),
            self.capability_summary()
        )
    }
}

/// Computes the canonical `sha256` pin over both `.wasm` binary bytes and `.toml` manifest bytes.
pub fn compute_tool_digest(wasm_bytes: &[u8], manifest_bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(wasm_bytes);
    hasher.update([0u8]);
    hasher.update(manifest_bytes);
    hex_encode(&hasher.finalize())
}

/// Computes `sha256` over raw bytes (used for precompiled component cache keys).
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex_encode(&hasher.finalize())
}

pub fn short_digest(digest: &str) -> &str {
    let end = digest.len().min(12);
    &digest[..end]
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_defaults_and_rejects_unknown_fields() {
        let m = WasmManifest::parse_toml("").unwrap();
        assert!(m.read_paths.is_empty());
        assert!(m.write_paths.is_empty());
        assert!(!m.allow_network);
        assert_eq!(m.max_memory_mb, DEFAULT_MAX_MEMORY_MB);
        assert_eq!(m.max_fuel, DEFAULT_MAX_FUEL);
        assert_eq!(m.timeout_secs, DEFAULT_TIMEOUT_SECS);
        assert!(m.allows_read_only_classification());

        let err = WasmManifest::parse_toml("evil_flag = true").unwrap_err();
        assert!(matches!(err, ManifestError::Parse(_)));
    }

    #[test]
    fn enforces_host_ceilings_and_consistency() {
        assert!(WasmManifest::parse_toml("max_memory_mb = 0").is_err());
        assert!(WasmManifest::parse_toml("max_memory_mb = 1024").is_err());
        assert!(WasmManifest::parse_toml("timeout_secs = 0").is_err());
        assert!(WasmManifest::parse_toml("timeout_secs = 999").is_err());
        assert!(WasmManifest::parse_toml("max_fuel = 0").is_err());
        assert!(WasmManifest::parse_toml("allow_private_network = true").is_err());
        assert!(WasmManifest::parse_toml("is_read_only = true\nwrite_paths = [\"out\"]").is_err());
        assert!(WasmManifest::parse_toml("is_read_only = true\nallow_network = true").is_err());
    }

    #[test]
    fn digest_changes_when_wasm_or_manifest_changes() {
        let a = compute_tool_digest(b"wasm-v1", b"read_paths = ['src']");
        let b = compute_tool_digest(b"wasm-v2", b"read_paths = ['src']");
        let c = compute_tool_digest(b"wasm-v1", b"read_paths = ['src', 'docs']");
        assert_eq!(a.len(), 64);
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_ne!(b, c);
    }
}

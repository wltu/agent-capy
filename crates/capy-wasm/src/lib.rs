//! Capability-sandboxed WebAssembly (WASI Preview 2 / Component Model) tools for `capy`.

pub mod approval;
pub mod host;
pub mod manifest;
pub mod sandbox;
pub mod tool;

pub use approval::{ApprovalError, SessionDeclines, TrustedWasmGrant, WasmApprovalStore};
pub use host::{CompiledComponent, HostError, WasmHost, WasmToolMetadata};
pub use manifest::{
    DEFAULT_MAX_FUEL, DEFAULT_MAX_MEMORY_MB, DEFAULT_TIMEOUT_SECS, HARD_MAX_FUEL,
    HARD_MAX_MEMORY_MB, HARD_MAX_TIMEOUT_SECS, ManifestError, ToolScope, WasmManifest,
    compute_tool_digest, sha256_hex, short_digest,
};
pub use sandbox::{SandboxError, ValidatedPreopen, WasmCapabilities, is_public_ip};
pub use tool::{
    MAX_DESCRIPTION_BYTES, MAX_TOOL_NAME_LEN, WasmTool, sanitize_wasm_description,
    sanitize_wasm_tool_name,
};

use capy_core::tool::{Registry, Tool};
use capy_tools::PathGuard;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::future::Future;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::time::SystemTime;

/// Maximum `.toml` manifest size read before user approval (64 KiB).
pub const MAX_MANIFEST_BYTES: u64 = 64 * 1024;
/// Maximum `.wasm` component size read before user approval (64 MiB).
pub const MAX_WASM_BYTES: u64 = 64 * 1024 * 1024;

/// Async approval callback invoked before instantiating an unapproved or modified WASM tool.
pub type ApprovalFuture<'a> = Pin<Box<dyn Future<Output = bool> + Send + 'a>>;

/// Summary of an unapproved WASM tool presented to the user before loading.
#[derive(Debug, Clone)]
pub struct PendingWasmApproval {
    pub tool_name: String,
    pub full_name: String,
    pub scope: ToolScope,
    pub digest: String,
    pub manifest: WasmManifest,
    pub prompt: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WasmToolState {
    Loaded,
    Declined,
    UnapprovedHeadless,
    Error(String),
}

/// Snapshot of a discovered WASM tool for `/wasm` status views and diagnostics.
#[derive(Debug, Clone)]
pub struct WasmToolStatus {
    pub tool_name: String,
    pub full_name: String,
    pub scope: ToolScope,
    pub digest_short: String,
    pub summary: String,
    pub effective_read_only: bool,
    pub cache_hit: Option<bool>,
    pub compile_ms: Option<u64>,
    pub state: WasmToolState,
}

/// Outcome of a `WasmManager::sync_registry` turn-boundary check.
#[derive(Debug, Default)]
pub struct WasmSyncReport {
    pub loaded: Vec<String>,
    pub updated: Vec<String>,
    pub removed: Vec<String>,
    pub notices: Vec<String>,
    pub warnings: Vec<String>,
}

impl WasmSyncReport {
    pub fn has_changes(&self) -> bool {
        !self.loaded.is_empty() || !self.updated.is_empty() || !self.removed.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FileStatKey {
    wasm_path: PathBuf,
    wasm_len: u64,
    wasm_mtime: Option<SystemTime>,
    manifest_path: PathBuf,
    manifest_len: u64,
    manifest_mtime: Option<SystemTime>,
    scope: ToolScope,
}

#[derive(Debug, Clone)]
struct LoadedEntry {
    stat: FileStatKey,
    digest: String,
    status: WasmToolStatus,
}

#[derive(Debug, Clone)]
struct DiscoveredCandidate {
    tool_name: String,
    full_name: String,
    scope: ToolScope,
    wasm_path: PathBuf,
    manifest_path: PathBuf,
    stat: FileStatKey,
}

/// Manages discovery, approval, precompiled caching, and turn-boundary hot-reload
/// of WASM tools across user-global (`$XDG_CONFIG_HOME/capy/tools/`) and
/// repo-local (`<project_root>/.capy/tools/`) directories.
pub struct WasmManager {
    host: Option<Arc<WasmHost>>,
    guard: PathGuard,
    approval_store: WasmApprovalStore,
    global_dir: Option<PathBuf>,
    project_dir: PathBuf,
    cli_grants: Vec<TrustedWasmGrant>,
    headless: bool,
    session_declines: SessionDeclines,
    entries: BTreeMap<String, LoadedEntry>,
    other_statuses: Vec<WasmToolStatus>,
    last_warnings: Vec<String>,
}

impl WasmManager {
    pub fn new(
        guard: PathGuard,
        cli_grants: Vec<TrustedWasmGrant>,
        headless: bool,
    ) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        let approval_store = WasmApprovalStore::default_store()?;
        let global_dir = capy_core::config::user_config_dir().map(|d| d.join("tools"));
        let project_dir = guard.root().join(".capy").join("tools");
        Ok(Self {
            host: None,
            guard,
            approval_store,
            global_dir,
            project_dir,
            cli_grants,
            headless,
            session_declines: SessionDeclines::default(),
            entries: BTreeMap::new(),
            other_statuses: Vec::new(),
            last_warnings: Vec::new(),
        })
    }

    pub fn with_paths(
        host: Arc<WasmHost>,
        guard: PathGuard,
        approval_store: WasmApprovalStore,
        global_dir: Option<PathBuf>,
        project_dir: PathBuf,
        cli_grants: Vec<TrustedWasmGrant>,
        headless: bool,
    ) -> Self {
        Self {
            host: Some(host),
            guard,
            approval_store,
            global_dir,
            project_dir,
            cli_grants,
            headless,
            session_declines: SessionDeclines::default(),
            entries: BTreeMap::new(),
            other_statuses: Vec::new(),
            last_warnings: Vec::new(),
        }
    }

    fn ensure_host(&mut self) -> Result<Arc<WasmHost>, String> {
        if let Some(ref host) = self.host {
            return Ok(Arc::clone(host));
        }
        let host = Arc::new(WasmHost::new().map_err(|e| e.to_string())?);
        self.host = Some(Arc::clone(&host));
        Ok(host)
    }

    pub fn host(&self) -> Option<&Arc<WasmHost>> {
        self.host.as_ref()
    }

    pub fn global_dir(&self) -> Option<&Path> {
        self.global_dir.as_deref()
    }

    pub fn project_dir(&self) -> &Path {
        &self.project_dir
    }

    pub fn approval_store(&self) -> &WasmApprovalStore {
        &self.approval_store
    }

    /// Returns the registered `wasm__*` full names of currently loaded tools whose
    /// verified digest matches an explicit `--trust-wasm <name>=<sha256>` CLI grant.
    pub fn cli_trusted_loaded_tools(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter(|(full_name, entry)| {
                self.cli_grants.iter().any(|g| {
                    (g.name == entry.status.tool_name || g.name == **full_name)
                        && g.sha256.eq_ignore_ascii_case(&entry.digest)
                })
            })
            .map(|(full_name, _)| full_name.clone())
            .collect()
    }

    /// Returns a snapshot of all currently known WASM tools (loaded, declined, errored).
    pub fn statuses(&self) -> Vec<WasmToolStatus> {
        let mut out: Vec<WasmToolStatus> =
            self.entries.values().map(|e| e.status.clone()).collect();
        out.extend(self.other_statuses.iter().cloned());
        out.sort_by(|a, b| a.full_name.cmp(&b.full_name));
        out
    }

    /// Formats a user-facing summary for the `/wasm` slash command.
    pub fn format_status_report(&self) -> String {
        let mut lines = Vec::new();
        lines.push("WASM tools:".to_string());
        if let Some(dir) = &self.global_dir {
            lines.push(format!("  global dir:  {}", dir.display()));
        }
        lines.push(format!("  project dir: {}", self.project_dir.display()));
        lines.push(format!(
            "  approvals:   {}",
            self.approval_store.path().display()
        ));

        let statuses = self.statuses();
        if statuses.is_empty() {
            lines.push("  (no .wasm + .toml tools discovered)".to_string());
        } else {
            for s in statuses {
                let state = match &s.state {
                    WasmToolState::Loaded => {
                        let ro = if s.effective_read_only {
                            "ro"
                        } else {
                            "rw/net"
                        };
                        let cache = match (s.cache_hit, s.compile_ms) {
                            (Some(true), Some(ms)) => format!(" · cache hit {ms}ms"),
                            (Some(false), Some(ms)) => format!(" · compiled {ms}ms"),
                            _ => String::new(),
                        };
                        format!("loaded [{ro}{cache}]")
                    }
                    WasmToolState::Declined => "declined (this session)".to_string(),
                    WasmToolState::UnapprovedHeadless => {
                        "blocked (unapproved in headless mode)".to_string()
                    }
                    WasmToolState::Error(err) => format!("error: {err}"),
                };
                lines.push(format!(
                    "  • {} ({}, sha256:{}) — {state}",
                    s.full_name,
                    s.scope.label(),
                    s.digest_short
                ));
                if !s.summary.is_empty() {
                    lines.push(format!("      {}", s.summary));
                }
            }
        }
        if !self.last_warnings.is_empty() {
            lines.push("  warnings:".to_string());
            for w in &self.last_warnings {
                lines.push(format!("    ⚠ {w}"));
            }
        }
        lines.join("\n")
    }

    /// Scans global and project tools directories, checks stat fingerprints for changes,
    /// validates manifests/capabilities, prompts for approval on new or modified digests,
    /// and updates `registry` in place (adding, replacing, or removing `wasm__*` tools).
    pub async fn sync_registry<F>(
        &mut self,
        registry: &mut Registry,
        mut prompt_approval: F,
    ) -> WasmSyncReport
    where
        F: FnMut(PendingWasmApproval) -> ApprovalFuture<'static>,
    {
        let mut report = WasmSyncReport::default();
        self.other_statuses.clear();

        let (candidates, scan_warnings) = self.discover_candidates();
        report.warnings.extend(scan_warnings);

        let discovered_names: BTreeSet<String> =
            candidates.iter().map(|c| c.full_name.clone()).collect();

        // Remove tools that disappeared from disk.
        let stale: Vec<String> = self
            .entries
            .keys()
            .filter(|name| !discovered_names.contains(*name))
            .cloned()
            .collect();
        for full_name in stale {
            self.entries.remove(&full_name);
            registry.remove(&full_name);
            report.removed.push(full_name.clone());
            report
                .notices
                .push(format!("wasm: unloaded removed tool `{full_name}`"));
        }

        for cand in candidates {
            // Fast path: unchanged file sizes & mtimes and already loaded.
            if let Some(existing) = self.entries.get(&cand.full_name)
                && existing.stat == cand.stat
                && registry.get(&cand.full_name).is_some()
            {
                continue;
            }

            let was_loaded = self.entries.contains_key(&cand.full_name);

            let wasm_bytes = match read_regular_file_capped(&cand.wasm_path, MAX_WASM_BYTES) {
                Ok(b) => b,
                Err(msg) => {
                    self.record_error_status(&cand, "", "", &msg, registry, &mut report);
                    continue;
                }
            };
            let manifest_bytes =
                match read_regular_file_capped(&cand.manifest_path, MAX_MANIFEST_BYTES) {
                    Ok(b) => b,
                    Err(msg) => {
                        self.record_error_status(&cand, "", "", &msg, registry, &mut report);
                        continue;
                    }
                };

            let digest = compute_tool_digest(&wasm_bytes, &manifest_bytes);
            let digest_short = short_digest(&digest).to_string();

            // If mtime changed (e.g. `touch`) without modifying bytes or scope, keep the loaded tool.
            if let Some(existing) = self.entries.get_mut(&cand.full_name)
                && existing.digest == digest
                && existing.stat.scope == cand.scope
                && registry.get(&cand.full_name).is_some()
            {
                existing.stat = cand.stat;
                continue;
            }

            let manifest_str = match std::str::from_utf8(&manifest_bytes) {
                Ok(s) => s,
                Err(e) => {
                    let msg = format!(
                        "manifest {} is not UTF-8: {e}",
                        cand.manifest_path.display()
                    );
                    self.record_error_status(&cand, &digest_short, "", &msg, registry, &mut report);
                    continue;
                }
            };
            let manifest = match WasmManifest::parse_toml(manifest_str) {
                Ok(m) => m,
                Err(e) => {
                    let msg = format!("manifest {}: {e}", cand.manifest_path.display());
                    self.record_error_status(&cand, &digest_short, "", &msg, registry, &mut report);
                    continue;
                }
            };
            let summary = manifest.capability_summary();

            // Validate paths against PathGuard BEFORE asking approval so invalid manifests
            // (e.g. `.git`, `.capy`, `.`, symlinks outside project) are rejected outright.
            let capabilities = match WasmCapabilities::from_manifest(&manifest, &self.guard) {
                Ok(c) => c,
                Err(e) => {
                    let msg = format!("tool `{}` rejected: {e}", cand.tool_name);
                    self.record_error_status(
                        &cand,
                        &digest_short,
                        &summary,
                        &msg,
                        registry,
                        &mut report,
                    );
                    continue;
                }
            };

            // Check if already approved via persistent store or `--trust-wasm <name>=<sha256>`.
            let cli_trusted = self.cli_grants.iter().any(|g| {
                (g.name == cand.tool_name || g.name == cand.full_name)
                    && g.sha256.eq_ignore_ascii_case(&digest)
            });
            let store_approved =
                match self
                    .approval_store
                    .is_approved(&cand.scope, &cand.tool_name, &digest)
                {
                    Ok(v) => v,
                    Err(e) => {
                        let msg = format!("approval store error for `{}`: {e}", cand.tool_name);
                        self.record_error_status(
                            &cand,
                            &digest_short,
                            &summary,
                            &msg,
                            registry,
                            &mut report,
                        );
                        continue;
                    }
                };

            if !cli_trusted && !store_approved {
                // If already loaded with an older digest, remove old version until new digest is approved.
                if was_loaded {
                    self.entries.remove(&cand.full_name);
                    registry.remove(&cand.full_name);
                    report.removed.push(cand.full_name.clone());
                }

                if self.headless {
                    let msg = format!(
                        "WASM tool `{}` ({}, sha256: {}) is not approved; refusing in headless mode \
                         (pass `--trust-wasm {}={digest}` or approve interactively first)",
                        cand.tool_name,
                        cand.scope.label(),
                        digest_short,
                        cand.tool_name
                    );
                    report.warnings.push(msg);
                    self.other_statuses.push(WasmToolStatus {
                        tool_name: cand.tool_name,
                        full_name: cand.full_name,
                        scope: cand.scope,
                        digest_short,
                        summary,
                        effective_read_only: false,
                        cache_hit: None,
                        compile_ms: None,
                        state: WasmToolState::UnapprovedHeadless,
                    });
                    continue;
                }

                if self
                    .session_declines
                    .is_declined(&cand.scope, &cand.tool_name, &digest)
                {
                    self.other_statuses.push(WasmToolStatus {
                        tool_name: cand.tool_name,
                        full_name: cand.full_name,
                        scope: cand.scope,
                        digest_short,
                        summary,
                        effective_read_only: false,
                        cache_hit: None,
                        compile_ms: None,
                        state: WasmToolState::Declined,
                    });
                    continue;
                }

                // Prompt BEFORE ever compiling or executing untrusted guest code!
                let prompt = manifest.approval_prompt(&cand.tool_name, &cand.scope, &digest);
                let approved = prompt_approval(PendingWasmApproval {
                    tool_name: cand.tool_name.clone(),
                    full_name: cand.full_name.clone(),
                    scope: cand.scope.clone(),
                    digest: digest.clone(),
                    manifest: manifest.clone(),
                    prompt,
                })
                .await;

                if !approved {
                    self.session_declines
                        .record(&cand.scope, &cand.tool_name, &digest);
                    report.notices.push(format!(
                        "wasm: declined `{}` (sha256: {digest_short})",
                        cand.tool_name
                    ));
                    self.other_statuses.push(WasmToolStatus {
                        tool_name: cand.tool_name,
                        full_name: cand.full_name,
                        scope: cand.scope,
                        digest_short,
                        summary,
                        effective_read_only: false,
                        cache_hit: None,
                        compile_ms: None,
                        state: WasmToolState::Declined,
                    });
                    continue;
                }

                if let Err(e) =
                    self.approval_store
                        .record_approval(&cand.scope, &cand.tool_name, &digest)
                {
                    report.warnings.push(format!(
                        "approved `{}` for this session, but failed to persist approval: {e}",
                        cand.tool_name
                    ));
                }
            }

            // Now approved — lazily initialize WasmHost and compile on a blocking thread
            // so CPU-heavy Cranelift compilation never stalls Tokio async workers or startup.
            let host = match self.ensure_host() {
                Ok(h) => h,
                Err(e) => {
                    let msg = format!(
                        "failed to initialize WASM host for `{}`: {e}",
                        cand.tool_name
                    );
                    self.record_error_status(
                        &cand,
                        &digest_short,
                        &summary,
                        &msg,
                        registry,
                        &mut report,
                    );
                    continue;
                }
            };
            let compile_host = Arc::clone(&host);
            let compiled = match tokio::task::spawn_blocking(move || {
                compile_host.compile_component(&wasm_bytes)
            })
            .await
            {
                Ok(Ok(c)) => c,
                Ok(Err(e)) => {
                    let msg = format!("failed to compile `{}`: {e}", cand.tool_name);
                    self.record_error_status(
                        &cand,
                        &digest_short,
                        &summary,
                        &msg,
                        registry,
                        &mut report,
                    );
                    continue;
                }
                Err(e) => {
                    let msg = format!("WASM compilation task failed for `{}`: {e}", cand.tool_name);
                    self.record_error_status(
                        &cand,
                        &digest_short,
                        &summary,
                        &msg,
                        registry,
                        &mut report,
                    );
                    continue;
                }
            };

            let metadata = match host
                .inspect_metadata(&compiled.component, &cand.tool_name)
                .await
            {
                Ok(m) => m,
                Err(e) => {
                    let msg = format!("failed to inspect `{}` metadata: {e}", cand.tool_name);
                    self.record_error_status(
                        &cand,
                        &digest_short,
                        &summary,
                        &msg,
                        registry,
                        &mut report,
                    );
                    continue;
                }
            };

            // Prevent colliding with non-WASM built-in/MCP tools (impossible with `wasm__`, double-checked).
            if !was_loaded && registry.get(&cand.full_name).is_some() {
                let msg = format!(
                    "WASM tool `{}` collides with an already registered tool",
                    cand.full_name
                );
                self.record_error_status(
                    &cand,
                    &digest_short,
                    &summary,
                    &msg,
                    registry,
                    &mut report,
                );
                continue;
            }

            let wasm_tool = WasmTool::new(
                cand.tool_name.clone(),
                metadata,
                Arc::clone(&host),
                compiled.component,
                capabilities,
            );
            let effective_read_only = wasm_tool.is_read_only();
            let boxed: Box<dyn Tool> = Box::new(wasm_tool);
            registry.replace(boxed);

            let status = WasmToolStatus {
                tool_name: cand.tool_name.clone(),
                full_name: cand.full_name.clone(),
                scope: cand.scope.clone(),
                digest_short: digest_short.clone(),
                summary: summary.clone(),
                effective_read_only,
                cache_hit: Some(compiled.cache_hit),
                compile_ms: Some(compiled.compile_ms),
                state: WasmToolState::Loaded,
            };
            self.entries.insert(
                cand.full_name.clone(),
                LoadedEntry {
                    stat: cand.stat,
                    digest,
                    status,
                },
            );

            let ro_tag = if effective_read_only { "ro" } else { "rw/net" };
            let cache_tag = if compiled.cache_hit {
                "cached"
            } else {
                "compiled"
            };
            if was_loaded {
                report.updated.push(cand.full_name.clone());
                report.notices.push(format!(
                    "wasm: reloaded `{}` ({}, {ro_tag}, {cache_tag} in {}ms)",
                    cand.full_name,
                    cand.scope.label(),
                    compiled.compile_ms
                ));
            } else {
                report.loaded.push(cand.full_name.clone());
                report.notices.push(format!(
                    "wasm: loaded `{}` ({}, {ro_tag}, {cache_tag} in {}ms)",
                    cand.full_name,
                    cand.scope.label(),
                    compiled.compile_ms
                ));
            }
        }

        self.last_warnings = report.warnings.clone();
        report
    }

    fn record_error_status(
        &mut self,
        cand: &DiscoveredCandidate,
        digest_short: &str,
        summary: &str,
        msg: &str,
        registry: &mut Registry,
        report: &mut WasmSyncReport,
    ) {
        if self.entries.remove(&cand.full_name).is_some() {
            registry.remove(&cand.full_name);
            report.removed.push(cand.full_name.clone());
        }
        report.warnings.push(msg.to_string());
        self.other_statuses.push(WasmToolStatus {
            tool_name: cand.tool_name.clone(),
            full_name: cand.full_name.clone(),
            scope: cand.scope.clone(),
            digest_short: digest_short.to_string(),
            summary: summary.to_string(),
            effective_read_only: false,
            cache_hit: None,
            compile_ms: None,
            state: WasmToolState::Error(msg.to_string()),
        });
    }

    fn discover_candidates(&self) -> (Vec<DiscoveredCandidate>, Vec<String>) {
        let mut by_full_name: BTreeMap<String, DiscoveredCandidate> = BTreeMap::new();
        let mut warnings = Vec::new();

        // 1. User-global tools take precedence.
        if let Some(global_dir) = &self.global_dir {
            scan_tools_dir(
                global_dir,
                ToolScope::Global,
                &mut by_full_name,
                &mut warnings,
            );
        }

        // 2. Project-local tools (cannot shadow user-global tools of the same name).
        scan_tools_dir(
            &self.project_dir,
            ToolScope::Project(self.guard.root().to_path_buf()),
            &mut by_full_name,
            &mut warnings,
        );

        (by_full_name.into_values().collect(), warnings)
    }
}

fn scan_tools_dir(
    dir: &Path,
    scope: ToolScope,
    out: &mut BTreeMap<String, DiscoveredCandidate>,
    warnings: &mut Vec<String>,
) {
    let entries = match fs::read_dir(dir) {
        Ok(rd) => rd,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => {
            warnings.push(format!(
                "failed to scan WASM tools directory {}: {e}",
                dir.display()
            ));
            return;
        }
    };

    let mut wasm_files: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("wasm") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            warnings.push(format!(
                "skipping symlinked WASM tool {} (symlinks are not allowed in tools directory)",
                path.display()
            ));
            continue;
        }
        if meta.is_file() {
            wasm_files.push(path);
        }
    }
    wasm_files.sort();

    for wasm_path in wasm_files {
        let Some(stem) = wasm_path.file_stem().and_then(|s| s.to_str()) else {
            continue;
        };
        let tool_name = stem.to_string();
        let manifest_path = wasm_path.with_extension("toml");
        let manifest_meta = match fs::symlink_metadata(&manifest_path) {
            Ok(meta) if meta.file_type().is_symlink() => {
                warnings.push(format!(
                    "skipping WASM tool `{tool_name}` ({}): manifest {} is a symlink (symlinks are not allowed)",
                    scope.label(),
                    manifest_path.display()
                ));
                continue;
            }
            Ok(meta) if meta.is_file() => meta,
            _ => {
                warnings.push(format!(
                    "skipping WASM tool `{tool_name}` ({}): missing required manifest {}",
                    scope.label(),
                    manifest_path.display()
                ));
                continue;
            }
        };

        let full_name = sanitize_wasm_tool_name(&tool_name);
        if let Some(existing) = out.get(&full_name) {
            warnings.push(format!(
                "ignoring {} WASM tool `{tool_name}` ({}): collides with {} tool `{}` (user-global takes precedence)",
                scope.label(),
                wasm_path.display(),
                existing.scope.label(),
                existing.tool_name
            ));
            continue;
        }

        let Ok(wasm_meta) = fs::symlink_metadata(&wasm_path) else {
            continue;
        };
        if wasm_meta.file_type().is_symlink() || !wasm_meta.is_file() {
            continue;
        }
        if wasm_meta.len() > MAX_WASM_BYTES {
            warnings.push(format!(
                "skipping WASM tool `{tool_name}` ({}): binary size {} exceeds {} MB limit",
                scope.label(),
                wasm_meta.len(),
                MAX_WASM_BYTES / (1024 * 1024)
            ));
            continue;
        }
        if manifest_meta.len() > MAX_MANIFEST_BYTES {
            warnings.push(format!(
                "skipping WASM tool `{tool_name}` ({}): manifest size {} exceeds {} KiB limit",
                scope.label(),
                manifest_meta.len(),
                MAX_MANIFEST_BYTES / 1024
            ));
            continue;
        }

        let stat = FileStatKey {
            wasm_path: wasm_path.clone(),
            wasm_len: wasm_meta.len(),
            wasm_mtime: wasm_meta.modified().ok(),
            manifest_path: manifest_path.clone(),
            manifest_len: manifest_meta.len(),
            manifest_mtime: manifest_meta.modified().ok(),
            scope: scope.clone(),
        };

        out.insert(
            full_name.clone(),
            DiscoveredCandidate {
                tool_name,
                full_name,
                scope: scope.clone(),
                wasm_path,
                manifest_path,
                stat,
            },
        );
    }
}

fn read_regular_file_capped(path: &Path, max_bytes: u64) -> Result<Vec<u8>, String> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| format!("failed to stat {}: {e}", path.display()))?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!(
            "refusing to read non-regular or symlinked file {}",
            path.display()
        ));
    }
    if meta.len() > max_bytes {
        return Err(format!(
            "file {} ({} bytes) exceeds {} byte limit",
            path.display(),
            meta.len(),
            max_bytes
        ));
    }

    let mut open_opts = fs::OpenOptions::new();
    open_opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        open_opts.custom_flags(libc::O_NOFOLLOW);
    }
    let file = open_opts
        .open(path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    let mut reader = file.take(max_bytes.saturating_add(1));
    reader
        .read_to_end(&mut buf)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if (buf.len() as u64) > max_bytes {
        return Err(format!(
            "file {} grew beyond {} byte limit while reading",
            path.display(),
            max_bytes
        ));
    }
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[tokio::test]
    async fn wasm_manager_new_initializes_host_lazily() {
        let dir = TempDir::new().unwrap();
        let guard = PathGuard::new(dir.path(), &[]).unwrap();
        let mut manager = WasmManager::new(guard, Vec::new(), true).unwrap();
        assert!(
            manager.host().is_none(),
            "WasmManager::new must not eagerly compile/init WasmHost"
        );

        // Isolate from any user-global WASM tools on the test machine and sync an empty project dir.
        manager.global_dir = None;
        let mut registry = Registry::new();
        let report = manager
            .sync_registry(&mut registry, |_| Box::pin(async { false }))
            .await;
        assert!(!report.has_changes());
        assert!(
            manager.host().is_none(),
            "sync_registry with no approved tools must keep WasmHost uninitialized"
        );

        // First call to ensure_host() initializes the host; subsequent calls reuse the same Arc.
        let first = manager.ensure_host().expect("lazy WasmHost init");
        assert!(manager.host().is_some());
        let second = manager.ensure_host().expect("cached WasmHost");
        assert!(Arc::ptr_eq(&first, &second));
    }
}

use anyhow::{Context, Result, bail};
use capy_core::config;
#[cfg(any(feature = "tui", test))]
use capy_core::session::utc_now_rfc3339;
#[cfg(any(feature = "tui", test))]
use capy_tools::PathGuard;
use serde::{Deserialize, Serialize};
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
#[cfg(unix)]
use std::time::Duration;
#[cfg(any(feature = "tui", test))]
use tokio::sync::mpsc;

pub const MAX_ATTACHMENT_BYTES: usize = 64 * 1024;
#[cfg(unix)]
const MAX_IPC_LINE_BYTES: usize = 256 * 1024;
#[cfg(any(feature = "tui", test))]
const MAX_DISK_READ_BYTES: u64 = 2 * 1024 * 1024;
#[cfg(unix)]
const IPC_IO_TIMEOUT: Duration = Duration::from_secs(2);
#[cfg(all(unix, any(feature = "tui", test)))]
const MAX_CONCURRENT_IPC_CONNS: usize = 16;

const VSCODE_EXT_DIR_NAME: &str = concat!("capy.capy-ide-", env!("CARGO_PKG_VERSION"));
const VSCODE_PACKAGE_JSON: &str = include_str!("../editors/vscode/package.json");
const VSCODE_EXTENSION_JS: &str = include_str!("../editors/vscode/extension.js");
const VSCODE_README_MD: &str = include_str!("../editors/vscode/README.md");

const ZED_TASK_LABEL: &str = "Send Selection to Capy";

#[cfg(any(feature = "tui", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IdeSelection {
    pub path: String,
    pub display_path: String,
    pub start_line: Option<u32>,
    pub end_line: Option<u32>,
    pub text: String,
    pub truncated: bool,
}

#[cfg(any(feature = "tui", test))]
impl IdeSelection {
    pub fn chip_label(&self) -> String {
        match (self.start_line, self.end_line) {
            (Some(s), Some(e)) if s == e => format!("@{}:L{s}", self.display_path),
            (Some(s), Some(e)) => format!("@{}:L{s}-L{e}", self.display_path),
            (Some(s), None) => format!("@{}:L{s}", self.display_path),
            _ => format!("@{}", self.display_path),
        }
    }
}

#[cfg(feature = "tui")]
impl From<IdeSelection> for capy_tui::ContextAttachment {
    fn from(s: IdeSelection) -> Self {
        Self {
            path: s.path,
            display_path: s.display_path,
            start_line: s.start_line,
            end_line: s.end_line,
            text: s.text,
            truncated: s.truncated,
        }
    }
}

#[cfg(any(feature = "tui", test))]
#[cfg_attr(not(feature = "tui"), allow(dead_code))]
#[derive(Debug, Clone)]
pub enum IdeIncomingEvent {
    Pinned(IdeSelection),
    Live(Option<IdeSelection>),
    Warning(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdeInstanceRecord {
    pub pid: u32,
    pub cwd: String,
    pub socket: String,
    pub started_at: String,
    #[serde(default)]
    pub last_active_ms: u64,
    #[serde(default)]
    pub ancestor_pids: Vec<u32>,
}

#[cfg(all(unix, any(feature = "tui", test)))]
fn parent_pid_of(pid: u32) -> Option<u32> {
    if pid <= 1 {
        return None;
    }
    if pid == std::process::id() {
        // SAFETY: `getppid` is always safe to call and has no preconditions.
        let ppid = unsafe { libc::getppid() };
        return u32::try_from(ppid).ok().filter(|&p| p > 1);
    }
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let after_comm = stat.rsplit_once(')')?.1;
        let ppid_str = after_comm.split_whitespace().nth(1)?;
        ppid_str.parse::<u32>().ok().filter(|&p| p > 1)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let out = std::process::Command::new("ps")
            .args(["-o", "ppid=", "-p", &pid.to_string()])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|&p| p > 1)
    }
}

/// Walks up to 6 parent PIDs so VS Code / Cursor can match `terminal.processId`
/// to the exact terminal tab running this `capy` instance.
#[cfg(all(unix, any(feature = "tui", test)))]
fn collect_ancestor_pids() -> Vec<u32> {
    let mut out = Vec::new();
    let mut cur = std::process::id();
    for _ in 0..6 {
        let Some(ppid) = parent_pid_of(cur) else {
            break;
        };
        if out.contains(&ppid) {
            break;
        }
        out.push(ppid);
        cur = ppid;
    }
    out
}

#[cfg(any(feature = "tui", test))]
fn now_epoch_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum IdeMessage {
    #[serde(rename = "pin_selection")]
    Pin {
        path: String,
        #[serde(default)]
        start_line: Option<u32>,
        #[serde(default)]
        end_line: Option<u32>,
        #[serde(default)]
        text: Option<String>,
    },
    #[serde(rename = "live_selection")]
    Live {
        path: String,
        #[serde(default)]
        start_line: Option<u32>,
        #[serde(default)]
        end_line: Option<u32>,
        #[serde(default)]
        text: Option<String>,
    },
    #[serde(rename = "clear_live_selection")]
    ClearLive,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdeResponse {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

pub fn ide_dir() -> Result<PathBuf> {
    let base = config::user_data_dir()
        .ok_or_else(|| anyhow::anyhow!("cannot determine user data directory for IDE IPC"))?;
    Ok(base.join("ide"))
}

/// Formats a user prompt with prepended `<context ...>` blocks for attached IDE selections.
#[cfg(feature = "tui")]
pub fn format_prompt_with_tui_attachments(
    prompt: &str,
    attachments: &[capy_tui::ContextAttachment],
) -> String {
    if attachments.is_empty() {
        return prompt.to_string();
    }
    let mut out = String::new();
    for att in attachments {
        out.push_str(&format_context_block(
            &att.display_path,
            att.start_line,
            att.end_line,
            &att.text,
            att.truncated,
        ));
        out.push('\n');
    }
    out.push('\n');
    out.push_str(prompt);
    out
}

#[cfg(any(feature = "tui", test))]
fn format_context_block(
    display_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
    text: &str,
    truncated: bool,
) -> String {
    let safe_path = display_path.replace('"', "'");
    let lines_attr = match (start_line, end_line) {
        (Some(s), Some(e)) if s == e => format!(" lines=\"{s}\""),
        (Some(s), Some(e)) => format!(" lines=\"{s}-{e}\""),
        (Some(s), None) => format!(" lines=\"{s}\""),
        _ => String::new(),
    };
    let trunc_attr = if truncated { " truncated=\"true\"" } else { "" };
    let body = text.trim_end_matches('\n');
    format!("<context path=\"{safe_path}\"{lines_attr}{trunc_attr}>\n{body}\n</context>")
}

#[cfg(any(feature = "tui", test))]
fn is_sensitive_external_path(path: &Path) -> bool {
    if let Some(home) = config::home_dir() {
        let canon_home = home.canonicalize().unwrap_or(home);
        for rel in capy_core::sandbox::DEFAULT_DENIED_READ_HOME_SUBPATHS {
            let denied = canon_home.join(rel);
            let denied_canon = denied.canonicalize().unwrap_or(denied);
            if path == denied_canon || path.starts_with(&denied_canon) {
                return true;
            }
        }
    }
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name == ".env"
        || name.starts_with(".env.")
        || name.ends_with(".pem")
        || name.ends_with(".key")
        || name.ends_with(".p12")
        || name.ends_with(".pfx")
        || name == "credentials"
        || name == "credentials.toml"
        || name == ".netrc"
        || name == ".git-credentials"
        || name == ".npmrc"
        || name == ".pypirc"
        || name == "id_rsa"
        || name == "id_ed25519"
        || name == "id_ecdsa"
        || name == "id_dsa"
    {
        return true;
    }
    for comp in path.components() {
        let s = comp.as_os_str().to_string_lossy().to_ascii_lowercase();
        if matches!(
            s.as_str(),
            ".git" | ".ssh" | ".aws" | ".gnupg" | ".kube" | ".docker"
        ) {
            return true;
        }
    }
    false
}

#[cfg(any(feature = "tui", test))]
fn read_bounded_utf8_file(path: &Path) -> std::result::Result<String, String> {
    let meta =
        fs::metadata(path).map_err(|e| format!("failed to stat `{}`: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("`{}` is not a regular file", path.display()));
    }
    if meta.len() > MAX_DISK_READ_BYTES {
        return Err(format!(
            "`{}` exceeds {} MB IDE read limit",
            path.display(),
            MAX_DISK_READ_BYTES / (1024 * 1024)
        ));
    }
    let file =
        fs::File::open(path).map_err(|e| format!("failed to open `{}`: {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_DISK_READ_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("failed to read `{}`: {e}", path.display()))?;
    if bytes.len() as u64 > MAX_DISK_READ_BYTES {
        return Err(format!(
            "`{}` exceeds {} MB IDE read limit",
            path.display(),
            MAX_DISK_READ_BYTES / (1024 * 1024)
        ));
    }
    String::from_utf8(bytes).map_err(|_| format!("`{}` is not valid UTF-8 text", path.display()))
}

/// Validates and normalizes an incoming IDE selection against `PathGuard` and size caps.
#[cfg(any(feature = "tui", test))]
pub fn build_selection(
    cwd: &Path,
    guard: &PathGuard,
    raw_path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
    maybe_text: Option<String>,
) -> std::result::Result<IdeSelection, String> {
    let trimmed_path = raw_path.trim();
    if trimmed_path.is_empty() {
        return Err("selection is missing a file path".into());
    }
    let path_obj = Path::new(trimmed_path);
    let abs_path = if path_obj.is_absolute() {
        path_obj.to_path_buf()
    } else {
        cwd.join(path_obj)
    };
    let canonical_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    let canonical_or_abs = abs_path.canonicalize().unwrap_or_else(|_| abs_path.clone());

    let inside_project = canonical_or_abs.starts_with(&canonical_cwd);
    if inside_project {
        let rel = canonical_or_abs
            .strip_prefix(&canonical_cwd)
            .unwrap_or(&canonical_or_abs);
        let rel_str = rel.to_string_lossy();
        if let Err(err) = guard.resolve_write(&rel_str) {
            return Err(format!(
                "blocked sensitive or denied path `{rel_str}`: {err}"
            ));
        }
    } else if is_sensitive_external_path(&canonical_or_abs) {
        return Err(format!(
            "blocked sensitive file `{}`",
            canonical_or_abs.display()
        ));
    }

    let display_path = if inside_project {
        canonical_or_abs
            .strip_prefix(&canonical_cwd)
            .unwrap_or(&canonical_or_abs)
            .to_string_lossy()
            .into_owned()
    } else {
        canonical_or_abs.display().to_string()
    };

    let (mut resolved_start, mut resolved_end) = match (start_line, end_line) {
        (Some(s), Some(e)) => (Some(s.min(e).max(1)), Some(s.max(e).max(1))),
        (Some(s), None) => (Some(s.max(1)), None),
        (None, Some(e)) => (Some(e.max(1)), Some(e.max(1))),
        (None, None) => (None, None),
    };

    let raw_text = match maybe_text {
        Some(t) if !t.trim().is_empty() => t,
        _ => {
            // If no literal text was supplied, read the requested line slice from disk
            // (strictly confined to inside-project PathGuard-approved files).
            if !inside_project {
                return Err("selection text is empty for file outside current workspace".into());
            }
            let content = read_bounded_utf8_file(&canonical_or_abs)?;
            let lines: Vec<&str> = content.lines().collect();
            let s = resolved_start.unwrap_or(1).max(1) as usize;
            let e = resolved_end.unwrap_or(s as u32).max(s as u32) as usize;
            if s > lines.len() {
                return Err(format!(
                    "line {s} is past end of `{display_path}` ({} lines)",
                    lines.len()
                ));
            }
            let slice_end = e.min(lines.len());
            resolved_start = Some(s as u32);
            resolved_end = Some(slice_end as u32);
            lines[s - 1..slice_end].join("\n")
        }
    };

    // Zed Tasks provide `$ZED_ROW` + `$ZED_SELECTED_TEXT` without an explicit end line.
    // Match the exact line range in the file near `row` for workspace files (or fall back
    // to line-count span without touching disk for files outside the workspace).
    if resolved_end.is_none()
        && let Some(row) = resolved_start
    {
        let (s, e) = if inside_project {
            infer_line_range(&canonical_or_abs, row, &raw_text)
        } else {
            let span_lines = raw_text
                .trim_end_matches(['\r', '\n'])
                .split('\n')
                .count()
                .max(1) as u32;
            (row, row.saturating_add(span_lines - 1))
        };
        resolved_start = Some(s);
        resolved_end = Some(e);
    }

    let (text, truncated) = truncate_utf8(&raw_text, MAX_ATTACHMENT_BYTES);
    Ok(IdeSelection {
        path: canonical_or_abs.display().to_string(),
        display_path,
        start_line: resolved_start,
        end_line: resolved_end,
        text,
        truncated,
    })
}

/// Infers `(start_line, end_line)` (1-indexed, inclusive) when only an anchor `row`
/// (e.g. Zed's `$ZED_ROW`) and `selected_text` are provided.
#[cfg(any(feature = "tui", test))]
pub fn infer_line_range(file_path: &Path, anchor_row: u32, selected_text: &str) -> (u32, u32) {
    let trimmed_newlines = selected_text.trim_end_matches(['\r', '\n']);
    let span_lines = trimmed_newlines.split('\n').count().max(1) as u32;
    let fallback = (anchor_row, anchor_row.saturating_add(span_lines - 1));

    let Ok(content) = read_bounded_utf8_file(file_path) else {
        return fallback;
    };
    let needle = trimmed_newlines.replace("\r\n", "\n");
    if needle.is_empty() {
        return fallback;
    }
    let haystack = content.replace("\r\n", "\n");
    let mut best: Option<(u32, u32, u32)> = None;
    let mut search_from = 0usize;
    while let Some(rel_idx) = haystack[search_from..].find(&needle) {
        let abs_idx = search_from + rel_idx;
        let start = (haystack[..abs_idx].bytes().filter(|&b| b == b'\n').count() as u32) + 1;
        let end = start.saturating_add(span_lines - 1);
        let dist = if anchor_row >= start && anchor_row <= end {
            0
        } else if anchor_row < start {
            start - anchor_row
        } else {
            anchor_row - end
        };
        if best.is_none_or(|(_, _, bd)| dist < bd) {
            best = Some((start, end, dist));
            if dist == 0 {
                break;
            }
        }
        let step = haystack[abs_idx..].chars().next().map_or(1, char::len_utf8);
        search_from = abs_idx + step;
    }
    best.map(|(s, e, _)| (s, e)).unwrap_or(fallback)
}

fn truncate_utf8(input: &str, max_bytes: usize) -> (String, bool) {
    if input.len() <= max_bytes {
        return (input.to_string(), false);
    }
    let cut = input.floor_char_boundary(max_bytes);
    (input[..cut].to_string(), true)
}

#[cfg(unix)]
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    let Ok(raw) = libc::pid_t::try_from(pid) else {
        return false;
    };
    // SAFETY: `kill(pid, 0)` only checks process existence without delivering a signal.
    let rc = unsafe { libc::kill(raw, 0) };
    if rc == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
fn is_pid_alive(_pid: u32) -> bool {
    false
}

#[cfg(all(unix, any(feature = "tui", test)))]
fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
}

#[cfg(all(unix, any(feature = "tui", test)))]
fn prune_stale_instances(dir: &Path) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("capy-") || !name.ends_with(".json") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            let _ = fs::remove_file(&path);
            continue;
        };
        match serde_json::from_str::<IdeInstanceRecord>(&raw) {
            Ok(rec) => {
                if !is_pid_alive(rec.pid) {
                    let _ = fs::remove_file(&path);
                    let _ = fs::remove_file(&rec.socket);
                }
            }
            Err(_) => {
                let _ = fs::remove_file(&path);
            }
        }
    }
}

pub fn list_live_instances_in(dir: &Path) -> Vec<IdeInstanceRecord> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with("capy-") || !name.ends_with(".json") {
            continue;
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        if let Ok(rec) = serde_json::from_str::<IdeInstanceRecord>(&raw)
            && is_pid_alive(rec.pid)
            && Path::new(&rec.socket).exists()
        {
            out.push(rec);
        }
    }
    out.sort_by(|a, b| {
        b.last_active_ms
            .cmp(&a.last_active_ms)
            .then_with(|| b.started_at.cmp(&a.started_at))
    });
    out
}

pub fn pick_instance_for_file<'a>(
    instances: &'a [IdeInstanceRecord],
    file_path: Option<&Path>,
) -> Option<&'a IdeInstanceRecord> {
    if instances.is_empty() {
        return None;
    }
    if let Some(fp) = file_path {
        let canon = fp.canonicalize().unwrap_or_else(|_| fp.to_path_buf());
        let mut best: Option<(&IdeInstanceRecord, usize)> = None;
        for inst in instances {
            let inst_cwd = Path::new(&inst.cwd);
            if canon.starts_with(inst_cwd) {
                let len = inst.cwd.len();
                let is_better = match best {
                    None => true,
                    Some((prev, prev_len)) => {
                        len > prev_len
                            || (len == prev_len
                                && (inst.last_active_ms, inst.started_at.as_str())
                                    > (prev.last_active_ms, prev.started_at.as_str()))
                    }
                };
                if is_better {
                    best = Some((inst, len));
                }
            }
        }
        if let Some((inst, _)) = best {
            return Some(inst);
        }
    }
    instances.iter().max_by(|a, b| {
        a.last_active_ms
            .cmp(&b.last_active_ms)
            .then_with(|| a.started_at.cmp(&b.started_at))
    })
}

#[cfg(all(unix, any(feature = "tui", test)))]
fn write_private_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;

    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("missing parent directory for {}", path.display()))?;
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("record");
    let tmp = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .mode(0o600)
        .open(&tmp)
        .with_context(|| format!("failed to open temp file {}", tmp.display()))?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, path)
        .with_context(|| format!("failed to rename {} to {}", tmp.display(), path.display()))?;
    Ok(())
}

/// Lifecycle guard for an active interactive `capy` IDE Unix socket bridge.
/// Automatically removes its socket and instance descriptor on drop.
#[cfg(any(feature = "tui", test))]
pub struct IdeBridgeHandle {
    socket_path: Option<PathBuf>,
    record_path: Option<PathBuf>,
    #[cfg(unix)]
    record_template: Option<IdeInstanceRecord>,
    #[cfg(unix)]
    path_guard: Option<std::sync::Arc<std::sync::RwLock<PathGuard>>>,
    task: Option<tokio::task::JoinHandle<()>>,
}

#[cfg(any(feature = "tui", test))]
impl IdeBridgeHandle {
    pub fn socket_path(&self) -> Option<&Path> {
        self.socket_path.as_deref()
    }

    /// Refreshes the active `PathGuard` (e.g. after `/setup` updates `permissions.deny_paths`).
    #[cfg(unix)]
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub fn update_path_guard(&self, new_guard: PathGuard) {
        if let Some(lock) = &self.path_guard
            && let Ok(mut guard) = lock.write()
        {
            *guard = new_guard;
        }
    }

    #[cfg(not(unix))]
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub fn update_path_guard(&self, _new_guard: PathGuard) {}

    /// Bumps `last_active_ms` in this session's descriptor so same-repo IDE selections
    /// route to the `capy` terminal the user last focused or interacted with.
    #[cfg(unix)]
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub fn touch_active(&self) {
        let (Some(rec_path), Some(tmpl)) = (&self.record_path, &self.record_template) else {
            return;
        };
        let mut updated = tmpl.clone();
        updated.last_active_ms = now_epoch_ms();
        if let Ok(bytes) = serde_json::to_vec_pretty(&updated) {
            let _ = write_private_atomic(rec_path, &bytes);
        }
    }

    #[cfg(not(unix))]
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub fn touch_active(&self) {}

    #[cfg(unix)]
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub fn start(
        cwd: PathBuf,
        path_guard: PathGuard,
    ) -> Result<(Self, mpsc::Receiver<IdeIncomingEvent>)> {
        let dir = ide_dir()?;
        Self::start_in(dir, cwd, path_guard)
    }

    #[cfg(unix)]
    pub fn start_in(
        dir: PathBuf,
        cwd: PathBuf,
        path_guard: PathGuard,
    ) -> Result<(Self, mpsc::Receiver<IdeIncomingEvent>)> {
        use std::sync::{Arc, RwLock};
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::UnixListener;
        use tokio::sync::Semaphore;
        use tokio::task::JoinSet;

        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create IDE IPC dir {}", dir.display()))?;
        set_mode(&dir, 0o700);
        prune_stale_instances(&dir);

        let pid = std::process::id();
        let socket_path = dir.join(format!("capy-{pid}.sock"));
        let record_path = dir.join(format!("capy-{pid}.json"));
        let _ = fs::remove_file(&socket_path);

        let listener = UnixListener::bind(&socket_path)
            .with_context(|| format!("failed to bind IDE socket {}", socket_path.display()))?;
        set_mode(&socket_path, 0o600);

        let canonical_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.clone());
        let record = IdeInstanceRecord {
            pid,
            cwd: canonical_cwd.display().to_string(),
            socket: socket_path.display().to_string(),
            started_at: utc_now_rfc3339(),
            last_active_ms: now_epoch_ms(),
            ancestor_pids: collect_ancestor_pids(),
        };
        write_private_atomic(&record_path, &serde_json::to_vec_pretty(&record)?)?;

        let shared_guard = Arc::new(RwLock::new(path_guard));
        let task_guard = Arc::clone(&shared_guard);
        let (tx, rx) = mpsc::channel(32);
        let task = tokio::spawn(async move {
            let conn_limit = Arc::new(Semaphore::new(MAX_CONCURRENT_IPC_CONNS));
            let mut conn_tasks: JoinSet<()> = JoinSet::new();
            loop {
                while conn_tasks.try_join_next().is_some() {}
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let Ok(permit) = Arc::clone(&conn_limit).acquire_owned().await else {
                    break;
                };
                let tx = tx.clone();
                let cwd = canonical_cwd.clone();
                let guard_lock = Arc::clone(&task_guard);
                conn_tasks.spawn(async move {
                    let _permit = permit;
                    let (read_half, mut write_half) = stream.into_split();
                    let limited = read_half.take(MAX_IPC_LINE_BYTES as u64);
                    let mut reader = BufReader::new(limited);
                    let mut line = String::new();
                    let Ok(Ok(n)) =
                        tokio::time::timeout(IPC_IO_TIMEOUT, reader.read_line(&mut line)).await
                    else {
                        return;
                    };
                    if n == 0 {
                        return;
                    }
                    let resp = match serde_json::from_str::<IdeMessage>(line.trim()) {
                        Ok(IdeMessage::ClearLive) => {
                            let _ = tx.send(IdeIncomingEvent::Live(None)).await;
                            IdeResponse {
                                ok: true,
                                message: None,
                            }
                        }
                        Ok(IdeMessage::Pin {
                            path,
                            start_line,
                            end_line,
                            text,
                        }) => {
                            let guard = match guard_lock.read() {
                                Ok(g) => g.clone(),
                                Err(e) => e.into_inner().clone(),
                            };
                            let built = tokio::task::spawn_blocking(move || {
                                build_selection(&cwd, &guard, &path, start_line, end_line, text)
                            })
                            .await
                            .unwrap_or_else(|e| Err(format!("IDE selection task failed: {e}")));
                            match built {
                                Ok(sel) => {
                                    let label = sel.chip_label();
                                    let _ = tx.send(IdeIncomingEvent::Pinned(sel)).await;
                                    IdeResponse {
                                        ok: true,
                                        message: Some(format!("attached {label}")),
                                    }
                                }
                                Err(reason) => {
                                    let _ = tx
                                        .send(IdeIncomingEvent::Warning(format!(
                                            "IDE selection rejected: {reason}"
                                        )))
                                        .await;
                                    IdeResponse {
                                        ok: false,
                                        message: Some(reason),
                                    }
                                }
                            }
                        }
                        Ok(IdeMessage::Live {
                            path,
                            start_line,
                            end_line,
                            text,
                        }) => {
                            let guard = match guard_lock.read() {
                                Ok(g) => g.clone(),
                                Err(e) => e.into_inner().clone(),
                            };
                            let built = tokio::task::spawn_blocking(move || {
                                build_selection(&cwd, &guard, &path, start_line, end_line, text)
                            })
                            .await
                            .unwrap_or_else(|e| Err(format!("IDE selection task failed: {e}")));
                            match built {
                                Ok(sel) => {
                                    let _ = tx.send(IdeIncomingEvent::Live(Some(sel))).await;
                                    IdeResponse {
                                        ok: true,
                                        message: None,
                                    }
                                }
                                Err(reason) => IdeResponse {
                                    ok: false,
                                    message: Some(reason),
                                },
                            }
                        }
                        Err(err) => IdeResponse {
                            ok: false,
                            message: Some(format!("invalid IDE message: {err}")),
                        },
                    };
                    if let Ok(mut bytes) = serde_json::to_vec(&resp) {
                        bytes.push(b'\n');
                        let _ = tokio::time::timeout(IPC_IO_TIMEOUT, write_half.write_all(&bytes))
                            .await;
                    }
                });
            }
        });

        Ok((
            Self {
                socket_path: Some(socket_path),
                record_path: Some(record_path),
                record_template: Some(record),
                path_guard: Some(shared_guard),
                task: Some(task),
            },
            rx,
        ))
    }

    #[cfg(not(unix))]
    pub fn start(
        _cwd: PathBuf,
        _path_guard: PathGuard,
    ) -> Result<(Self, mpsc::Receiver<IdeIncomingEvent>)> {
        let (_tx, rx) = mpsc::channel(1);
        Ok((
            Self {
                socket_path: None,
                record_path: None,
                task: None,
            },
            rx,
        ))
    }
}

#[cfg(any(feature = "tui", test))]
impl Drop for IdeBridgeHandle {
    fn drop(&mut self) {
        if let Some(task) = self.task.take() {
            task.abort();
        }
        if let Some(sock) = self.socket_path.take() {
            let _ = fs::remove_file(sock);
        }
        if let Some(rec) = self.record_path.take() {
            let _ = fs::remove_file(rec);
        }
    }
}

/// Sends a pinned code selection to the matching running interactive `capy` instance.
#[cfg(unix)]
pub async fn send_selection_in_dir(
    dir: &Path,
    path: &str,
    start_line: Option<u32>,
    end_line: Option<u32>,
    text: Option<String>,
) -> Result<String> {
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tokio::net::UnixStream;

    let instances = list_live_instances_in(dir);
    let Some(target) = pick_instance_for_file(&instances, Some(Path::new(path))) else {
        bail!("no running interactive `capy` session found — run `capy` in your terminal first");
    };

    // Cap outgoing selection to MAX_ATTACHMENT_BYTES + 1 so oversized selections stay well
    // inside `MAX_IPC_LINE_BYTES` and trigger clean server-side `truncated = true` instead of
    // getting cut mid-JSON.
    let bounded_text = text.map(|t| truncate_utf8(&t, MAX_ATTACHMENT_BYTES + 1).0);

    let stream = tokio::time::timeout(IPC_IO_TIMEOUT, UnixStream::connect(&target.socket))
        .await
        .map_err(|_| {
            anyhow::anyhow!(
                "timed out connecting to capy IDE socket at {}",
                target.socket
            )
        })?
        .with_context(|| format!("failed to connect to capy IDE socket at {}", target.socket))?;
    let (read_half, mut write_half) = stream.into_split();
    let msg = IdeMessage::Pin {
        path: path.to_string(),
        start_line,
        end_line,
        text: bounded_text,
    };
    let mut payload = serde_json::to_vec(&msg)?;
    payload.push(b'\n');
    tokio::time::timeout(IPC_IO_TIMEOUT, async {
        write_half.write_all(&payload).await?;
        let _ = write_half.shutdown().await;
        Ok::<(), std::io::Error>(())
    })
    .await
    .map_err(|_| anyhow::anyhow!("timed out sending selection to capy IDE socket"))??;

    let mut reader = BufReader::new(read_half.take(MAX_IPC_LINE_BYTES as u64));
    let mut line = String::new();
    tokio::time::timeout(IPC_IO_TIMEOUT, reader.read_line(&mut line))
        .await
        .map_err(|_| anyhow::anyhow!("timed out waiting for capy IDE bridge response"))??;
    if line.trim().is_empty() {
        bail!("capy IDE bridge closed the connection without responding");
    }
    let resp: IdeResponse = serde_json::from_str(line.trim())
        .with_context(|| format!("unexpected IDE bridge response: {}", line.trim()))?;
    if resp.ok {
        Ok(resp
            .message
            .unwrap_or_else(|| "attached selection to capy".into()))
    } else {
        bail!(
            "{}",
            resp.message
                .unwrap_or_else(|| "capy rejected selection".into())
        )
    }
}

#[cfg(not(unix))]
pub async fn send_selection_in_dir(
    _dir: &Path,
    _path: &str,
    _start_line: Option<u32>,
    _end_line: Option<u32>,
    _text: Option<String>,
) -> Result<String> {
    bail!("IDE Unix socket bridge is currently supported on macOS and Linux")
}

#[derive(Debug, PartialEq, Eq)]
pub struct ParsedAttachArgs {
    pub use_zed_env: bool,
    pub read_stdin: bool,
    pub path: Option<String>,
    pub start_line: Option<u32>,
    pub end_line: Option<u32>,
    pub text: Option<String>,
}

/// Splits `/attach` arguments while respecting single/double quotes so paths with spaces work.
fn split_attach_tokens(raw: &str) -> std::result::Result<Vec<String>, String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut in_token = false;

    for ch in raw.chars() {
        if escaped {
            current.push(ch);
            escaped = false;
            in_token = true;
            continue;
        }
        match quote {
            Some('"') => match ch {
                '\\' => escaped = true,
                '"' => quote = None,
                _ => current.push(ch),
            },
            Some('\'') => match ch {
                '\'' => quote = None,
                _ => current.push(ch),
            },
            Some(_) => unreachable!(),
            None => match ch {
                '\\' => {
                    escaped = true;
                    in_token = true;
                }
                '"' | '\'' => {
                    quote = Some(ch);
                    in_token = true;
                }
                c if c.is_whitespace() => {
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                }
                _ => {
                    current.push(ch);
                    in_token = true;
                }
            },
        }
    }
    if escaped {
        current.push('\\');
    }
    if quote.is_some() {
        return Err("unterminated quote in /attach arguments".into());
    }
    if in_token {
        tokens.push(current);
    }
    Ok(tokens)
}

pub fn parse_attach_args(raw_args: &str) -> std::result::Result<ParsedAttachArgs, String> {
    let tokens = split_attach_tokens(raw_args)?;
    let mut parsed = ParsedAttachArgs {
        use_zed_env: false,
        read_stdin: false,
        path: None,
        start_line: None,
        end_line: None,
        text: None,
    };

    let mut i = 0;
    while i < tokens.len() {
        match tokens[i].as_str() {
            "--zed" => parsed.use_zed_env = true,
            "--stdin" => parsed.read_stdin = true,
            "--start" => {
                i += 1;
                let v = tokens
                    .get(i)
                    .ok_or_else(|| "--start requires a line number".to_string())?;
                parsed.start_line = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid --start `{v}`"))?,
                );
            }
            "--end" => {
                i += 1;
                let v = tokens
                    .get(i)
                    .ok_or_else(|| "--end requires a line number".to_string())?;
                parsed.end_line = Some(
                    v.parse::<u32>()
                        .map_err(|_| format!("invalid --end `{v}`"))?,
                );
            }
            "--text" => {
                let rest = tokens[i + 1..].join(" ");
                if !rest.is_empty() {
                    parsed.text = Some(rest);
                }
                break;
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown /attach option: {other}"));
            }
            pos => {
                if parsed.path.is_none() {
                    parsed.path = Some(pos.to_string());
                } else {
                    return Err(format!("unexpected extra /attach argument: {pos}"));
                }
            }
        }
        i += 1;
    }
    Ok(parsed)
}

/// Handles `capy -p "/attach ..."` (including `capy -p "/attach --zed"` for Zed Tasks).
pub async fn handle_headless_attach(raw_args: &str) -> Result<String> {
    let dir = ide_dir()?;
    let mut parsed = parse_attach_args(raw_args).map_err(crate::exit::UsageError::new)?;

    if parsed.use_zed_env {
        if parsed.path.is_none() {
            parsed.path = std::env::var("ZED_FILE")
                .ok()
                .filter(|s| !s.trim().is_empty());
        }
        if parsed.start_line.is_none() {
            parsed.start_line = std::env::var("ZED_ROW")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok());
        }
        if parsed.text.is_none() {
            parsed.text = std::env::var("ZED_SELECTED_TEXT")
                .ok()
                .filter(|s| !s.trim().is_empty());
        }
    } else if parsed.read_stdin && parsed.text.is_none() {
        let mut bytes = Vec::new();
        std::io::stdin()
            .take((MAX_ATTACHMENT_BYTES + 2) as u64)
            .read_to_end(&mut bytes)
            .context("failed to read selection text from stdin")?;
        let s = String::from_utf8_lossy(&bytes).into_owned();
        if !s.trim().is_empty() {
            parsed.text = Some(s);
        }
    }

    let Some(file_path) = parsed.path else {
        return Err(crate::exit::UsageError::new(
            "usage: capy -p \"/attach <file> [--start N] [--end M] [--stdin | --text ...]\" or `capy -p \"/attach-zed\"`",
        )
        .into());
    };

    send_selection_in_dir(
        &dir,
        &file_path,
        parsed.start_line,
        parsed.end_line,
        parsed.text,
    )
    .await
}

pub struct IdeCommandOutcome {
    pub message: String,
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub set_live: Option<bool>,
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub claim_target: bool,
}

fn detect_editor_hint() -> &'static str {
    if std::env::var_os("CURSOR_TRACE_ID").is_some()
        || std::env::var("TERM_PROGRAM")
            .ok()
            .is_some_and(|v| v.to_ascii_lowercase().contains("cursor"))
    {
        "Cursor"
    } else if std::env::var_os("VSCODE_IPC_HOOK_CLI").is_some()
        || std::env::var("TERM_PROGRAM")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("vscode"))
    {
        "VS Code"
    } else if std::env::var_os("ZED_TERM").is_some()
        || std::env::var("TERM_PROGRAM")
            .ok()
            .is_some_and(|v| v.eq_ignore_ascii_case("zed"))
    {
        "Zed"
    } else {
        "Standalone terminal"
    }
}

pub fn handle_ide_slash_command(
    raw_args: &str,
    cwd: &Path,
    socket_path: Option<&Path>,
    bridge_error: Option<&str>,
    live_enabled: bool,
) -> Result<IdeCommandOutcome> {
    let parts: Vec<&str> = raw_args.split_whitespace().collect();
    match parts.as_slice() {
        [] | ["status"] => {
            let editor = detect_editor_hint();
            let sock = match (socket_path, bridge_error) {
                (Some(p), _) => p.display().to_string(),
                (None, Some(err)) => format!("inactive ({err})"),
                (None, None) => "inactive (available in interactive TUI mode)".into(),
            };
            let live_str = if socket_path.is_none() {
                "inactive"
            } else if live_enabled {
                "on"
            } else {
                "off"
            };
            let canonical_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
            let cwd_str = canonical_cwd.display().to_string();
            let my_pid = std::process::id();
            let same_repo: Vec<IdeInstanceRecord> = ide_dir()
                .map(|d| list_live_instances_in(&d))
                .unwrap_or_default()
                .into_iter()
                .filter(|r| r.cwd == cwd_str)
                .collect();
            let active_pid = same_repo.first().map(|r| r.pid);
            let target_line = match (same_repo.len(), active_pid) {
                (0, _) => "no active IPC listener".to_string(),
                (1, Some(p)) if p == my_pid => {
                    format!("this session (PID {my_pid}, sole session in repo)")
                }
                (n, Some(p)) if p == my_pid => format!(
                    "★ this session (PID {my_pid}) — active target among {n} sessions in this repo"
                ),
                (n, Some(p)) => format!(
                    "other session (PID {p}) among {n} in this repo — click here or run `/ide target` to switch"
                ),
                _ => "unknown".to_string(),
            };
            let msg = format!(
                "IDE bridge ({editor}):\n\
                 - target: {target_line}\n\
                 - socket: {sock}\n\
                 - live highlight tracking: {live_str} (/ide live on|off)\n\
                 - pin shortcut: Cmd+Shift+L (macOS) / Ctrl+Shift+L (Linux) · Ctrl+X removes chip\n\
                 - commands: /ide target | /ide install vscode | /ide install cursor | /ide install zed"
            );
            Ok(IdeCommandOutcome {
                message: msg,
                set_live: None,
                claim_target: false,
            })
        }
        ["target"] | ["use"] | ["focus"] => {
            if socket_path.is_none() {
                let detail = bridge_error
                    .map(|e| format!(": {e}"))
                    .unwrap_or_else(|| " (available in interactive TUI mode)".into());
                bail!("IDE bridge is not active in this session{detail}");
            }
            let my_pid = std::process::id();
            Ok(IdeCommandOutcome {
                message: format!(
                    "★ this capy session (PID {my_pid}) is now the active IDE target for {}",
                    cwd.display()
                ),
                set_live: None,
                claim_target: true,
            })
        }
        ["live", "on"] => {
            if socket_path.is_none() {
                bail!(
                    "IDE bridge is not active in this session (available in interactive TUI mode)"
                );
            }
            Ok(IdeCommandOutcome {
                message: "IDE live highlight tracking enabled".into(),
                set_live: Some(true),
                claim_target: false,
            })
        }
        ["live", "off"] => {
            if socket_path.is_none() {
                bail!(
                    "IDE bridge is not active in this session (available in interactive TUI mode)"
                );
            }
            Ok(IdeCommandOutcome {
                message: "IDE live highlight tracking disabled (Cmd+Shift+L pinning still active)"
                    .into(),
                set_live: Some(false),
                claim_target: false,
            })
        }
        ["install", target] => {
            let home = config::home_dir()
                .ok_or_else(|| anyhow::anyhow!("cannot locate home directory"))?;
            match target.to_ascii_lowercase().as_str() {
                "vscode" | "code" => {
                    let ext_dir =
                        install_vscode_extension_in(&home.join(".vscode").join("extensions"))?;
                    Ok(IdeCommandOutcome {
                        message: format!(
                            "installed VS Code extension to {}\nReload VS Code (Cmd+Shift+P -> Developer: Reload Window), then highlight code and press Cmd+Shift+L.",
                            ext_dir.display()
                        ),
                        set_live: None,
                        claim_target: false,
                    })
                }
                "cursor" => {
                    let ext_dir =
                        install_vscode_extension_in(&home.join(".cursor").join("extensions"))?;
                    Ok(IdeCommandOutcome {
                        message: format!(
                            "installed Cursor extension to {}\nReload Cursor (Cmd+Shift+P -> Developer: Reload Window), then highlight code and press Cmd+Shift+L.",
                            ext_dir.display()
                        ),
                        set_live: None,
                        claim_target: false,
                    })
                }
                "zed" => {
                    let zed_dir = std::env::var_os("XDG_CONFIG_HOME")
                        .filter(|v| !v.is_empty())
                        .map(|v| PathBuf::from(v).join("zed"))
                        .unwrap_or_else(|| home.join(".config").join("zed"));
                    let (tasks_path, keymap_path) = install_zed_integration_in(&zed_dir)?;
                    let shortcut = if cfg!(target_os = "macos") {
                        "Cmd+Shift+L"
                    } else {
                        "Ctrl+Shift+L"
                    };
                    Ok(IdeCommandOutcome {
                        message: format!(
                            "installed Zed integration:\n- task: {}\n- keymap ({shortcut}): {}\nHighlight code in Zed and press {shortcut} to attach it to capy.",
                            tasks_path.display(),
                            keymap_path.display()
                        ),
                        set_live: None,
                        claim_target: false,
                    })
                }
                other => bail!("unknown IDE target `{other}` (expected: vscode, cursor, or zed)"),
            }
        }
        _ => bail!("usage: /ide [status | target | install <vscode|cursor|zed> | live <on|off>]"),
    }
}

pub fn install_vscode_extension_in(extensions_root: &Path) -> Result<PathBuf> {
    fs::create_dir_all(extensions_root)
        .with_context(|| format!("failed to create {}", extensions_root.display()))?;
    // Remove older installed versions of `capy.capy-ide-*` so upgrades never
    // leave duplicate extension directories behind.
    if let Ok(entries) = fs::read_dir(extensions_root) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.starts_with("capy.capy-ide-") && name_str != VSCODE_EXT_DIR_NAME {
                let path = entry.path();
                if path.is_dir() {
                    let _ = fs::remove_dir_all(&path);
                }
            }
        }
    }
    let ext_dir = extensions_root.join(VSCODE_EXT_DIR_NAME);
    fs::create_dir_all(&ext_dir)
        .with_context(|| format!("failed to create {}", ext_dir.display()))?;
    fs::write(ext_dir.join("package.json"), VSCODE_PACKAGE_JSON)?;
    fs::write(ext_dir.join("extension.js"), VSCODE_EXTENSION_JS)?;
    fs::write(ext_dir.join("README.md"), VSCODE_README_MD)?;
    Ok(ext_dir)
}

pub fn install_zed_integration_in(zed_config_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    fs::create_dir_all(zed_config_dir)
        .with_context(|| format!("failed to create {}", zed_config_dir.display()))?;

    let capy_cmd = std::env::current_exe()
        .ok()
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n == "capy" || n == "capy.exe")
        })
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "capy".into());

    let tasks_path = zed_config_dir.join("tasks.json");
    let mut tasks = load_jsonc_array(&tasks_path)?;
    let new_task = serde_json::json!({
        "label": ZED_TASK_LABEL,
        "command": capy_cmd,
        "args": ["-p", "/attach-zed"],
        "hide": "on_success",
        "reveal": "always",
        "reveal_target": "dock",
        "use_new_terminal": true,
        "allow_concurrent_runs": true
    });
    if let Some(existing) = tasks
        .iter_mut()
        .find(|t| t.get("label").and_then(|l| l.as_str()) == Some(ZED_TASK_LABEL))
    {
        *existing = new_task;
    } else {
        tasks.push(new_task);
    }
    write_json_with_backup(&tasks_path, &serde_json::Value::Array(tasks))?;

    let keymap_path = zed_config_dir.join("keymap.json");
    let mut keymap = load_jsonc_array(&keymap_path)?;
    let binding_key = if cfg!(target_os = "macos") {
        "cmd-shift-l"
    } else {
        "ctrl-shift-l"
    };
    let binding_val = serde_json::json!(["task::Spawn", { "task_name": ZED_TASK_LABEL }]);
    let mut updated = false;
    for entry in &mut keymap {
        if entry.get("context").and_then(|c| c.as_str()) == Some("Editor")
            && let Some(bindings) = entry.get_mut("bindings").and_then(|b| b.as_object_mut())
        {
            bindings.insert(binding_key.to_string(), binding_val.clone());
            updated = true;
            break;
        }
    }
    if !updated {
        keymap.push(serde_json::json!({
            "context": "Editor",
            "bindings": {
                binding_key: binding_val
            }
        }));
    }
    write_json_with_backup(&keymap_path, &serde_json::Value::Array(keymap))?;

    Ok((tasks_path, keymap_path))
}

fn write_json_with_backup(path: &Path, value: &serde_json::Value) -> Result<()> {
    if path.is_file() {
        let backup = path.with_extension("json.capy.bak");
        if !backup.exists() {
            fs::copy(path, &backup).with_context(|| {
                format!(
                    "failed to back up {} to {}",
                    path.display(),
                    backup.display()
                )
            })?;
        }
    }
    let rendered = format!("{}\n", serde_json::to_string_pretty(value)?);
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("missing parent directory for {}", path.display()))?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.json");
    let tmp = parent.join(format!(".{name}.{}.tmp", std::process::id()));
    fs::write(&tmp, rendered)
        .with_context(|| format!("failed to write temporary file {}", tmp.display()))?;
    fs::rename(&tmp, path)
        .with_context(|| format!("failed to replace {} atomically", path.display()))?;
    Ok(())
}

/// Strips `//`, `/* */` comments and trailing commas from JSONC files (such as Zed config).
pub fn strip_jsonc(input: &str) -> String {
    let mut no_comments = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    let mut in_str = false;
    let mut escaped = false;
    while i < chars.len() {
        let c = chars[i];
        if in_str {
            no_comments.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            no_comments.push(c);
            i += 1;
        } else if c == '/' && i + 1 < chars.len() && chars[i + 1] == '/' {
            i += 2;
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
        } else if c == '/' && i + 1 < chars.len() && chars[i + 1] == '*' {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i = (i + 2).min(chars.len());
            no_comments.push(' ');
        } else {
            no_comments.push(c);
            i += 1;
        }
    }

    // Remove trailing commas before `]` or `}` outside strings.
    let chars2: Vec<char> = no_comments.chars().collect();
    let mut out = String::with_capacity(no_comments.len());
    let mut j = 0;
    in_str = false;
    escaped = false;
    while j < chars2.len() {
        let c = chars2[j];
        if in_str {
            out.push(c);
            if escaped {
                escaped = false;
            } else if c == '\\' {
                escaped = true;
            } else if c == '"' {
                in_str = false;
            }
            j += 1;
            continue;
        }
        if c == '"' {
            in_str = true;
            out.push(c);
            j += 1;
        } else if c == ',' {
            let mut k = j + 1;
            while k < chars2.len() && chars2[k].is_whitespace() {
                k += 1;
            }
            if k < chars2.len() && matches!(chars2[k], ']' | '}') {
                j += 1;
            } else {
                out.push(c);
                j += 1;
            }
        } else {
            out.push(c);
            j += 1;
        }
    }
    out
}

fn load_jsonc_array(path: &Path) -> Result<Vec<serde_json::Value>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let raw =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let cleaned = strip_jsonc(&raw);
    if cleaned.trim().is_empty() {
        return Ok(Vec::new());
    }
    let val: serde_json::Value = serde_json::from_str(&cleaned)
        .with_context(|| format!("failed to parse JSONC in {}", path.display()))?;
    match val {
        serde_json::Value::Array(arr) => Ok(arr),
        _ => bail!("expected a JSON array in {}", path.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn blocks_secret_paths_and_resolves_relative_display_path() {
        let dir = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        fs::write(
            dir.path().join("src/main.rs"),
            "fn main() {\n    println!(\"hi\");\n}\n",
        )
        .unwrap();
        fs::write(dir.path().join(".env"), "API_KEY=secret\n").unwrap();

        let guard = PathGuard::with_extra_denies(dir.path(), &[]).unwrap();
        let ok = build_selection(
            dir.path(),
            &guard,
            dir.path().join("src/main.rs").to_str().unwrap(),
            Some(1),
            Some(3),
            Some("fn main() {\n    println!(\"hi\");\n}".into()),
        )
        .unwrap();
        assert_eq!(ok.display_path, "src/main.rs");
        assert_eq!(ok.chip_label(), "@src/main.rs:L1-L3");
        assert!(!ok.truncated);

        let blocked = build_selection(
            dir.path(),
            &guard,
            dir.path().join(".env").to_str().unwrap(),
            Some(1),
            Some(1),
            Some("API_KEY=secret".into()),
        );
        assert!(blocked.is_err(), ".env must be rejected");
    }

    #[test]
    fn infers_exact_zed_line_range_even_when_anchor_is_at_end() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("lib.rs");
        fs::write(&file, "line1\nfn alpha() {\n    let x = 1;\n}\nline5\n").unwrap();

        // Anchor row 4 (bottom-to-top selection in Zed) still resolves to L2-L4!
        assert_eq!(
            infer_line_range(&file, 4, "fn alpha() {\n    let x = 1;\n}"),
            (2, 4)
        );
        // Anchor row 2 (top-to-bottom) resolves to L2-L4 as well.
        assert_eq!(
            infer_line_range(&file, 2, "fn alpha() {\n    let x = 1;\n}"),
            (2, 4)
        );

        // Multi-byte UTF-8 text repeated before anchor_row must not panic when advancing search_from.
        let utf8_file = dir.path().join("utf8.rs");
        fs::write(&utf8_file, "// — note\nlet a = 1;\n// — note\n").unwrap();
        assert_eq!(infer_line_range(&utf8_file, 3, "— note"), (3, 3));
    }

    #[test]
    fn picks_longest_workspace_prefix_and_most_recently_active_same_repo() {
        let instances = vec![
            IdeInstanceRecord {
                pid: 1,
                cwd: "/work/repo".into(),
                socket: "/tmp/a.sock".into(),
                started_at: "2026-12-27T01:00:00Z".into(),
                last_active_ms: 1000,
                ancestor_pids: Vec::new(),
            },
            IdeInstanceRecord {
                pid: 2,
                cwd: "/work/repo/subcrate".into(),
                socket: "/tmp/b.sock".into(),
                started_at: "2026-12-27T00:00:00Z".into(),
                last_active_ms: 900,
                ancestor_pids: Vec::new(),
            },
            // Older session in `/work/repo` that was focused MORE recently than PID 1!
            IdeInstanceRecord {
                pid: 3,
                cwd: "/work/repo".into(),
                socket: "/tmp/c.sock".into(),
                started_at: "2026-12-27T00:30:00Z".into(),
                last_active_ms: 2500,
                ancestor_pids: Vec::new(),
            },
        ];
        // Subcrate still wins for files inside subcrate (longest cwd prefix).
        let picked = pick_instance_for_file(
            &instances,
            Some(Path::new("/work/repo/subcrate/src/lib.rs")),
        )
        .unwrap();
        assert_eq!(picked.pid, 2);

        // Among two sessions in `/work/repo`, the more recently active one (PID 3) wins!
        let picked_root =
            pick_instance_for_file(&instances, Some(Path::new("/work/repo/README.md"))).unwrap();
        assert_eq!(picked_root.pid, 3);
    }

    #[test]
    fn installs_vscode_extension_and_merges_zed_jsonc_idempotently() {
        let dir = TempDir::new().unwrap();
        let ext_root = dir.path().join("vscode-ext");
        let stale_dir = ext_root.join("capy.capy-ide-0.0.1");
        fs::create_dir_all(&stale_dir).unwrap();
        fs::write(stale_dir.join("package.json"), "{}").unwrap();
        let ext_dir = install_vscode_extension_in(&ext_root).unwrap();
        assert!(!stale_dir.exists(), "older capy-ide version must be pruned");
        assert!(ext_dir.join("package.json").is_file());
        assert!(ext_dir.join("extension.js").is_file());
        assert!(ext_dir.join("README.md").is_file());

        let zed_dir = dir.path().join("zed");
        fs::create_dir_all(&zed_dir).unwrap();
        fs::write(
            zed_dir.join("tasks.json"),
            "// Existing Zed tasks\n[\n  { \"label\": \"My Task\", \"command\": \"echo\", },\n]\n",
        )
        .unwrap();
        fs::write(
            zed_dir.join("keymap.json"),
            "/* User keymap */\n[\n  { \"context\": \"Editor\", \"bindings\": { \"cmd-k\": \"editor::DeleteLine\", }, },\n]\n",
        )
        .unwrap();

        let (tasks_p, keymap_p) = install_zed_integration_in(&zed_dir).unwrap();
        let backup_after_first = fs::read_to_string(zed_dir.join("tasks.json.capy.bak")).unwrap();
        assert!(
            backup_after_first.contains("// Existing Zed tasks"),
            "first install must preserve original commented tasks.json backup"
        );
        // Second install is idempotent (does not duplicate the task or clobber original backup).
        install_zed_integration_in(&zed_dir).unwrap();
        assert_eq!(
            fs::read_to_string(zed_dir.join("tasks.json.capy.bak")).unwrap(),
            backup_after_first
        );

        let tasks: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&tasks_p).unwrap()).unwrap();
        let arr = tasks.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        assert_eq!(arr[0]["label"], "My Task");
        assert_eq!(arr[1]["label"], ZED_TASK_LABEL);
        assert_eq!(arr[1]["args"], serde_json::json!(["-p", "/attach-zed"]));
        assert_eq!(arr[1]["reveal"], "always");
        assert_eq!(arr[1]["reveal_target"], "dock");
        assert_eq!(arr[1]["hide"], "on_success");
        assert_eq!(arr[1]["use_new_terminal"], true);

        let keymap: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(&keymap_p).unwrap()).unwrap();
        let bindings = keymap[0]["bindings"].as_object().unwrap();
        assert!(bindings.contains_key("cmd-k"));
        let expected_key = if cfg!(target_os = "macos") {
            "cmd-shift-l"
        } else {
            "ctrl-shift-l"
        };
        assert!(bindings.contains_key(expected_key));
    }

    #[test]
    fn formats_context_prompt_blocks_cleanly() {
        let block = format_context_block("src/main.rs", Some(10), Some(12), "let x = 1;\n", false);
        assert_eq!(
            block,
            "<context path=\"src/main.rs\" lines=\"10-12\">\nlet x = 1;\n</context>"
        );
        #[cfg(feature = "tui")]
        {
            let att = capy_tui::ContextAttachment {
                path: "/repo/src/main.rs".into(),
                display_path: "src/main.rs".into(),
                start_line: Some(10),
                end_line: Some(12),
                text: "let x = 1;\n".into(),
                truncated: false,
            };
            let prompt = format_prompt_with_tui_attachments("explain this", &[att]);
            assert_eq!(
                prompt,
                "<context path=\"src/main.rs\" lines=\"10-12\">\nlet x = 1;\n</context>\n\nexplain this"
            );
        }
    }

    #[test]
    fn parse_attach_args_supports_quoted_paths_stdin_and_errors() {
        let parsed =
            parse_attach_args("\"my folder/main.rs\" --start 10 --end 20 --stdin").unwrap();
        assert_eq!(parsed.path.as_deref(), Some("my folder/main.rs"));
        assert_eq!(parsed.start_line, Some(10));
        assert_eq!(parsed.end_line, Some(20));
        assert!(parsed.read_stdin);
        assert!(!parsed.use_zed_env);

        let with_text = parse_attach_args("src/lib.rs --text fn foo() {}").unwrap();
        assert_eq!(with_text.text.as_deref(), Some("fn foo() {}"));

        assert!(parse_attach_args("\"unterminated").is_err());
        assert!(parse_attach_args("src/lib.rs --bogus").is_err());
    }

    #[test]
    fn strip_jsonc_preserves_urls_and_escaped_quotes_inside_strings() {
        let raw = r#"[
  // top comment
  { "url": "https://example.com/*keep*/", "quote": "a\"//b", },
  /* block */
]"#;
        let cleaned = strip_jsonc(raw);
        let parsed: serde_json::Value = serde_json::from_str(&cleaned).unwrap();
        assert_eq!(parsed[0]["url"], "https://example.com/*keep*/");
        assert_eq!(parsed[0]["quote"], "a\"//b");
    }

    #[test]
    fn ide_slash_command_rejects_target_and_live_when_bridge_inactive() {
        let dir = TempDir::new().unwrap();
        assert!(handle_ide_slash_command("target", dir.path(), None, None, false).is_err());
        assert!(handle_ide_slash_command("live on", dir.path(), None, None, false).is_err());
        let status = handle_ide_slash_command(
            "status",
            dir.path(),
            None,
            Some("socket permission denied"),
            false,
        )
        .unwrap();
        assert!(status.message.contains("socket permission denied"));

        let active_sock = dir.path().join("capy.sock");
        let target_ok =
            handle_ide_slash_command("target", dir.path(), Some(&active_sock), None, true).unwrap();
        assert!(target_ok.claim_target);
        let live_off =
            handle_ide_slash_command("live off", dir.path(), Some(&active_sock), None, true)
                .unwrap();
        assert_eq!(live_off.set_live, Some(false));
    }

    #[test]
    fn sensitive_external_path_blocks_standard_credential_files() {
        assert!(is_sensitive_external_path(Path::new("/tmp/.netrc")));
        assert!(is_sensitive_external_path(Path::new(
            "/tmp/.git-credentials"
        )));
        assert!(is_sensitive_external_path(Path::new("/tmp/client.p12")));
        assert!(is_sensitive_external_path(Path::new("/tmp/.kube/config")));
        assert!(is_sensitive_external_path(Path::new(
            "/tmp/.cargo/credentials"
        )));
        assert!(!is_sensitive_external_path(Path::new("/tmp/demo.rs")));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_bridge_round_trips_pin_live_and_rejects_secrets() {
        let dir = TempDir::new().unwrap();
        let ide_home = TempDir::new().unwrap();
        fs::create_dir_all(dir.path().join("src")).unwrap();
        let main_rs = dir.path().join("src/main.rs");
        fs::write(&main_rs, "fn main() {}\n").unwrap();
        let env_file = dir.path().join(".env");
        fs::write(&env_file, "SECRET=1\n").unwrap();

        let guard = PathGuard::with_extra_denies(dir.path(), &[]).unwrap();
        let (handle, mut rx) = IdeBridgeHandle::start_in(
            ide_home.path().to_path_buf(),
            dir.path().to_path_buf(),
            guard,
        )
        .unwrap();
        assert!(handle.socket_path().unwrap().exists());

        let ok_msg = send_selection_in_dir(
            ide_home.path(),
            main_rs.to_str().unwrap(),
            Some(1),
            Some(1),
            Some("fn main() {}".into()),
        )
        .await
        .unwrap();
        assert!(ok_msg.contains("@src/main.rs:L1"), "{ok_msg}");

        match rx.recv().await.unwrap() {
            IdeIncomingEvent::Pinned(sel) => {
                assert_eq!(sel.display_path, "src/main.rs");
                assert_eq!(sel.text, "fn main() {}");
            }
            other => panic!("expected Pinned, got {other:?}"),
        }

        let err = send_selection_in_dir(
            ide_home.path(),
            env_file.to_str().unwrap(),
            Some(1),
            Some(1),
            Some("SECRET=1".into()),
        )
        .await
        .unwrap_err();
        assert!(err.to_string().contains("blocked"), "{err:#}");

        let sock_copy = handle.socket_path().unwrap().to_path_buf();
        drop(handle);
        assert!(!sock_copy.exists(), "socket must be cleaned up on drop");
    }
}

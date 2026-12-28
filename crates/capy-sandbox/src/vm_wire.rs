//! Pure-std wire types, base64 byte encoding, and path validation shared between
//! `capy-sandbox` (host) and `capy-vm-agent` (Linux guest).

use serde::{Deserialize, Serialize};

/// Guest `AF_VSOCK` port serving `capy-vm-agent` exec/sync RPCs.
pub const VM_AGENT_VSOCK_PORT: u32 = 5000;

/// Host `AF_VSOCK` port receiving guest->host HTTP CONNECT egress proxy connections.
pub const VM_EGRESS_PROXY_VSOCK_PORT: u32 = 5001;

/// Maximum single RPC frame size (32 MiB) to prevent memory exhaustion over vsock.
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// Protocol version checked during `Ping`/`Pong` handshake.
pub const PROTOCOL_VERSION: u32 = 1;

/// File content update or deletion sent during host↔guest workspace delta sync.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDelta {
    /// Workspace-relative POSIX path (never absolute, never containing `..`, `.git`, or `.capy`).
    pub rel_path: String,
    /// `Some(bytes)` to create/overwrite, `None` to delete. Base64-encoded on the wire.
    #[serde(default, with = "opt_b64")]
    pub content: Option<Vec<u8>>,
    /// Unix permission mode bits (masked to `0o777`).
    pub mode: Option<u32>,
}

/// Request sent from host controller to `capy-vm-agent`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VmRequest {
    Ping,
    Exec {
        program: String,
        args: Vec<String>,
        /// Workspace-relative working directory (empty string or `"."` for `/workspace`).
        cwd_rel: String,
        env: Vec<(String, String)>,
        timeout_secs: u64,
        /// Whether guest should inject `HTTP_PROXY`/`HTTPS_PROXY` pointing at its local vsock bridge.
        enable_egress_proxy: bool,
    },
    /// Pushes host-modified workspace files into the guest before an `Exec` call (Firecracker).
    SyncPush {
        files: Vec<FileDelta>,
    },
    /// Pulls files created/modified/deleted inside `/workspace` since `since_mtime_nanos` (Firecracker).
    SyncPull {
        since_mtime_nanos: u64,
        /// Relative paths currently known to the host so guest deletions emit `content: None`.
        #[serde(default)]
        known_files: Vec<String>,
    },
    Shutdown,
}

/// Response sent from `capy-vm-agent` back to host controller.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum VmResponse {
    Pong {
        version: u32,
        workspace_mounted: bool,
        #[serde(default)]
        guest_now_nanos: u64,
    },
    ExecResult {
        exit_code: Option<i32>,
        signal: Option<i32>,
        #[serde(with = "b64")]
        stdout: Vec<u8>,
        #[serde(with = "b64")]
        stderr: Vec<u8>,
        timed_out: bool,
    },
    SyncFiles {
        files: Vec<FileDelta>,
        guest_now_nanos: u64,
    },
    Ack,
    Error {
        message: String,
    },
}

/// Validates a workspace-relative path for delta sync (rejects absolute paths, `..`,
/// `.git`, and `.capy` case-insensitively at any path segment).
pub fn is_safe_sync_rel_path(rel: &str) -> bool {
    if rel.is_empty() || rel.starts_with('/') || rel.contains('\0') || rel.contains('\\') {
        return false;
    }
    for part in rel.split('/') {
        if part.is_empty()
            || part == "."
            || part == ".."
            || part.eq_ignore_ascii_case(".git")
            || part.eq_ignore_ascii_case(".capy")
        {
            return false;
        }
    }
    true
}

// Compact zero-dependency RFC 4648 base64 codec so binary RPC fields stay 1.33x instead of ~3.7x
// JSON integer arrays.
const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn b64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ENC[((triple >> 18) & 0x3f) as usize] as char);
        out.push(B64_ENC[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ENC[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ENC[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn b64_val(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if !bytes.len().is_multiple_of(4) {
        return Err("invalid base64 length".into());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.as_chunks::<4>().0 {
        let v0 = b64_val(chunk[0]).ok_or_else(|| "invalid base64 char".to_string())? as u32;
        let v1 = b64_val(chunk[1]).ok_or_else(|| "invalid base64 char".to_string())? as u32;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';
        let v2 = if pad2 {
            0
        } else {
            b64_val(chunk[2]).ok_or_else(|| "invalid base64 char".to_string())? as u32
        };
        let v3 = if pad3 {
            0
        } else {
            b64_val(chunk[3]).ok_or_else(|| "invalid base64 char".to_string())? as u32
        };
        let triple = (v0 << 18) | (v1 << 12) | (v2 << 6) | v3;
        out.push(((triple >> 16) & 0xff) as u8);
        if !pad2 {
            out.push(((triple >> 8) & 0xff) as u8);
        }
        if !pad3 {
            out.push((triple & 0xff) as u8);
        }
    }
    Ok(out)
}

mod b64 {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&b64_encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let s = String::deserialize(d)?;
        b64_decode(&s).map_err(serde::de::Error::custom)
    }
}

mod opt_b64 {
    use super::*;
    use serde::{Deserializer, Serializer};

    pub fn serialize<S: Serializer>(opt: &Option<Vec<u8>>, s: S) -> Result<S::Ok, S::Error> {
        match opt {
            Some(bytes) => s.serialize_some(&b64_encode(bytes)),
            None => s.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Option<Vec<u8>>, D::Error> {
        let opt = Option::<String>::deserialize(d)?;
        match opt {
            Some(s) => b64_decode(&s).map(Some).map_err(serde::de::Error::custom),
            None => Ok(None),
        }
    }
}

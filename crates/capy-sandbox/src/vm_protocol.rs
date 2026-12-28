//! Hypervisor-agnostic framed JSON-RPC protocol spoken over `AF_VSOCK` between
//! the host (`FirecrackerSandbox` or `VzSandbox`) and the Linux guest agent (`capy-vm-agent`).
//!
//! Framing: 4-byte big-endian unsigned payload length (`u32`, capped at [`MAX_FRAME_BYTES`])
//! followed by UTF-8 JSON bytes.

#[path = "vm_wire.rs"]
mod vm_wire;

pub use vm_wire::{
    FileDelta, MAX_FRAME_BYTES, PROTOCOL_VERSION, VM_AGENT_VSOCK_PORT, VM_EGRESS_PROXY_VSOCK_PORT,
    VmRequest, VmResponse, is_safe_sync_rel_path,
};

use serde::{Deserialize, Serialize};
use std::io;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

const FRAME_READ_CHUNK: usize = 64 * 1024;

/// Writes one length-prefixed JSON frame to an async stream.
pub async fn write_frame<W, T>(writer: &mut W, msg: &T) -> io::Result<()>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let payload = serde_json::to_vec(msg)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("json encode: {e}")))?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "frame size {} exceeds MAX_FRAME_BYTES ({MAX_FRAME_BYTES})",
                payload.len()
            ),
        ));
    }
    let len_be = (payload.len() as u32).to_be_bytes();
    writer.write_all(&len_be).await?;
    writer.write_all(&payload).await?;
    writer.flush().await
}

/// Reads one length-prefixed JSON frame from an async stream incrementally (never pre-allocating
/// up to `MAX_FRAME_BYTES` upfront from an untrusted length header).
pub async fn read_frame<R, T>(reader: &mut R) -> io::Result<T>
where
    R: AsyncRead + Unpin,
    T: for<'de> Deserialize<'de>,
{
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len == 0 || len > MAX_FRAME_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid frame length {len} (max {MAX_FRAME_BYTES})"),
        ));
    }
    let mut payload = Vec::with_capacity(len.min(FRAME_READ_CHUNK));
    let mut remaining = len;
    let mut chunk = [0u8; FRAME_READ_CHUNK];
    while remaining > 0 {
        let want = remaining.min(chunk.len());
        let n = reader.read(&mut chunk[..want]).await?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated RPC frame",
            ));
        }
        payload.extend_from_slice(&chunk[..n]);
        remaining -= n;
    }
    serde_json::from_slice(&payload)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("json decode: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn frame_roundtrip_and_invalid_length_rejection() {
        let (mut a, mut b) = tokio::io::duplex(4096);
        let req = VmRequest::Exec {
            program: "cargo".into(),
            args: vec!["test".into()],
            cwd_rel: ".".into(),
            env: vec![("RUST_BACKTRACE".into(), "1".into())],
            timeout_secs: 30,
            enable_egress_proxy: true,
        };
        write_frame(&mut a, &req).await.unwrap();
        let decoded: VmRequest = read_frame(&mut b).await.unwrap();
        assert_eq!(decoded, req);

        // Oversized frame header must be rejected before allocation.
        let bad_len = ((MAX_FRAME_BYTES as u32) + 1).to_be_bytes();
        a.write_all(&bad_len).await.unwrap();
        let err = read_frame::<_, VmRequest>(&mut b).await.unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn safe_sync_rel_path_rejects_traversal_git_and_capy() {
        assert!(is_safe_sync_rel_path("src/main.rs"));
        assert!(is_safe_sync_rel_path("Cargo.toml"));
        assert!(!is_safe_sync_rel_path(""));
        assert!(!is_safe_sync_rel_path("/etc/passwd"));
        assert!(!is_safe_sync_rel_path("../escape.txt"));
        assert!(!is_safe_sync_rel_path("src/../../etc/passwd"));
        assert!(!is_safe_sync_rel_path(".git/hooks/post-checkout"));
        assert!(!is_safe_sync_rel_path(".GIT/hooks/post-checkout"));
        assert!(!is_safe_sync_rel_path(
            "vendor/sub/.git/hooks/post-checkout"
        ));
        assert!(!is_safe_sync_rel_path(".capy/features.json"));
        assert!(!is_safe_sync_rel_path(".CAPY/verify.toml"));
    }
}

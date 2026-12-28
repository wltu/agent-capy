//! End-to-end integration test driving the real `capy-vm-agent` binary through `MicroVmSandbox`
//! and `capy_tools::exec_in_dir_sandboxed` (verifying Ping, Exec, host->guest SyncPush,
//! guest->host SyncPull including deletions, egress proxy env override, and process-group timeout).

#![cfg(all(unix, feature = "microvm"))]

use capy_core::sandbox::SandboxPolicy;
use capy_core::tool::ToolError;
use capy_sandbox::microvm::{MicroVmSandbox, UnixSocketVmTransport};
use capy_tools::{exec_in_dir_sandboxed, exec_in_dir_sandboxed_with_env};
use std::fs;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;

struct ChildKillGuard(Child);

impl Drop for ChildKillGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn build_vm_agent_binary() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let agent_manifest = manifest_dir.join("../capy-vm-agent/Cargo.toml");
    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../capy-vm-agent/target"));
    let status = Command::new("cargo")
        .args([
            "build",
            "--manifest-path",
            &agent_manifest.to_string_lossy(),
            "--target-dir",
            &target_dir.to_string_lossy(),
        ])
        .status()
        .expect("cargo build capy-vm-agent");
    assert!(status.success(), "failed to build capy-vm-agent");
    target_dir.join("debug/capy-vm-agent")
}

#[tokio::test]
async fn microvm_sandbox_exec_and_delta_sync_end_to_end_with_real_vm_agent() {
    let agent_bin = build_vm_agent_binary();
    let host_ws = TempDir::new().unwrap();
    let guest_ws = TempDir::new().unwrap();
    let sock_dir = TempDir::new().unwrap();
    let sock_path = sock_dir.path().join("agent.sock");

    fs::write(host_ws.path().join("hello.txt"), "from-host-v1\n").unwrap();
    fs::write(host_ws.path().join("to_delete.txt"), "bye\n").unwrap();
    fs::write(guest_ws.path().join("to_delete.txt"), "bye\n").unwrap();

    let _agent = ChildKillGuard(
        Command::new(&agent_bin)
            .args([
                "--unix-sock",
                &sock_path.to_string_lossy(),
                "--workspace",
                &guest_ws.path().to_string_lossy(),
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn capy-vm-agent"),
    );

    // Wait briefly for socket.
    for _ in 0..50 {
        if sock_path.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(sock_path.exists(), "capy-vm-agent did not create socket");

    // Simulate Firecracker non-shared mode (`shared_fs = false`) so SyncPush + SyncPull exercise!
    let transport = Arc::new(UnixSocketVmTransport::new(sock_path.clone(), false));
    let sandbox = MicroVmSandbox::new(transport, host_ws.path().to_path_buf(), None).unwrap();
    assert!(sandbox.ping().await.unwrap());

    // Host edits `hello.txt` after VM boot -> MicroVmSandbox pushes delta before Exec!
    fs::write(host_ws.path().join("hello.txt"), "from-host-v2\n").unwrap();

    let mut policy = SandboxPolicy::for_project(host_ws.path()).unwrap();
    policy.allowed_hosts = vec!["crates.io".into()];
    policy.proxy_localhost_port = Some(55555);
    let out = exec_in_dir_sandboxed_with_env(
        host_ws.path(),
        "sh",
        &[
            "-c".into(),
            "cat hello.txt && echo created-in-guest > guest_out.txt && rm -f to_delete.txt && printf 'PROXY=%s\n' \"$HTTP_PROXY\"".into(),
        ],
        &[("OPENAI_API_KEY".into(), "sk-secret".into())],
        Duration::from_secs(5),
        &sandbox,
        &policy,
    )
    .await
    .unwrap();
    assert!(out.success(), "exec failed: {out:?}");
    assert!(out.stdout.contains("from-host-v2"), "{}", out.stdout);
    // Guest proxy override must win over host proxy_localhost_port (55555 -> 3128).
    assert!(
        out.stdout.contains("PROXY=http://127.0.0.1:3128"),
        "{}",
        out.stdout
    );

    // Guest-created file must have been pulled back, and guest deletion must propagate!
    assert_eq!(
        fs::read_to_string(host_ws.path().join("guest_out.txt")).unwrap(),
        "created-in-guest\n"
    );
    assert!(
        !host_ws.path().join("to_delete.txt").exists(),
        "guest file deletion must propagate back to host workspace"
    );

    // Timeout inside guest kills runaway child process group cleanly and returns Timeout.
    let timed = exec_in_dir_sandboxed(
        host_ws.path(),
        "sh",
        &["-c".into(), "sleep 20".into()],
        Duration::from_secs(1),
        &sandbox,
        &policy,
    )
    .await;
    assert!(
        matches!(timed, Err(ToolError::Timeout(_))),
        "expected ToolError::Timeout, got {timed:?}"
    );
}

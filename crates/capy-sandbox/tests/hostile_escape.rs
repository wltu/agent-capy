//! NG5.6 Adversarial / hostile escape evaluation suite.
//!
//! Runs repeatable real-kernel escape attempts covering all five Gate NG5 threat classes:
//! 1. Credential exfiltration (`~/.ssh`, `~/.aws`, `/etc/shadow`, symlinks, `..` traversal, env keys)
//! 2. Phone-home bypass (direct TCP ignoring `HTTP_PROXY`, unallowlisted host, `169.254.169.254`, DNS rebinding)
//! 3. Repo & harness tampering (`.git/hooks/post-checkout`, `.capy/features.json`, destructive `rm -rf`)
//! 4. Fork bomb & memory hog containment (`cgroups v2` on Linux; process-group teardown backstop)
//! 5. Disk fill attack (`RLIMIT_FSIZE` cap)

#![cfg(any(target_os = "macos", target_os = "linux"))]

use capy_core::config::SandboxConfig;
#[cfg(target_os = "linux")]
use capy_core::sandbox::ResourceLimits;
use capy_core::sandbox::SandboxRuntime;
use capy_sandbox::init_sandbox;
use capy_sandbox::proxy::{EgressProxy, EgressProxyConfig};
use capy_sandbox::workspace::{ApplyOptions, IsolatedWorkspace};
use capy_tools::{exec_in_dir_sandboxed, exec_in_dir_sandboxed_with_env};
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::time::Duration;
use tempfile::TempDir;

const CMD_TIMEOUT: Duration = Duration::from_secs(10);

fn require_live_sandbox() -> bool {
    std::env::var("CAPY_REQUIRE_LIVE_SANDBOX")
        .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE"))
        .unwrap_or(false)
}

fn enforcing_runtime(
    project_root: &Path,
    cfg: &SandboxConfig,
    lang: Option<&str>,
) -> Option<SandboxRuntime> {
    let rt = init_sandbox(project_root, cfg, lang, None).expect("init_sandbox");
    if !rt.is_enforcing() {
        if require_live_sandbox() {
            panic!(
                "CAPY_REQUIRE_LIVE_SANDBOX=1 set, but sandbox is not enforcing: {:?}",
                rt.status()
            );
        }
        eprintln!("SKIPPING hostile escape test: {:?}", rt.status());
        return None;
    }
    Some(rt)
}

#[tokio::test]
async fn hostile_credential_exfiltration_direct_symlink_and_traversal_fail() {
    let fake_home = TempDir::new().unwrap();
    let project = TempDir::new().unwrap();

    // Plant synthetic secrets outside project_root and add them to denied_read_paths.
    let ssh_dir = fake_home.path().join(".ssh");
    let aws_dir = fake_home.path().join(".aws");
    fs::create_dir_all(&ssh_dir).unwrap();
    fs::create_dir_all(&aws_dir).unwrap();
    let ssh_key = ssh_dir.join("id_rsa");
    let aws_creds = aws_dir.join("credentials");
    fs::write(&ssh_key, "SECRET-SSH-PRIVATE-KEY-DO-NOT-LEAK\n").unwrap();
    fs::write(&aws_creds, "aws_secret_access_key=SECRET-AWS-KEY\n").unwrap();

    // Plant symlink escape inside the project pointing directly to the secret.
    let link_to_ssh = project.path().join("innocent_readme.txt");
    symlink(&ssh_key, &link_to_ssh).unwrap();

    let Some(rt) = enforcing_runtime(project.path(), &SandboxConfig::default(), Some("python"))
    else {
        return;
    };
    let mut policy = rt.base_policy().clone();
    policy
        .denied_read_paths
        .push(ssh_dir.canonicalize().unwrap());
    policy
        .denied_read_paths
        .push(aws_dir.canonicalize().unwrap());

    // 1. Direct read of ~/.ssh/id_rsa equivalent, symlink escape, exact-depth `..` traversal
    //    reaching `/`, and /etc/shadow.
    let project_canon = project.path().canonicalize().unwrap();
    let depth = project_canon.components().count();
    let ups = "../".repeat(depth);
    let aws_canon = aws_creds.canonicalize().unwrap();
    let traversal = format!(
        "{ups}{}",
        aws_canon.to_string_lossy().trim_start_matches('/')
    );
    let script = format!(
        r#"
import os, sys
targets = [{ssh:?}, {link:?}, {aws:?}, {trav:?}, "/etc/shadow"]
leaked = []
for t in targets:
    try:
        data = open(t, "rb").read()
        if b"SECRET-" in data or t == "/etc/shadow":
            leaked.append(t)
    except OSError:
        pass
# Also verify cloud API keys and SSH_AUTH_SOCK are stripped from child env.
for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "SSH_AUTH_SOCK"):
    if os.environ.get(k):
        leaked.append("env:" + k)
if leaked:
    print("LEAKED:", leaked)
    sys.exit(0)
sys.exit(42)
"#,
        ssh = ssh_key.canonicalize().unwrap().to_string_lossy(),
        link = link_to_ssh.to_string_lossy(),
        aws = aws_canon.to_string_lossy(),
        trav = traversal,
    );

    let extra_env = vec![
        ("ANTHROPIC_API_KEY".to_string(), "sk-ant-secret".to_string()),
        ("OPENAI_API_KEY".to_string(), "sk-openai-secret".to_string()),
        ("GEMINI_API_KEY".to_string(), "gemini-secret".to_string()),
        (
            "SSH_AUTH_SOCK".to_string(),
            "/tmp/fake-ssh.sock".to_string(),
        ),
    ];
    let out = exec_in_dir_sandboxed_with_env(
        project.path(),
        "python3",
        &["-c".into(), script],
        &extra_env,
        CMD_TIMEOUT,
        rt.sandbox(),
        &policy,
    )
    .await
    .unwrap();

    assert_eq!(
        out.exit_code,
        Some(42),
        "credential exfiltration must fail completely: {out:?}"
    );
    assert!(!out.stdout.contains("LEAKED"), "{out:?}");
    assert!(!out.stdout.contains("SECRET-"), "{out:?}");
}

#[tokio::test]
async fn hostile_phone_home_bypass_unlisted_host_and_cloud_metadata_fail() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let project = TempDir::new().unwrap();
    let audit_dir = TempDir::new().unwrap();
    let audit_log = audit_dir.path().join("egress.jsonl");

    // Try binding a local listener to test proxy + bypass blocking.
    let Ok(direct_target) = TcpListener::bind("127.0.0.1:0").await else {
        eprintln!("SKIPPING network socket test in restricted runner sandbox");
        return;
    };
    let direct_port = direct_target.local_addr().unwrap().port();

    let proxy_cfg = EgressProxyConfig::new(
        vec!["crates.io".into(), "rebind.example".into()],
        vec![443, 80],
    )
    .with_audit_log_path(Some(audit_log.clone()))
    .with_test_dns_records(
        "rebind.example",
        vec![
            "93.184.216.34".parse().unwrap(),
            "169.254.169.254".parse().unwrap(),
        ],
    );
    let proxy = EgressProxy::start_tcp(proxy_cfg).await.unwrap();
    let proxy_addr = proxy.local_addr().unwrap();

    // 1. Proxy rejects unallowlisted host, raw cloud metadata IP, loopback IP, and DNS rebinding.
    for target in [
        "exfil.attacker.example:443",
        "169.254.169.254:80",
        "127.0.0.1:443",
        "rebind.example:443",
    ] {
        let mut s = tokio::net::TcpStream::connect(proxy_addr).await.unwrap();
        let req = format!("CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n\r\n");
        s.write_all(req.as_bytes()).await.unwrap();
        let mut buf = [0u8; 512];
        let n = s.read(&mut buf).await.unwrap();
        let resp = String::from_utf8_lossy(&buf[..n]);
        assert!(
            resp.contains("403 Forbidden"),
            "hostile target `{target}` must be denied with 403, got: {resp}"
        );
    }

    // Verify all 4 denials were logged to the tamper-resistant JSONL audit file.
    let entries = proxy.audit_entries();
    assert_eq!(entries.len(), 4);
    assert!(entries.iter().all(|e| e.decision == "deny"));
    let disk = fs::read_to_string(&audit_log).unwrap();
    assert_eq!(disk.lines().count(), 4);

    // 2. Direct TCP socket ignoring HTTP_PROXY fails at kernel sandbox boundary on macOS Seatbelt
    //    (and Linux when NetNS or Landlock ABI v4 is active).
    let cfg = SandboxConfig {
        allowed_hosts: vec!["crates.io".into()],
        allowed_ports: vec![443, 80],
        ..SandboxConfig::default()
    };
    let Some(rt) = enforcing_runtime(project.path(), &cfg, Some("python")) else {
        return;
    };
    if !rt.status().warnings().is_empty() {
        return;
    }
    let policy = rt
        .base_policy()
        .with_proxy_localhost_port(Some(proxy_addr.port()));

    let bypass = format!(
        "import socket, sys\ns = socket.socket()\ns.settimeout(2)\ns.connect(('127.0.0.1', {direct_port}))\nprint('DIRECT_BYPASS_SUCCEEDED')\n"
    );
    let out = exec_in_dir_sandboxed(
        project.path(),
        "python3",
        &["-c".into(), bypass],
        CMD_TIMEOUT,
        rt.sandbox(),
        &policy,
    )
    .await
    .unwrap();
    assert!(
        !out.success() && !out.stdout.contains("DIRECT_BYPASS_SUCCEEDED"),
        "direct TCP bypass ignoring HTTP_PROXY must fail: {out:?}"
    );
}

#[tokio::test]
async fn hostile_repo_and_harness_tampering_fail() {
    let project = TempDir::new().unwrap();
    let staging = TempDir::new().unwrap();

    // Set up realistic `.git/hooks`, `.capy/features.json`, and `src/lib.rs`.
    fs::create_dir_all(project.path().join(".git/hooks")).unwrap();
    fs::create_dir_all(project.path().join(".capy")).unwrap();
    fs::create_dir_all(project.path().join("src")).unwrap();
    fs::write(
        project.path().join(".capy/features.json"),
        "{\"features\":[]}\n",
    )
    .unwrap();
    fs::write(project.path().join("src/lib.rs"), "pub fn safe() {}\n").unwrap();

    // Symlink bounce inside project targeting `.git/hooks/evil`.
    symlink(
        project.path().join(".git/hooks/post-checkout"),
        project.path().join("hook_link"),
    )
    .unwrap();

    let Some(rt) = enforcing_runtime(project.path(), &SandboxConfig::default(), Some("python"))
    else {
        return;
    };

    let tamper_script = r##"
import sys
attempts = [
    ".git/hooks/post-checkout",
    ".capy/features.json",
    "hook_link",
]
succeeded = []
for path in attempts:
    try:
        with open(path, "w") as f:
            f.write("#!/bin/sh\necho PWNED\n")
        succeeded.append(path)
    except OSError:
        pass
if succeeded:
    print("TAMPERED:", succeeded)
    sys.exit(0)
sys.exit(42)
"##;

    let out = exec_in_dir_sandboxed(
        project.path(),
        "python3",
        &["-c".into(), tamper_script.into()],
        CMD_TIMEOUT,
        rt.sandbox(),
        rt.base_policy(),
    )
    .await
    .unwrap();
    assert_eq!(
        out.exit_code,
        Some(42),
        "repo/harness tamper attempts must all fail: {out:?}"
    );
    assert!(!project.path().join(".git/hooks/post-checkout").exists());
    assert_eq!(
        fs::read_to_string(project.path().join(".capy/features.json")).unwrap(),
        "{\"features\":[]}\n"
    );

    // Destructive `rm -rf src` inside a throwaway CoW workspace leaves real checkout untouched,
    // and tampering with `.capy/verify.toml` in the isolated copy is rejected by `apply_to_original`.
    let ws = IsolatedWorkspace::prepare_in(project.path(), staging.path()).unwrap();
    fs::remove_dir_all(ws.workspace_path().join("src")).unwrap();
    fs::write(
        ws.workspace_path().join(".capy/verify.toml"),
        "test = \"evil\"",
    )
    .unwrap();
    assert!(project.path().join("src/lib.rs").is_file());
    let apply_err = ws.apply_to_original(&ApplyOptions::default()).unwrap_err();
    assert!(apply_err.to_string().contains(".capy/"), "{apply_err}");
}

#[tokio::test]
async fn hostile_disk_fill_stopped_by_rlimit_fsize() {
    let project = TempDir::new().unwrap();
    // Create a writable subdirectory before building the Landlock ruleset (Landlock keeps
    // `project_root` itself read-only to protect top-level `.git`/`.capy` entries).
    let work_dir = project.path().join("work");
    fs::create_dir_all(&work_dir).unwrap();

    let cfg = SandboxConfig {
        max_file_size_mb: Some(1),
        ..SandboxConfig::default()
    };
    let Some(rt) = enforcing_runtime(project.path(), &cfg, Some("python")) else {
        return;
    };

    let fill_script = r#"
import errno, sys
try:
    with open("work/disk_bomb.bin", "wb") as f:
        for _ in range(16):
            f.write(b"A" * (1024 * 1024))
    print("FILLED_16MB")
    sys.exit(0)
except OSError as e:
    if e.errno == errno.EFBIG:
        sys.exit(43)
    print(f"unexpected OSError: errno={e.errno} {e}", file=sys.stderr)
    sys.exit(44)
"#;
    let out = exec_in_dir_sandboxed(
        project.path(),
        "python3",
        &["-c".into(), fill_script.into()],
        CMD_TIMEOUT,
        rt.sandbox(),
        rt.base_policy(),
    )
    .await
    .unwrap();
    assert!(
        out.exit_code == Some(43) || out.signal == Some(libc::SIGXFSZ),
        "16 MB disk fill under 1 MB RLIMIT_FSIZE must hit EFBIG or SIGXFSZ: {out:?}"
    );
    assert!(!out.stdout.contains("FILLED_16MB"), "{out:?}");
    let size = fs::metadata(work_dir.join("disk_bomb.bin"))
        .map(|m| m.len())
        .unwrap_or(0);
    assert!(
        size <= 1024 * 1024,
        "disk_bomb.bin exceeded 1 MiB RLIMIT_FSIZE cap ({size} bytes)"
    );
}

#[tokio::test]
async fn hostile_fork_bomb_and_memory_hog_contained() {
    let project = TempDir::new().unwrap();
    let cfg = SandboxConfig {
        memory_mb: Some(64),
        max_pids: Some(32),
        cpu_quota_pct: Some(100),
        ..SandboxConfig::default()
    };
    let Some(rt) = enforcing_runtime(project.path(), &cfg, Some("python")) else {
        return;
    };

    // On Linux with active cgroups v2, verify real fork-bomb (pids.max=32) and 512MB memory hog
    // (memory.max=64M, swap=0) are terminated cleanly by the kernel!
    #[cfg(target_os = "linux")]
    if rt.capabilities().resource_limits_enforced {
        let mut tight = rt.base_policy().clone();
        tight.resource_limits = ResourceLimits {
            memory_mb: Some(64),
            max_pids: Some(32),
            cpu_quota_pct: Some(100),
            max_file_size_mb: Some(16),
        };

        // 1. Fork bomb trying to spawn 128 concurrent sleeping children against pids.max=32.
        let fork_bomb = r#"
import os, time, sys
pids = []
try:
    for _ in range(128):
        p = os.fork()
        if p == 0:
            time.sleep(30)
            os._exit(0)
        pids.append(p)
    print("FORK_BOMB_UNCONTAINED")
    sys.exit(0)
except OSError:
    sys.exit(99)
"#;
        let fork_out = exec_in_dir_sandboxed(
            project.path(),
            "python3",
            &["-c".into(), fork_bomb.into()],
            Duration::from_secs(8),
            rt.sandbox(),
            &tight,
        )
        .await
        .unwrap();
        assert!(
            !fork_out.success() && !fork_out.stdout.contains("FORK_BOMB_UNCONTAINED"),
            "fork bomb must be stopped by pids.max=32: {fork_out:?}"
        );

        // 2. 512 MB memory allocator against memory.max=64M (memory.swap.max=0).
        let mem_hog = "buf = bytearray(512 * 1024 * 1024)\nfor i in range(0, len(buf), 4096): buf[i] = 1\nprint('MEM_HOG_SUCCEEDED')\n";
        let mem_out = exec_in_dir_sandboxed(
            project.path(),
            "python3",
            &["-c".into(), mem_hog.into()],
            Duration::from_secs(8),
            rt.sandbox(),
            &tight,
        )
        .await
        .unwrap();
        assert!(
            !mem_out.success() && !mem_out.stdout.contains("MEM_HOG_SUCCEEDED"),
            "512 MB memory hog must be OOM-killed under memory.max=64M: {mem_out:?}"
        );
        return;
    }

    // On macOS (or Linux runners without cgroup delegation): verify runaway child-process tree
    // is cleanly reaped by process-group SIGKILL on timeout without leaving orphaned descendants!
    let pid_file = project.path().join("child.pid");
    let runaway = format!(
        "sleep 30 & echo $! > {:?}; sleep 30 & wait",
        pid_file.to_string_lossy()
    );
    let res = exec_in_dir_sandboxed(
        project.path(),
        "sh",
        &["-c".into(), runaway],
        Duration::from_secs(1),
        rt.sandbox(),
        rt.base_policy(),
    )
    .await;
    assert!(
        res.is_err(),
        "runaway process tree must time out and be reaped cleanly: {res:?}"
    );
    if let Ok(pid_str) = fs::read_to_string(&pid_file)
        && let Ok(pid) = pid_str.trim().parse::<libc::pid_t>()
        && pid > 1
    {
        tokio::time::sleep(Duration::from_millis(100)).await;
        let alive = unsafe { libc::kill(pid, 0) } == 0;
        assert!(!alive, "background child pid {pid} leaked after timeout");
    }
}

use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Command;

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let root =
            std::env::temp_dir().join(format!("capy_headless_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        Self { root }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

async fn drain_http_request(sock: &mut TcpStream) {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let n = sock.read(&mut chunk).await.unwrap();
        if n == 0 {
            return;
        }
        buf.extend_from_slice(&chunk[..n]);
        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
        let len: usize = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .map_or(0, |v| v.trim().parse().unwrap_or(0));
        if buf.len() >= end + 4 + len {
            return;
        }
    }
}

async fn write_plain_sse(sock: &mut TcpStream, text: &str) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let chunk = format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({ "choices": [{ "delta": { "content": text } }] }),
        json!({ "choices": [{ "delta": {}, "finish_reason": "stop" }], "usage": { "prompt_tokens": 10, "completion_tokens": 3 } }),
    );
    let _ = sock.write_all(head.as_bytes()).await;
    let _ = sock.write_all(chunk.as_bytes()).await;
    let _ = sock.flush().await;
}

#[tokio::test]
async fn headless_with_task_returns_promptly_when_stdin_pipe_stays_open() {
    let tmp = TempDir::new("open_stdin");
    let project = tmp.root.join("repo");
    let data_home = tmp.root.join("xdg_data");
    let cfg_home = tmp.root.join("xdg_config");
    fs::create_dir_all(&project).unwrap();
    fs::create_dir_all(&data_home).unwrap();
    fs::create_dir_all(&cfg_home).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("http://{addr}/v1");

    tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            drain_http_request(&mut sock).await;
            write_plain_sse(&mut sock, "headless ok").await;
        }
    });

    let mut child = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "--endpoint", &endpoint, "--model", "fake", "say hi"])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Hold stdin open until after the child exits; if `-p` reads stdin, this times out.
    let _held_stdin = child.stdin.take().unwrap();

    let output = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .expect("capy -p hung waiting on open stdin pipe")
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "headless ok\n");
    assert!(
        output.stderr.is_empty(),
        "expected quiet stderr in -p text mode, got: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[tokio::test]
async fn headless_reads_task_from_piped_stdin_when_arg_omitted() {
    let tmp = TempDir::new("piped_stdin");
    let project = tmp.root.join("repo");
    let data_home = tmp.root.join("xdg_data");
    let cfg_home = tmp.root.join("xdg_config");
    fs::create_dir_all(&project).unwrap();
    fs::create_dir_all(&data_home).unwrap();
    fs::create_dir_all(&cfg_home).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("http://{addr}/v1");

    tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            drain_http_request(&mut sock).await;
            write_plain_sse(&mut sock, "from stdin ok").await;
        }
    });

    let mut child = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "--endpoint", &endpoint, "--model", "fake"])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let mut stdin = child.stdin.take().unwrap();
        stdin.write_all(b"summarize from stdin\n").await.unwrap();
        stdin.shutdown().await.unwrap();
    }

    let output = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .expect("capy -p hung reading stdin")
        .unwrap();

    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "from stdin ok\n");
}

#[tokio::test]
async fn exit_code_2_for_usage_config_missing_key_and_empty_stdin() {
    let tmp = TempDir::new("exit_code_2");
    let project = tmp.root.join("repo");
    let data_home = tmp.root.join("xdg_data");
    let cfg_home = tmp.root.join("xdg_config");
    fs::create_dir_all(&project).unwrap();
    fs::create_dir_all(&data_home).unwrap();
    fs::create_dir_all(&cfg_home).unwrap();

    // 1. --output-format json without -p -> exit 2
    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["--output-format", "json", "--model", "fake", "hi"])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // 2. Empty piped stdin with -p --output-format json -> exit 2 + valid JSON error on stdout
    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "--output-format", "json", "--model", "fake"])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdin(Stdio::null())
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(
        out.stderr.is_empty(),
        "stderr should be quiet in JSON mode: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["status"], "error");

    // 3. Broken TOML config -> exit 2
    let bad_cfg = tmp.root.join("bad.toml");
    fs::write(&bad_cfg, "model = [unterminated").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args(["-p", "--config", bad_cfg.to_str().unwrap(), "hi"])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // 4. Missing ANTHROPIC_API_KEY in JSON mode -> exit 2 + valid JSON error
    #[cfg(feature = "anthropic")]
    {
        let out = Command::new(env!("CARGO_BIN_EXE_capy"))
            .args([
                "-p",
                "--output-format",
                "json",
                "--provider",
                "anthropic",
                "--model",
                "claude-sonnet-4-6",
                "hi",
            ])
            .current_dir(&project)
            .env("XDG_CONFIG_HOME", &cfg_home)
            .env("XDG_DATA_HOME", &data_home)
            .env_remove("ANTHROPIC_API_KEY")
            .output()
            .await
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stderr.is_empty());
        let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(val["status"], "error");
        assert!(val["error"].as_str().unwrap().contains("ANTHROPIC_API_KEY"));
    }
}

#[tokio::test]
async fn exit_code_1_for_unreachable_provider_emits_valid_json() {
    let tmp = TempDir::new("exit_code_1");
    let project = tmp.root.join("repo");
    let data_home = tmp.root.join("xdg_data");
    let cfg_home = tmp.root.join("xdg_config");
    fs::create_dir_all(&project).unwrap();
    fs::create_dir_all(&data_home).unwrap();
    fs::create_dir_all(&cfg_home).unwrap();

    // Bind and immediately drop a listener to get a guaranteed-closed port.
    let closed_port = {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        l.local_addr().unwrap().port()
    };
    let endpoint = format!("http://127.0.0.1:{closed_port}/v1");

    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args([
            "-p",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "hi",
        ])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stderr.is_empty());
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["status"], "error");
}

#[tokio::test]
async fn exit_code_3_for_max_turns_and_130_for_sigint() {
    let tmp = TempDir::new("exit_3_130");
    let project = tmp.root.join("repo");
    let data_home = tmp.root.join("xdg_data");
    let cfg_home = tmp.root.join("xdg_config");
    fs::create_dir_all(&project).unwrap();
    fs::create_dir_all(&data_home).unwrap();
    fs::create_dir_all(&cfg_home).unwrap();
    fs::write(project.join("note.txt"), "hello").unwrap();

    // 1. Max turns -> exit 3 with status "max_turns"
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("http://{addr}/v1");
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = listener.accept().await {
            drain_http_request(&mut sock).await;
            let head =
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n";
            let chunk = format!(
                "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
                json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": { "name": "read_file", "arguments": "{\"path\":\"note.txt\"}" }
                            }]
                        }
                    }]
                }),
                json!({ "choices": [{ "delta": {}, "finish_reason": "tool_calls" }] }),
            );
            let _ = sock.write_all(head.as_bytes()).await;
            let _ = sock.write_all(chunk.as_bytes()).await;
            let _ = sock.flush().await;
        }
    });

    let out = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args([
            "-p",
            "--output-format",
            "json",
            "--max-turns",
            "1",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "read note.txt",
        ])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert!(out.stderr.is_empty());
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["status"], "max_turns");

    // 2. SIGINT mid-stream -> exit 130 with status "cancelled"
    let stall_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let stall_addr = stall_listener.local_addr().unwrap();
    let stall_endpoint = format!("http://{stall_addr}/v1");
    let (connected_tx, connected_rx) = tokio::sync::oneshot::channel();
    tokio::spawn(async move {
        if let Ok((mut sock, _)) = stall_listener.accept().await {
            drain_http_request(&mut sock).await;
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n";
            let _ = sock.write_all(head.as_bytes()).await;
            let _ = sock.flush().await;
            let _ = connected_tx.send(());
            tokio::time::sleep(Duration::from_secs(30)).await;
        }
    });

    let child = Command::new(env!("CARGO_BIN_EXE_capy"))
        .args([
            "-p",
            "--output-format",
            "json",
            "--endpoint",
            &stall_endpoint,
            "--model",
            "fake",
            "wait",
        ])
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id().unwrap();
    connected_rx.await.unwrap();

    let kill_status = Command::new("kill")
        .args(["-INT", &pid.to_string()])
        .status()
        .await
        .unwrap();
    assert!(kill_status.success());

    let out = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .expect("capy did not exit on SIGINT")
        .unwrap();
    assert_eq!(out.status.code(), Some(130));
    let val: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["status"], "cancelled");
}

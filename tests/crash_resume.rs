use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

struct TempDir {
    root: PathBuf,
}

impl TempDir {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("capy_itest_{name}_{}", std::process::id()));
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

async fn read_json(sock: &mut TcpStream) -> Value {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = sock.read(&mut chunk).await.unwrap();
        assert!(n > 0, "client closed before sending full request");
        buf.extend_from_slice(&chunk[..n]);
        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
        let len: usize = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .map_or(0, |v| v.trim().parse().unwrap());
        let body = end + 4;
        if buf.len() >= body + len {
            return serde_json::from_slice(&buf[body..body + len]).unwrap();
        }
    }
}

async fn write_sse(sock: &mut TcpStream, chunks: &[&str]) {
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    let _ = sock.write_all(head.as_bytes()).await;
    for chunk in chunks {
        let _ = sock.write_all(chunk.as_bytes()).await;
        let _ = sock.flush().await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sigkill_mid_turn_preserves_flushed_tool_turn_and_resumes_cleanly() {
    let tmp = TempDir::new("sigkill_resume");
    let project = tmp.root.join("repo");
    let data_home = tmp.root.join("xdg_data");
    let cfg_path = tmp.root.join("config.toml");
    fs::create_dir_all(&project).unwrap();
    fs::create_dir_all(&data_home).unwrap();
    fs::write(project.join("hello.txt"), "secret-value-42\n").unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let endpoint = format!("http://{addr}/v1");
    fs::write(
        &cfg_path,
        format!("endpoint = \"{endpoint}\"\nmodel = \"fake\"\n"),
    )
    .unwrap();

    let seen: Arc<Mutex<Vec<Value>>> = Arc::default();
    let seen_bg = seen.clone();
    let (stall_tx, stall_rx) = oneshot::channel::<()>();

    tokio::spawn(async move {
        let mut stall_tx = Some(stall_tx);
        for req_idx in 0..3 {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let body = read_json(&mut sock).await;
            seen_bg.lock().unwrap().push(body);

            match req_idx {
                0 => {
                    // Turn 1: ask capy to read hello.txt.
                    let c1 = format!(
                        "data: {}\n\n",
                        json!({
                            "choices": [{
                                "delta": {
                                    "tool_calls": [{
                                        "index": 0,
                                        "id": "call_read_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": r#"{"path":"hello.txt"}"#
                                        }
                                    }]
                                }
                            }]
                        })
                    );
                    let c2 =
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n";
                    let c3 = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20}}\n\n";
                    write_sse(&mut sock, &[&c1, c2, c3, "data: [DONE]\n"]).await;
                }
                1 => {
                    // Turn 2: stream two partial chunks and stall until SIGKILL.
                    write_sse(
                        &mut sock,
                        &[
                            "data: {\"choices\":[{\"delta\":{\"content\":\"Working\"}}]}\n\n",
                            "data: {\"choices\":[{\"delta\":{\"content\":\" on it...\"}}]}\n\n",
                        ],
                    )
                    .await;
                    if let Some(tx) = stall_tx.take() {
                        let _ = tx.send(());
                    }
                    let mut sink = [0u8; 1];
                    let _ = tokio::time::timeout(
                        std::time::Duration::from_secs(10),
                        sock.read(&mut sink),
                    )
                    .await;
                }
                _ => {
                    // Turn 3 (after --continue): finish cleanly.
                    let c1 = "data: {\"choices\":[{\"delta\":{\"content\":\"all done\"}}]}\n\n";
                    let c2 = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n";
                    let c3 = "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":220,\"completion_tokens\":12}}\n\n";
                    write_sse(&mut sock, &[c1, c2, c3, "data: [DONE]\n"]).await;
                }
            }
        }
    });

    let bin = env!("CARGO_BIN_EXE_capy");
    let mut child = Command::new(bin)
        .current_dir(&project)
        .env("XDG_DATA_HOME", &data_home)
        .args([
            "-p",
            "--config",
            cfg_path.to_str().unwrap(),
            "read hello.txt",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    // Wait until turn 1 completed and turn 2 is actively streaming, then send SIGKILL.
    tokio::time::timeout(std::time::Duration::from_secs(5), stall_rx)
        .await
        .expect("timed out waiting for turn 2 to stall")
        .unwrap();
    child.kill().unwrap();
    let status = child.wait().unwrap();
    assert!(!status.success());

    // Verify JSONL transcript on disk already contains the flushed read_file call and result.
    let sessions_root = data_home.join("capy").join("sessions");
    let mut jsonl_files = Vec::new();
    for entry in fs::read_dir(&sessions_root).unwrap() {
        let proj_dir = entry.unwrap().path();
        for f in fs::read_dir(&proj_dir).unwrap() {
            let p = f.unwrap().path();
            if p.extension().and_then(|e| e.to_str()) == Some("jsonl") {
                jsonl_files.push(p);
            }
        }
    }
    assert_eq!(jsonl_files.len(), 1, "expected exactly one session file");
    let raw_before = fs::read_to_string(&jsonl_files[0]).unwrap();
    assert!(
        raw_before.contains("\"type\":\"tool_result\""),
        "{raw_before}"
    );
    assert!(raw_before.contains("secret-value-42"), "{raw_before}");

    // Resume with -p --continue "finish up" and verify clean completion.
    let output = Command::new(bin)
        .current_dir(&project)
        .env("XDG_DATA_HOME", &data_home)
        .args([
            "-p",
            "--config",
            cfg_path.to_str().unwrap(),
            "--continue",
            "finish up",
        ])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "resume failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "all done");

    // Inspect request #3 sent to the model: turn 1's tool_call + tool_result must be paired and intact.
    let requests = seen.lock().unwrap();
    assert_eq!(requests.len(), 3);
    let msgs = requests[2]["messages"].as_array().unwrap();
    assert!(
        msgs.iter().any(|m| m["role"] == "tool"
            && m["tool_call_id"] == "call_read_1"
            && m["content"]
                .as_str()
                .unwrap_or("")
                .contains("secret-value-42")),
        "missing turn 1 tool result in resumed request: {msgs:#?}"
    );
    assert_eq!(
        msgs.last().unwrap()["content"],
        Value::String("finish up".into())
    );
}

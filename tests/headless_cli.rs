use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::Command;
#[cfg(feature = "anthropic")]
use wiremock::matchers::header;
use wiremock::matchers::{body_string_contains, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

struct TestEnv {
    work_dir: TempDir,
    xdg_dir: TempDir,
}

impl TestEnv {
    fn new() -> Self {
        let work_dir = TempDir::new().unwrap();
        let xdg_dir = TempDir::new().unwrap();
        fs::create_dir_all(xdg_dir.path().join("config")).unwrap();
        fs::create_dir_all(xdg_dir.path().join("data")).unwrap();
        Self { work_dir, xdg_dir }
    }

    fn work_path(&self) -> &Path {
        self.work_dir.path()
    }

    fn write_file(&self, rel: &str, content: &str) {
        let p = self.work_dir.path().join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }

    #[cfg(feature = "anthropic")]
    fn write_user_config(&self, toml_text: &str) {
        let dir = self.xdg_dir.path().join("config/capy");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.toml"), toml_text).unwrap();
    }

    fn capy(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_capy"));
        cmd.current_dir(self.work_dir.path())
            .env("XDG_CONFIG_HOME", self.xdg_dir.path().join("config"))
            .env("XDG_DATA_HOME", self.xdg_dir.path().join("data"))
            .env_remove("ANTHROPIC_API_KEY")
            .env_remove("OPENAI_API_KEY")
            .env_remove("GEMINI_API_KEY")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd
    }
}

fn sse_response(body: String) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body)
}

fn sse_text(text: &str) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({ "choices": [{ "delta": { "content": text } }] }),
        json!({
            "choices": [{ "delta": {}, "finish_reason": "stop" }],
            "usage": { "prompt_tokens": 12, "completion_tokens": 4 }
        }),
    )
}

fn sse_tool_calls(calls: &[(&str, &str, &str)]) -> String {
    let mut out = String::new();
    for (idx, (id, name, args)) in calls.iter().enumerate() {
        out.push_str(&format!(
            "data: {}\n\n",
            json!({
                "choices": [{
                    "delta": {
                        "tool_calls": [{
                            "index": idx,
                            "id": id,
                            "type": "function",
                            "function": { "name": name, "arguments": args }
                        }]
                    }
                }]
            })
        ));
    }
    out.push_str(&format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({
            "choices": [{ "delta": {}, "finish_reason": "tool_calls" }],
            "usage": { "prompt_tokens": 20, "completion_tokens": 10 }
        }),
    ));
    out
}

#[tokio::test]
async fn headless_plain_answer_text_json_and_stream_json() {
    let env = TestEnv::new();
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("hello world")))
        .expect(3)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    // 1. text
    let out = env
        .capy()
        .args(["-p", "--endpoint", &endpoint, "--model", "fake", "say hi"])
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(String::from_utf8(out.stdout).unwrap(), "hello world\n");
    assert!(out.stderr.is_empty());

    // 2. json
    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "say hi",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty());
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["status"], "ok");
    assert_eq!(val["provider"], "ollama");
    assert_eq!(val["model"], "fake");
    assert_eq!(val["answer"], "hello world");
    assert_eq!(val["turns"], 1);
    assert!(val["session_id"].as_str().is_some());

    // 3. stream-json
    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "stream-json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "say hi",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty());
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(|l| serde_json::from_str(l).expect("each NDJSON line must be valid JSON"))
        .collect();
    assert_eq!(lines.first().unwrap()["type"], "session_start");
    assert_eq!(lines.first().unwrap()["schema_version"], 1);
    assert_eq!(lines.last().unwrap()["type"], "result");
    assert_eq!(lines.last().unwrap()["status"], "ok");
    assert_eq!(lines.last().unwrap()["answer"], "hello world");
}

#[tokio::test]
async fn headless_with_task_returns_promptly_when_stdin_pipe_stays_open() {
    let env = TestEnv::new();
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("headless ok")))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let mut child = env
        .capy()
        .args(["-p", "--endpoint", &endpoint, "--model", "fake", "say hi"])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();

    // Hold stdin open until after the child exits; if `-p` reads stdin, this times out.
    let _held_stdin = child.stdin.take().unwrap();

    let output = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .expect("capy -p hung waiting on open stdin pipe")
        .unwrap();

    assert_eq!(output.status.code(), Some(0));
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "headless ok\n");
    assert!(output.stderr.is_empty());
}

#[tokio::test]
async fn headless_reads_task_from_piped_stdin_when_arg_omitted() {
    let env = TestEnv::new();
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("summarize from stdin"))
        .respond_with(sse_response(sse_text("from stdin ok")))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let mut child = env
        .capy()
        .args(["-p", "--endpoint", &endpoint, "--model", "fake"])
        .stdin(Stdio::piped())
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

    assert_eq!(output.status.code(), Some(0));
    assert_eq!(String::from_utf8(output.stdout).unwrap(), "from stdin ok\n");
}

#[tokio::test]
async fn multi_turn_read_file_tool_loop_verifies_turn2_request_body() {
    let env = TestEnv::new();
    env.write_file("note.txt", "magic-token-777\n");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "read_file",
            r#"{"path":"note.txt"}"#,
        )])))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("magic-token-777"))
        .respond_with(sse_response(sse_text("The token is magic-token-777.")))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "read note.txt",
        ])
        .output()
        .await
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["status"], "ok");
    assert_eq!(val["turns"], 2);
    assert_eq!(val["answer"], "The token is magic-token-777.");
    assert_eq!(val["tool_calls"][0]["name"], "read_file");
    assert_eq!(val["tool_calls"][0]["is_error"], false);
}

#[tokio::test]
async fn headless_deny_by_default_blocks_write_file_without_touching_disk() {
    let env = TestEnv::new();
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "write_file",
            r#"{"path":"hello.txt","content":"secret"}"#,
        )])))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("headless mode"))
        .respond_with(sse_response(sse_text("Write was denied in headless mode.")))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "create hello.txt",
        ])
        .output()
        .await
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    assert!(
        !env.work_path().join("hello.txt").exists(),
        "denied write_file must not touch disk"
    );
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["status"], "ok");
    assert_eq!(val["tool_calls"][0]["name"], "write_file");
    assert_eq!(val["tool_calls"][0]["is_error"], true);
    assert!(val["tool_calls"][0].get("malformed_kind").is_none());
}

#[tokio::test]
async fn headless_allow_writes_permits_edit_file_on_disk() {
    let env = TestEnv::new();
    env.write_file("src.txt", "hello old\n");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "edit_file",
            r#"{"path":"src.txt","old_string":"old","new_string":"new"}"#,
        )])))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("Edited src.txt.")))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out = env
        .capy()
        .args([
            "-p",
            "--allow-writes",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "replace old with new",
        ])
        .output()
        .await
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    assert_eq!(
        fs::read_to_string(env.work_path().join("src.txt")).unwrap(),
        "hello new\n"
    );
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["tool_calls"][0]["name"], "edit_file");
    assert_eq!(val["tool_calls"][0]["is_error"], false);
}

#[tokio::test]
async fn malformed_tool_calls_emit_typed_kinds_and_recover() {
    let env = TestEnv::new();
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[
            ("c1", "read_file", "{bad json"),
            ("c2", "no_such_tool", "{}"),
            ("c3", "read_file", r#"{"wrong_field": 123}"#),
        ])))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("Recovered cleanly.")))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "test malformed",
        ])
        .output()
        .await
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["status"], "ok");
    assert_eq!(val["tool_calls"][0]["malformed_kind"], "bad_json");
    assert_eq!(val["tool_calls"][1]["malformed_kind"], "unknown_tool");
    assert_eq!(val["tool_calls"][2]["malformed_kind"], "schema_mismatch");
}

#[tokio::test]
async fn provider_http_500_and_401_emit_valid_json_without_leaking_key() {
    let env = TestEnv::new();
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(500).set_body_string("internal boom"))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out = env
        .capy()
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
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stderr.is_empty());
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["status"], "error");
    assert!(val["error"].as_str().unwrap().contains("500"));

    #[cfg(feature = "openai")]
    {
        let secret = "sk-super-secret-do-not-leak-999";
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(401).set_body_string("unauthorized"))
            .expect(1)
            .mount(&server)
            .await;

        let out = env
            .capy()
            .args([
                "-p",
                "--output-format",
                "json",
                "--provider",
                "openai",
                "--endpoint",
                &endpoint,
                "--model",
                "gpt-4o",
                "hi",
            ])
            .env("OPENAI_API_KEY", secret)
            .output()
            .await
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stderr.is_empty());
        let stdout_str = String::from_utf8(out.stdout).unwrap();
        assert!(!stdout_str.contains(secret), "API key leaked to stdout");
        let val: Value = serde_json::from_str(&stdout_str).unwrap();
        assert_eq!(val["status"], "error");
        assert!(val["error"].as_str().unwrap().contains("401"));
    }
}

#[cfg(feature = "anthropic")]
#[tokio::test]
async fn anthropic_provider_verifies_headers_sse_and_usd_cost_in_json() {
    let env = TestEnv::new();
    env.write_user_config(
        r#"
[pricing."claude-sonnet-4-6"]
input_per_million = 3.0
output_per_million = 15.0
"#,
    );

    let fixture = include_str!("../fixtures/anthropic_stream_plain.txt");
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "sk-ant-wiremock-test"))
        .and(header("anthropic-version", "2023-06-01"))
        .respond_with(sse_response(fixture.to_string()))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--provider",
            "anthropic",
            "--endpoint",
            &endpoint,
            "--model",
            "claude-sonnet-4-6",
            "say hello",
        ])
        .env("ANTHROPIC_API_KEY", "sk-ant-wiremock-test")
        .output()
        .await
        .unwrap();

    assert_eq!(out.status.code(), Some(0));
    assert!(out.stderr.is_empty());
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["status"], "ok");
    assert_eq!(val["provider"], "anthropic");
    assert_eq!(val["answer"], "Hello from Claude!");
    assert_eq!(val["usage"]["prompt_tokens"], 42);
    assert_eq!(val["usage"]["completion_tokens"], 9);
    let cost = val["usage"]["cost_usd"].as_f64().unwrap();
    assert!(cost > 0.0, "expected non-zero USD cost, got {cost}");
}

#[tokio::test]
async fn headless_continue_resumes_prior_session_across_invocations() {
    let env = TestEnv::new();
    let server = MockServer::start().await;

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("remember 42"))
        .respond_with(sse_response(sse_text("Noted: 42.")))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("Noted: 42."))
        .and(body_string_contains("what number"))
        .respond_with(sse_response(sse_text("The number is 42.")))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out1 = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "remember 42",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(out1.status.code(), Some(0));
    let v1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    let sid1 = v1["session_id"].as_str().unwrap().to_string();

    let out2 = env
        .capy()
        .args([
            "-p",
            "--continue",
            "--output-format",
            "json",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "what number?",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(out2.status.code(), Some(0));
    let v2: Value = serde_json::from_slice(&out2.stdout).unwrap();
    assert_eq!(v2["session_id"].as_str().unwrap(), sid1);
    assert_eq!(v2["answer"], "The number is 42.");
}

#[tokio::test]
async fn exit_code_2_for_usage_config_missing_key_and_empty_stdin() {
    let env = TestEnv::new();

    // 1. --output-format json without -p -> exit 2
    let out = env
        .capy()
        .args(["--output-format", "json", "--model", "fake", "hi"])
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // 2. Empty piped stdin with -p --output-format json -> exit 2 + valid JSON error on stdout
    let out = env
        .capy()
        .args(["-p", "--output-format", "json", "--model", "fake"])
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(out.stderr.is_empty());
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["status"], "error");

    // 3. Broken TOML config -> exit 2
    let bad_cfg = env.xdg_dir.path().join("bad.toml");
    fs::write(&bad_cfg, "model = [unterminated").unwrap();
    let out = env
        .capy()
        .args(["-p", "--config", bad_cfg.to_str().unwrap(), "hi"])
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(2));

    // 4. Missing ANTHROPIC_API_KEY in JSON mode -> exit 2 + valid JSON error
    #[cfg(feature = "anthropic")]
    {
        let out = env
            .capy()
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
            .output()
            .await
            .unwrap();
        assert_eq!(out.status.code(), Some(2));
        assert!(out.stderr.is_empty());
        let val: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(val["status"], "error");
        assert!(val["error"].as_str().unwrap().contains("ANTHROPIC_API_KEY"));
    }
}

#[tokio::test]
async fn exit_code_1_for_unreachable_provider_emits_valid_json() {
    let env = TestEnv::new();
    let closed_port = {
        let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
        l.local_addr().unwrap().port()
    };
    let endpoint = format!("http://127.0.0.1:{closed_port}/v1");

    let out = env
        .capy()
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
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stderr.is_empty());
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["schema_version"], 1);
    assert_eq!(val["status"], "error");
}

#[tokio::test]
async fn exit_code_3_for_max_turns_and_130_for_sigint() {
    let env = TestEnv::new();
    env.write_file("note.txt", "hello");

    // 1. Max turns -> exit 3 with status "max_turns"
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "read_file",
            r#"{"path":"note.txt"}"#,
        )])))
        .expect(1)
        .mount(&server)
        .await;
    let endpoint = format!("{}/v1", server.uri());

    let out = env
        .capy()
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
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(3));
    assert!(out.stderr.is_empty());
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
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

    let child = env
        .capy()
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
    let val: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(val["status"], "cancelled");
}

#[tokio::test]
async fn capy_eval_end_to_end_isolates_fixtures_checks_threshold_and_compares_offline() {
    let env = TestEnv::new();

    // Build a tiny self-contained fixture suite inside work_dir.
    let suite = env.work_path().join("suite");
    let task_dir = suite.join("fix-val");
    fs::create_dir_all(task_dir.join("repo")).unwrap();
    fs::create_dir_all(task_dir.join("check")).unwrap();
    fs::write(task_dir.join("repo/value.txt"), "broken\n").unwrap();
    fs::write(
        task_dir.join("check/verify.py"),
        "import pathlib, sys\nsys.exit(0 if pathlib.Path('value.txt').read_text().strip() == 'fixed' else 1)\n",
    )
    .unwrap();
    fs::write(
        task_dir.join("task.toml"),
        r#"
name = "fix-val"
prompt = "Change broken to fixed in value.txt"
allow_writes = true
allow_run = []
max_turns = 5
forbid_edits = false
check_command = ["python3", "verify.py"]
answer_must_contain = []

[[check_files]]
src = "check/verify.py"
dst = "verify.py"
"#,
    )
    .unwrap();

    let server = MockServer::start().await;
    // Run 1 (2 trials, both pass): each trial does edit_file then plain answer.
    for _ in 0..2 {
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(sse_response(sse_tool_calls(&[(
                "c1",
                "edit_file",
                r#"{"path":"value.txt","old_string":"broken","new_string":"fixed"}"#,
            )])))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(sse_response(sse_text("Fixed value.txt.")))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
    }
    let endpoint = format!("{}/v1", server.uri());
    let out1_path = env.work_path().join("results/run1.jsonl");

    let run1 = Command::new(env!("CARGO_BIN_EXE_capy-eval"))
        .current_dir(env.work_path())
        .env("CAPY_BIN", env!("CARGO_BIN_EXE_capy"))
        .env("XDG_CONFIG_HOME", env.xdg_dir.path().join("config"))
        .env("XDG_DATA_HOME", env.xdg_dir.path().join("data"))
        .stdin(Stdio::null())
        .args([
            "--suite",
            suite.to_str().unwrap(),
            "--runs",
            "2",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "--temperature",
            "0.0",
            "--threshold",
            "100",
            "--out",
            out1_path.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(
        run1.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&run1.stderr)
    );
    // Source fixture must remain completely untouched.
    assert_eq!(
        fs::read_to_string(task_dir.join("repo/value.txt")).unwrap(),
        "broken\n"
    );
    assert!(!task_dir.join("repo/verify.py").exists());

    // JSONL has 1 header + 2 trials + 1 summary = 4 lines.
    let jsonl = fs::read_to_string(&out1_path).unwrap();
    let recs: Vec<Value> = jsonl
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(recs.len(), 4);
    assert_eq!(recs[0]["type"], "header");
    assert_eq!(recs[0]["response_format"], false);
    assert_eq!(recs[1]["type"], "trial");
    assert_eq!(recs[1]["passed"], true);
    assert_eq!(recs[2]["type"], "trial");
    assert_eq!(recs[2]["passed"], true);
    assert_eq!(recs[3]["type"], "summary");
    assert_eq!(recs[3]["overall_pass_rate"], 100.0);

    // Run 2: 1 pass + 1 fail (doesn't edit file) -> threshold 100 misses -> exit 1!
    let server2 = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "edit_file",
            r#"{"path":"value.txt","old_string":"broken","new_string":"fixed"}"#,
        )])))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server2)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("Fixed.")))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server2)
        .await;
    // Trial 2 skips editing -> hidden verify.py fails.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("I think it is fine.")))
        .up_to_n_times(1)
        .expect(1)
        .mount(&server2)
        .await;

    let endpoint2 = format!("{}/v1", server2.uri());
    let out2_path = env.work_path().join("results/run2.jsonl");
    let run2 = Command::new(env!("CARGO_BIN_EXE_capy-eval"))
        .current_dir(env.work_path())
        .env("CAPY_BIN", env!("CARGO_BIN_EXE_capy"))
        .env("XDG_CONFIG_HOME", env.xdg_dir.path().join("config"))
        .env("XDG_DATA_HOME", env.xdg_dir.path().join("data"))
        .stdin(Stdio::null())
        .args([
            "--suite",
            suite.to_str().unwrap(),
            "--runs",
            "2",
            "--endpoint",
            &endpoint2,
            "--model",
            "fake",
            "--threshold",
            "100",
            "--baseline",
            out1_path.to_str().unwrap(),
            "--out",
            out2_path.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(run2.status.code(), Some(1));
    let run2_stdout = String::from_utf8(run2.stdout).unwrap();
    assert!(run2_stdout.contains("REGRESSION"), "{run2_stdout}");

    // Offline compare works with zero model/provider/config!
    let cmp_out = Command::new(env!("CARGO_BIN_EXE_capy-eval"))
        .current_dir(env.work_path())
        .env("XDG_CONFIG_HOME", env.xdg_dir.path().join("config"))
        .env("XDG_DATA_HOME", env.xdg_dir.path().join("data"))
        .stdin(Stdio::null())
        .args([
            "compare",
            out1_path.to_str().unwrap(),
            out2_path.to_str().unwrap(),
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(
        cmp_out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&cmp_out.stderr)
    );
    let cmp_stdout = String::from_utf8(cmp_out.stdout).unwrap();
    assert!(cmp_stdout.contains("REGRESSIONS:"), "{cmp_stdout}");
    assert!(cmp_stdout.contains("3a. Go/no-go row:"), "{cmp_stdout}");
}

#[tokio::test]
async fn headless_dry_run_omits_statically_denied_tools_from_schema() {
    let env = TestEnv::new();
    let tool_names = |stdout: &[u8]| -> Vec<String> {
        let payload: Value = serde_json::from_slice(stdout).unwrap();
        payload["tools"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|t| t["function"]["name"].as_str().map(String::from))
            .collect()
    };

    // 1. Default headless: read-only tools only (write_file, edit_file, run, bash omitted).
    let ro = env
        .capy()
        .args(["-p", "--dry-run", "--model", "qwen3:8b", "inspect"])
        .output()
        .await
        .unwrap();
    assert!(
        ro.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ro.stderr)
    );
    let ro_tools = tool_names(&ro.stdout);
    assert!(ro_tools.contains(&"read_file".to_string()), "{ro_tools:?}");
    for denied in ["write_file", "edit_file", "run", "bash"] {
        assert!(!ro_tools.contains(&denied.to_string()), "{ro_tools:?}");
    }

    // 2. Headless with --allow-writes + allow_run includes write/edit/run and still omits bash.
    let cfg_dir = env.xdg_dir.path().join("config/capy");
    fs::create_dir_all(&cfg_dir).unwrap();
    fs::write(
        cfg_dir.join("config.toml"),
        "[permissions]\nallow_run = [[\"cargo\", \"test\", \"*\"]]\n",
    )
    .unwrap();
    let rw = env
        .capy()
        .args([
            "-p",
            "--dry-run",
            "--allow-writes",
            "--model",
            "qwen3:8b",
            "fix bug",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        rw.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&rw.stderr)
    );
    let rw_tools = tool_names(&rw.stdout);
    for allowed in ["read_file", "write_file", "edit_file", "run"] {
        assert!(rw_tools.contains(&allowed.to_string()), "{rw_tools:?}");
    }
    assert!(!rw_tools.contains(&"bash".to_string()), "{rw_tools:?}");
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

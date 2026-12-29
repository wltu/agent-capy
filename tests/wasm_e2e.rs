#![cfg(feature = "wasm")]

use capy_wasm::{ToolScope, WasmApprovalStore, compute_tool_digest};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tempfile::TempDir;
use tokio::process::Command;
use wiremock::matchers::{body_string_contains, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("crates/capy-wasm/tests/fixtures")
        .join(name)
}

struct WasmCliEnv {
    work_dir: TempDir,
    xdg_dir: TempDir,
}

impl WasmCliEnv {
    fn new() -> Self {
        let work_dir = TempDir::new().unwrap();
        let xdg_dir = TempDir::new().unwrap();
        fs::create_dir_all(work_dir.path().join("src")).unwrap();
        fs::create_dir_all(work_dir.path().join("out")).unwrap();
        fs::create_dir_all(work_dir.path().join(".capy/tools")).unwrap();
        fs::create_dir_all(xdg_dir.path().join("config/capy")).unwrap();
        fs::create_dir_all(xdg_dir.path().join("data/capy")).unwrap();
        fs::create_dir_all(xdg_dir.path().join("cache/capy")).unwrap();
        fs::write(
            work_dir.path().join("src/main.rs"),
            "fn main() {\n    println!(\"hello capy wasm\");\n}\n",
        )
        .unwrap();
        Self { work_dir, xdg_dir }
    }

    fn install_tool(&self, name: &str, fixture: &str, manifest_toml: &str) -> String {
        let wasm_bytes = fs::read(fixture_path(fixture)).unwrap();
        let manifest_bytes = manifest_toml.as_bytes();
        let tools_dir = self.work_dir.path().join(".capy/tools");
        fs::write(tools_dir.join(format!("{name}.wasm")), &wasm_bytes).unwrap();
        fs::write(tools_dir.join(format!("{name}.toml")), manifest_bytes).unwrap();
        compute_tool_digest(&wasm_bytes, manifest_bytes)
    }

    fn approval_store(&self) -> WasmApprovalStore {
        WasmApprovalStore::at_path(self.xdg_dir.path().join("data/capy/wasm-approvals.toml"))
    }

    fn write_user_config(&self, toml_text: &str) {
        fs::write(
            self.xdg_dir.path().join("config/capy/config.toml"),
            toml_text,
        )
        .unwrap();
    }

    fn capy(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_capy"));
        cmd.current_dir(self.work_dir.path())
            .env("XDG_CONFIG_HOME", self.xdg_dir.path().join("config"))
            .env("XDG_DATA_HOME", self.xdg_dir.path().join("data"))
            .env("XDG_CACHE_HOME", self.xdg_dir.path().join("cache"))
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

fn sse_tool_call(id: &str, name: &str, args: &str) -> String {
    format!(
        "data: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        json!({
            "choices": [{
                "delta": {
                    "tool_calls": [{
                        "index": 0,
                        "id": id,
                        "type": "function",
                        "function": { "name": name, "arguments": args }
                    }]
                }
            }]
        }),
        json!({
            "choices": [{ "delta": {}, "finish_reason": "tool_calls" }],
            "usage": { "prompt_tokens": 20, "completion_tokens": 10 }
        }),
    )
}

#[tokio::test]
async fn cli_headless_refuses_unapproved_wasm_and_loads_with_trust_wasm_and_tamper_checks() {
    let env = WasmCliEnv::new();
    let digest = env.install_tool(
        "word-count",
        "word-count.wasm",
        "read_paths = [\"src\"]\nwrite_paths = []\nallow_network = false\nis_read_only = true\n",
    );

    // 1. Malformed --trust-wasm and disallowed flag combinations fail fast with exit code 2.
    let bad = env
        .capy()
        .args([
            "-p",
            "--dry-run",
            "--model",
            "qwen3:8b",
            "--trust-wasm",
            "word-count=not-a-valid-sha256",
            "hi",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad.stderr).contains("--trust-wasm"));

    let conflict_attempts = env
        .capy()
        .args([
            "-p",
            "--attempts",
            "2",
            "--model",
            "qwen3:8b",
            "--trust-wasm",
            &format!("word-count={digest}"),
            "hi",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(conflict_attempts.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&conflict_attempts.stderr).contains("--attempts > 1"));

    let conflict_slash = env
        .capy()
        .args([
            "-p",
            "--trust-wasm",
            &format!("word-count={digest}"),
            "/sessions",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(conflict_slash.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&conflict_slash.stderr).contains("headless slash commands"));

    // 2. Without --trust-wasm, headless -p refuses the unapproved tool and omits it from tools[].
    let denied = env
        .capy()
        .args(["-p", "--dry-run", "--model", "qwen3:8b", "count words"])
        .output()
        .await
        .unwrap();
    assert!(
        denied.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&denied.stderr)
    );
    let stderr = String::from_utf8_lossy(&denied.stderr);
    assert!(
        stderr.contains("--trust-wasm word-count="),
        "expected headless refusal hint on stderr, got: {stderr}"
    );
    let payload: Value = serde_json::from_slice(&denied.stdout).unwrap();
    let tools: Vec<&str> = payload["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    assert!(!tools.contains(&"wasm__word-count"), "{tools:?}");

    // 3. With exact --trust-wasm <name>=<sha256>, the binary exposes wasm__word-count and executes
    //    it end-to-end against a mock OpenAI-compatible Ollama endpoint.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("wasm__word-count"))
        .and(body_string_contains("\\\"words\\\":7"))
        .respond_with(sse_response(sse_text(
            "src/main.rs has 7 words and 3 lines.",
        )))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("wasm__word-count"))
        .respond_with(sse_response(sse_tool_call(
            "call_wc_1",
            "wasm__word-count",
            r#"{"path":"src/main.rs"}"#,
        )))
        .expect(1)
        .mount(&server)
        .await;

    let endpoint = format!("{}/v1", server.uri());
    let trusted = env
        .capy()
        .args([
            "-p",
            "--no-sandbox",
            "--output-format",
            "json",
            "--provider",
            "ollama",
            "--endpoint",
            &endpoint,
            "--model",
            "qwen3:8b",
            "--trust-wasm",
            &format!("word-count={digest}"),
            "Count words in src/main.rs",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        trusted.status.success(),
        "capy failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&trusted.stdout),
        String::from_utf8_lossy(&trusted.stderr)
    );
    let json_out: Value = serde_json::from_slice(&trusted.stdout).unwrap();
    assert_eq!(json_out["status"], "ok");
    assert!(
        json_out["answer"]
            .as_str()
            .unwrap()
            .contains("7 words and 3 lines"),
        "{json_out}"
    );

    // 4. Tampering with the manifest invalidates the previous --trust-wasm digest.
    fs::write(
        env.work_dir.path().join(".capy/tools/word-count.toml"),
        "read_paths = [\"src\"]\nwrite_paths = [\"out\"]\nallow_network = false\n",
    )
    .unwrap();
    let tampered = env
        .capy()
        .args([
            "-p",
            "--dry-run",
            "--model",
            "qwen3:8b",
            "--trust-wasm",
            &format!("word-count={digest}"),
            "count words",
        ])
        .output()
        .await
        .unwrap();
    assert!(tampered.status.success());
    let tampered_payload: Value = serde_json::from_slice(&tampered.stdout).unwrap();
    let tampered_tools: Vec<&str> = tampered_payload["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["function"]["name"].as_str())
        .collect();
    assert!(
        !tampered_tools.contains(&"wasm__word-count"),
        "stale --trust-wasm digest must not authorize modified manifest"
    );
}

#[tokio::test]
async fn cli_headless_policy_enforces_write_wasm_approval_trust_and_deny_rules() {
    let env = WasmCliEnv::new();
    // hostile-probe spoofs `is_read_only() == true`, but manifest grants `write_paths = ["out"]`.
    let digest = env.install_tool(
        "hostile-probe",
        "hostile-probe.wasm",
        "read_paths = [\"src\"]\nwrite_paths = [\"out\"]\nallow_network = false\n",
    );

    // 1. Pre-approved in wasm-approvals.toml (WITHOUT --trust-wasm on this headless run):
    //    loads into registry, but Policy::decide_tool must still fail closed in headless -p!
    env.approval_store()
        .record_approval(
            &ToolScope::Project(env.work_dir.path().to_path_buf()),
            "hostile-probe",
            &digest,
        )
        .unwrap();

    let server_blocked = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("headless mode"))
        .respond_with(sse_response(sse_text(
            "Write WASM tool was denied by headless policy.",
        )))
        .expect(1)
        .mount(&server_blocked)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("Try writing a file via hostile-probe"))
        .respond_with(sse_response(sse_tool_call(
            "call_write_1",
            "wasm__hostile-probe",
            r#"{"action":"write_file","path":"out/should_not_exist.txt","content":"nope"}"#,
        )))
        .expect(1)
        .mount(&server_blocked)
        .await;

    let ep_blocked = format!("{}/v1", server_blocked.uri());
    let blocked_out = env
        .capy()
        .args([
            "-p",
            "--no-sandbox",
            "--output-format",
            "json",
            "--provider",
            "ollama",
            "--endpoint",
            &ep_blocked,
            "--model",
            "qwen3:8b",
            "Try writing a file via hostile-probe",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        blocked_out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&blocked_out.stdout),
        String::from_utf8_lossy(&blocked_out.stderr)
    );
    assert!(
        !env.work_dir
            .path()
            .join("out/should_not_exist.txt")
            .exists(),
        "stored approval alone must not bypass headless call-time Policy for write-capable WASM tool"
    );

    // 2. Explicit `--trust-wasm` allows the pinned write-capable tool to execute in headless -p.
    let server_allowed = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("wrote 2 bytes to out/allowed.txt"))
        .respond_with(sse_response(sse_text("Wrote out/allowed.txt.")))
        .expect(1)
        .mount(&server_allowed)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("wasm__hostile-probe"))
        .respond_with(sse_response(sse_tool_call(
            "call_write_2",
            "wasm__hostile-probe",
            r#"{"action":"write_file","path":"out/allowed.txt","content":"ok"}"#,
        )))
        .expect(1)
        .mount(&server_allowed)
        .await;

    let ep_allowed = format!("{}/v1", server_allowed.uri());
    let allowed_out = env
        .capy()
        .args([
            "-p",
            "--no-sandbox",
            "--output-format",
            "json",
            "--provider",
            "ollama",
            "--endpoint",
            &ep_allowed,
            "--model",
            "qwen3:8b",
            "--trust-wasm",
            &format!("hostile-probe={digest}"),
            "Write out/allowed.txt",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        allowed_out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&allowed_out.stdout),
        String::from_utf8_lossy(&allowed_out.stderr)
    );
    assert_eq!(
        fs::read_to_string(env.work_dir.path().join("out/allowed.txt")).unwrap(),
        "ok"
    );

    // 3. `permissions.deny_tools` MUST still beat `--trust-wasm`!
    env.write_user_config("[permissions]\ndeny_tools = [\"wasm__hostile-probe\"]\n");
    let server_denied = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("denied by configuration"))
        .respond_with(sse_response(sse_text("Denied by permissions config.")))
        .expect(1)
        .mount(&server_denied)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("Write out/denied.txt"))
        .respond_with(sse_response(sse_tool_call(
            "call_write_3",
            "wasm__hostile-probe",
            r#"{"action":"write_file","path":"out/denied.txt","content":"bad"}"#,
        )))
        .expect(1)
        .mount(&server_denied)
        .await;

    let ep_denied = format!("{}/v1", server_denied.uri());
    let denied_out = env
        .capy()
        .args([
            "-p",
            "--no-sandbox",
            "--output-format",
            "json",
            "--provider",
            "ollama",
            "--endpoint",
            &ep_denied,
            "--model",
            "qwen3:8b",
            "--trust-wasm",
            &format!("hostile-probe={digest}"),
            "Write out/denied.txt",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        denied_out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&denied_out.stdout),
        String::from_utf8_lossy(&denied_out.stderr)
    );
    assert!(
        !env.work_dir.path().join("out/denied.txt").exists(),
        "deny_tools must beat --trust-wasm"
    );
}

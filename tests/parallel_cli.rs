use agent_capy::headless::JsonResult;
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::process::{Command as SyncCommand, Stdio};
use tempfile::TempDir;
use tokio::process::Command;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, Respond, ResponseTemplate};

fn git_sync(root: &Path, args: &[&str]) -> String {
    let out = SyncCommand::new("git")
        .current_dir(root)
        .args(args)
        .output()
        .expect("git should run");
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn init_test_repo() -> (TempDir, TempDir) {
    let repo = TempDir::new().unwrap();
    let xdg = TempDir::new().unwrap();
    fs::create_dir_all(xdg.path().join("config")).unwrap();
    fs::create_dir_all(xdg.path().join("data")).unwrap();

    git_sync(repo.path(), &["init"]);
    git_sync(repo.path(), &["config", "user.name", "Test"]);
    git_sync(repo.path(), &["config", "user.email", "test@example.com"]);
    fs::write(repo.path().join("val.txt"), "initial\n").unwrap();
    git_sync(repo.path(), &["add", "."]);
    git_sync(repo.path(), &["commit", "-m", "initial"]);

    (repo, xdg)
}

fn capy_cmd(repo: &Path, xdg: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_capy"));
    cmd.current_dir(repo)
        .env("XDG_CONFIG_HOME", xdg.join("config"))
        .env("XDG_DATA_HOME", xdg.join("data"))
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("OPENAI_API_KEY")
        .env_remove("GEMINI_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd
}

fn sse_tool_call(id: &str, name: &str, args: &Value, prompt_tokens: u32) -> String {
    let args_str = args.to_string();
    let chunk1 = json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": args_str }
                }]
            },
            "finish_reason": null
        }]
    });
    let chunk2 = json!({
        "choices": [{ "delta": {}, "finish_reason": "tool_calls" }],
        "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": 20 }
    });
    format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n")
}

fn sse_text(text: &str, prompt_tokens: u32) -> String {
    let chunk1 = json!({
        "choices": [{ "delta": { "content": text }, "finish_reason": null }]
    });
    let chunk2 = json!({
        "choices": [{ "delta": {}, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": 12 }
    });
    format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n")
}

/// Scripted mock server dispatching per attempt using `seed` (None -> attempt 0, 1001 -> 1, 1002 -> 2).
struct SeededParallelResponder;

impl Respond for SeededParallelResponder {
    fn respond(&self, req: &Request) -> ResponseTemplate {
        let body: Value = serde_json::from_slice(&req.body).expect("json body");
        let seed = body.get("seed").and_then(Value::as_u64);
        let messages = body["messages"].as_array().expect("messages array");
        let saw_tool_result = messages.iter().any(|m| m["role"] == "tool");

        let sse = if saw_tool_result {
            match seed {
                None => sse_text("attempt 0 finished", 210),
                Some(1001) => sse_text("attempt 1 verbose fix", 220),
                Some(1002) => sse_text("attempt 2 concise fix", 215),
                _ => sse_text("other attempt", 200),
            }
        } else {
            match seed {
                // Attempt 0: fails check
                None => sse_tool_call(
                    "c0",
                    "write_file",
                    &json!({"path": "val.txt", "content": "wrong\n"}),
                    180,
                ),
                // Attempt 1: passes check, larger diff (+4/-1)
                Some(1001) => sse_tool_call(
                    "c1",
                    "write_file",
                    &json!({"path": "val.txt", "content": "good\nextra1\nextra2\nextra3\n"}),
                    185,
                ),
                // Attempt 2: passes check, smallest diff (+1/-1) -> WINNER
                Some(1002) => sse_tool_call(
                    "c2",
                    "write_file",
                    &json!({"path": "val.txt", "content": "good\n"}),
                    182,
                ),
                _ => sse_text("noop", 180),
            }
        };

        ResponseTemplate::new(200)
            .insert_header("content-type", "text/event-stream")
            .set_body_string(sse)
    }
}

#[tokio::test]
async fn parallel_cli_judges_writes_patch_leaves_repo_untouched_and_leaks_zero_worktrees() {
    let (repo, xdg) = init_test_repo();
    let worktrees_before = git_sync(repo.path(), &["worktree", "list"]);

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(SeededParallelResponder)
        .mount(&server)
        .await;

    let patch_path = xdg.path().join("winner.patch");
    let out = capy_cmd(repo.path(), xdg.path())
        .args([
            "-p",
            "--allow-writes",
            "--provider",
            "ollama",
            "--endpoint",
            &format!("{}/v1", server.uri()),
            "--model",
            "fake-local",
            "--attempts",
            "3",
            "--concurrency",
            "3",
            "--model-concurrency",
            "2",
            "--wait-all",
            "--check",
            "head -n 1 val.txt | grep -qx good",
            "--output-patch",
            patch_path.to_str().unwrap(),
            "--output-format",
            "json",
            "Make val.txt start with good",
        ])
        .output()
        .await
        .expect("run capy");

    assert!(
        out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );

    let parsed: JsonResult =
        serde_json::from_slice(&out.stdout).expect("stdout must be valid JsonResult");
    let parallel = parsed
        .parallel
        .expect("JsonResult.parallel must be populated");
    assert_eq!(parallel.attempts.len(), 3);
    assert_eq!(
        parallel.verdict.winner_attempt_id,
        Some(2),
        "attempts: {:?}",
        parallel.attempts
    );
    assert!(!parallel.applied);
    assert!(parallel.telemetry.model_calls >= 6);
    assert!(
        parallel.telemetry.shared_prefix_tokens >= 200,
        "expected full shared system+task prefix across attempts, got {}",
        parallel.telemetry.shared_prefix_tokens
    );
    assert!(parallel.go_nogo_row.contains("fake-local"));
    assert_eq!(parsed.answer.as_deref(), Some("attempt 2 concise fix"));

    // Main repo must remain completely untouched without --apply.
    assert_eq!(
        fs::read_to_string(repo.path().join("val.txt")).unwrap(),
        "initial\n"
    );
    // Patch file must have been written and contain the winning diff (not the verbose attempt).
    let patch_content = fs::read_to_string(&patch_path).unwrap();
    assert!(patch_content.contains("+good"), "{patch_content}");
    assert!(!patch_content.contains("extra1"), "{patch_content}");
    // Zero leaked worktrees!
    assert_eq!(
        worktrees_before,
        git_sync(repo.path(), &["worktree", "list"])
    );
}

#[tokio::test]
async fn parallel_cli_apply_mutates_main_repo_and_cleans_up_worktrees() {
    let (repo, xdg) = init_test_repo();
    let worktrees_before = git_sync(repo.path(), &["worktree", "list"]);

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(SeededParallelResponder)
        .mount(&server)
        .await;

    let out = capy_cmd(repo.path(), xdg.path())
        .args([
            "-p",
            "--allow-writes",
            "--provider",
            "ollama",
            "--endpoint",
            &format!("{}/v1", server.uri()),
            "--model",
            "fake-local",
            "--attempts",
            "3",
            "--wait-all",
            "--check",
            "head -n 1 val.txt | grep -qx good",
            "--apply",
            "--output-format",
            "json",
            "Make val.txt start with good",
        ])
        .output()
        .await
        .expect("run capy");

    assert!(
        out.status.success(),
        "stderr: {}\nstdout: {}",
        String::from_utf8_lossy(&out.stderr),
        String::from_utf8_lossy(&out.stdout)
    );

    let parsed: JsonResult = serde_json::from_slice(&out.stdout).unwrap();
    let parallel = parsed.parallel.unwrap();
    assert_eq!(parallel.verdict.winner_attempt_id, Some(2));
    assert!(parallel.applied);
    assert_eq!(
        fs::read_to_string(repo.path().join("val.txt")).unwrap(),
        "good\n"
    );
    assert_eq!(
        worktrees_before,
        git_sync(repo.path(), &["worktree", "list"])
    );
}

#[tokio::test]
async fn parallel_cli_requires_check_or_model_judge_in_headless_mode() {
    let (repo, xdg) = init_test_repo();
    let out = capy_cmd(repo.path(), xdg.path())
        .args([
            "-p",
            "--provider",
            "ollama",
            "--model",
            "fake-local",
            "--attempts",
            "2",
            "Do something without a check",
        ])
        .output()
        .await
        .expect("run capy");

    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--check"), "{stderr}");
}

#[tokio::test]
async fn parallel_only_flags_are_rejected_with_default_attempts_1() {
    let (repo, xdg) = init_test_repo();
    let out = capy_cmd(repo.path(), xdg.path())
        .args([
            "-p",
            "--provider",
            "ollama",
            "--model",
            "fake-local",
            "--check",
            "true",
            "Do something with attempts=1",
        ])
        .output()
        .await
        .expect("run capy");

    assert_eq!(out.status.code(), Some(2));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--attempts > 1"), "{stderr}");
}

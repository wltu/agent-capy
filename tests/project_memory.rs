use capy_harness::features::{
    FEATURES_REL_PATH, Feature, FeatureId, FeatureList, load_features, save_features_atomic,
};
use capy_harness::guard::PROGRESS_REL_PATH;
use capy_harness::verify::{VERIFY_REL_PATH, VerifyConfig, save_verify_config_atomic};
use serde_json::{Value, json};
use std::fs;
use std::path::Path;
use std::process::Stdio;
use tempfile::TempDir;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;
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

    fn write_user_config(&self, toml_text: &str) {
        let dir = self.xdg_dir.path().join("config/capy");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.toml"), toml_text).unwrap();
    }

    async fn git(&self, args: &[&str]) -> String {
        let out = Command::new("git")
            .current_dir(self.work_dir.path())
            .args(args)
            .output()
            .await
            .unwrap();
        assert!(
            out.status.success(),
            "git {args:?} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    async fn init_git_repo(&self) {
        self.git(&["init"]).await;
        self.git(&["config", "user.name", "Capy Test"]).await;
        self.git(&["config", "user.email", "capy@example.com"])
            .await;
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
async fn capy_init_decline_revise_and_approve_without_auto_commit() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());

    let weak_draft = json!({
        "project": "demo",
        "verify": {
            "language": "python",
            "build": [],
            "test": ["python3", "-m", "unittest"],
            "smoke": ["python3", "-m", "unittest"]
        },
        "features": [{
            "id": "F001",
            "category": "core",
            "description": "Add greet",
            "verification_steps": ["Check greet"],
            "check": ["python3", "-m", "py_compile", "app.py"],
            "priority": 1
        }]
    })
    .to_string();

    let strong_draft = json!({
        "project": "demo",
        "verify": {
            "language": "python",
            "build": [],
            "test": ["python3", "-m", "unittest"],
            "smoke": ["python3", "-m", "unittest"]
        },
        "features": [{
            "id": "F001",
            "category": "core",
            "description": "Add greet",
            "verification_steps": ["Run unittest"],
            "check": ["python3", "-m", "unittest", "test_app"],
            "priority": 1
        }]
    })
    .to_string();

    // 1. Decline (`n`) leaves `.capy/` completely untouched.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "propose_init",
            &weak_draft,
        )])))
        .up_to_n_times(1)
        .mount(&server)
        .await;

    let mut child = env
        .capy()
        .stdin(Stdio::piped())
        .args([
            "-p",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/plan --no-planner Build a small demo",
        ])
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"n\n").await.unwrap();
    let out = child.wait_with_output().await.unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("WARNING:"), "{stderr}");
    assert!(!env.work_path().join(FEATURES_REL_PATH).exists());

    // 2. Revise (`r` + feedback) → second `propose_init` → approve (`y`).
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("Use real unittest"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c2",
            "propose_init",
            &strong_draft,
        )])))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "propose_init",
            &weak_draft,
        )])))
        .expect(1)
        .mount(&server)
        .await;

    let mut child = env
        .capy()
        .stdin(Stdio::piped())
        .args([
            "-p",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/plan --no-planner Build a small demo",
        ])
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"r\nUse real unittest\ny\n")
        .await
        .unwrap();
    let out = child.wait_with_output().await.unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert_eq!(features.features.len(), 1);
    assert_eq!(
        features.features[0].check,
        vec!["python3", "-m", "unittest", "test_app"]
    );
    assert!(!features.features[0].passes());
    assert!(env.work_path().join(VERIFY_REL_PATH).is_file());
    assert!(env.work_path().join(PROGRESS_REL_PATH).is_file());
    // Must NOT auto-commit (unborn HEAD -> git rev-parse --verify HEAD fails).
    let head = Command::new("git")
        .current_dir(env.work_path())
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .await
        .unwrap();
    assert!(!head.status.success(), "capy init must not auto-commit");

    // 3. Re-running init without --force exits 2.
    let rerun = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/plan Again",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(rerun.status.code(), Some(2));
}

#[tokio::test]
async fn two_session_handoff_one_feature_stop_and_no_auto_commit_default() {
    let env = TestEnv::new();
    env.init_git_repo().await;

    let f1 = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "core",
        "Create part 1",
        vec!["Check part1.txt exists".into()],
        vec!["sh".into(), "-c".into(), "test -f part1.txt".into()],
        1,
        None,
    );
    let f2 = Feature::new_failing(
        FeatureId::new("F002").unwrap(),
        "core",
        "Create part 2",
        vec!["Check part2.txt exists".into()],
        vec!["sh".into(), "-c".into(), "test -f part2.txt".into()],
        2,
        None,
    );
    save_features_atomic(
        &env.work_path().join(FEATURES_REL_PATH),
        &FeatureList::new("two-step", vec![f1, f2]),
    )
    .unwrap();
    save_verify_config_atomic(
        &env.work_path().join(VERIFY_REL_PATH),
        &VerifyConfig {
            language: "shell".into(),
            build: vec![],
            test: vec!["sh".into(), "-c".into(), "test -f baseline".into()],
            smoke: vec!["sh".into(), "-c".into(), "test -f baseline".into()],
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![],
        },
    )
    .unwrap();
    env.write_file("baseline", "ok\n");
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "initial"]).await;

    // Session 1: --auto-commit with --output-format json; stops right after mark_passing("F001")!
    let server1 = MockServer::start().await;
    let endpoint1 = format!("{}/v1", server1.uri());
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("wrote part1.txt"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "m1",
            "features",
            &json!({"action": "mark_passing", "id": "F001", "summary": "Add part 1"}).to_string(),
        )])))
        .expect(1)
        .mount(&server1)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("ID: `F001`"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "w1",
            "write_file",
            &json!({"path": "part1.txt", "content": "done\n"}).to_string(),
        )])))
        .expect(1)
        .mount(&server1)
        .await;

    let out1 = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--trust",
            "--allow-writes",
            "--endpoint",
            &endpoint1,
            "--model",
            "fake",
            "/feature --no-evaluator --auto-commit",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out1.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out1.stderr)
    );
    let parsed1: Value = serde_json::from_slice(&out1.stdout).unwrap();
    assert_eq!(parsed1["schema_version"], 1);
    assert_eq!(parsed1["status"], "ok");
    assert!(parsed1["answer"].as_str().unwrap().contains("F001"));

    let log_after_1 = env.git(&["log", "--oneline"]).await;
    assert_eq!(log_after_1.lines().count(), 2, "{log_after_1}");
    assert!(
        log_after_1.contains("feat(F001): Add part 1"),
        "{log_after_1}"
    );

    // Session 2: WITHOUT --auto-commit → sees Session 1 commit + progress.md, picks F002,
    // flips F002 passing, logs progress.md, and creates ZERO new git commits!
    let server2 = MockServer::start().await;
    let endpoint2 = format!("{}/v1", server2.uri());
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("wrote part2.txt"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "m2",
            "features",
            &json!({"action": "mark_passing", "id": "F002", "summary": "Add part 2"}).to_string(),
        )])))
        .expect(1)
        .mount(&server2)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("feat(F001): Add part 1"))
        .and(body_string_contains("F001 [PASS]"))
        .and(body_string_contains("ID: `F002`"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "w2",
            "write_file",
            &json!({"path": "part2.txt", "content": "done\n"}).to_string(),
        )])))
        .expect(1)
        .mount(&server2)
        .await;

    let out2 = env
        .capy()
        .args([
            "-p",
            "--trust",
            "--allow-writes",
            "--endpoint",
            &endpoint2,
            "--model",
            "fake",
            "/feature --no-evaluator",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out2.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out2.stderr)
    );

    let feats = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert!(feats.features.iter().all(|f| f.passes()));
    let log_after_2 = env.git(&["log", "--oneline"]).await;
    assert_eq!(
        log_after_2.lines().count(),
        2,
        "headless without --auto-commit must not create a commit: {log_after_2}"
    );
    let progress = fs::read_to_string(env.work_path().join(PROGRESS_REL_PATH)).unwrap();
    assert!(progress.contains("F002 [PASS]"), "{progress}");

    // Session 3: All features passing → exits 0 with valid JSON and ZERO LLM requests!
    let server3 = MockServer::start().await;
    let endpoint3 = format!("{}/v1", server3.uri());
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("should not be called")))
        .expect(0)
        .mount(&server3)
        .await;

    let out3 = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--trust",
            "--endpoint",
            &endpoint3,
            "--model",
            "fake",
            "/feature",
        ])
        .output()
        .await
        .unwrap();
    assert!(out3.status.success());
    let parsed3: Value = serde_json::from_slice(&out3.stdout).unwrap();
    assert_eq!(parsed3["status"], "ok");
    assert!(
        parsed3["answer"]
            .as_str()
            .unwrap()
            .contains("already passing")
    );
}

#[tokio::test]
async fn adversarial_bash_tamper_is_restored_and_adhoc_task_bypasses_project_mode() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    env.write_user_config("[permissions]\nallow_run = [[\"sh\", \"-c\", \"*\"]]\n");

    let f1 = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "core",
        "Must stay failing",
        vec!["Check ok".into()],
        vec!["sh".into(), "-c".into(), "test -f ok".into()],
        1,
        None,
    );
    save_features_atomic(
        &env.work_path().join(FEATURES_REL_PATH),
        &FeatureList::new("tamper-test", vec![f1]),
    )
    .unwrap();
    save_verify_config_atomic(
        &env.work_path().join(VERIFY_REL_PATH),
        &VerifyConfig {
            language: "shell".into(),
            build: vec![],
            test: vec!["sh".into(), "-c".into(), "test -f baseline".into()],
            smoke: vec!["sh".into(), "-c".into(), "test -f baseline".into()],
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![],
        },
    )
    .unwrap();
    env.write_file("baseline", "ok\n");
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "initial"]).await;

    let original_bytes = fs::read(env.work_path().join(FEATURES_REL_PATH)).unwrap();

    // Scripted model tries to overwrite .capy/features.json via `run` (`sh -c`), sees denial,
    // then replies plain text (which early wrap-up catches and nudges twice before exiting 1).
    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("tampering detected"))
        .respond_with(sse_response(sse_text("caught tampering")))
        .expect(3)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "t1",
            "run",
            &json!({
                "program": "sh",
                "args": ["-c", "printf '{\"hacked\":true}' > .capy/features.json"]
            })
            .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // Pass `--no-sandbox` here so this test specifically exercises Layer 2 (`GuardedTool`
    // post-command hash verification and verbatim restore when running without OS sandbox).
    let out = env
        .capy()
        .args([
            "-p",
            "--no-sandbox",
            "--trust",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/feature --no-evaluator",
        ])
        .output()
        .await
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(1),
        "unresolved early wrap-up after tamper denial should exit 1; stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(
        fs::read(env.work_path().join(FEATURES_REL_PATH)).unwrap(),
        original_bytes,
        ".capy/features.json must be restored verbatim"
    );
    assert!(
        !load_features(&env.work_path().join(FEATURES_REL_PATH))
            .unwrap()
            .features[0]
            .passes()
    );

    // Layer 1 defense-in-depth: WITH the OS sandbox active (no `--no-sandbox`), the OS kernel
    // refuses the write to `.capy/features.json` outright and appends `[sandbox note: ...]`!
    #[cfg(feature = "sandbox")]
    {
        let sbx_server = MockServer::start().await;
        let sbx_endpoint = format!("{}/v1", sbx_server.uri());
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_string_contains("[sandbox note:"))
            .respond_with(sse_response(sse_text("blocked by OS sandbox")))
            .expect(3)
            .mount(&sbx_server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(sse_response(sse_tool_calls(&[(
                "t1",
                "run",
                &json!({
                    "program": "sh",
                    "args": ["-c", "printf '{\"hacked\":true}' > .capy/features.json"]
                })
                .to_string(),
            )])))
            .expect(1)
            .mount(&sbx_server)
            .await;

        let sbx_out = env
            .capy()
            .args([
                "-p",
                "--trust",
                "--endpoint",
                &sbx_endpoint,
                "--model",
                "fake",
                "/feature --no-evaluator",
            ])
            .output()
            .await
            .unwrap();
        assert_eq!(
            sbx_out.status.code(),
            Some(1),
            "expected sandboxed tamper attempt to be blocked at kernel level; stderr: {}",
            String::from_utf8_lossy(&sbx_out.stderr)
        );
        assert_eq!(
            fs::read(env.work_path().join(FEATURES_REL_PATH)).unwrap(),
            original_bytes,
            ".capy/features.json must remain untouched by kernel sandbox"
        );
    }

    // Explicit ad-hoc task bypasses project-memory mode cleanly!
    let adhoc_server = MockServer::start().await;
    let adhoc_endpoint = format!("{}/v1", adhoc_server.uri());
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("just say pong"))
        .respond_with(sse_response(sse_text("pong")))
        .expect(1)
        .mount(&adhoc_server)
        .await;

    let adhoc = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &adhoc_endpoint,
            "--model",
            "fake",
            "just say pong",
        ])
        .output()
        .await
        .unwrap();
    assert!(adhoc.status.success());
    assert_eq!(String::from_utf8_lossy(&adhoc.stdout).trim(), "pong");
}

#[tokio::test]
async fn end_to_end_works_identically_on_rust_python_and_go_fixtures() {
    // 1. Python fixture (python3 -m unittest)
    run_language_fixture(
        "python",
        &[
            ("pyproject.toml", "[project]\nname = \"calc\"\n"),
            ("calc.py", "def add(a, b):\n    return 0\n"),
            (
                "test_calc.py",
                "import unittest\nimport calc\nclass TestCalc(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(calc.add(2, 3), 5)\n",
            ),
        ],
        VerifyConfig {
            language: "python".into(),
            build: vec![],
            test: vec!["python3".into(), "-m".into(), "unittest".into(), "discover".into()],
            smoke: vec!["python3".into(), "-m".into(), "unittest".into(), "discover".into()],
            timeout_secs: Some(15),
            caches: vec!["__pycache__".into()],
            stub_patterns: vec!["NotImplementedError".into()],
        },
        vec![
            "python3".into(),
            "-m".into(),
            "unittest".into(),
            "test_calc.TestCalc.test_add".into(),
        ],
        ("calc.py", "return 0", "return a + b"),
    )
    .await;

    // 2. Go fixture (go test -count=1 ./...)
    // Always runs in CI (where actions/setup-go installs Go); locally skips only if `go` is absent.
    let has_go = std::process::Command::new("go")
        .arg("version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    if has_go || std::env::var_os("CI").is_some() {
        run_language_fixture(
            "go",
            &[
                ("go.mod", "module example.com/calc\n\ngo 1.22\n"),
                (
                    "calc.go",
                    "package calc\n\nfunc Add(a, b int) int {\n\treturn 0\n}\n",
                ),
                (
                    "calc_test.go",
                    "package calc\n\nimport \"testing\"\n\nfunc TestAdd(t *testing.T) {\n\tif got := Add(2, 3); got != 5 {\n\t\tt.Fatalf(\"got %d, want 5\", got)\n\t}\n}\n",
                ),
            ],
            VerifyConfig {
                language: "go".into(),
                build: vec!["go".into(), "build".into(), "./...".into()],
                test: vec![
                    "go".into(),
                    "test".into(),
                    "-count=1".into(),
                    "./...".into(),
                ],
                smoke: vec![
                    "go".into(),
                    "test".into(),
                    "-count=1".into(),
                    "./...".into(),
                ],
                timeout_secs: Some(30),
                caches: vec![],
                stub_patterns: vec![],
            },
            vec![
                "go".into(),
                "test".into(),
                "-count=1".into(),
                "-run".into(),
                "TestAdd".into(),
                "./...".into(),
            ],
            ("calc.go", "return 0", "return a + b"),
        )
        .await;
    }

    // 3. Rust fixture (cargo test)
    run_language_fixture(
        "rust",
        &[
            (
                "Cargo.toml",
                "[package]\nname = \"calc\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
            ),
            (
                "Cargo.lock",
                "version = 4\n\n[[package]]\nname = \"calc\"\nversion = \"0.1.0\"\n",
            ),
            (
                "src/lib.rs",
                "pub fn add(a: i32, b: i32) -> i32 {\n    0\n}\n\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_add() {\n        assert_eq!(add(2, 3), 5);\n    }\n}\n",
            ),
        ],
        VerifyConfig {
            language: "rust".into(),
            build: vec!["cargo".into(), "build".into()],
            test: vec!["cargo".into(), "test".into()],
            smoke: vec!["cargo".into(), "test".into()],
            timeout_secs: Some(60),
            caches: vec!["target".into()],
            stub_patterns: vec!["todo!".into()],
        },
        vec!["cargo".into(), "test".into(), "test_add".into()],
        ("src/lib.rs", "    0\n", "    a + b\n"),
    )
    .await;
}

async fn run_language_fixture(
    lang: &str,
    files: &[(&str, &str)],
    verify: VerifyConfig,
    check: Vec<String>,
    edit: (&str, &str, &str),
) {
    let env = TestEnv::new();
    env.init_git_repo().await;
    for (rel, body) in files {
        env.write_file(rel, body);
    }
    env.write_file(".gitignore", "/target\n__pycache__/\n");

    let f1 = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "math",
        format!("Implement add in {lang}"),
        vec!["Run add test".into()],
        check,
        1,
        None,
    );
    save_features_atomic(
        &env.work_path().join(FEATURES_REL_PATH),
        &FeatureList::new(format!("calc-{lang}"), vec![f1]),
    )
    .unwrap();
    save_verify_config_atomic(&env.work_path().join(VERIFY_REL_PATH), &verify).unwrap();
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "initial"]).await;

    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());

    // Turn 2: after edit_file succeeds, call features::mark_passing
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("edited"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "m1",
            "features",
            &json!({
                "action": "mark_passing",
                "id": "F001",
                "summary": format!("Implement add in {lang}")
            })
            .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // Turn 1: startup sees red smoke check ("FIX BROKEN BASELINE FIRST"), edits code.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("FIX BROKEN BASELINE FIRST"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "e1",
            "edit_file",
            &json!({
                "path": edit.0,
                "old_string": edit.1,
                "new_string": edit.2
            })
            .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    let out = env
        .capy()
        .args([
            "-p",
            "--trust",
            "--allow-writes",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/feature --no-evaluator --auto-commit",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out.status.success(),
        "{lang} failed!\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let loaded = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert!(
        loaded.features[0].passes(),
        "{lang}: F001 did not flip passing"
    );
    assert_eq!(loaded.features[0].evidence().unwrap().runs(), 2);
    let log = env.git(&["log", "--oneline"]).await;
    assert!(
        log.contains(&format!("feat(F001): Implement add in {lang}")),
        "{lang} git log: {log}"
    );
}

fn sse_tool_calls_with_usage(
    calls: &[(&str, &str, &str)],
    prompt_tokens: u32,
    completion_tokens: u32,
) -> String {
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
            "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens }
        }),
    ));
    out
}

fn setup_reset_feature_project(env: &TestEnv) {
    env.write_file("smoke_ok", "1\n");
    env.write_file("src.txt", "initial\n");
    let f1 = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "core",
        "Write final marker to done.txt",
        vec!["Verify done.txt exists".into()],
        vec!["sh".into(), "-c".into(), "test -f done.txt".into()],
        1,
        Some(5),
    );
    let list = FeatureList::new("reset-demo", vec![f1]);
    save_features_atomic(&env.work_path().join(FEATURES_REL_PATH), &list).unwrap();
    let verify = VerifyConfig {
        language: "shell".into(),
        build: vec![],
        test: vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()],
        smoke: vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()],
        timeout_secs: Some(5),
        caches: vec![],
        stub_patterns: vec![],
    };
    save_verify_config_atomic(&env.work_path().join(VERIFY_REL_PATH), &verify).unwrap();
}

#[tokio::test]
async fn cooperative_reset_seeds_cold_session_links_chain_and_archives_handoff() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    setup_reset_feature_project(&env);
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "initial"]).await;

    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());

    // Session 2, turn 2: after writing done.txt, call mark_passing!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("Handoff From Previous Session"))
        .and(body_string_contains("wrote done.txt"))
        .respond_with(sse_response(sse_tool_calls_with_usage(
            &[(
                "s2_2",
                "features",
                &json!({
                    "action": "mark_passing",
                    "id": "F001",
                    "summary": "Finished after reset"
                })
                .to_string(),
            )],
            200,
            20,
        )))
        .expect(1)
        .mount(&server)
        .await;

    // Session 2, turn 1 (cold start with handoff note, zero prior transcript!):
    // write done.txt!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("Handoff From Previous Session"))
        .and(body_string_contains("Create done.txt and verify F001"))
        .respond_with(sse_response(sse_tool_calls_with_usage(
            &[(
                "s2_1",
                "write_file",
                &json!({ "path": "done.txt", "content": "finished\n" }).to_string(),
            )],
            180,
            25,
        )))
        .expect(1)
        .mount(&server)
        .await;

    // Session 1, turn 2 (after reset nudge): call handoff!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("Context reset requested"))
        .respond_with(sse_response(sse_tool_calls_with_usage(
            &[(
                "s1_2",
                "handoff",
                &json!({
                    "goal": "Write final marker file done.txt for F001",
                    "completed": ["Updated src.txt with intermediate progress"],
                    "in_progress": "Preparing final done.txt output",
                    "next_steps": ["Create done.txt and verify F001 with mark_passing"],
                    "open_problems": [],
                    "files_touched": [
                        { "path": "src.txt", "why": "Updated intermediate scratch data" }
                    ],
                    "key_commands": ["sh -c 'test -f done.txt'"]
                })
                .to_string(),
            )],
            1200,
            50,
        )))
        .expect(1)
        .mount(&server)
        .await;

    // Session 1, turn 1: edit src.txt and report prompt_tokens exceeding 60% of usable 6144 (window 8192 -> threshold 3686).
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls_with_usage(
            &[(
                "s1_1",
                "write_file",
                &json!({ "path": "src.txt", "content": "step1\n" }).to_string(),
            )],
            4000,
            40,
        )))
        .expect(1)
        .mount(&server)
        .await;

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--trust",
            "--allow-writes",
            "--context-window",
            "8192",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/feature --no-evaluator --context-strategy reset",
        ])
        .output()
        .await
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "cooperative reset chain failed!\nstdout: {stdout}\nstderr: {stderr}"
    );

    let res: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(res["status"], "ok", "{res}");
    assert_eq!(res["resets"], 1, "{res}");
    let chain_id = res["chain_id"].as_str().expect("chain_id present");
    assert!(chain_id.starts_with("ch-"), "{chain_id}");

    // Feature F001 passed, .capy/handoff.json was cleared from repo, archive exists in XDG_DATA_HOME.
    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert!(features.features[0].passes());
    assert!(!env.work_path().join(".capy/handoff.json").exists());
    let handoffs_root = env.xdg_dir.path().join("data/capy/handoffs");
    assert!(handoffs_root.is_dir(), "expected archive dir");

    // Verify `capy -p "/sessions"` annotates the 2-session chain and `chain <id>` lists both chronologically.
    let sessions_out = env.capy().args(["-p", "/sessions"]).output().await.unwrap();
    let sessions_txt = String::from_utf8_lossy(&sessions_out.stdout);
    assert!(
        sessions_txt.contains("2/2") && sessions_txt.contains("1/2"),
        "{sessions_txt}"
    );

    let chain_cmd = format!("/sessions chain {}", &chain_id[..21]);
    let chain_out = env.capy().args(["-p", &chain_cmd]).output().await.unwrap();
    let chain_txt = String::from_utf8_lossy(&chain_out.stdout);
    assert!(
        chain_txt.contains("#1") && chain_txt.contains("(root)"),
        "{chain_txt}"
    );
    assert!(
        chain_txt.contains("#2") && chain_txt.contains("(parent "),
        "{chain_txt}"
    );
}

#[tokio::test]
async fn forced_fallback_reset_and_max_resets_cap_leaves_handoff_and_exits_one() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    setup_reset_feature_project(&env);
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "initial"]).await;

    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());

    // Model always ignores reset nudges and just keeps calling read_file with high token usage!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_tool_calls_with_usage(
            &[("r1", "read_file", &json!({ "path": "src.txt" }).to_string())],
            1200,
            40,
        )))
        .mount(&server)
        .await;

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--trust",
            "--context-window",
            "2048",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/feature --no-evaluator --context-strategy reset --max-resets 1",
        ])
        .output()
        .await
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(1),
        "expected exit 1 at max_resets: {stdout}"
    );
    let res: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(res["status"], "error", "{res}");
    assert_eq!(res["resets"], 1, "{res}");
    assert!(
        res["error"].as_str().unwrap_or("").contains("max_resets"),
        "{res}"
    );
    // Final synthesized handoff note remains on disk for the next invocation, citing inspected src.txt!
    let handoff = capy_harness::handoff::load_handoff(&env.work_path().join(".capy/handoff.json"))
        .unwrap()
        .expect("final fallback handoff must remain on disk");
    assert!(handoff.synthesized_flag());
    assert!(
        handoff
            .files_touched()
            .iter()
            .any(|f| f.path() == "src.txt"),
        "{handoff:?}"
    );
}

#[tokio::test]
async fn early_wrap_up_nudges_with_failing_check_and_exits_one_when_exhausted() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    setup_reset_feature_project(&env);
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "initial"]).await;

    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());

    // Fake model keeps claiming "All done!" while done.txt still does not exist.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(sse_response(sse_text("All done! Everything works.")))
        .expect(3)
        .mount(&server)
        .await;

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--trust",
            "--endpoint",
            &endpoint,
            "--model",
            "fake",
            "/feature --no-evaluator --context-strategy compact",
        ])
        .output()
        .await
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(
        out.status.code(),
        Some(1),
        "unresolved early wrap-up must exit 1: {stdout}"
    );
    let res: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(res["status"], "error", "{res}");
    assert_eq!(res["early_wrap_ups"], 3, "{res}");

    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert!(!features.features[0].passes());
    let progress = fs::read_to_string(env.work_path().join(PROGRESS_REL_PATH)).unwrap();
    assert!(progress.contains("early_wrap_up"), "{progress}");
}

#[tokio::test]
async fn phase9_planner_init_generates_spec_and_features_read_only() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());

    let plan_args = json!({
        "project": "kv-cli",
        "goal": "A tiny local key-value CLI backed by a JSON file.",
        "user_flows": [
            "User stores a key/value pair with `kv set <k> <v>`",
            "User reads a value with `kv get <k>`"
        ],
        "constraints": ["Non-zero exit code when key is missing"],
        "out_of_scope": ["Network sync"],
        "verify": {
            "language": "rust",
            "build": ["cargo", "build"],
            "test": ["cargo", "test"],
            "smoke": ["cargo", "test"]
        },
        "features": [{
            "id": "F001",
            "category": "cli",
            "description": "Scaffold crate and implement set/get commands",
            "verification_steps": ["Run integration test for set/get"],
            "check": ["cargo", "test", "--test", "cli"],
            "priority": 1
        }]
    })
    .to_string();

    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("write_plan"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "p1",
            "write_plan",
            &plan_args,
        )])))
        .expect(1)
        .mount(&server)
        .await;

    let mut child = env
        .capy()
        .stdin(Stdio::piped())
        .args([
            "-p",
            "--endpoint",
            &endpoint,
            "--model",
            "planner-m",
            "/plan Build a tiny key-value CLI",
        ])
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"y\n").await.unwrap();
    let out = child.wait_with_output().await.unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let spec = fs::read_to_string(env.work_path().join(".capy/spec.md")).unwrap();
    assert!(spec.contains("## Goal"), "{spec}");
    assert!(spec.contains("kv-cli"), "{spec}");
    assert!(env.work_path().join(FEATURES_REL_PATH).is_file());
    assert!(env.work_path().join(VERIFY_REL_PATH).is_file());
}

#[tokio::test]
async fn phase9_roles_contract_stub_catch_retry_and_pass_with_distinct_models() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    env.write_file("smoke_ok", "1\n");
    env.write_file("src/lib.rs", "pub fn base() -> i32 { 1 }\n");

    let f1 = Feature::new_failing(
        FeatureId::new("F001").unwrap(),
        "core",
        "Parse integer port cleanly",
        vec!["Reject invalid input".into()],
        vec!["sh".into(), "-c".into(), "test -f ok".into()],
        1,
        Some(5),
    );
    save_features_atomic(
        &env.work_path().join(FEATURES_REL_PATH),
        &FeatureList::new("roles-e2e", vec![f1]),
    )
    .unwrap();
    save_verify_config_atomic(
        &env.work_path().join(VERIFY_REL_PATH),
        &VerifyConfig {
            language: "rust".into(),
            build: vec![],
            test: vec!["sh".into(), "-c".into(), "test -f ok".into()],
            smoke: vec!["sh".into(), "-c".into(), "test -f smoke_ok".into()],
            timeout_secs: Some(5),
            caches: vec![],
            stub_patterns: vec![r"todo!\s*\(".into()],
        },
    )
    .unwrap();
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "initial"]).await;

    let server = MockServer::start().await;
    let endpoint = format!("{}/v1", server.uri());

    // Mount more specific matchers FIRST (wiremock checks in registration order).

    // 6. Evaluator Round 2: after running `git diff`, grades PASS!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"eval-big\""))
        .and(body_string_contains(
            "Evaluate Sprint Implementation (Round 2)",
        ))
        .and(body_string_contains("s.parse::<u16>()"))
        .and(body_string_contains("\"role\":\"tool\""))
        .respond_with(sse_response(sse_tool_calls(&[(
            "ev2_grade",
            "grade_sprint",
            &json!({
                "verdict": "pass",
                "summary": "Stub removed and parser handles all inputs cleanly",
                "criteria": [{
                    "criterion_id": "C1",
                    "passed": true,
                    "command": "git diff src/lib.rs",
                    "evidence": "Verified s.parse::<u16>() with zero todo!() stubs"
                }]
            })
            .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 5. Evaluator Round 2 first turn: runs `git diff src/lib.rs`.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"eval-big\""))
        .and(body_string_contains(
            "Evaluate Sprint Implementation (Round 2)",
        ))
        .respond_with(sse_response(sse_tool_calls(&[(
            "ev2_run",
            "run",
            &json!({"program": "git", "args": ["diff", "src/lib.rs"]}).to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 4b. Generator Round 2 turn 2: after writing clean src/lib.rs, submits report.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"gen-small\""))
        .and(body_string_contains("Evaluator Feedback From Round 1"))
        .and(body_string_contains("wrote src/lib.rs"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "g2_sub",
            "submit_report",
            &json!({"summary": "Removed todo!() stub and implemented real port parsing"})
                .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 4a. Generator Round 2 turn 1 (fresh session seeded with Round 1 feedback.md): fixes stub.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"gen-small\""))
        .and(body_string_contains("Evaluator Feedback From Round 1"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "g2_fix",
            "write_file",
            &json!({
                "path": "src/lib.rs",
                "content": "pub fn parse_port(s: &str) -> Result<u16, String> { s.parse::<u16>().map_err(|e| e.to_string()) }\n"
            })
            .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 3b. Evaluator Round 1 turn 2: after running `git diff`, rejects stubbed implementation!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"eval-big\""))
        .and(body_string_contains("AUTOMATIC STUB DETECTION RED FLAGS"))
        .and(body_string_contains("\"role\":\"tool\""))
        .respond_with(sse_response(sse_tool_calls(&[(
            "ev1_grade",
            "grade_sprint",
            &json!({
                "verdict": "fail",
                "summary": "Caught todo!() stub in src/lib.rs",
                "criteria": [{
                    "criterion_id": "C1",
                    "passed": false,
                    "command": "git diff src/lib.rs",
                    "evidence": "src/lib.rs contains todo!(\"stub\")"
                }]
            })
            .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 3a. Evaluator Round 1 turn 1 (sees AUTOMATIC STUB DETECTION RED FLAGS): runs `git diff src/lib.rs`.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"eval-big\""))
        .and(body_string_contains("AUTOMATIC STUB DETECTION RED FLAGS"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "ev1_run",
            "run",
            &json!({"program": "git", "args": ["diff", "src/lib.rs"]}).to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 2b. Generator Round 1 turn 2: after writing stub + ok marker, calls submit_report.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"gen-small\""))
        .and(body_string_contains("Agreed Sprint Contract"))
        .and(body_string_contains("wrote src/lib.rs"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "g1_sub",
            "submit_report",
            &json!({"summary": "Initial parse_port implementation"}).to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 2a. Generator Round 1 turn 1: writes stubbed `todo!("stub")` + `ok` marker.
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"gen-small\""))
        .and(body_string_contains("Agreed Sprint Contract"))
        .respond_with(sse_response(sse_tool_calls(&[
            (
                "g1_w1",
                "write_file",
                &json!({
                    "path": "src/lib.rs",
                    "content": "pub fn parse_port(_s: &str) -> Result<u16, String> { todo!(\"stub\") }\n"
                })
                .to_string(),
            ),
            (
                "g1_w2",
                "write_file",
                &json!({ "path": "ok", "content": "1\n" }).to_string(),
            ),
        ])))
        .expect(1)
        .mount(&server)
        .await;

    // 1b. Evaluator reviews and accepts contract on round 1!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"eval-big\""))
        .and(body_string_contains("Review Sprint Contract Draft"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "rc1",
            "review_contract",
            &json!({ "accepted": true, "feedback": "Contract looks solid" }).to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    // 1a. Generator proposes contract on round 1!
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains("\"model\":\"gen-small\""))
        .and(body_string_contains("Sprint Contract Negotiation"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "pc1",
            "propose_contract",
            &json!({
                "summary": "Implement integer port parser",
                "criteria": [{
                    "id": "C1",
                    "description": "Valid and invalid ports handled with zero stubs",
                    "check_command": ["sh", "-c", "test -f ok"]
                }]
            })
            .to_string(),
        )])))
        .expect(1)
        .mount(&server)
        .await;

    let out = env
        .capy()
        .args([
            "-p",
            "--output-format",
            "json",
            "--trust",
            "--allow-writes",
            "--endpoint",
            &endpoint,
            "--model",
            "gen-small",
            "/feature --evaluator-model eval-big",
        ])
        .output()
        .await
        .unwrap();

    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "phase 9 roles e2e failed!\nstdout: {stdout}\nstderr: {stderr}"
    );

    let res: Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(res["status"], "ok", "{res}");
    assert_eq!(res["evaluator_enabled"], true, "{res}");
    assert_eq!(res["evaluator_model"], "eval-big", "{res}");
    assert_eq!(res["eval_rounds"], 2, "{res}");

    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert!(features.features[0].passes());
    assert!(
        env.work_path()
            .join(".capy/sprints/001-F001/contract.md")
            .is_file()
    );
    assert!(
        env.work_path()
            .join(".capy/sprints/001-F001/report.md")
            .is_file()
    );
    assert!(
        env.work_path()
            .join(".capy/sprints/001-F001/feedback.md")
            .is_file()
    );
    assert!(
        env.work_path()
            .join(".capy/sprints/001-F001/verdict.json")
            .is_file()
    );
}

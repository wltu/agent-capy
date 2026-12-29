use capy_harness::features::{
    FEATURES_REL_PATH, Feature, FeatureId, FeatureList, load_features, save_features_atomic,
};
use capy_harness::handoff::HANDOFF_REL_PATH;
use capy_harness::report::load_run_report;
use capy_harness::runner::{REPORTS_REL_DIR, RunStage, StopReason, load_run_state};
use capy_harness::verify::{VERIFY_REL_PATH, VerifyConfig, save_verify_config_atomic};
use serde_json::json;
use std::fs;
use std::path::Path;
use std::process::Stdio;
use std::time::Duration;
use tempfile::TempDir;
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

    fn setup_python_features(&self, specs: &[(&str, u32, &str, &str)]) {
        self.write_file(
            ".gitignore",
            ".capy/handoff.json\n.capy/sprints/\n.capy/run.json\n.capy/reports/\n",
        );
        let verify = VerifyConfig {
            language: "python".into(),
            build: vec!["python3".into(), "-c".into(), "print('build ok')".into()],
            test: vec!["python3".into(), "-c".into(), "print('test ok')".into()],
            smoke: vec!["python3".into(), "-c".into(), "print('smoke ok')".into()],
            caches: Vec::new(),
            timeout_secs: Some(15),
            stub_patterns: Vec::new(),
        };
        save_verify_config_atomic(&self.work_path().join(VERIFY_REL_PATH), &verify).unwrap();

        let feats: Vec<Feature> = specs
            .iter()
            .map(|(id, prio, desc, check_expr)| {
                Feature::new_failing(
                    FeatureId::new(*id).unwrap(),
                    "cli",
                    *desc,
                    vec![format!("Verify {id}")],
                    vec!["python3".into(), "-c".into(), (*check_expr).into()],
                    *prio,
                    None,
                )
            })
            .collect();
        let list = FeatureList::new("demo-app", feats);
        save_features_atomic(&self.work_path().join(FEATURES_REL_PATH), &list).unwrap();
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
            "usage": { "prompt_tokens": 20, "completion_tokens": 10 }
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
            "usage": { "prompt_tokens": 30, "completion_tokens": 15 }
        })
    ));
    out
}

#[tokio::test]
async fn capy_run_safety_caps_refuse_yolo_without_isolation_long_and_unpriced_cost() {
    let env = TestEnv::new();

    #[cfg_attr(feature = "microvm", allow(unused_mut))]
    let mut cases = vec![
        (
            vec![
                "-p",
                "--no-sandbox",
                "--model",
                "qwen3:8b",
                "/run --yolo --max-duration 2h build cli",
            ],
            "verified strong isolation",
        ),
        (
            vec!["-p", "--model", "qwen3:8b", "/run --yolo build cli"],
            "explicit budget",
        ),
        (
            vec![
                "-p",
                "--model",
                "qwen3:8b",
                "/run --yolo --max-duration 25h build cli",
            ],
            "24h",
        ),
        (
            vec![
                "-p",
                "--no-sandbox",
                "--model",
                "qwen3:8b",
                "/run --isolation cow build cli",
            ],
            "cannot combine `--no-sandbox`",
        ),
        (
            vec![
                "-p",
                "--isolation",
                "microvm",
                "--model",
                "qwen3:8b",
                "explain this repo",
            ],
            "/run",
        ),
        (
            vec![
                "-p",
                "--model",
                "qwen3:8b",
                "/run --max-duration 2h build cli",
            ],
            "--allow-long-run",
        ),
        (
            vec![
                "-p",
                "--model",
                "qwen3:8b",
                "/run --max-duration 5h --allow-long-run build cli",
            ],
            "--yolo",
        ),
        (
            vec![
                "-p",
                "--model",
                "qwen3:8b",
                "/run --max-cost-usd 1.0 build cli",
            ],
            "[pricing]",
        ),
    ];

    // On macOS without microVM feature/image, native Seatbelt + CoW lacks Linux cgroups v2 and must refuse --yolo.
    #[cfg(all(target_os = "macos", not(feature = "microvm")))]
    cases.push((
        vec![
            "-p",
            "--model",
            "qwen3:8b",
            "/run --yolo --max-duration 2h build cli",
        ],
        "verified strong isolation",
    ));

    #[cfg(not(feature = "microvm"))]
    cases.push((
        vec![
            "-p",
            "--model",
            "qwen3:8b",
            "/run --isolation microvm build cli",
        ],
        "--features microvm",
    ));

    #[cfg(not(feature = "sandbox"))]
    cases.push((
        vec![
            "-p",
            "--model",
            "qwen3:8b",
            "/run --isolation cow build cli",
        ],
        "--features sandbox",
    ));

    for (args, expected_substr) in cases {
        let out = env.capy().args(&args).output().await.unwrap();
        assert_eq!(out.status.code(), Some(2), "args={args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected_substr),
            "args={args:?}, stderr={stderr}"
        );
    }
}

#[tokio::test]
async fn capy_run_multi_feature_priority_commits_and_reports() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    env.setup_python_features(&[
        (
            "F001",
            2,
            "Create f1.txt",
            "import pathlib, sys; sys.exit(0 if pathlib.Path('f1.txt').exists() else 1)",
        ),
        (
            "F002",
            1,
            "Create f2.txt",
            "import pathlib, sys; sys.exit(0 if pathlib.Path('f2.txt').exists() else 1)",
        ),
        (
            "F003",
            3,
            "Create f3.txt",
            "import pathlib, sys; sys.exit(0 if pathlib.Path('f3.txt').exists() else 1)",
        ),
    ]);
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "init"]).await;

    let server = MockServer::start().await;

    // Order must be F002 (P1) -> F001 (P2) -> F003 (P3).
    for (fid, filename) in [("F002", "f2.txt"), ("F001", "f1.txt"), ("F003", "f3.txt")] {
        let write_args = json!({ "path": filename, "content": format!("{fid} ok\n") }).to_string();
        let mark_args =
            json!({ "action": "mark_passing", "id": fid, "summary": format!("Added {filename}") })
                .to_string();
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_string_contains(format!("ID: `{fid}`")))
            .respond_with(sse_response(sse_tool_calls(&[
                ("c1", "write_file", &write_args),
                ("c2", "features", &mark_args),
            ])))
            .up_to_n_times(1)
            .mount(&server)
            .await;
    }

    let out = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &server.uri(),
            "--model",
            "fake-local",
            "--trust",
            "--allow-writes",
            "/run --no-evaluator",
        ])
        .output()
        .await
        .unwrap();

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "capy run failed:\n{stderr}");

    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert_eq!(features.counts(), (3, 3));

    let log = env.git(&["log", "--oneline"]).await;
    let lines: Vec<&str> = log.lines().collect();
    assert_eq!(lines.len(), 4, "expected init + 3 feature commits:\n{log}");
    assert!(lines[0].contains("feat(F003)"), "{log}");
    assert!(lines[1].contains("feat(F001)"), "{log}");
    assert!(lines[2].contains("feat(F002)"), "{log}");

    let status = env.git(&["status", "--short"]).await;
    assert!(status.trim().is_empty(), "dirty git status:\n{status}");

    let state = load_run_state(env.work_path()).unwrap().unwrap();
    assert_eq!(state.stop_reason, Some(StopReason::AllFeaturesPassed));

    let report_json = env
        .work_path()
        .join(REPORTS_REL_DIR)
        .join(format!("{}.json", state.run_id));
    let report = load_run_report(&report_json).unwrap();
    assert_eq!(report.summary.passed_features, 3);
    assert_eq!(report.summary.total_features, 3);
}

#[tokio::test]
async fn capy_run_kill9_mid_build_resumes_cleanly() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    env.setup_python_features(&[
        (
            "F001",
            1,
            "Create f1.txt",
            "import pathlib, sys; sys.exit(0 if pathlib.Path('f1.txt').exists() else 1)",
        ),
        (
            "F002",
            2,
            "Create f2.txt",
            "import pathlib, sys; sys.exit(0 if pathlib.Path('f2.txt').exists() else 1)",
        ),
    ]);
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "init"]).await;

    // 1. First run hangs during F001 Building; we wait until .capy/run.json exists at Building and SIGKILL it!
    let slow_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(sse_response(sse_text("slow")).set_delay(Duration::from_secs(30)))
        .mount(&slow_server)
        .await;

    let mut child = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &slow_server.uri(),
            "--model",
            "fake-local",
            "--trust",
            "--allow-writes",
            "/run --no-evaluator",
        ])
        .spawn()
        .unwrap();

    // Poll briefly until .capy/run.json persists Building stage with active_feature set.
    let mut saw_building = false;
    for _ in 0..100 {
        if let Ok(Some(st)) = load_run_state(env.work_path())
            && st.stage == RunStage::Building
            && st.active_feature.is_some()
        {
            saw_building = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(saw_building, "run.json never reached Building before kill");

    // Send real SIGKILL (`kill -9`)!
    child.kill().await.unwrap();
    let _ = child.wait().await;

    // .capy/run.json must be intact and valid JSON after SIGKILL.
    let crashed_state = load_run_state(env.work_path()).unwrap().unwrap();
    assert_eq!(crashed_state.stage, RunStage::Building);
    assert_eq!(
        crashed_state.active_feature.as_ref().map(FeatureId::as_str),
        Some("F001")
    );

    // 2. Resume against a fast mock server and verify both features finish cleanly.
    let fast_server = MockServer::start().await;
    for (fid, filename) in [("F001", "f1.txt"), ("F002", "f2.txt")] {
        let write_args = json!({ "path": filename, "content": "ok\n" }).to_string();
        let mark_args = json!({ "action": "mark_passing", "id": fid }).to_string();
        Mock::given(method("POST"))
            .and(path("/chat/completions"))
            .and(body_string_contains(format!("ID: `{fid}`")))
            .respond_with(sse_response(sse_tool_calls(&[
                ("c1", "write_file", &write_args),
                ("c2", "features", &mark_args),
            ])))
            .up_to_n_times(1)
            .mount(&fast_server)
            .await;
    }

    let resumed = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &fast_server.uri(),
            "--model",
            "fake-local",
            "--trust",
            "--allow-writes",
            "/run --resume --no-evaluator",
        ])
        .output()
        .await
        .unwrap();

    let stderr = String::from_utf8_lossy(&resumed.stderr);
    assert!(resumed.status.success(), "resume failed:\n{stderr}");

    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert_eq!(features.counts(), (2, 2));
    let final_state = load_run_state(env.work_path()).unwrap().unwrap();
    assert_eq!(final_state.resume_count, 1);
    assert_eq!(final_state.stop_reason, Some(StopReason::AllFeaturesPassed));
}

#[cfg(unix)]
#[tokio::test]
async fn capy_run_sigterm_saves_wip_handoff_and_resumes() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    env.setup_python_features(&[(
        "F001",
        1,
        "Create f1.txt with done",
        "import pathlib, sys; p = pathlib.Path('f1.txt'); sys.exit(0 if p.exists() and 'done' in p.read_text() else 1)",
    )]);
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "init"]).await;

    // Turn 1 writes partial f1.txt; Turn 2 delays so we send SIGTERM mid-build.
    let server = MockServer::start().await;
    let partial_args = json!({ "path": "f1.txt", "content": "partial\n" }).to_string();
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "write_file",
            &partial_args,
        )])))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(sse_response(sse_text("waiting")).set_delay(Duration::from_secs(30)))
        .mount(&server)
        .await;

    let child = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &server.uri(),
            "--model",
            "fake-local",
            "--trust",
            "--allow-writes",
            "/run --no-evaluator",
        ])
        .spawn()
        .unwrap();

    // Wait for partial f1.txt to be written, then send SIGTERM.
    let mut saw_partial = false;
    for _ in 0..100 {
        if env.work_path().join("f1.txt").is_file() {
            saw_partial = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    assert!(saw_partial, "partial file was never written");

    let pid = child.id().expect("child pid").to_string();
    let kill_status = Command::new("kill")
        .args(["-TERM", &pid])
        .status()
        .await
        .unwrap();
    assert!(kill_status.success());
    let output = tokio::time::timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .expect("capy did not exit cleanly on SIGTERM")
        .unwrap();
    assert_eq!(
        output.status.code(),
        Some(130),
        "stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let git_status = env.git(&["status", "--short"]).await;
    assert!(
        git_status.trim().is_empty(),
        "SIGTERM must leave git clean:\n{git_status}"
    );
    let log = env.git(&["log", "--oneline"]).await;
    assert!(log.contains("wip(F001)"), "expected WIP commit:\n{log}");
    assert!(
        env.work_path().join(HANDOFF_REL_PATH).is_file(),
        "expected .capy/handoff.json after SIGTERM stop"
    );

    let paused = load_run_state(env.work_path()).unwrap().unwrap();
    assert_eq!(paused.stop_reason, Some(StopReason::UserCancelled));
    assert_eq!(paused.paused_stage, Some(RunStage::Building));

    // Resume and finish F001.
    let server2 = MockServer::start().await;
    let done_args = json!({ "path": "f1.txt", "content": "done\n" }).to_string();
    let mark_args = json!({ "action": "mark_passing", "id": "F001" }).to_string();
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(sse_response(sse_tool_calls(&[
            ("c1", "write_file", &done_args),
            ("c2", "features", &mark_args),
        ])))
        .up_to_n_times(1)
        .mount(&server2)
        .await;

    let resumed = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &server2.uri(),
            "--model",
            "fake-local",
            "--trust",
            "--allow-writes",
            "/run --resume --no-evaluator",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        resumed.status.success(),
        "resume failed:\n{}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert_eq!(features.counts(), (1, 1));
}

#[tokio::test]
async fn capy_run_stall_skips_broken_feature_rolls_back_and_passes_next() {
    let env = TestEnv::new();
    env.init_git_repo().await;
    env.setup_python_features(&[
        ("F001", 1, "Impossible feature", "import sys; sys.exit(1)"),
        (
            "F002",
            2,
            "Solvable feature requiring clean repo",
            "import pathlib, sys; sys.exit(0 if pathlib.Path('f2.txt').exists() and not pathlib.Path('broken.py').exists() else 1)",
        ),
    ]);
    env.git(&["add", "-A"]).await;
    env.git(&["commit", "-m", "init"]).await;

    let server = MockServer::start().await;

    // F001 writes broken.py and stops without passing (repeatedly -> stalled & rolled back).
    let broken_args = json!({ "path": "broken.py", "content": "syntax error (((\n" }).to_string();
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_string_contains("ID: `F001`"))
        .respond_with(sse_response(sse_tool_calls(&[(
            "c1",
            "write_file",
            &broken_args,
        )])))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_string_contains("ID: `F001`"))
        .respond_with(sse_response(sse_text("giving up on F001")))
        .mount(&server)
        .await;

    // F002 writes f2.txt and passes ONLY because broken.py was rolled back!
    let f2_args = json!({ "path": "f2.txt", "content": "clean\n" }).to_string();
    let mark_f2 = json!({ "action": "mark_passing", "id": "F002" }).to_string();
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_string_contains("ID: `F002`"))
        .respond_with(sse_response(sse_tool_calls(&[
            ("c1", "write_file", &f2_args),
            ("c2", "features", &mark_f2),
        ])))
        .up_to_n_times(1)
        .mount(&server)
        .await;

    let out = env
        .capy()
        .args([
            "-p",
            "--endpoint",
            &server.uri(),
            "--model",
            "fake-local",
            "--trust",
            "--allow-writes",
            "/run --no-evaluator",
        ])
        .output()
        .await
        .unwrap();

    // Exit code 1 because run ended Stalled (1 passed, 1 skipped).
    assert_eq!(
        out.status.code(),
        Some(1),
        "stderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        !env.work_path().join("broken.py").exists(),
        "broken.py from skipped F001 must be rolled back"
    );
    let features = load_features(&env.work_path().join(FEATURES_REL_PATH)).unwrap();
    assert_eq!(features.counts(), (1, 2));
    assert!(
        features
            .get(&FeatureId::new("F002").unwrap())
            .unwrap()
            .passes()
    );

    let state = load_run_state(env.work_path()).unwrap().unwrap();
    assert_eq!(state.skipped_features.len(), 1);
    assert_eq!(state.skipped_features[0].id.as_str(), "F001");
    assert!(state.skipped_features[0].patch_path.is_some());
    assert!(matches!(
        state.stop_reason,
        Some(StopReason::Stalled { .. })
    ));
}

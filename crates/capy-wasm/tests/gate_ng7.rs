use capy_core::agent::{self, AgentEvent, ApprovalDecision};
use capy_core::config::PermissionsConfig;
use capy_core::context::{ContextBudget, ContextManager};
use capy_core::message::{Message, ToolCall};
use capy_core::policy::{Decision, Policy};
use capy_core::provider::{ChatFuture, ChatOptions, Provider, Reply, StreamEvent};
use capy_core::tool::{Registry, SideEffect, Tool, ToolError, ToolSpec, limits};
use capy_tools::PathGuard;
use capy_wasm::{
    TrustedWasmGrant, WasmApprovalStore, WasmCapabilities, WasmHost, WasmManager, WasmManifest,
    WasmTool, compute_tool_digest,
};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio::sync::mpsc;

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn python_fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/wasm-tools/py-ast-stats/dist/py-ast-stats.wasm")
}

struct FakeProvider {
    replies: Mutex<VecDeque<Reply>>,
    seen_tools: Mutex<Vec<Vec<ToolSpec>>>,
}

impl FakeProvider {
    fn new(replies: Vec<Reply>) -> Self {
        Self {
            replies: Mutex::new(replies.into()),
            seen_tools: Mutex::new(Vec::new()),
        }
    }

    fn seen_tool_names(&self) -> Vec<Vec<String>> {
        self.seen_tools
            .lock()
            .unwrap()
            .iter()
            .map(|specs| specs.iter().map(|s| s.name.clone()).collect())
            .collect()
    }
}

impl Provider for FakeProvider {
    fn name(&self) -> &str {
        "fake"
    }

    fn model(&self) -> &str {
        "fake-model"
    }

    fn endpoint_display(&self) -> &str {
        "fake://local"
    }

    fn chat_stream<'a>(
        &'a self,
        _messages: &'a [Message],
        tools: &'a [ToolSpec],
        _options: ChatOptions<'a>,
        _sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        self.seen_tools.lock().unwrap().push(tools.to_vec());
        let reply = self.replies.lock().unwrap().pop_front().unwrap_or(Reply {
            reasoning: None,
            text: Some("done".into()),
            tool_calls: Vec::new(),
            usage: Some((10, 5)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        });
        Box::pin(async move { Ok(reply) })
    }

    fn dry_run_request(&self, _messages: &[Message], tools: &[ToolSpec]) -> Value {
        json!({ "tools": tools })
    }
}

fn test_context() -> ContextManager {
    ContextManager::new(ContextBudget {
        context_window: 32_768,
        reserve_output_tokens: 2_048,
        compact_threshold_pct: 80,
    })
}

fn setup_project() -> TempDir {
    let tmp = TempDir::new().unwrap();
    fs::create_dir_all(tmp.path().join("src")).unwrap();
    fs::create_dir_all(tmp.path().join("out")).unwrap();
    fs::create_dir_all(tmp.path().join(".git")).unwrap();
    fs::create_dir_all(tmp.path().join(".capy/tools")).unwrap();
    fs::write(
        tmp.path().join("src/main.rs"),
        "fn main() {\n    println!(\"hello capy wasm\");\n}\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("Cargo.toml"),
        "[package]\nname = \"demo\"\n",
    )
    .unwrap();
    tmp
}

#[tokio::test]
async fn ng7_rust_word_count_runs_through_wasm_tool_agent_and_policy() {
    let tmp = setup_project();
    let tools_dir = tmp.path().join(".capy/tools");
    let cache_dir = tmp.path().join("cache");
    let approvals = WasmApprovalStore::at_path(tmp.path().join("approvals.toml"));

    fs::copy(
        fixture_path("word-count.wasm"),
        tools_dir.join("word-count.wasm"),
    )
    .unwrap();
    fs::write(
        tools_dir.join("word-count.toml"),
        "read_paths = [\"src\"]\nwrite_paths = []\nallow_network = false\nis_read_only = true\n",
    )
    .unwrap();

    let host = Arc::new(WasmHost::with_cache_dir(Some(cache_dir)).unwrap());
    let guard = PathGuard::default_for(tmp.path()).unwrap();
    let mut mgr =
        WasmManager::with_paths(host, guard, approvals, None, tools_dir, Vec::new(), false);

    let mut registry = Registry::new();
    let prompts = Arc::new(AtomicUsize::new(0));
    let prompts_clone = Arc::clone(&prompts);
    let report = mgr
        .sync_registry(&mut registry, move |_pending| {
            prompts_clone.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { true })
        })
        .await;

    assert_eq!(prompts.load(Ordering::SeqCst), 1);
    assert_eq!(report.loaded, vec!["wasm__word-count"]);

    let tool = registry.get("wasm__word-count").expect("registered");
    assert!(tool.is_read_only());
    assert_eq!(tool.spec().parameters["type"], "object");

    // Policy auto-allows host-verified read-only WASM tool, while deny_tools still wins.
    let policy = Policy::default();
    assert_eq!(
        policy.decide_tool(tool, &json!({"path": "src/main.rs"})),
        Decision::Allow
    );
    let denied_policy = Policy::from_config(&PermissionsConfig {
        deny_tools: vec!["wasm__word-count".into()],
        ..PermissionsConfig::default()
    });
    assert!(matches!(
        denied_policy.decide_tool(tool, &json!({"path": "src/main.rs"})),
        Decision::Deny(_)
    ));

    // Drive through capy-core::agent::run with FakeProvider.
    let provider = FakeProvider::new(vec![
        Reply {
            reasoning: None,
            text: None,
            tool_calls: vec![ToolCall {
                id: "tc-1".into(),
                name: "wasm__word-count".into(),
                arguments: r#"{"path":"src/main.rs"}"#.into(),
                opaque_metadata: None,
            }],
            usage: Some((20, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        },
        Reply {
            reasoning: None,
            text: Some("Counted words in src/main.rs.".into()),
            tool_calls: Vec::new(),
            usage: Some((30, 10)),
            cached_tokens: None,
            cost_usd: None,
            timing: None,
            truncated: false,
        },
    ]);

    let mut history = vec![
        Message::System("You are a test agent.".into()),
        Message::User("Count words in src/main.rs".into()),
    ];
    let mut run_policy = Policy::default();
    let mut ctx = test_context();
    let (tx, mut rx) = mpsc::channel(64);
    let drain = tokio::spawn(async move {
        let mut results = Vec::new();
        while let Some(ev) = rx.recv().await {
            if let AgentEvent::ToolResult {
                name,
                content,
                is_error,
                ..
            } = ev
            {
                results.push((name, content, is_error));
            }
        }
        results
    });

    let outcome = agent::run_cancellable(
        agent::Runtime {
            provider: &provider,
            config: &agent::Config {
                max_turns: 4,
                temperature: None,
            },
            registry: &registry,
        },
        agent::TurnState {
            policy: &mut run_policy,
            history: &mut history,
            session: None,
            context: &mut ctx,
        },
        tx,
        std::future::pending::<()>(),
    )
    .await;
    assert!(matches!(outcome, agent::TurnOutcome::Completed(Ok(()))));

    let tool_results = drain.await.unwrap();
    assert_eq!(tool_results.len(), 1);
    assert_eq!(tool_results[0].0, "wasm__word-count");
    assert!(
        !tool_results[0].2,
        "unexpected error: {}",
        tool_results[0].1
    );
    let parsed: Value = serde_json::from_str(&tool_results[0].1).unwrap();
    assert_eq!(parsed["lines"], 3);
    assert_eq!(parsed["words"], 7);
    assert!(provider.seen_tool_names()[0].contains(&"wasm__word-count".to_string()));
}

#[tokio::test]
async fn ng7_python_componentize_py_tool_runs_identically() {
    let py_wasm = python_fixture_path();
    if !py_wasm.is_file() {
        eprintln!(
            "skipping Python WASM test: {} not built (run scripts/build-wasm-fixtures.sh)",
            py_wasm.display()
        );
        return;
    }

    let tmp = setup_project();
    fs::write(
        tmp.path().join("src/sample.py"),
        "import os\nfrom pathlib import Path\n\nclass Greeter:\n    def greet(self, name):\n        return f'hi {name}'\n\ndef add(a, b):\n    return a + b\n",
    )
    .unwrap();

    let tools_dir = tmp.path().join(".capy/tools");
    fs::copy(&py_wasm, tools_dir.join("py-ast-stats.wasm")).unwrap();
    fs::write(
        tools_dir.join("py-ast-stats.toml"),
        "read_paths = [\"src\"]\nwrite_paths = []\nallow_network = false\nmax_memory_mb = 128\ntimeout_secs = 20\nis_read_only = true\n",
    )
    .unwrap();

    let host = Arc::new(WasmHost::with_cache_dir(Some(tmp.path().join("cache"))).unwrap());
    let guard = PathGuard::default_for(tmp.path()).unwrap();
    let approvals = WasmApprovalStore::at_path(tmp.path().join("approvals.toml"));
    let mut mgr =
        WasmManager::with_paths(host, guard, approvals, None, tools_dir, Vec::new(), false);

    let mut registry = Registry::new();
    let report = mgr
        .sync_registry(&mut registry, |_| Box::pin(async { true }))
        .await;
    assert_eq!(
        report.loaded,
        vec!["wasm__py-ast-stats"],
        "warnings: {:?}",
        report.warnings
    );

    let tool = registry.get("wasm__py-ast-stats").unwrap();
    assert!(tool.is_read_only());

    let out = tool
        .run(json!({"path": "src/sample.py"}))
        .await
        .expect("python ast stats should succeed");
    let stats: Value = serde_json::from_str(&out).unwrap();
    assert_eq!(stats["functions"], 2);
    assert_eq!(stats["classes"], 1);
    assert_eq!(stats["imports"], 2);

    // Python component must also be confined to `src/` and fail reading Cargo.toml!
    let escaped = tool.run(json!({"path": "Cargo.toml"})).await;
    assert!(
        escaped.is_err(),
        "python component must not read ungranted Cargo.toml"
    );
}

#[tokio::test]
async fn ng7_capability_scoped_access_cannot_be_bypassed() {
    let tmp = setup_project();
    let guard = PathGuard::default_for(tmp.path()).unwrap();
    let host = Arc::new(WasmHost::with_cache_dir(None).unwrap());
    let wasm_bytes = fs::read(fixture_path("hostile-probe.wasm")).unwrap();
    let compiled = host.compile_component(&wasm_bytes).unwrap();
    let meta = host
        .inspect_metadata(&compiled.component, "hostile-probe")
        .await
        .unwrap();
    // Guest intentionally claims `is_read_only() == true` to test spoofing protection!
    assert!(meta.guest_is_read_only);

    // 1. Read-only access to `src/`, zero network.
    let ro_manifest = WasmManifest::parse_toml(
        "read_paths = [\"src\"]\nwrite_paths = []\nallow_network = false\n",
    )
    .unwrap();
    let ro_caps = WasmCapabilities::from_manifest(&ro_manifest, &guard).unwrap();
    let ro_tool = WasmTool::new(
        "hostile-probe",
        meta.clone(),
        Arc::clone(&host),
        compiled.component.clone(),
        ro_caps,
    );
    assert!(ro_tool.is_read_only());
    assert_eq!(ro_tool.side_effect(), SideEffect::ReadOnly);

    // Allowed: reading src/main.rs
    let ok = ro_tool
        .run(json!({"action": "read_file", "path": "src/main.rs"}))
        .await
        .unwrap();
    assert!(ok.contains("hello capy wasm"));

    // Blocked: writing into read-only src/
    assert!(
        ro_tool
            .run(json!({"action": "write_file", "path": "src/main.rs", "content": "pwned"}))
            .await
            .is_err()
    );
    assert!(
        fs::read_to_string(tmp.path().join("src/main.rs"))
            .unwrap()
            .contains("hello capy wasm")
    );

    // Blocked: reading ungranted sibling Cargo.toml
    assert!(
        ro_tool
            .run(json!({"action": "read_file", "path": "Cargo.toml"}))
            .await
            .is_err()
    );

    // Blocked: reading ~/.ssh/id_rsa and /etc/passwd
    assert!(
        ro_tool
            .run(json!({"action": "read_file", "path": "/etc/passwd"}))
            .await
            .is_err()
    );
    if let Ok(home) = std::env::var("HOME") {
        assert!(
            ro_tool
                .run(json!({"action": "read_file", "path": format!("{home}/.ssh/id_rsa")}))
                .await
                .is_err()
        );
    }

    // Blocked: opening a TCP socket when allow_network = false
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let local_addr = listener.local_addr().unwrap();
    assert!(
        ro_tool
            .run(json!({"action": "tcp_connect", "addr": local_addr.to_string()}))
            .await
            .is_err()
    );

    // 2. Network enabled (public-only default): loopback MUST still be blocked by socket_addr_check!
    let net_manifest =
        WasmManifest::parse_toml("read_paths = []\nwrite_paths = []\nallow_network = true\n")
            .unwrap();
    let net_caps = WasmCapabilities::from_manifest(&net_manifest, &guard).unwrap();
    let net_tool = WasmTool::new(
        "hostile-probe-net",
        meta.clone(),
        Arc::clone(&host),
        compiled.component.clone(),
        net_caps,
    );
    // Guest spoofed is_read_only=true, but host MUST override to false because allow_network=true!
    assert!(!net_tool.is_read_only());
    assert_eq!(net_tool.side_effect(), SideEffect::External);
    assert_eq!(
        Policy::default().decide_tool(&net_tool, &json!({})),
        Decision::Ask
    );
    assert!(
        net_tool
            .run(json!({"action": "tcp_connect", "addr": local_addr.to_string()}))
            .await
            .is_err(),
        "loopback must be blocked when allow_private_network = false"
    );

    // 3. Write grant on `out/`: writing succeeds, AND spoofed guest is_read_only is defeated!
    let rw_manifest = WasmManifest::parse_toml(
        "read_paths = [\"src\"]\nwrite_paths = [\"out\"]\nallow_network = false\n",
    )
    .unwrap();
    let rw_caps = WasmCapabilities::from_manifest(&rw_manifest, &guard).unwrap();
    let rw_tool = WasmTool::new(
        "hostile-probe-rw",
        meta,
        Arc::clone(&host),
        compiled.component,
        rw_caps,
    );
    assert!(!rw_tool.is_read_only());
    assert_eq!(rw_tool.side_effect(), SideEffect::WorkspaceFiles);
    assert_eq!(
        Policy::default().decide_tool(&rw_tool, &json!({})),
        Decision::Ask
    );
    rw_tool
        .run(json!({"action": "write_file", "path": "out/written.txt", "content": "ok"}))
        .await
        .unwrap();
    assert_eq!(
        fs::read_to_string(tmp.path().join("out/written.txt")).unwrap(),
        "ok"
    );

    // 4. Forbidden write targets `.git` and `.capy` and `.` are rejected outright.
    for bad_manifest in [
        "write_paths = [\".git\"]",
        "write_paths = [\".capy\"]",
        "read_paths = [\".\"]",
    ] {
        let m = WasmManifest::parse_toml(bad_manifest).unwrap();
        assert!(
            WasmCapabilities::from_manifest(&m, &guard).is_err(),
            "expected `{bad_manifest}` to be rejected"
        );
    }
}

#[tokio::test]
async fn ng7_resource_limits_hold_against_hostile_components() {
    let tmp = setup_project();
    let guard = PathGuard::default_for(tmp.path()).unwrap();
    let host = Arc::new(WasmHost::with_cache_dir(None).unwrap());
    let wasm_bytes = fs::read(fixture_path("hostile-probe.wasm")).unwrap();
    let compiled = host.compile_component(&wasm_bytes).unwrap();
    let meta = host
        .inspect_metadata(&compiled.component, "hostile-probe")
        .await
        .unwrap();

    // Tight limits: 32 MB memory, 5M fuel, 1s timeout.
    let manifest = WasmManifest::parse_toml(
        "read_paths = [\"src\"]\nmax_memory_mb = 32\nmax_fuel = 5000000\ntimeout_secs = 1\n",
    )
    .unwrap();
    let caps = WasmCapabilities::from_manifest(&manifest, &guard).unwrap();
    let tool = WasmTool::new(
        "hostile-probe",
        meta,
        Arc::clone(&host),
        compiled.component,
        caps,
    );

    // (1) Infinite CPU loop -> terminated cleanly by fuel/epoch.
    let t0 = Instant::now();
    let err = tool
        .run(json!({"action": "infinite_loop"}))
        .await
        .unwrap_err();
    assert!(
        matches!(err, ToolError::Execution(_) | ToolError::Timeout(_)),
        "unexpected error for infinite_loop: {err:?}"
    );
    assert!(t0.elapsed().as_secs() < 5, "infinite_loop took too long");

    // (2) Blocked WASI sleep -> terminated cleanly by timeout/epoch.
    let t1 = Instant::now();
    let err = tool.run(json!({"action": "sleep_loop"})).await.unwrap_err();
    assert!(
        matches!(err, ToolError::Timeout(_)),
        "expected Timeout for sleep_loop, got: {err:?}"
    );
    assert!(t1.elapsed().as_secs() < 5, "sleep_loop took too long");

    // (3) 500 MB allocation bomb -> stopped by 32 MB ResourceLimiter without OOMing host.
    let err = tool.run(json!({"action": "alloc_bomb"})).await.unwrap_err();
    assert!(
        matches!(err, ToolError::Execution(_)),
        "expected Execution trap for alloc_bomb, got: {err:?}"
    );

    // (4) Explicit guest panic -> trapped cleanly into ToolError::Execution.
    let err = tool.run(json!({"action": "panic"})).await.unwrap_err();
    assert!(
        matches!(err, ToolError::Execution(_)),
        "expected Execution trap for panic, got: {err:?}"
    );

    // (5) Oversized output -> truncated to capy-core limits::READ_LIMIT.
    let big = tool.run(json!({"action": "big_output"})).await.unwrap();
    assert!(big.contains("[truncated: showing the first"));
    assert!(big.len() < limits::READ_LIMIT + 128);

    // (6) Host survives completely unscathed — fresh Store call succeeds immediately!
    let healthy = tool
        .run(json!({"action": "read_file", "path": "src/main.rs"}))
        .await
        .unwrap();
    assert!(healthy.contains("hello capy wasm"));
}

#[tokio::test]
async fn ng7_approval_pinning_tamper_detection_and_hot_reload() {
    let tmp = setup_project();
    let global_dir = tmp.path().join("global-tools");
    let project_dir = tmp.path().join(".capy/tools");
    let cache_dir = tmp.path().join("cache");
    fs::create_dir_all(&global_dir).unwrap();

    let approvals = WasmApprovalStore::at_path(tmp.path().join("wasm-approvals.toml"));
    let host = Arc::new(WasmHost::with_cache_dir(Some(cache_dir.clone())).unwrap());
    let guard = PathGuard::default_for(tmp.path()).unwrap();

    // Start empty session (no tools yet).
    let mut mgr = WasmManager::with_paths(
        Arc::clone(&host),
        guard.clone(),
        approvals.clone(),
        Some(global_dir.clone()),
        project_dir.clone(),
        Vec::new(),
        false,
    );
    let mut registry = Registry::new();
    let r0 = mgr
        .sync_registry(&mut registry, |_| Box::pin(async { false }))
        .await;
    assert!(!r0.has_changes());
    assert!(registry.get("wasm__word-count").is_none());

    // Bare .wasm without .toml is skipped with a warning (never prompts!).
    let wasm_bytes = fs::read(fixture_path("word-count.wasm")).unwrap();
    fs::write(project_dir.join("word-count.wasm"), &wasm_bytes).unwrap();
    let prompt_count = Arc::new(AtomicUsize::new(0));
    let pc = Arc::clone(&prompt_count);
    let r_bare = mgr
        .sync_registry(&mut registry, move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { true })
        })
        .await;
    assert_eq!(prompt_count.load(Ordering::SeqCst), 0);
    assert!(
        r_bare
            .warnings
            .iter()
            .any(|w| w.contains("missing required manifest"))
    );

    // Drop manifest mid-session -> hot-reload detects it, prompts once, compiles, registers!
    let manifest_v1 = b"read_paths = [\"src\"]\nis_read_only = true\n";
    fs::write(project_dir.join("word-count.toml"), manifest_v1).unwrap();
    let pc = Arc::clone(&prompt_count);
    let r1 = mgr
        .sync_registry(&mut registry, move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { true })
        })
        .await;
    assert_eq!(prompt_count.load(Ordering::SeqCst), 1);
    assert_eq!(r1.loaded, vec!["wasm__word-count"]);

    // Verify tool runs immediately on next turn!
    let res = registry
        .get("wasm__word-count")
        .unwrap()
        .run(json!({"path": "src/main.rs"}))
        .await
        .unwrap();
    assert!(
        res.contains("\"words\":7") || res.contains("\"words\": 7"),
        "got: {res}"
    );

    // Second sync with no changes -> fast path (0 prompts, no changes).
    let pc = Arc::clone(&prompt_count);
    let r2 = mgr
        .sync_registry(&mut registry, move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { true })
        })
        .await;
    assert_eq!(prompt_count.load(Ordering::SeqCst), 1);
    assert!(!r2.has_changes());

    // Tamper with `.wasm` binary bytes while keeping `.toml` unchanged -> must invalidate sha256!
    let hostile_bytes = fs::read(fixture_path("hostile-probe.wasm")).unwrap();
    fs::write(project_dir.join("word-count.wasm"), &hostile_bytes).unwrap();
    let pc = Arc::clone(&prompt_count);
    let r_tamper_wasm = mgr
        .sync_registry(&mut registry, move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { false })
        })
        .await;
    assert_eq!(prompt_count.load(Ordering::SeqCst), 2);
    assert!(
        r_tamper_wasm
            .removed
            .contains(&"wasm__word-count".to_string())
    );
    assert!(registry.get("wasm__word-count").is_none());

    // Restore original `.wasm` (matches already-approved digest_v1 -> reloads with 0 extra prompts!).
    fs::write(project_dir.join("word-count.wasm"), &wasm_bytes).unwrap();
    let pc = Arc::clone(&prompt_count);
    let r_restore = mgr
        .sync_registry(&mut registry, move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { false })
        })
        .await;
    assert_eq!(prompt_count.load(Ordering::SeqCst), 2);
    assert_eq!(r_restore.loaded, vec!["wasm__word-count"]);

    // Tamper with manifest (expand capability to write_paths = ["out"]) -> invalidates sha256!
    // Decline the tampered version -> old tool is unloaded, and next sync doesn't spam-reprompt!
    let manifest_v2 = b"read_paths = [\"src\"]\nwrite_paths = [\"out\"]\n";
    fs::write(project_dir.join("word-count.toml"), manifest_v2).unwrap();
    let pc = Arc::clone(&prompt_count);
    let r3 = mgr
        .sync_registry(&mut registry, move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { false })
        })
        .await;
    assert_eq!(prompt_count.load(Ordering::SeqCst), 3);
    assert!(r3.removed.contains(&"wasm__word-count".to_string()));
    assert!(registry.get("wasm__word-count").is_none());

    // Subsequent turn does not re-prompt for the same declined digest.
    let pc = Arc::clone(&prompt_count);
    let _r4 = mgr
        .sync_registry(&mut registry, move |_| {
            pc.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { true })
        })
        .await;
    assert_eq!(prompt_count.load(Ordering::SeqCst), 3);

    // Headless mode: refuses unapproved digest loudly, accepts exact `--trust-wasm <name>=<sha256>`.
    let digest_v2 = compute_tool_digest(&wasm_bytes, manifest_v2);
    let mut headless_denied = WasmManager::with_paths(
        Arc::clone(&host),
        guard.clone(),
        approvals.clone(),
        None,
        project_dir.clone(),
        Vec::new(),
        true,
    );
    let mut h_reg = Registry::new();
    let rh1 = headless_denied
        .sync_registry(&mut h_reg, |_| Box::pin(async { true }))
        .await;
    assert!(h_reg.get("wasm__word-count").is_none());
    assert!(rh1.warnings.iter().any(|w| w.contains("--trust-wasm")));

    let grant = TrustedWasmGrant::parse(&format!("word-count={digest_v2}")).unwrap();
    let mut headless_trusted = WasmManager::with_paths(
        Arc::clone(&host),
        guard.clone(),
        approvals.clone(),
        None,
        project_dir.clone(),
        vec![grant],
        true,
    );
    let rh2 = headless_trusted
        .sync_registry(&mut h_reg, |_| Box::pin(async { false }))
        .await;
    assert_eq!(rh2.loaded, vec!["wasm__word-count"]);
    assert!(h_reg.get("wasm__word-count").is_some());
    assert_eq!(
        headless_trusted.cli_trusted_loaded_tools(),
        vec!["wasm__word-count".to_string()]
    );

    // A write-capable tool pinned with --trust-wasm can run in headless mode once the host
    // applies the CLI trust override, while deny_tools still takes precedence.
    let rw_tool = h_reg.get("wasm__word-count").unwrap();
    assert!(!rw_tool.is_read_only());
    let headless_with_override = Policy::default()
        .with_headless(true)
        .with_override("wasm__word-count", Decision::Allow);
    assert_eq!(
        headless_with_override.decide_tool(rw_tool, &json!({})),
        Decision::Allow
    );

    // Symlinked manifests and oversized manifests are rejected before reading/prompting.
    #[cfg(unix)]
    {
        let secret_file = tmp.path().join("outside-secret.txt");
        fs::write(&secret_file, "SUPER_SECRET_PRIVATE_KEY_LINE").unwrap();
        fs::write(project_dir.join("symlinked.wasm"), &wasm_bytes).unwrap();
        std::os::unix::fs::symlink(&secret_file, project_dir.join("symlinked.toml")).unwrap();

        let r_sym = headless_trusted
            .sync_registry(&mut h_reg, |_| Box::pin(async { true }))
            .await;
        assert!(h_reg.get("wasm__symlinked").is_none());
        assert!(
            r_sym
                .warnings
                .iter()
                .any(|w| w.contains("is a symlink") && !w.contains("SUPER_SECRET")),
            "expected symlink warning without leaking secret content, got: {:?}",
            r_sym.warnings
        );
        fs::remove_file(project_dir.join("symlinked.wasm")).unwrap();
        fs::remove_file(project_dir.join("symlinked.toml")).unwrap();
    }

    fs::write(project_dir.join("huge-manifest.wasm"), &wasm_bytes).unwrap();
    fs::write(
        project_dir.join("huge-manifest.toml"),
        "a".repeat((capy_wasm::MAX_MANIFEST_BYTES as usize) + 16),
    )
    .unwrap();
    let r_big = headless_trusted
        .sync_registry(&mut h_reg, |_| Box::pin(async { true }))
        .await;
    assert!(h_reg.get("wasm__huge-manifest").is_none());
    assert!(
        r_big
            .warnings
            .iter()
            .any(|w| w.contains("exceeds") && w.contains("KiB")),
        "expected manifest size cap warning, got: {:?}",
        r_big.warnings
    );
    fs::remove_file(project_dir.join("huge-manifest.wasm")).unwrap();
    fs::remove_file(project_dir.join("huge-manifest.toml")).unwrap();

    // Fresh WasmHost hitting the same cache_dir gets a precompiled cache hit!
    let fresh_host = WasmHost::with_cache_dir(Some(cache_dir)).unwrap();
    let cached = fresh_host.compile_component(&wasm_bytes).unwrap();
    assert!(cached.cache_hit, "expected precompiled .cwasm cache hit");

    // Same-digest scope switch (project -> global) updates scope and prompts for global approval.
    fs::write(project_dir.join("word-count.toml"), manifest_v1).unwrap();
    let mut scope_mgr = WasmManager::with_paths(
        Arc::clone(&host),
        guard.clone(),
        approvals.clone(),
        Some(global_dir.clone()),
        project_dir.clone(),
        Vec::new(),
        false,
    );
    let mut scope_reg = Registry::new();
    let _ = scope_mgr
        .sync_registry(&mut scope_reg, |_| Box::pin(async { true }))
        .await;
    assert_eq!(scope_mgr.statuses()[0].scope.label(), "project");

    // User-global tool takes precedence over repo-local tool of the same name (even with same digest).
    fs::write(global_dir.join("word-count.wasm"), &wasm_bytes).unwrap();
    fs::write(global_dir.join("word-count.toml"), manifest_v1).unwrap();
    let global_prompts = Arc::new(AtomicUsize::new(0));
    let gp = Arc::clone(&global_prompts);
    let r_scope = scope_mgr
        .sync_registry(&mut scope_reg, move |_| {
            gp.fetch_add(1, Ordering::SeqCst);
            Box::pin(async { true })
        })
        .await;
    assert_eq!(
        global_prompts.load(Ordering::SeqCst),
        1,
        "global scope with identical digest must still require global approval"
    );
    assert_eq!(scope_mgr.statuses()[0].scope.label(), "global");
    assert!(
        r_scope
            .warnings
            .iter()
            .any(|w| w.contains("user-global takes precedence"))
    );

    fs::write(project_dir.join("word-count.toml"), manifest_v2).unwrap();
    let mut prec_mgr = WasmManager::with_paths(
        Arc::clone(&host),
        guard,
        approvals,
        Some(global_dir),
        project_dir.clone(),
        Vec::new(),
        false,
    );
    let mut prec_reg = Registry::new();
    let rp = prec_mgr
        .sync_registry(&mut prec_reg, |_| Box::pin(async { true }))
        .await;
    assert!(
        rp.warnings
            .iter()
            .any(|w| w.contains("user-global takes precedence"))
    );
    // Global tool had read-only manifest_v1, whereas project had rw manifest_v2 -> loaded tool is read-only!
    assert!(prec_reg.get("wasm__word-count").unwrap().is_read_only());

    // Removing the tool from disk unregisters it cleanly on next turn.
    fs::remove_file(project_dir.join("word-count.wasm")).unwrap();
    fs::remove_file(project_dir.join("word-count.toml")).unwrap();
    let r_rm = headless_trusted
        .sync_registry(&mut h_reg, |_| Box::pin(async { false }))
        .await;
    assert!(r_rm.removed.contains(&"wasm__word-count".to_string()));
    assert!(h_reg.get("wasm__word-count").is_none());

    // Also test non-interactive ApprovalDecision isn't unused (keep import clean).
    let _ = ApprovalDecision::Approve;
}

#[tokio::test]
async fn ng7_compile_cache_and_call_latency_benchmark() {
    let tmp = setup_project();
    let guard = PathGuard::default_for(tmp.path()).unwrap();
    let cache_dir = tmp.path().join("bench-cache");
    let host = Arc::new(WasmHost::with_cache_dir(Some(cache_dir.clone())).unwrap());

    let rust_bytes = fs::read(fixture_path("word-count.wasm")).unwrap();
    let cold_rust = host.compile_component(&rust_bytes).unwrap();
    assert!(!cold_rust.cache_hit);

    let host2 = Arc::new(WasmHost::with_cache_dir(Some(cache_dir.clone())).unwrap());
    let warm_rust = host2.compile_component(&rust_bytes).unwrap();
    assert!(warm_rust.cache_hit);

    let manifest =
        WasmManifest::parse_toml("read_paths = [\"src\"]\nis_read_only = true\n").unwrap();
    let caps = WasmCapabilities::from_manifest(&manifest, &guard).unwrap();

    // Measure 10 fresh-Store invocations of Rust word-count.
    let mut rust_call_us = Vec::new();
    for _ in 0..10 {
        let t = Instant::now();
        let out = host2
            .run_component(
                &warm_rust.component,
                "word-count",
                &caps,
                r#"{"path":"src/main.rs"}"#,
            )
            .await
            .unwrap();
        assert!(out.contains("\"words\":7") || out.contains("\"words\": 7"));
        rust_call_us.push(t.elapsed().as_micros());
    }
    rust_call_us.sort_unstable();
    let rust_median_ms = rust_call_us[rust_call_us.len() / 2] as f64 / 1000.0;
    eprintln!(
        "[NG7 BENCH] rust word-count: cold_compile={}ms, warm_cache={}ms, median_fresh_call={:.2}ms",
        cold_rust.compile_ms, warm_rust.compile_ms, rust_median_ms
    );

    let py_path = python_fixture_path();
    if py_path.is_file() {
        fs::write(
            tmp.path().join("src/bench.py"),
            "import math\n\ndef area(r):\n    return math.pi * r * r\n",
        )
        .unwrap();
        let py_bytes = fs::read(&py_path).unwrap();
        let cold_py = host.compile_component(&py_bytes).unwrap();
        assert!(!cold_py.cache_hit);
        let warm_py = host2.compile_component(&py_bytes).unwrap();
        assert!(warm_py.cache_hit);

        let py_manifest = WasmManifest::parse_toml(
            "read_paths = [\"src\"]\nmax_memory_mb = 128\ntimeout_secs = 20\nis_read_only = true\n",
        )
        .unwrap();
        let py_caps = WasmCapabilities::from_manifest(&py_manifest, &guard).unwrap();
        let t = Instant::now();
        let out = host2
            .run_component(
                &warm_py.component,
                "py-ast-stats",
                &py_caps,
                r#"{"path":"src/bench.py"}"#,
            )
            .await
            .unwrap();
        let py_call_ms = t.elapsed().as_secs_f64() * 1000.0;
        assert!(out.contains("\"functions\":1") || out.contains("\"functions\": 1"));
        eprintln!(
            "[NG7 BENCH] python py-ast-stats: cold_compile={}ms, warm_cache={}ms, fresh_call={:.2}ms",
            cold_py.compile_ms, warm_py.compile_ms, py_call_ms
        );
    }
}

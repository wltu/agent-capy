use capy_core::tool::ToolError;
use capy_mcp::{McpError, McpServerSpec, McpSession};
use serde_json::json;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

fn temp_log(name: &str) -> PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "capy_mcp_test_{name}_{}_{id}.log",
        std::process::id()
    ))
}

fn test_server_spec(name: &str) -> McpServerSpec {
    let bin = env!("CARGO_BIN_EXE_capy-test-mcp-server");
    McpServerSpec {
        name: name.into(),
        command: bin.into(),
        args: Vec::new(),
        env: BTreeMap::new(),
    }
}

#[tokio::test]
async fn connects_lists_calls_redirects_stderr_handles_errors_timeouts_and_crashes() {
    let log_path = temp_log("main");
    let session = McpSession::connect(
        &test_server_spec("echo_srv"),
        log_path.clone(),
        Duration::from_secs(10),
    )
    .await
    .expect("should connect to test MCP server");

    let tools = session
        .list_tools(Duration::from_secs(5))
        .await
        .expect("list_tools should succeed");
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, vec!["echo", "fail", "slow", "crash"]);

    // Normal call + stderr log redirection check.
    let out = session
        .call_tool(
            "echo",
            json!({ "message": "hello mcp" }),
            Duration::from_secs(5),
        )
        .await
        .expect("echo should succeed");
    assert_eq!(out, "hello mcp");

    // Server stderr must land in log_path (and never corrupt stdout JSON-RPC).
    let log_text = std::fs::read_to_string(&log_path).expect("log file should exist");
    assert!(
        log_text.contains("test_mcp_server: echo called on stderr"),
        "{log_text}"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&log_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "MCP log file should be owner-only (0600)");
    }

    // MCP `is_error: true` maps to ToolError::Execution.
    let fail_err = session
        .call_tool(
            "fail",
            json!({ "reason": "bad query" }),
            Duration::from_secs(5),
        )
        .await
        .unwrap_err();
    assert!(matches!(fail_err, ToolError::Execution(_)), "{fail_err:?}");
    assert!(fail_err.to_string().contains("bad query"), "{fail_err}");

    // Slow tool call honors timeout cleanly.
    let timeout_err = session
        .call_tool("slow", json!({ "ms": 5000 }), Duration::from_millis(150))
        .await
        .unwrap_err();
    assert!(
        matches!(timeout_err, ToolError::Timeout(_)),
        "{timeout_err:?}"
    );

    // Clean shutdown.
    session.shutdown().await;
    let _ = std::fs::remove_file(&log_path);
}

#[tokio::test]
async fn server_crash_mid_session_returns_tool_error_without_panicking() {
    let log_path = temp_log("crash");
    let session = McpSession::connect(
        &test_server_spec("crashy"),
        log_path.clone(),
        Duration::from_secs(10),
    )
    .await
    .unwrap();

    let err = session
        .call_tool("crash", json!({}), Duration::from_secs(5))
        .await
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("crashy"), "{msg}");
    assert!(msg.contains(&log_path.display().to_string()), "{msg}");

    // Subsequent call after crash also fails cleanly without hanging or panicking.
    let err2 = session
        .call_tool(
            "echo",
            json!({ "message": "after crash" }),
            Duration::from_secs(2),
        )
        .await
        .unwrap_err();
    assert!(err2.to_string().contains("crashy"), "{err2}");

    session.shutdown().await;
    let _ = std::fs::remove_file(&log_path);
}

#[tokio::test]
async fn bad_command_and_startup_timeout_return_typed_mcp_errors() {
    let log_path = temp_log("bad_cmd");
    let bad = McpServerSpec {
        name: "missing".into(),
        command: "capy_no_such_mcp_binary_xyz".into(),
        args: Vec::new(),
        env: BTreeMap::new(),
    };
    let err = McpSession::connect(&bad, log_path.clone(), Duration::from_secs(5))
        .await
        .err()
        .unwrap();
    assert!(matches!(err, McpError::Spawn { .. }), "{err:?}");
    assert!(err.to_string().contains("missing"), "{err}");
    let _ = std::fs::remove_file(&log_path);

    // A process that never answers MCP initialize hits startup_timeout instead of hanging.
    let hang_log = temp_log("hang");
    let hanging = McpServerSpec {
        name: "hanger".into(),
        command: "cat".into(),
        args: Vec::new(),
        env: BTreeMap::new(),
    };
    let err = McpSession::connect(&hanging, hang_log.clone(), Duration::from_millis(200))
        .await
        .err()
        .unwrap();
    assert!(matches!(err, McpError::StartupTimeout { .. }), "{err:?}");
    assert!(err.to_string().contains("hanger"), "{err}");
    let _ = std::fs::remove_file(&hang_log);
}

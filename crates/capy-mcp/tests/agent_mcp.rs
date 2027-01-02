use capy_core::agent::{
    AgentEvent, ApprovalDecision, Config, Runtime, TurnOutcome, TurnState, run_cancellable,
};
use capy_core::config::{McpServerConfig, PermissionsConfig};
use capy_core::context::ContextManager;
use capy_core::message::{Message, ToolCall};
use capy_core::policy::Policy;
use capy_core::provider::{ChatFuture, ChatOptions, Provider, Reply, StreamEvent};
use capy_core::tool::{Registry, ToolSpec};
use capy_mcp::McpManager;
use serde_json::json;
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::sync::mpsc;

struct ScriptedProvider {
    turns: Mutex<VecDeque<Reply>>,
}

impl ScriptedProvider {
    fn new(turns: Vec<Reply>) -> Self {
        Self {
            turns: Mutex::new(turns.into()),
        }
    }
}

impl Provider for ScriptedProvider {
    fn name(&self) -> &str {
        "scripted"
    }

    fn model(&self) -> &str {
        "fake"
    }

    fn endpoint_display(&self) -> &str {
        "memory://scripted"
    }

    fn chat_stream<'a>(
        &'a self,
        _messages: &'a [Message],
        _tools: &'a [ToolSpec],
        _options: ChatOptions<'a>,
        sink: Option<mpsc::Sender<StreamEvent>>,
    ) -> ChatFuture<'a> {
        let reply = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .expect("ScriptedProvider ran out of turns");
        Box::pin(async move {
            if let Some(tx) = sink {
                if let Some(ref t) = reply.text {
                    let _ = tx.send(StreamEvent::Text(t.clone())).await;
                }
                for tc in &reply.tool_calls {
                    let _ = tx
                        .send(StreamEvent::ToolCallStarted {
                            id: tc.id.clone(),
                            name: tc.name.clone(),
                        })
                        .await;
                }
            }
            Ok(reply)
        })
    }

    fn dry_run_request(&self, _messages: &[Message], _tools: &[ToolSpec]) -> serde_json::Value {
        json!({})
    }
}

fn temp_log_dir(name: &str) -> std::path::PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("capy_mcp_agent_{name}_{}_{id}", std::process::id()))
}

fn mcp_servers_map(include_broken: bool) -> BTreeMap<String, McpServerConfig> {
    let mut map = BTreeMap::new();
    map.insert(
        "test".into(),
        McpServerConfig {
            command: env!("CARGO_BIN_EXE_capy-test-mcp-server").into(),
            ..McpServerConfig::default()
        },
    );
    if include_broken {
        map.insert(
            "broken".into(),
            McpServerConfig {
                command: "capy_nonexistent_mcp_binary_xyz".into(),
                ..McpServerConfig::default()
            },
        );
    }
    map
}

#[tokio::test]
async fn mcp_tools_ask_by_default_honor_decline_approve_deny_and_survive_crash() {
    let log_dir = temp_log_dir("full");
    let servers = mcp_servers_map(true);
    let report = McpManager::connect_all(
        &servers,
        &log_dir,
        Duration::from_secs(10),
        Duration::from_secs(5),
        &["read_file".into()],
    )
    .await;

    // Broken server warns and continues; healthy server registers all 4 namespaced tools.
    assert_eq!(report.warnings.len(), 1);
    assert_eq!(report.warnings[0].server, "broken");
    assert_eq!(report.connected.len(), 1);
    assert_eq!(report.connected[0].name, "test");
    assert_eq!(report.connected[0].tool_count, 4);

    let mut registry = Registry::new();
    for t in report.tools {
        registry.register(t);
    }
    assert!(registry.get("mcp__test__echo").is_some());
    assert!(registry.get("mcp__test__crash").is_some());
    for spec in registry.specs() {
        assert!(spec.name.len() <= 64, "{}", spec.name);
        assert!(spec.description.starts_with("[MCP server: test]"));
    }

    // 1. Default Policy asks (allow_session == false); declining skips execution.
    {
        let provider = ScriptedProvider::new(vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c1".into(),
                    name: "mcp__test__echo".into(),
                    arguments: r#"{"message":"secret"}"#.into(),
                    opaque_metadata: None,
                }],
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: Some("understood, skipped".into()),
                tool_calls: Vec::new(),
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ]);
        let mut policy = Policy::default();
        let mut history = vec![Message::User("echo".into())];
        let mut context = ContextManager::default();
        let cfg = Config {
            max_turns: 4,
            temperature: None,
        };
        let rt = Runtime {
            provider: &provider,
            config: &cfg,
            registry: &registry,
        };
        let state = TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };
        let (tx, mut rx) = mpsc::channel(32);
        let (outcome, (asked, allow_sess, tool_out)) = tokio::join!(
            run_cancellable(rt, state, tx, std::future::pending::<()>()),
            async move {
                let mut asked = false;
                let mut allow_sess = true;
                let mut tool_out = String::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::ApprovalNeeded {
                            preview,
                            allow_session,
                            respond,
                            ..
                        } => {
                            asked = true;
                            allow_sess = allow_session;
                            assert!(preview.contains("MCP test/echo"), "{preview}");
                            let _ = respond.send(ApprovalDecision::Decline);
                        }
                        AgentEvent::ToolResult { content, .. } => tool_out = content,
                        _ => {}
                    }
                }
                (asked, allow_sess, tool_out)
            }
        );
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(asked, "MCP tools must default to Ask");
        assert!(!allow_sess, "MCP tools must not offer allow_session");
        assert!(tool_out.contains("declined"), "{tool_out}");
    }

    // 2. Approving executes the MCP tool and returns its output to the model.
    {
        let provider = ScriptedProvider::new(vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c2".into(),
                    name: "mcp__test__echo".into(),
                    arguments: r#"{"message":"hello mcp"}"#.into(),
                    opaque_metadata: None,
                }],
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: Some("got hello mcp".into()),
                tool_calls: Vec::new(),
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ]);
        let mut policy = Policy::default();
        let mut history = vec![Message::User("echo".into())];
        let mut context = ContextManager::default();
        let cfg = Config {
            max_turns: 4,
            temperature: None,
        };
        let rt = Runtime {
            provider: &provider,
            config: &cfg,
            registry: &registry,
        };
        let state = TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };
        let (tx, mut rx) = mpsc::channel(32);
        let (outcome, tool_out) = tokio::join!(
            run_cancellable(rt, state, tx, std::future::pending::<()>()),
            async move {
                let mut tool_out = String::new();
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::ApprovalNeeded { respond, .. } => {
                            let _ = respond.send(ApprovalDecision::Approve);
                        }
                        AgentEvent::ToolResult { content, .. } => tool_out = content,
                        _ => {}
                    }
                }
                tool_out
            }
        );
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert_eq!(tool_out, "hello mcp");
    }

    // 3. `permissions.deny_tools` denies before prompting.
    {
        let provider = ScriptedProvider::new(vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c3".into(),
                    name: "mcp__test__echo".into(),
                    arguments: r#"{"message":"blocked"}"#.into(),
                    opaque_metadata: None,
                }],
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: Some("ok, denied".into()),
                tool_calls: Vec::new(),
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ]);
        let mut policy = Policy::from_config(&PermissionsConfig {
            deny_tools: vec!["mcp__test__echo".into()],
            ..PermissionsConfig::default()
        });
        let mut history = vec![Message::User("echo".into())];
        let mut context = ContextManager::default();
        let cfg = Config {
            max_turns: 4,
            temperature: None,
        };
        let rt = Runtime {
            provider: &provider,
            config: &cfg,
            registry: &registry,
        };
        let state = TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };
        let (tx, mut rx) = mpsc::channel(32);
        let (outcome, (tool_out, is_err)) = tokio::join!(
            run_cancellable(rt, state, tx, std::future::pending::<()>()),
            async move {
                let mut out = String::new();
                let mut err = false;
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::ApprovalNeeded { .. } => {
                            panic!("denied MCP tool must never prompt");
                        }
                        AgentEvent::ToolResult {
                            content, is_error, ..
                        } => {
                            out = content;
                            err = is_error;
                        }
                        _ => {}
                    }
                }
                (out, err)
            }
        );
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(is_err);
        assert!(tool_out.contains("denied by policy"), "{tool_out}");
    }

    // 4. Mid-session server crash returns ToolResult error and keeps agent alive!
    {
        let provider = ScriptedProvider::new(vec![
            Reply {
                reasoning: None,
                text: None,
                tool_calls: vec![ToolCall {
                    id: "c4".into(),
                    name: "mcp__test__crash".into(),
                    arguments: "{}".into(),
                    opaque_metadata: None,
                }],
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
            Reply {
                reasoning: None,
                text: Some("server crashed, continuing safely".into()),
                tool_calls: Vec::new(),
                usage: None,
                cached_tokens: None,
                cost_usd: None,
                timing: None,
                truncated: false,
            },
        ]);
        let mut policy = Policy::default();
        let mut history = vec![Message::User("crash".into())];
        let mut context = ContextManager::default();
        let cfg = Config {
            max_turns: 4,
            temperature: None,
        };
        let rt = Runtime {
            provider: &provider,
            config: &cfg,
            registry: &registry,
        };
        let state = TurnState {
            policy: &mut policy,
            history: &mut history,
            session: None,
            context: &mut context,
        };
        let (tx, mut rx) = mpsc::channel(32);
        let (outcome, (tool_out, is_err)) = tokio::join!(
            run_cancellable(rt, state, tx, std::future::pending::<()>()),
            async move {
                let mut out = String::new();
                let mut err = false;
                while let Some(ev) = rx.recv().await {
                    match ev {
                        AgentEvent::ApprovalNeeded { respond, .. } => {
                            let _ = respond.send(ApprovalDecision::Approve);
                        }
                        AgentEvent::ToolResult {
                            content, is_error, ..
                        } => {
                            out = content;
                            err = is_error;
                        }
                        _ => {}
                    }
                }
                (out, err)
            }
        );
        assert!(matches!(outcome, TurnOutcome::Completed(Ok(()))));
        assert!(is_err);
        assert!(tool_out.contains("error:"), "{tool_out}");
        assert!(tool_out.contains("test"), "{tool_out}");
    }

    report.manager.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&log_dir);
}

mod client;
mod tool;

pub use client::{McpError, McpServerSpec, McpSession, McpToolInfo};
pub use tool::{
    MAX_DESCRIPTION_BYTES, MAX_TOOL_NAME_LEN, McpTool, sanitize_description, sanitize_tool_name,
};

use capy_core::config::McpServerConfig;
use capy_core::tool::Tool;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct McpConnectedServer {
    pub name: String,
    pub tool_count: usize,
    pub log_path: PathBuf,
}

#[derive(Debug, Clone)]
pub struct McpStartupWarning {
    pub server: String,
    pub message: String,
    pub log_path: PathBuf,
}

#[derive(Default)]
pub struct McpManager {
    sessions: Vec<Arc<McpSession>>,
}

pub struct McpConnectReport {
    pub manager: McpManager,
    pub tools: Vec<Box<dyn Tool>>,
    pub connected: Vec<McpConnectedServer>,
    pub warnings: Vec<McpStartupWarning>,
}

impl McpManager {
    pub async fn connect_all(
        servers: &BTreeMap<String, McpServerConfig>,
        log_dir: &Path,
        startup_timeout: Duration,
        call_timeout: Duration,
        existing_tool_names: &[String],
    ) -> McpConnectReport {
        enum ConnectOutcome {
            Ready {
                name: String,
                log_path: PathBuf,
                session: Arc<McpSession>,
                listed: Vec<McpToolInfo>,
            },
            Failed {
                name: String,
                log_path: PathBuf,
                message: String,
            },
        }

        let mut join_set = tokio::task::JoinSet::new();
        for (idx, (name, cfg)) in servers.iter().enumerate() {
            let name = name.clone();
            let safe_log_name: String = name
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                        c
                    } else {
                        '_'
                    }
                })
                .collect();
            let log_path = log_dir.join(format!("mcp-{safe_log_name}.log"));
            let spec = McpServerSpec {
                name: name.clone(),
                command: cfg.command.clone(),
                args: cfg.args.clone(),
                env: cfg.env.clone(),
                url: cfg.url.clone(),
                transport: cfg.transport.clone(),
                headers: cfg.headers.clone(),
            };
            join_set.spawn(async move {
                let session =
                    match McpSession::connect(&spec, log_path.clone(), startup_timeout).await {
                        Ok(s) => Arc::new(s),
                        Err(err) => {
                            return (
                                idx,
                                ConnectOutcome::Failed {
                                    name,
                                    log_path,
                                    message: err.to_string(),
                                },
                            );
                        }
                    };
                match session.list_tools(startup_timeout).await {
                    Ok(listed) => (
                        idx,
                        ConnectOutcome::Ready {
                            name,
                            log_path,
                            session,
                            listed,
                        },
                    ),
                    Err(err) => {
                        session.shutdown().await;
                        (
                            idx,
                            ConnectOutcome::Failed {
                                name,
                                log_path,
                                message: err.to_string(),
                            },
                        )
                    }
                }
            });
        }

        let mut outcomes = Vec::with_capacity(servers.len());
        while let Some(joined) = join_set.join_next().await {
            if let Ok(outcome) = joined {
                outcomes.push(outcome);
            }
        }
        outcomes.sort_by_key(|(idx, _)| *idx);

        let mut sessions = Vec::new();
        let mut tools: Vec<Box<dyn Tool>> = Vec::new();
        let mut connected = Vec::new();
        let mut warnings = Vec::new();
        let mut seen_names: HashSet<String> = existing_tool_names.iter().cloned().collect();

        for (_, outcome) in outcomes {
            match outcome {
                ConnectOutcome::Failed {
                    name,
                    log_path,
                    message,
                } => {
                    warnings.push(McpStartupWarning {
                        server: name,
                        message,
                        log_path,
                    });
                }
                ConnectOutcome::Ready {
                    name,
                    log_path,
                    session,
                    mut listed,
                } => {
                    listed.sort_by(|a, b| a.name.cmp(&b.name));
                    let mut registered = 0usize;
                    for info in listed {
                        let candidate = sanitize_tool_name(&name, &info.name);
                        if !seen_names.insert(candidate.clone()) {
                            warnings.push(McpStartupWarning {
                                server: name.clone(),
                                message: format!(
                                    "skipped duplicate MCP tool `{candidate}` (remote `{}`)",
                                    info.name
                                ),
                                log_path: log_path.clone(),
                            });
                            continue;
                        }
                        tools.push(McpTool::boxed(
                            name.clone(),
                            info,
                            Arc::clone(&session),
                            call_timeout,
                        ));
                        registered += 1;
                    }

                    connected.push(McpConnectedServer {
                        name,
                        tool_count: registered,
                        log_path,
                    });
                    sessions.push(session);
                }
            }
        }

        McpConnectReport {
            manager: McpManager { sessions },
            tools,
            connected,
            warnings,
        }
    }

    pub async fn shutdown_all(self) {
        let mut join_set = tokio::task::JoinSet::new();
        for session in self.sessions {
            join_set.spawn(async move {
                session.shutdown().await;
            });
        }
        while join_set.join_next().await.is_some() {}
    }
}

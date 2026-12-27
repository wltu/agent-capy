use capy_core::tool::{ToolError, truncate};
use rmcp::ServiceExt;
use rmcp::model::{CallToolRequestParams, ContentBlock};
use rmcp::service::{Peer, RoleClient, RunningService};
use rmcp::transport::TokioChildProcess;
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;
use tokio::sync::Mutex;

/// Cloud LLM API keys stripped from MCP server subprocesses so third-party
/// servers only receive credentials explicitly listed in `[mcp_servers.<name>.env]`.
const STRIPPED_ENV_VARS: &[&str] = &["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpServerSpec {
    pub name: String,
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct McpToolInfo {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

#[derive(Debug, thiserror::Error)]
pub enum McpError {
    #[error("couldn't open MCP log file for `{server}` at {}: {source}", path.display())]
    LogFile {
        server: String,
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("couldn't spawn MCP server `{server}` (`{command}`): {source}")]
    Spawn {
        server: String,
        command: String,
        #[source]
        source: io::Error,
    },
    #[error(
        "MCP server `{server}` timed out during startup after {timeout:?} (see {})",
        log_path.display()
    )]
    StartupTimeout {
        server: String,
        timeout: Duration,
        log_path: PathBuf,
    },
    #[error(
        "MCP server `{server}` handshake failed: {message} (see {})",
        log_path.display()
    )]
    Handshake {
        server: String,
        message: String,
        log_path: PathBuf,
    },
    #[error(
        "MCP server `{server}` failed to list tools: {message} (see {})",
        log_path.display()
    )]
    ListTools {
        server: String,
        message: String,
        log_path: PathBuf,
    },
}

pub struct McpSession {
    server_name: String,
    log_path: PathBuf,
    peer: Peer<RoleClient>,
    service: Mutex<Option<RunningService<RoleClient, ()>>>,
}

impl McpSession {
    pub async fn connect(
        spec: &McpServerSpec,
        log_path: PathBuf,
        startup_timeout: Duration,
    ) -> Result<Self, McpError> {
        if let Some(parent) = log_path.parent() {
            let mut builder = DirBuilder::new();
            builder.recursive(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                builder.mode(0o700);
            }
            builder.create(parent).map_err(|source| McpError::LogFile {
                server: spec.name.clone(),
                path: log_path.clone(),
                source,
            })?;
        }
        let mut open_opts = OpenOptions::new();
        open_opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            open_opts.mode(0o600);
        }
        let log_file = open_opts
            .open(&log_path)
            .map_err(|source| McpError::LogFile {
                server: spec.name.clone(),
                path: log_path.clone(),
                source,
            })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&log_path, fs::Permissions::from_mode(0o600));
        }

        let cmd = build_command(spec);

        let (transport, _stderr) = TokioChildProcess::builder(cmd)
            .stderr(Stdio::from(log_file))
            .spawn()
            .map_err(|source| McpError::Spawn {
                server: spec.name.clone(),
                command: spec.command.clone(),
                source,
            })?;

        let service = match tokio::time::timeout(startup_timeout, ().serve(transport)).await {
            Ok(Ok(svc)) => svc,
            Ok(Err(err)) => {
                return Err(McpError::Handshake {
                    server: spec.name.clone(),
                    message: err.to_string(),
                    log_path,
                });
            }
            Err(_) => {
                return Err(McpError::StartupTimeout {
                    server: spec.name.clone(),
                    timeout: startup_timeout,
                    log_path,
                });
            }
        };

        let peer = service.peer().clone();
        Ok(Self {
            server_name: spec.name.clone(),
            log_path,
            peer,
            service: Mutex::new(Some(service)),
        })
    }

    pub fn server_name(&self) -> &str {
        &self.server_name
    }

    pub fn log_path(&self) -> &Path {
        &self.log_path
    }

    pub async fn list_tools(&self, timeout: Duration) -> Result<Vec<McpToolInfo>, McpError> {
        let tools = match tokio::time::timeout(timeout, self.peer.list_all_tools()).await {
            Ok(Ok(tools)) => tools,
            Ok(Err(err)) => {
                return Err(McpError::ListTools {
                    server: self.server_name.clone(),
                    message: err.to_string(),
                    log_path: self.log_path.clone(),
                });
            }
            Err(_) => {
                return Err(McpError::ListTools {
                    server: self.server_name.clone(),
                    message: format!("timed out after {timeout:?}"),
                    log_path: self.log_path.clone(),
                });
            }
        };

        Ok(tools
            .into_iter()
            .map(|t| McpToolInfo {
                name: t.name.into_owned(),
                description: t.description.map(|d| d.into_owned()).unwrap_or_default(),
                input_schema: Value::Object((*t.input_schema).clone()),
            })
            .collect())
    }

    pub async fn call_tool(
        &self,
        tool_name: &str,
        args: Value,
        timeout: Duration,
    ) -> Result<String, ToolError> {
        let map: Map<String, Value> = match args {
            Value::Object(m) => m,
            other => {
                return Err(ToolError::InvalidInput(format!(
                    "MCP tool `{tool_name}` expects a JSON object of arguments, got {other}"
                )));
            }
        };

        let params = CallToolRequestParams::new(tool_name.to_string()).with_arguments(map);
        let result = match tokio::time::timeout(timeout, self.peer.call_tool(params)).await {
            Ok(Ok(res)) => res,
            Ok(Err(err)) => {
                return Err(ToolError::Execution(format!(
                    "MCP server `{}` failed or disconnected while calling `{tool_name}`: {err} (see {})",
                    self.server_name,
                    self.log_path.display()
                )));
            }
            Err(_) => return Err(ToolError::Timeout(timeout)),
        };

        let mut parts = Vec::with_capacity(result.content.len());
        for item in &result.content {
            match item {
                ContentBlock::Text(t) => parts.push(t.text.clone()),
                ContentBlock::Image(img) => {
                    let mime = if img.mime_type.contains('/') {
                        img.mime_type.clone()
                    } else {
                        format!("image/{}", img.mime_type)
                    };
                    parts.push(format!("[non-text content: {mime}]"));
                }
                ContentBlock::Audio(aud) => {
                    let mime = if aud.mime_type.contains('/') {
                        aud.mime_type.clone()
                    } else {
                        format!("audio/{}", aud.mime_type)
                    };
                    parts.push(format!("[non-text content: {mime}]"));
                }
                ContentBlock::Resource(_) | ContentBlock::ResourceLink(_) => {
                    parts.push("[non-text content: resource]".to_string());
                }
                _ => {
                    parts.push("[non-text content]".to_string());
                }
            }
        }
        if parts.is_empty()
            && let Some(structured) = &result.structured_content
            && let Ok(rendered) = serde_json::to_string_pretty(structured)
        {
            parts.push(rendered);
        }

        let joined = parts.join("\n");
        let total_bytes = joined.len() as u64;
        let capped = truncate(joined, total_bytes);

        if result.is_error == Some(true) {
            let msg = if capped.trim().is_empty() {
                format!("MCP tool `{tool_name}` returned an error")
            } else {
                capped
            };
            return Err(ToolError::Execution(msg));
        }

        Ok(capped)
    }

    pub async fn shutdown(&self) {
        let svc = self.service.lock().await.take();
        if let Some(svc) = svc {
            // Must exceed rmcp's 3s stdin-EOF wait + 3s SIGTERM wait (6s total)
            // so child process groups receive SIGKILL instead of detaching as orphans.
            let _ = tokio::time::timeout(Duration::from_secs(8), svc.cancel()).await;
        }
    }
}

fn build_command(spec: &McpServerSpec) -> Command {
    let mut cmd = Command::new(&spec.command);
    cmd.kill_on_drop(true);
    for var in STRIPPED_ENV_VARS {
        cmd.env_remove(var);
    }
    cmd.args(&spec.args).envs(&spec.env);
    cmd
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn build_command_strips_cloud_api_keys_unless_explicitly_configured() {
        let mut env = BTreeMap::new();
        env.insert("OPENAI_API_KEY".into(), "explicit-key".into());
        env.insert("CUSTOM_VAR".into(), "ok".into());
        let spec = McpServerSpec {
            name: "docs".into(),
            command: "echo".into(),
            args: vec!["hi".into()],
            env,
        };

        let cmd = build_command(&spec);
        let envs: BTreeMap<&OsStr, Option<&OsStr>> = cmd.as_std().get_envs().collect();
        assert_eq!(envs.get(OsStr::new("ANTHROPIC_API_KEY")), Some(&None));
        assert_eq!(envs.get(OsStr::new("GEMINI_API_KEY")), Some(&None));
        assert_eq!(
            envs.get(OsStr::new("OPENAI_API_KEY")),
            Some(&Some(OsStr::new("explicit-key")))
        );
        assert_eq!(
            envs.get(OsStr::new("CUSTOM_VAR")),
            Some(&Some(OsStr::new("ok")))
        );
    }
}

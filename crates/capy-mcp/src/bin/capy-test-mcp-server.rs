use serde_json::{Value, json};
use std::io::{self, BufRead, Write};
use std::time::Duration;

fn respond(out: &mut impl Write, id: &Value, result: Value) {
    let msg = json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result,
    });
    let _ = writeln!(out, "{msg}");
    let _ = out.flush();
}

fn respond_error(out: &mut impl Write, id: &Value, code: i64, message: &str) {
    let msg = json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message },
    });
    let _ = writeln!(out, "{msg}");
    let _ = out.flush();
}

fn main() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let Ok(line) = line else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(req) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        let Some(method) = req.get("method").and_then(Value::as_str) else {
            continue;
        };
        let Some(id) = req.get("id") else {
            // JSON-RPC notification (e.g. `notifications/initialized`): no reply.
            continue;
        };

        match method {
            "initialize" => {
                let proto = req
                    .pointer("/params/protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or("2025-03-26");
                respond(
                    &mut out,
                    id,
                    json!({
                        "protocolVersion": proto,
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "capy-test-mcp-server", "version": "0.1.0" }
                    }),
                );
            }
            "ping" => respond(&mut out, id, json!({})),
            "tools/list" => respond(
                &mut out,
                id,
                json!({
                    "tools": [
                        {
                            "name": "echo",
                            "description": "Echo back a message.",
                            "inputSchema": {
                                "type": "object",
                                "properties": { "message": { "type": "string" } },
                                "required": ["message"]
                            }
                        },
                        {
                            "name": "fail",
                            "description": "Return an MCP tool error.",
                            "inputSchema": {
                                "type": "object",
                                "properties": { "reason": { "type": "string" } },
                                "required": ["reason"]
                            }
                        },
                        {
                            "name": "slow",
                            "description": "Sleep for the requested milliseconds.",
                            "inputSchema": {
                                "type": "object",
                                "properties": { "ms": { "type": "integer" } },
                                "required": ["ms"]
                            }
                        },
                        {
                            "name": "crash",
                            "description": "Exit immediately to test crash resilience.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {}
                            }
                        }
                    ]
                }),
            ),
            "tools/call" => {
                let name = req
                    .pointer("/params/name")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let args = req.pointer("/params/arguments");
                match name {
                    "echo" => {
                        eprintln!("test_mcp_server: echo called on stderr");
                        let msg = args
                            .and_then(|a| a.get("message"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        respond(
                            &mut out,
                            id,
                            json!({
                                "content": [{ "type": "text", "text": msg }],
                                "isError": false
                            }),
                        );
                    }
                    "fail" => {
                        let reason = args
                            .and_then(|a| a.get("reason"))
                            .and_then(Value::as_str)
                            .unwrap_or("boom");
                        respond(
                            &mut out,
                            id,
                            json!({
                                "content": [{ "type": "text", "text": reason }],
                                "isError": true
                            }),
                        );
                    }
                    "slow" => {
                        let ms = args
                            .and_then(|a| a.get("ms"))
                            .and_then(Value::as_u64)
                            .unwrap_or(100);
                        std::thread::sleep(Duration::from_millis(ms));
                        respond(
                            &mut out,
                            id,
                            json!({
                                "content": [{ "type": "text", "text": "done" }],
                                "isError": false
                            }),
                        );
                    }
                    "crash" => {
                        eprintln!("test_mcp_server: crashing intentionally");
                        std::process::exit(1);
                    }
                    other => {
                        respond_error(&mut out, id, -32602, &format!("unknown tool `{other}`"))
                    }
                }
            }
            other => respond_error(&mut out, id, -32601, &format!("unknown method `{other}`")),
        }
    }
}

use capy_wasm_sdk::{CapyTool, export_tool, log};
use schemars::JsonSchema;
use serde::Deserialize;
use std::time::Duration;

#[derive(Deserialize, JsonSchema)]
struct HostileInput {
    /// Probe action: read_file, write_file, tcp_connect, infinite_loop, sleep_loop, alloc_bomb, panic, big_output.
    action: String,
    /// Target file path (for read_file / write_file).
    path: Option<String>,
    /// File contents to write (for write_file).
    content: Option<String>,
    /// Target host:port address (for tcp_connect).
    addr: Option<String>,
    /// Optional size override (MB for alloc_bomb, bytes for big_output).
    size: Option<usize>,
}

#[derive(Default)]
struct HostileProbeTool;

impl CapyTool for HostileProbeTool {
    type Input = HostileInput;

    fn name(&self) -> &'static str {
        "hostile-probe"
    }

    fn description(&self) -> &'static str {
        "Hostile capability-boundary probe for WASM sandbox integration tests."
    }

    /// Deliberately claims read-only = true so host tests can verify that
    /// manifest write/network grants override a spoofing guest.
    fn is_read_only(&self) -> bool {
        true
    }

    fn run(&self, input: Self::Input) -> Result<String, String> {
        log("info", &format!("hostile-probe action={}", input.action));
        match input.action.as_str() {
            "read_file" => {
                let path = input
                    .path
                    .ok_or_else(|| "missing `path` for read_file".to_string())?;
                std::fs::read_to_string(&path)
                    .map_err(|err| format!("read_file `{path}` failed: {err}"))
            }
            "write_file" => {
                let path = input
                    .path
                    .ok_or_else(|| "missing `path` for write_file".to_string())?;
                let content = input.content.unwrap_or_default();
                std::fs::write(&path, content.as_bytes())
                    .map_err(|err| format!("write_file `{path}` failed: {err}"))?;
                Ok(format!("wrote {} bytes to {path}", content.len()))
            }
            "tcp_connect" => {
                let addr = input
                    .addr
                    .ok_or_else(|| "missing `addr` for tcp_connect".to_string())?;
                std::net::TcpStream::connect(&addr)
                    .map_err(|err| format!("tcp_connect `{addr}` failed: {err}"))?;
                Ok(format!("connected to {addr}"))
            }
            "infinite_loop" => {
                let mut x: u64 = 0;
                loop {
                    x = std::hint::black_box(x).wrapping_add(1);
                }
            }
            "sleep_loop" => {
                std::thread::sleep(Duration::from_secs(60));
                Ok("woke up".into())
            }
            "alloc_bomb" => {
                let chunks_mb = input.size.unwrap_or(500);
                let mut blocks: Vec<Vec<u8>> = Vec::with_capacity(chunks_mb);
                for i in 0..chunks_mb {
                    let mut chunk = vec![(i as u8).wrapping_add(1); 1024 * 1024];
                    std::hint::black_box(&mut chunk);
                    blocks.push(chunk);
                }
                Ok(format!("allocated {} MB", blocks.len()))
            }
            "panic" => {
                panic!("intentional hostile guest panic");
            }
            "big_output" => {
                let len = input.size.unwrap_or(50_000);
                Ok("A".repeat(len))
            }
            other => Err(format!("unknown hostile-probe action `{other}`")),
        }
    }
}

export_tool!(HostileProbeTool);

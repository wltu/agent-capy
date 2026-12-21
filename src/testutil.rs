use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub(crate) struct TempDir {
    pub(crate) root: PathBuf,
}

impl TempDir {
    pub(crate) fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!("capy_{name}_{}_{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        Self { root }
    }

    #[allow(dead_code)]
    pub(crate) fn write(&self, rel: &str, contents: &str) -> PathBuf {
        let p = self.root.join(rel);
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(&p, contents).unwrap();
        p
    }

    pub(crate) fn mkdir(&self, rel: &str) -> PathBuf {
        let p = self.root.join(rel);
        std::fs::create_dir_all(&p).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

pub(crate) type Seen = Arc<Mutex<Vec<Value>>>;

// A fake Ollama: answers each request with the next canned (status, body)
// (the last one repeats forever) and records every request body it received.
// 200 JSON `{ choices: [{ message: ... }] }` replies are converted to SSE automatically.
pub(crate) async fn fake_ollama(replies: Vec<(u16, String)>) -> (String, Seen) {
    let stream_replies = replies
        .into_iter()
        .map(|(status, body)| {
            if status == 200 {
                let sse = json_reply_to_sse(&body).unwrap_or(body);
                (status, "text/event-stream", vec![sse.into_bytes()])
            } else {
                (status, "application/json", vec![body.into_bytes()])
            }
        })
        .collect();
    fake_ollama_stream(stream_replies).await
}

fn json_reply_to_sse(body: &str) -> Option<String> {
    let v: Value = serde_json::from_str(body).ok()?;
    let msg = v.get("choices")?.as_array()?.first()?.get("message")?;
    let mut sse = String::new();
    if let Some(r) = msg.get("reasoning").and_then(Value::as_str)
        && !r.is_empty()
    {
        sse.push_str(&format!(
            "data: {}\n\n",
            json!({ "choices": [{ "delta": { "reasoning": r } }] })
        ));
    }
    if let Some(c) = msg.get("content").and_then(Value::as_str)
        && !c.is_empty()
    {
        sse.push_str(&format!(
            "data: {}\n\n",
            json!({ "choices": [{ "delta": { "content": c } }] })
        ));
    }
    let mut has_tools = false;
    if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
        has_tools = !calls.is_empty();
        for (idx, call) in calls.iter().enumerate() {
            sse.push_str(&format!(
                "data: {}\n\n",
                json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": idx,
                                "id": call.get("id").and_then(Value::as_str).unwrap_or(""),
                                "type": "function",
                                "function": call.get("function").cloned().unwrap_or(Value::Null),
                            }]
                        }
                    }]
                })
            ));
        }
    }
    let finish = if has_tools { "tool_calls" } else { "stop" };
    sse.push_str(&format!(
        "data: {}\n\n",
        json!({ "choices": [{ "delta": {}, "finish_reason": finish }] })
    ));
    if let Some(usage) = v.get("usage") {
        sse.push_str(&format!(
            "data: {}\n\n",
            json!({ "choices": [], "usage": usage })
        ));
    }
    sse.push_str("data: [DONE]\n");
    Some(sse)
}

// A streaming fake Ollama: answers each request with `(status, content_type, chunks)`,
// writing and flushing each chunk separately so tests can split lines/UTF-8 across
// TCP writes or close the socket early to simulate a dropped connection.
pub(crate) async fn fake_ollama_stream(
    replies: Vec<(u16, &'static str, Vec<Vec<u8>>)>,
) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/chat/completions", listener.local_addr().unwrap());
    let seen: Seen = Arc::default();
    let log = seen.clone();
    tokio::spawn(async move {
        for i in 0..usize::MAX {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let request = read_json(&mut sock).await; // lock after the await, not across it
            log.lock().unwrap().push(request);
            let (status, content_type, chunks) = &replies[i.min(replies.len() - 1)];
            let _ = write_response(&mut sock, *status, content_type, chunks).await;
        }
    });
    (url, seen)
}

async fn write_response(
    sock: &mut TcpStream,
    status: u16,
    content_type: &str,
    chunks: &[Vec<u8>],
) -> bool {
    let head = format!(
        "HTTP/1.1 {status} Fake\r\nContent-Type: {content_type}\r\n\
         Cache-Control: no-cache\r\nConnection: close\r\n\r\n"
    );
    if sock.write_all(head.as_bytes()).await.is_err() {
        return false;
    }
    for chunk in chunks {
        if sock.write_all(chunk).await.is_err() || sock.flush().await.is_err() {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone)]
pub(crate) struct CapturedRequest {
    pub(crate) target: String,
    pub(crate) headers: std::collections::BTreeMap<String, String>,
    pub(crate) body: Value,
}

pub(crate) type CapturedRequests = Arc<Mutex<Vec<CapturedRequest>>>;

// A streaming fake HTTP server returning `(base_url, captured_requests)` so provider
// tests can verify exact URL paths, auth headers, and JSON payloads.
pub(crate) async fn fake_http_stream(
    replies: Vec<(u16, &'static str, Vec<Vec<u8>>)>,
) -> (String, CapturedRequests) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let seen: CapturedRequests = Arc::default();
    let log = seen.clone();
    tokio::spawn(async move {
        for i in 0..usize::MAX {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let request = read_http_request(&mut sock).await;
            log.lock().unwrap().push(request);
            let (status, content_type, chunks) = &replies[i.min(replies.len() - 1)];
            let _ = write_response(&mut sock, *status, content_type, chunks).await;
        }
    });
    (base_url, seen)
}

// Reads one HTTP request and returns its target path, lowercase headers, and JSON body.
async fn read_http_request(sock: &mut TcpStream) -> CapturedRequest {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = sock.read(&mut chunk).await.unwrap();
        assert!(n > 0, "client closed before sending a full request");
        buf.extend_from_slice(&chunk[..n]);
        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&buf[..end]).into_owned();
        let mut lines = head.lines();
        let request_line = lines.next().unwrap_or("");
        let target = request_line
            .split_whitespace()
            .nth(1)
            .unwrap_or("")
            .to_string();
        let mut headers = std::collections::BTreeMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let len: usize = headers
            .get("content-length")
            .map_or(0, |v| v.parse().unwrap());
        let body_start = end + 4;
        if buf.len() >= body_start + len {
            let body = serde_json::from_slice(&buf[body_start..body_start + len]).unwrap();
            return CapturedRequest {
                target,
                headers,
                body,
            };
        }
    }
}

// Reads one HTTP request and returns its JSON body.
async fn read_json(sock: &mut TcpStream) -> Value {
    read_http_request(sock).await.body
}

// A streaming fake Ollama that sends the first reply's chunks, holds the socket open
// until the client disconnects (or `hold` elapses), and serves subsequent replies normally.
pub(crate) async fn fake_ollama_stream_hold(
    first_chunks: Vec<Vec<u8>>,
    hold: std::time::Duration,
    follow_up: Vec<(u16, &'static str, Vec<Vec<u8>>)>,
) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/chat/completions", listener.local_addr().unwrap());
    let seen: Seen = Arc::default();
    let log = seen.clone();
    tokio::spawn(async move {
        for i in 0..usize::MAX {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            let request = read_json(&mut sock).await;
            log.lock().unwrap().push(request);
            if i == 0 {
                if write_response(&mut sock, 200, "text/event-stream", &first_chunks).await {
                    let mut sink = [0u8; 1];
                    let _ = tokio::time::timeout(hold, sock.read(&mut sink)).await;
                }
            } else {
                let (status, content_type, chunks) = &follow_up[(i - 1).min(follow_up.len() - 1)];
                let _ = write_response(&mut sock, *status, content_type, chunks).await;
            }
        }
    });
    (url, seen)
}

pub(crate) fn text_reply(text: &str) -> Value {
    json!({ "choices": [{ "message": { "role": "assistant", "content": text } }] })
}

pub(crate) fn tool_reply(calls: &[(&str, &str, Value)]) -> Value {
    let calls: Vec<Value> = calls
        .iter()
        .map(|(id, name, args)| {
            json!({ "id": id, "type": "function",
                    "function": { "name": name, "arguments": args.to_string() } })
        })
        .collect();
    json!({ "choices": [{ "message": { "role": "assistant", "content": "", "tool_calls": calls } }] })
}

use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub(crate) type Seen = Arc<Mutex<Vec<Value>>>;

// A fake Ollama: answers each request with the next canned (status, body)
// (the last one repeats forever) and records every request body it received.
pub(crate) async fn fake_ollama(replies: Vec<(u16, String)>) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/chat/completions", listener.local_addr().unwrap());
    let seen: Seen = Arc::default();
    let log = seen.clone();
    tokio::spawn(async move {
        for i in 0..usize::MAX {
            let (mut sock, _) = listener.accept().await.unwrap();
            let request = read_json(&mut sock).await; // lock after the await, not across it
            log.lock().unwrap().push(request);
            let (status, body) = &replies[i.min(replies.len() - 1)];
            let resp = format!(
                "HTTP/1.1 {status} Fake\r\nContent-Type: application/json\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).await.unwrap();
        }
    });
    (url, seen)
}

// Reads one HTTP request and returns its JSON body.
async fn read_json(sock: &mut TcpStream) -> Value {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        let n = sock.read(&mut chunk).await.unwrap();
        assert!(n > 0, "client closed before sending a full request");
        buf.extend_from_slice(&chunk[..n]);
        let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&buf[..end]).to_lowercase();
        let len: usize = head
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .map_or(0, |v| v.trim().parse().unwrap());
        let body = end + 4;
        if buf.len() >= body + len {
            return serde_json::from_slice(&buf[body..body + len]).unwrap();
        }
    }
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

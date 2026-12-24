use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};

pub(crate) type Seen = Arc<Mutex<Vec<Value>>>;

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
            let request = read_http_request(&mut sock).await.body;
            log.lock().unwrap().push(request);
            let (status, content_type, chunks) = &replies[i.min(replies.len() - 1)];
            let _ = write_response(&mut sock, *status, content_type, chunks).await;
        }
    });
    (url, seen)
}

#[allow(dead_code)] // used when openai, anthropic, or gemini features are enabled
#[derive(Debug, Clone)]
pub(crate) struct CapturedRequest {
    pub(crate) target: String,
    pub(crate) headers: BTreeMap<String, String>,
    pub(crate) body: Value,
}

#[allow(dead_code)]
pub(crate) type CapturedRequests = Arc<Mutex<Vec<CapturedRequest>>>;

#[allow(dead_code)]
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
        let mut headers = BTreeMap::new();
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

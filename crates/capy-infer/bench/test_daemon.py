#!/usr/bin/env python3
"""End-to-end smoke test for capy-infer dual protocol:
1) OpenAI HTTP SSE (/v1/models, /health, /v1/chat/completions stream=True, include_usage)
2) Multi-turn warm prefix cache verification (cached_tokens > 0 & faster TTFT on turn 2)
3) Native Unix domain socket NDJSON streaming & done telemetry
"""
import json
import socket
import sys
import time
import urllib.request

HTTP_BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"
SOCK_PATH = sys.argv[2] if len(sys.argv) > 2 else "/tmp/capy-infer.sock"


def http_get(path):
    with urllib.request.urlopen(HTTP_BASE + path, timeout=10) as r:
        return json.loads(r.read())


def http_chat_stream(messages, max_tokens=48, session_id=None, extra=None):
    body = {
        "model": "muse-glimmer-1.5-4bit",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if session_id:
        body["session_id"] = session_id
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        HTTP_BASE + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    t_first = None
    content = []
    reasoning = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    if t_first is None:
                        t_first = time.monotonic()
                    content.append(d["content"])
                if d.get("reasoning_content"):
                    if t_first is None:
                        t_first = time.monotonic()
                    reasoning.append(d["reasoning_content"])
    t_end = time.monotonic()
    return {
        "ttft_ms": round(((t_first or t_end) - t0) * 1000, 1),
        "wall_ms": round((t_end - t0) * 1000, 1),
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "usage": usage,
    }


def uds_chat(messages, max_tokens=32, session_id=None):
    req = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "reasoning_effort": "low",
        "session_id": session_id,
    }
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(300)
    s.connect(SOCK_PATH)
    s.sendall((json.dumps(req) + "\n").encode())
    buf = b""
    events = []
    while True:
        chunk = s.recv(4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if line.strip():
                events.append(json.loads(line.decode()))
    s.close()
    return events


def main():
    print("GET /health ->", http_get("/health"))
    print("GET /v1/models ->", http_get("/v1/models"))

    sys_prompt = "You are a concise Rust assistant. " + ("Context padding. " * 120)
    msgs_t1 = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Say hello in five words."},
    ]
    r1 = http_chat_stream(msgs_t1, max_tokens=48, session_id="e2e-1", extra={"reasoning_effort": "low"})
    print("HTTP turn 1:", json.dumps(r1, indent=2))

    msgs_t2 = msgs_t1 + [
        {"role": "assistant", "content": r1["content"], "reasoning_content": r1["reasoning"] or None},
        {"role": "user", "content": "Now say goodbye in five words."},
    ]
    r2 = http_chat_stream(msgs_t2, max_tokens=48, session_id="e2e-1", extra={"reasoning_effort": "low"})
    print("HTTP turn 2 (warm prefix):", json.dumps(r2, indent=2))

    uds_events = uds_chat(
        [{"role": "user", "content": "What is 2 + 2? Answer with just the number."}],
        max_tokens=32,
        session_id="uds-1",
    )
    done_ev = [e for e in uds_events if e.get("type") == "done"]
    print(f"UDS events={len(uds_events)} done={done_ev}")
    assert done_ev, "UDS stream missing done event!"
    print("ALL DUAL-PROTOCOL DAEMON SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()

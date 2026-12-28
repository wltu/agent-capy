#!/usr/bin/env python3
"""Benchmark Lever 6 (Interleaved Chunked Prefill):
Runs an active streaming decode request (Stream A, 160 tokens) while firing a cold ~8K-token
request (Stream B) 0.5s after Stream A begins decoding. Measures Stream A's inter-token latency
(median, p95, max stall ms) and Stream B's TTFT / prefill tok/s."""
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

URL = os.environ.get("CAPY_INFER_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL = os.environ.get("CAPY_INFER_MODEL", "muse-glimmer-1.5-4bit")


def stream_decode(results: dict, started_evt: threading.Event):
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed step-by-step explanation of how Raft consensus works in distributed systems.",
            }
        ],
        "max_tokens": 160,
        "temperature": 0.0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    chunk_times = []
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    now = time.monotonic()
                    chunk_times.append(now)
                    if len(chunk_times) == 5:
                        started_evt.set()
            if ev.get("usage"):
                results["usage"] = ev["usage"]
    gaps_ms = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0
        for i in range(1, len(chunk_times))
    ]
    gaps_sorted = sorted(gaps_ms)
    results["chunks"] = len(chunk_times)
    results["wall_s"] = round(time.monotonic() - t0, 3)
    results["median_gap_ms"] = round(statistics.median(gaps_sorted), 1) if gaps_sorted else 0.0
    results["p95_gap_ms"] = (
        round(gaps_sorted[int(0.95 * (len(gaps_sorted) - 1))], 1) if gaps_sorted else 0.0
    )
    results["max_stall_ms"] = round(max(gaps_sorted), 1) if gaps_sorted else 0.0


def cold_long_prefill(results: dict, started_evt: threading.Event):
    started_evt.wait(timeout=30)
    # Unique ~6K-token prompt (defeats RadixCache so it must cold-prefill)
    nonce = time.time_ns()
    filler = " ".join(
        f"entry_{i}_token_alpha_beta_gamma_delta_epsilon_zeta_eta" for i in range(520)
    )
    prompt = f"[cold-{nonce}] {filler}\n\nReply with the single word: acknowledged."
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 16,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        d = json.loads(resp.read().decode())
    results["wall_s"] = round(time.monotonic() - t0, 3)
    results["prompt_tokens"] = d.get("usage", {}).get("prompt_tokens", 0)
    results["cached_tokens"] = (
        d.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
    )
    results["prefill_ms"] = round(d.get("timings", {}).get("prompt_eval_ms", 0.0), 1)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    started = threading.Event()
    res_a, res_b = {}, {}
    errors = []

    def run_checked(fn, *args):
        try:
            fn(*args)
        except Exception as exc:
            errors.append(exc)
            started.set()

    ta = threading.Thread(target=run_checked, args=(stream_decode, res_a, started))
    tb = threading.Thread(target=run_checked, args=(cold_long_prefill, res_b, started))
    ta.start()
    tb.start()
    ta.join()
    tb.join()
    if errors:
        raise errors[0]
    print(
        f"[{tag}] Stream A (decode): chunks={res_a.get('chunks')} wall={res_a.get('wall_s')}s "
        f"| median_gap={res_a.get('median_gap_ms')}ms p95={res_a.get('p95_gap_ms')}ms "
        f"MAX_STALL={res_a.get('max_stall_ms')}ms"
    )
    print(
        f"[{tag}] Stream B (cold {res_b.get('prompt_tokens')}tok prefill): "
        f"wall={res_b.get('wall_s')}s prefill_ms={res_b.get('prefill_ms')}ms cached={res_b.get('cached_tokens')}"
    )


if __name__ == "__main__":
    main()

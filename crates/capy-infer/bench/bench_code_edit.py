#!/usr/bin/env python3
"""Benchmark coding-edit / refactoring prompts (temp=0.0) to measure lossless N-gram
and DFlash-2 speculative decoding speedup and exact greedy output parity."""
import json
import os
import sys
import time
import urllib.request

URL = os.environ.get("CAPY_INFER_URL", "http://127.0.0.1:8080/v1/chat/completions")
MODEL = os.environ.get("CAPY_INFER_MODEL", "muse-glimmer-1.5-4bit")

RUST_SNIPPET = """
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct CacheEntry<V> {
    pub value: V,
    pub inserted_at: Instant,
    pub last_accessed: Instant,
    pub hit_count: u64,
}

pub struct TtlLruCache<K, V> {
    capacity: usize,
    ttl: Duration,
    entries: HashMap<K, CacheEntry<V>>,
}

impl<K: Eq + std::hash::Hash + Clone, V: Clone> TtlLruCache<K, V> {
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            capacity: capacity.max(1),
            ttl,
            entries: HashMap::new(),
        }
    }

    pub fn get(&mut self, key: &K) -> Option<V> {
        let now = Instant::now();
        if let Some(entry) = self.entries.get_mut(key) {
            if now.duration_since(entry.inserted_at) > self.ttl {
                self.entries.remove(key);
                return None;
            }
            entry.last_accessed = now;
            entry.hit_count += 1;
            return Some(entry.value.clone());
        }
        None
    }

    pub fn insert(&mut self, key: K, value: V) {
        let now = Instant::now();
        if self.entries.len() >= self.capacity && !self.entries.contains_key(&key) {
            if let Some(oldest_key) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.last_accessed)
                .map(|(k, _)| k.clone())
            {
                self.entries.remove(&oldest_key);
            }
        }
        self.entries.insert(
            key,
            CacheEntry {
                value,
                inserted_at: now,
                last_accessed: now,
                hit_count: 0,
            },
        );
    }
}
""".strip()

PROMPTS = [
    (
        "rust_refactor",
        f"Here is a Rust module:\n```rust\n{RUST_SNIPPET}\n```\n\n"
        "Rewrite the ENTIRE module verbatim, adding a `pub fn remove(&mut self, key: &K) -> Option<V>` "
        "method and a `pub fn len(&self) -> usize` method. Keep all existing structs, fields, derives, "
        "and methods identical. Output ONLY the complete Rust code block.",
    ),
    (
        "json_summary",
        f"Analyze this Rust code:\n```rust\n{RUST_SNIPPET}\n```\n\n"
        "List every struct, field, and method name verbatim in a clean markdown table.",
    ),
]


def call_once(prompt: str, max_tokens: int = 384):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode())
    wall_s = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "wall_s": round(wall_s, 3),
        "completion_tokens": usage.get("completion_tokens", 0),
        "decode_ms": round(timings.get("decode_ms", 0.0), 1),
        "decode_tok_s": round(timings.get("decode_tok_s", 0.0), 2),
        "spec_drafted": timings.get("spec_drafted", 0),
        "spec_accepted": timings.get("spec_accepted", 0),
        "content": content,
    }


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "run"
    out_path = sys.argv[2] if len(sys.argv) > 2 else None
    results = {}
    for name, prompt in PROMPTS:
        r = call_once(prompt)
        acc_rate = (
            100.0 * r["spec_accepted"] / r["spec_drafted"]
            if r["spec_drafted"] > 0
            else 0.0
        )
        print(
            f"[{tag}] {name:14s}: {r['completion_tokens']:3d} tok in {r['decode_ms']:7.1f} ms "
            f"= {r['decode_tok_s']:6.2f} tok/s | spec={r['spec_accepted']}/{r['spec_drafted']} ({acc_rate:.1f}%)"
        )
        results[name] = r
    if out_path:
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

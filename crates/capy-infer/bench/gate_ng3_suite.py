#!/usr/bin/env python3
"""Gate NG3 functional & agentic workload benchmark suite:
1) Live llguidance tool-calling suite (5 tool-use prompts -> malformed rate & mask latency)
2) Live llguidance JSON Schema response_format with thinking enabled
3) 4-way forked parallel attempts sharing a ~3K-token coding prefix (Radix + Batching)
4) Optional disk KV save/resume benchmark (`--mode save` / `--mode resume`)
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_s": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace target text in a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
]

TOOL_PROMPTS = [
    "Read lines 1 to 40 of src/main.rs using read_file.",
    "Run `cargo test` with timeout_s 60 using run_command.",
    "Read Cargo.toml using read_file.",
    "Edit src/lib.rs to replace `foo` with `bar` using edit_file.",
    "Run `git status` using run_command.",
]

SHARED_CODE_CONTEXT = (
    "You are a senior Rust systems engineer working on a local MLX inference daemon.\n"
    + "\n".join(
        f"// Module section {i}: implements sliding-window attention, RadixAttention block sharing, "
        f"unified-memory LRU eviction, and safetensors KV serialization for layer {i % 52}."
        for i in range(130)
    )
)


def post_chat(base_url, model, body, timeout=300):
    payload = {"model": model, "stream": False, **body}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return data, (time.monotonic() - t0) * 1000.0


def run_tool_suite(base_url, model):
    valid = 0
    malformed = 0
    details = []
    valid_names = {t["function"]["name"] for t in TOOLS}

    for prompt in TOOL_PROMPTS:
        resp, wall_ms = post_chat(
            base_url,
            model,
            {
                "messages": [{"role": "user", "content": prompt}],
                "tools": TOOLS,
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning_effort": "low",
            },
        )
        msg = resp["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        ok = False
        if tcs:
            tc = tcs[0]
            fn = tc.get("function", {})
            name = fn.get("name")
            try:
                args = json.loads(fn.get("arguments", "{}"))
            except Exception:
                args = None
            req_fields = next(
                (t["function"]["parameters"]["required"] for t in TOOLS if t["function"]["name"] == name),
                None,
            )
            if name in valid_names and isinstance(args, dict) and req_fields is not None:
                if all(k in args for k in req_fields):
                    ok = True
        if ok:
            valid += 1
        else:
            malformed += 1
        details.append(
            {
                "prompt": prompt,
                "ok": ok,
                "tool_calls": tcs,
                "timings": resp.get("timings"),
                "wall_ms": round(wall_ms, 1),
            }
        )
    return {"valid": valid, "malformed": malformed, "total": len(TOOL_PROMPTS), "details": details}


def run_json_schema_test(base_url, model):
    schema = {
        "type": "object",
        "properties": {
            "language": {"type": "string"},
            "memory_safe": {"type": "boolean"},
            "edition": {"type": "integer"},
        },
        "required": ["language", "memory_safe", "edition"],
        "additionalProperties": False,
    }
    resp, wall_ms = post_chat(
        base_url,
        model,
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Return JSON describing Rust (edition 2024, memory_safe true).",
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "lang_info", "schema": schema},
            },
            "temperature": 0.0,
            "max_tokens": 256,
            "reasoning_effort": "low",
        },
    )
    msg = resp["choices"][0]["message"]
    content = msg.get("content") or ""
    parsed = None
    valid = False
    try:
        parsed = json.loads(content)
        valid = (
            isinstance(parsed, dict)
            and isinstance(parsed.get("language"), str)
            and isinstance(parsed.get("memory_safe"), bool)
            and isinstance(parsed.get("edition"), int)
        )
    except Exception:
        valid = False
    return {
        "valid": valid,
        "parsed": parsed,
        "has_reasoning": bool(msg.get("reasoning_content")),
        "timings": resp.get("timings"),
        "wall_ms": round(wall_ms, 1),
    }


def run_parallel_attempts(base_url, model, attempts=4, include_effort=True):
    # Warm the shared exploration turn once (simulating #2 midpoint fork)
    base_msgs = [
        {"role": "system", "content": SHARED_CODE_CONTEXT},
        {"role": "user", "content": "Acknowledge the architecture in one short sentence."},
    ]
    extra = {"reasoning_effort": "low"} if include_effort else {}
    warm_resp, warm_ms = post_chat(
        base_url,
        model,
        {
            "messages": base_msgs,
            "temperature": 0.0,
            "max_tokens": 32,
            **extra,
        },
    )
    warm_msg = warm_resp["choices"][0]["message"]
    shared_history = base_msgs + [
        {
            "role": "assistant",
            "content": warm_msg.get("content") or "Acknowledged.",
            "reasoning_content": warm_msg.get("reasoning_content"),
        }
    ]
    fork_prompts = [
        "Propose implementation approach A: optimize Metal KV cache layout in 60 words.",
        "Propose implementation approach B: optimize RadixAttention LRU eviction in 60 words.",
        "Propose implementation approach C: optimize llguidance mask bitset application in 60 words.",
        "Propose implementation approach D: optimize continuous batching scheduler in 60 words.",
    ][:attempts]

    t0 = time.monotonic()
    with ThreadPoolExecutor(attempts) as ex:
        futs = [
            ex.submit(
                post_chat,
                base_url,
                model,
                {
                    "messages": shared_history + [{"role": "user", "content": fp}],
                    "temperature": 0.6,
                    "max_tokens": 128,
                    **extra,
                },
            )
            for fp in fork_prompts
        ]
        results = [f.result() for f in futs]
    wall_s = time.monotonic() - t0

    total_comp = sum(r[0]["usage"]["completion_tokens"] for r in results)
    prompt_toks = [r[0]["usage"]["prompt_tokens"] for r in results]
    cached_toks = [
        r[0]["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
        for r in results
    ]
    prefill_ms_list = [
        (r[0].get("timings") or {}).get("prompt_eval_ms") for r in results
    ]
    return {
        "attempts": attempts,
        "warm_turn_ms": round(warm_ms, 1),
        "warm_prompt_tokens": warm_resp["usage"]["prompt_tokens"],
        "parallel_wall_s": round(wall_s, 2),
        "total_completion_tokens": total_comp,
        "aggregate_tok_s": round(total_comp / wall_s, 2),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "prefill_ms": prefill_ms_list,
    }


def run_disk_resume(base_url, model, mode, state_file="/tmp/capy-infer-disk-t1.json"):
    sid = "gate-ng3-disk-resume"
    msgs_t1 = [
        {"role": "system", "content": SHARED_CODE_CONTEXT},
        {"role": "user", "content": "Summarize in 10 words."},
    ]
    if mode == "save":
        resp, wall_ms = post_chat(
            base_url,
            model,
            {
                "messages": msgs_t1,
                "temperature": 0.0,
                "max_tokens": 32,
                "reasoning_effort": "low",
                "session_id": sid,
            },
        )
        return {
            "mode": "save",
            "wall_ms": round(wall_ms, 1),
            "usage": resp["usage"],
            "timings": resp.get("timings"),
            "assistant": resp["choices"][0]["message"],
        }
    else:
        # Read saved turn1 reply from state file
        with open(state_file, "r") as f:
            t1 = json.load(f)
        a = t1["assistant"]
        msgs_t2 = msgs_t1 + [
            {
                "role": "assistant",
                "content": a.get("content") or "",
                "reasoning_content": a.get("reasoning_content"),
            },
            {"role": "user", "content": "Now give one bullet point."},
        ]
        resp, wall_ms = post_chat(
            base_url,
            model,
            {
                "messages": msgs_t2,
                "temperature": 0.0,
                "max_tokens": 32,
                "reasoning_effort": "low",
                "session_id": sid,
            },
        )
        return {
            "mode": "resume",
            "wall_ms": round(wall_ms, 1),
            "usage": resp["usage"],
            "timings": resp.get("timings"),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="muse-glimmer-1.5-4bit")
    ap.add_argument(
        "--mode",
        choices=["all", "parallel", "disk-save", "disk-resume"],
        default="all",
    )
    ap.add_argument("--no-reasoning-effort", action="store_true")
    ap.add_argument("--state-file", default="/tmp/capy-infer-disk-t1.json")
    args = ap.parse_args()

    if args.mode == "all":
        out = {
            "tool_suite": run_tool_suite(args.base_url, args.model),
            "json_schema": run_json_schema_test(args.base_url, args.model),
            "parallel_attempts": run_parallel_attempts(
                args.base_url, args.model, 4, include_effort=not args.no_reasoning_effort
            ),
        }
        print(json.dumps(out, indent=2))
    elif args.mode == "parallel":
        print(
            json.dumps(
                run_parallel_attempts(
                    args.base_url, args.model, 4, include_effort=not args.no_reasoning_effort
                ),
                indent=2,
            )
        )
    elif args.mode == "disk-save":
        res = run_disk_resume(args.base_url, args.model, "save", args.state_file)
        with open(args.state_file, "w") as f:
            json.dump(res, f, indent=2)
        print(json.dumps(res, indent=2))
    elif args.mode == "disk-resume":
        res = run_disk_resume(args.base_url, args.model, "resume", args.state_file)
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

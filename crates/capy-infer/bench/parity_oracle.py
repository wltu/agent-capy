#!/usr/bin/env python3
"""Generate greedy (temp=0.0) reference token sequences from Python mlx-lm for NG3.1 parity check.

Usage:
  .venv/bin/python bench/parity_oracle.py bench/models/Muse-Glimmer-1.5-30B-MLX-4bit [out.json]
"""
import json
import sys
import time

import mlx.core as mx
import mlx_lm

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n: int) -> int:\n    ",
    "Explain why RadixAttention speeds up multi-turn agentic coding in two sentences:",
    "1 + 1 = 2\n2 + 2 = 4\n4 + 4 = 8\n8 + 8 =",
    "In Rust, ownership prevents data races by",
]


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    model_path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else "bench/parity_ref.json"
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 32

    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(model_path)
    load_s = time.perf_counter() - t0
    print(f"loaded model in {load_s:.2f}s", flush=True)

    results = []
    for prompt in PROMPTS:
        # Match exact raw tokenization (with BOS via encode)
        prompt_ids = tokenizer.encode(prompt)
        cache = model.make_cache()
        t_p0 = time.perf_counter()
        x = mx.array([prompt_ids], dtype=mx.int32)
        logits = model(x, cache=cache)
        next_tok = mx.argmax(logits[:, -1, :], axis=-1)
        mx.eval(next_tok)
        prefill_ms = (time.perf_counter() - t_p0) * 1000.0

        gen_ids = [int(next_tok.item())]
        t_d0 = time.perf_counter()
        eos_ids = set(getattr(tokenizer, "eos_token_ids", None) or [200001, 200008])
        for _ in range(max_tokens - 1):
            if gen_ids[-1] in eos_ids:
                break
            x = mx.array([[gen_ids[-1]]], dtype=mx.int32)
            logits = model(x, cache=cache)
            next_tok = mx.argmax(logits[:, -1, :], axis=-1)
            mx.eval(next_tok)
            gen_ids.append(int(next_tok.item()))
        decode_ms = (time.perf_counter() - t_d0) * 1000.0
        toks_per_s = (len(gen_ids) - 1) / (decode_ms / 1000.0) if len(gen_ids) > 1 and decode_ms > 0 else 0.0

        text = tokenizer.decode(gen_ids)
        print(
            f"prompt={prompt!r}\n  prompt_len={len(prompt_ids)} prefill={prefill_ms:.1f}ms "
            f"decode={toks_per_s:.2f} tok/s gen_ids[:8]={gen_ids[:8]}\n  text={text!r}",
            flush=True,
        )
        results.append({
            "prompt": prompt,
            "prompt_ids": prompt_ids,
            "gen_ids": gen_ids,
            "text": text,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "decode_tok_s": round(toks_per_s, 2),
        })

    payload = {
        "model_path": model_path,
        "mlx_version": mx.__version__,
        "load_s": round(load_s, 2),
        "max_tokens": max_tokens,
        "cases": results,
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()

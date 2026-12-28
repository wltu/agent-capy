#!/usr/bin/env python3
"""Inspect mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit metadata & exact tensor sizes without downloading weights.

Downloads only config.json, tokenizer_config.json, model.safetensors.index.json, and reads the
small JSON header (first ~64 KiB via HTTP Range) of each safetensors shard to compute exact
per-component byte sizes (dense text weights, lm_head, vision tower, embeddings) for ceiling.py.
"""
import json
import os
import struct
import sys
import urllib.request

from huggingface_hub import hf_hub_download, hf_hub_url

REPO_ID = sys.argv[1] if len(sys.argv) > 1 else "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "model_meta")
os.makedirs(OUT_DIR, exist_ok=True)


def fetch_safetensors_header(repo_id, filename):
    url = hf_hub_url(repo_id=repo_id, filename=filename)
    req = urllib.request.Request(url, headers={"Range": "bytes=0-7"})
    with urllib.request.urlopen(req, timeout=30) as r:
        header_len = struct.unpack("<Q", r.read(8))[0]
    req = urllib.request.Request(url, headers={"Range": f"bytes=8-{8 + header_len - 1}"})
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read(header_len)
    return json.loads(raw.decode("utf-8"))


def main():
    for fname in ("config.json", "tokenizer_config.json", "model.safetensors.index.json"):
        try:
            p = hf_hub_download(repo_id=REPO_ID, filename=fname, local_dir=OUT_DIR)
            print(f"downloaded {fname} -> {p}")
        except Exception as e:
            print(f"warning: could not download {fname}: {e}")

    index_path = os.path.join(OUT_DIR, "model.safetensors.index.json")
    shards = []
    if os.path.exists(index_path):
        idx = json.load(open(index_path))
        shards = sorted(set(idx["weight_map"].values()))
    else:
        shards = ["model.safetensors"]

    totals = {"vision": 0, "embed": 0, "lm_head": 0, "text_dense": 0, "other": 0}
    sample_keys = {k: [] for k in totals}
    all_headers = {}

    for shard in shards:
        hdr = fetch_safetensors_header(REPO_ID, shard)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            nbytes = end - start
            all_headers[name] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "bytes": nbytes,
                "shard": shard,
            }
            low = name.lower()
            if "vision" in low or "visual" in low or "projector" in low or "mm_projector" in low:
                cat = "vision"
            elif "lm_head" in low:
                cat = "lm_head"
            elif "embed_tokens" in low:
                cat = "embed"
            elif "layers." in low or "norm" in low:
                cat = "text_dense"
            else:
                cat = "other"
            totals[cat] += nbytes
            if len(sample_keys[cat]) < 6:
                sample_keys[cat].append((name, meta["dtype"], meta["shape"], nbytes))

    summary = {
        "repo_id": REPO_ID,
        "shards": shards,
        "tensor_count": len(all_headers),
        "bytes_by_category": totals,
        "gb_by_category": {k: round(v / 1e9, 4) for k, v in totals.items()},
        "gib_by_category": {k: round(v / (2**30), 4) for k, v in totals.items()},
        "sample_keys": sample_keys,
    }
    with open(os.path.join(OUT_DIR, "tensor_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(OUT_DIR, "tensors_full.json"), "w") as f:
        json.dump(all_headers, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

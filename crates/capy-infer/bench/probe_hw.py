#!/usr/bin/env python3
"""Measure real Apple Silicon Metal memory bandwidth and FP16/BF16 GEMM TFLOPS using MLX.

Follows ~/.agents/skills/inference-optimisation/references/ceilings.md:
- Device-to-device copy of a large buffer gives realistic memory bandwidth (GB/s).
- Large square FP16/BF16 GEMM (4096^3 and 8192^3) gives realistic compute (TFLOPS).
"""
import json
import platform
import statistics
import subprocess
import time

import mlx.core as mx


def check_ac_power():
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        return "AC Power" in out
    except Exception:
        return None


def measure_bandwidth(size_mb=512, warmup=5, iters=20):
    """Measure read+write bandwidth via large float32 elementwise copy (2x buffer bytes)."""
    n_elems = (size_mb * 1024 * 1024) // 4
    src = mx.ones((n_elems,), dtype=mx.float32)
    mx.eval(src)

    for _ in range(warmup):
        dst = mx.add(src, 0.0)
        mx.eval(dst)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        dst = mx.add(src, 0.0)
        mx.eval(dst)
        times.append(time.perf_counter() - t0)

    # Read src (size_mb MiB) + write dst (size_mb MiB)
    total_bytes = 2 * n_elems * 4
    med = statistics.median(times)
    gbs = total_bytes / med / 1e9
    return {
        "size_mb": size_mb,
        "median_ms": round(med * 1000, 3),
        "p10_ms": round(sorted(times)[max(0, len(times) // 10)] * 1000, 3),
        "p90_ms": round(sorted(times)[min(len(times) - 1, (9 * len(times)) // 10)] * 1000, 3),
        "bandwidth_gbs": round(gbs, 2),
    }


def measure_gemm(n, dtype, dtype_name, warmup=3, iters=10):
    a = mx.random.normal((n, n)).astype(dtype)
    b = mx.random.normal((n, n)).astype(dtype)
    mx.eval(a, b)

    for _ in range(warmup):
        c = mx.matmul(a, b)
        mx.eval(c)

    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        c = mx.matmul(a, b)
        mx.eval(c)
        times.append(time.perf_counter() - t0)

    flops = 2.0 * (n ** 3)
    med = statistics.median(times)
    tflops = flops / med / 1e12
    return {
        "n": n,
        "dtype": dtype_name,
        "median_ms": round(med * 1000, 2),
        "tflops": round(tflops, 2),
    }


def main():
    dev_info = mx.device_info() if hasattr(mx, "device_info") else {}
    res = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "machine": platform.machine(),
        "macos": platform.mac_ver()[0],
        "on_ac_power": check_ac_power(),
        "mlx_version": mx.__version__,
        "mlx_device_info": {k: str(v) for k, v in dev_info.items()},
        "bandwidth": [
            measure_bandwidth(256),
            measure_bandwidth(512),
            measure_bandwidth(1024),
        ],
        "gemm": [
            measure_gemm(4096, mx.float16, "fp16"),
            measure_gemm(8192, mx.float16, "fp16", warmup=2, iters=6),
            measure_gemm(4096, mx.bfloat16, "bf16"),
            measure_gemm(8192, mx.bfloat16, "bf16", warmup=2, iters=6),
        ],
    }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

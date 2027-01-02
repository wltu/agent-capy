#!/usr/bin/env python3
"""Run agent-capy on SWE-bench Verified or SWE-bench Multilingual inside official Docker images.

Generates standard SWE-bench `predictions.jsonl` patches and prints (or optionally executes)
the official `swebench.harness.run_evaluation` grading command.

Examples:
    # Dry-run: verify dataset loading and stratified 50-task selection (no Docker / LLM calls)
    benchmarks/.venv/bin/python benchmarks/run_swebench.py --dataset verified --subset 50 --dry-run

    # Generate predictions for a 50-task stratified ablation slice on local Ollama ($0)
    benchmarks/.venv/bin/python benchmarks/run_swebench.py \
        --dataset verified --subset 50 --seed 42 \
        --model qwen3.8-27b:latest --codeintel treesitter --run-id capy-v2-qwen38

    # Grade predictions with the official SWE-bench Docker harness
    benchmarks/.venv/bin/python -m swebench.harness.run_evaluation \
        --dataset_name SWE-bench/SWE-bench_Verified \
        --predictions_path benchmarks/results/capy-v2-qwen38/predictions.jsonl \
        --max_workers 2 --run_id capy-v2-qwen38
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import random
import shlex
import subprocess
import sys
import tarfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from datasets import load_dataset

_BENCHMARKS_DIR = Path(__file__).resolve().parent
_DEFAULT_BIN_DIR = _BENCHMARKS_DIR / "bin"
_DEFAULT_CONFIG = _BENCHMARKS_DIR / "capy-bench.toml"
_DEFAULT_RESULTS_DIR = _BENCHMARKS_DIR / "results"

DATASETS: dict[str, tuple[str, str]] = {
    "verified": ("SWE-bench/SWE-bench_Verified", "test"),
    "multilingual": ("SWE-bench/SWE-bench_Multilingual", "test"),
}


def stratified_sample(
    instances: list[dict[str, Any]], count: int, seed: int
) -> list[dict[str, Any]]:
    """Select `count` instances proportionally across repositories with a deterministic seed."""
    if count <= 0 or count >= len(instances):
        return list(instances)

    rng = random.Random(seed)
    by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for inst in instances:
        by_repo[inst.get("repo", "unknown")].append(inst)

    for repo_items in by_repo.values():
        rng.shuffle(repo_items)

    # Largest-remainder proportional allocation across repositories.
    repos = sorted(by_repo.keys())
    total = len(instances)
    quotas: dict[str, int] = {}
    remainders: dict[str, float] = {}
    for repo in repos:
        exact = count * len(by_repo[repo]) / total
        quota = min(len(by_repo[repo]), int(exact))
        quotas[repo] = quota
        remainders[repo] = exact - quota

    left = count - sum(quotas.values())
    if left > 0:
        spare = [r for r in repos if quotas[r] < len(by_repo[r])]
        spare.sort(key=lambda r: (-remainders[r], r))
        for repo in spare[:left]:
            quotas[repo] += 1

    selected: list[dict[str, Any]] = []
    for repo in repos:
        selected.extend(by_repo[repo][: quotas[repo]])

    selected.sort(key=lambda x: x["instance_id"])
    return selected


def _make_tar_bytes(files: list[tuple[str, bytes, int]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for arcname, data, mode in files:
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mode = mode
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _resolve_binary(arch: str, override: str | None) -> Path:
    if override:
        path = Path(override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"capy binary not found: {path}")
        return path

    norm = arch.strip().lower()
    if norm in ("aarch64", "arm64"):
        path = _DEFAULT_BIN_DIR / "capy-linux-aarch64"
    elif norm in ("x86_64", "amd64"):
        path = _DEFAULT_BIN_DIR / "capy-linux-x86_64"
    else:
        raise RuntimeError(f"Unsupported container arch: {arch!r}")

    if not path.is_file():
        native = _BENCHMARKS_DIR.parent / "target" / "release" / "capy"
        host_arch = platform.machine().strip().lower()
        if (
            platform.system().lower() == "linux"
            and native.is_file()
            and host_arch in (norm, "amd64" if norm == "x86_64" else "arm64")
        ):
            return native
        raise FileNotFoundError(
            f"Missing Linux capy binary at {path}. Build it first with `cargo build --release --bin capy` or `cargo zigbuild`."
        )
    return path


def _build_task_prompt(instance: dict[str, Any]) -> str:
    repo = instance.get("repo", "")
    problem = instance.get("problem_statement", "").strip()
    return (
        f"You are working in the repository `{repo}` at `/testbed`.\n"
        "Resolve the following GitHub issue by editing the repository directly and "
        "verifying your fix with the relevant tests. Do not commit your changes; leave "
        "your final edits cleanly in the working tree.\n\n"
        f"<issue>\n{problem}\n</issue>\n"
    )


def _extract_git_diff(container: Any) -> str:
    """Extract unified diff against HEAD (including untracked files) without stderr noise."""
    diff_code, diff_streams = container.exec_run(
        [
            "bash",
            "-lc",
            "git config --global --add safe.directory /testbed && "
            "git -C /testbed add -N -- . ':(exclude).capy' && "
            "git -C /testbed diff HEAD -- . ':(exclude).capy'",
        ],
        workdir="/testbed",
        demux=True,
    )
    stdout_bytes, stderr_bytes = diff_streams
    if diff_code != 0:
        err_msg = (stderr_bytes or stdout_bytes or b"").decode(
            "utf-8", errors="replace"
        ).strip()
        raise RuntimeError(
            f"git diff failed inside /testbed (exit={diff_code}): {err_msg}"
        )
    return (stdout_bytes or b"").decode("utf-8", errors="replace")


def _run_instance_in_docker(
    instance: dict[str, Any],
    args: argparse.Namespace,
    run_dir: Path,
    client: Any,
) -> dict[str, Any]:
    import docker
    from swebench.harness.utils import make_test_spec

    spec = make_test_spec(instance)
    image_name = spec.image

    try:
        client.images.get(image_name)
    except docker.errors.ImageNotFound:
        print(f"  pulling {image_name}...", flush=True)
        client.images.pull(image_name)

    container = client.containers.run(
        image_name,
        command="sleep infinity",
        detach=True,
        working_dir="/testbed",
        extra_hosts={"host.docker.internal": "host-gateway"},
    )

    started = time.monotonic()
    instance_id = instance["instance_id"]
    log_dir = run_dir / "logs" / instance_id
    log_dir.mkdir(parents=True, exist_ok=True)

    try:
        arch_code, arch_out = container.exec_run("uname -m")
        if arch_code != 0:
            raise RuntimeError(f"uname -m failed: {arch_out!r}")
        arch = arch_out.decode("utf-8", errors="replace").strip()

        local_bin = _resolve_binary(arch, args.binary)
        local_cfg = Path(args.config).expanduser().resolve()
        prompt_bytes = _build_task_prompt(instance).encode("utf-8")

        tar_bin = _make_tar_bytes([("capy", local_bin.read_bytes(), 0o755)])
        container.put_archive("/usr/local/bin", tar_bin)

        tar_tmp = _make_tar_bytes(
            [
                ("capy-bench.toml", local_cfg.read_bytes(), 0o644),
                ("capy-prompt.txt", prompt_bytes, 0o644),
            ]
        )
        container.put_archive("/tmp", tar_tmp)

        endpoint = args.endpoint or (
            "http://host.docker.internal:8080/v1"
            if args.provider == "capy-infer"
            else "http://host.docker.internal:11434/v1"
            if args.provider == "ollama"
            else None
        )

        capy_argv = [
            "/usr/local/bin/capy",
            "-p",
            "--allow-writes",
            "--dangerously-allow-all",
            "--no-sandbox",
            "--output-format",
            "stream-json",
            "--config",
            "/tmp/capy-bench.toml",
            "--provider",
            args.provider,
            "--model",
            args.model,
            "--max-turns",
            str(args.max_turns),
            "--context-window",
            str(args.context_window),
            "--reserve-output",
            str(args.reserve_output),
            "--temperature",
            str(args.temperature),
            "--timeout",
            str(args.cmd_timeout),
        ]
        if endpoint:
            capy_argv.extend(["--endpoint", endpoint])
        if args.codeintel:
            capy_argv.extend(["--codeintel", args.codeintel])
        if args.attempts > 1:
            capy_argv.extend(["--attempts", str(args.attempts), "--apply", "--model-judge"])

        exec_env: dict[str, str] = {}
        is_openrouter = bool(endpoint and "openrouter.ai" in endpoint.lower())
        if args.provider == "openai":
            if is_openrouter and os.environ.get("OPENROUTER_API_KEY"):
                exec_env["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
            elif os.environ.get("OPENAI_API_KEY"):
                exec_env["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"]
            elif os.environ.get("OPENROUTER_API_KEY"):
                exec_env["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
            if os.environ.get("OPENAI_BASE_URL"):
                exec_env["OPENAI_BASE_URL"] = os.environ["OPENAI_BASE_URL"]
        elif args.provider == "anthropic":
            if os.environ.get("ANTHROPIC_API_KEY"):
                exec_env["ANTHROPIC_API_KEY"] = os.environ["ANTHROPIC_API_KEY"]
        elif args.provider == "gemini":
            if os.environ.get("GEMINI_API_KEY"):
                exec_env["GEMINI_API_KEY"] = os.environ["GEMINI_API_KEY"]
        elif args.provider == "ollama":
            if os.environ.get("OLLAMA_HOST"):
                exec_env["OLLAMA_HOST"] = os.environ["OLLAMA_HOST"]

        shell_cmd = (
            "[ -f /opt/miniconda3/bin/activate ] && "
            "source /opt/miniconda3/bin/activate && conda activate testbed || true; "
            f"timeout -k 10 {int(args.instance_timeout)} "
            f"{shlex.join(capy_argv)} < /tmp/capy-prompt.txt "
            f"> /tmp/capy-stream.jsonl 2> /tmp/capy-stderr.log"
        )
        exit_code, _ = container.exec_run(
            ["bash", "-lc", shell_cmd],
            workdir="/testbed",
            environment=exec_env or None,
        )

        # Save stream & stderr logs
        for remote, local_name in (
            ("/tmp/capy-stream.jsonl", "capy-stream.jsonl"),
            ("/tmp/capy-stderr.log", "capy-stderr.log"),
        ):
            rc, out = container.exec_run(["cat", remote])
            if rc == 0 and out:
                (log_dir / local_name).write_bytes(out)

        # Extract git diff against HEAD including newly created files (excluding ephemeral `.capy`)
        patch = _extract_git_diff(container)
        elapsed = round(time.monotonic() - started, 2)

        return {
            "instance_id": instance_id,
            "model_name_or_path": args.run_id,
            "model_patch": patch,
            "capy_exit_code": exit_code,
            "elapsed_sec": elapsed,
        }
    finally:
        try:
            container.remove(force=True)
        except Exception:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASETS.keys()),
        default="verified",
        help="SWE-bench dataset split to run (default: verified)",
    )
    parser.add_argument(
        "--subset",
        type=int,
        default=0,
        help="Stratified subset size (0 = full dataset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified subset selection",
    )
    parser.add_argument(
        "--instance-ids",
        nargs="+",
        default=None,
        help="Explicit list of instance IDs to run",
    )
    parser.add_argument("--provider", default="capy-infer")
    parser.add_argument("--model", default="muse-glimmer-1.5-4bit")
    parser.add_argument(
        "--endpoint",
        default=None,
        help=(
            "Override LLM endpoint (defaults to http://host.docker.internal:8080/v1 "
            "for capy-infer and http://host.docker.internal:11434/v1 for ollama)"
        ),
    )
    parser.add_argument("--codeintel", default="treesitter", choices=["off", "treesitter", "full"])
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=200)
    parser.add_argument("--context-window", type=int, default=65536)
    parser.add_argument("--reserve-output", type=int, default=16384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--cmd-timeout", type=int, default=120)
    parser.add_argument("--instance-timeout", type=int, default=1800)
    parser.add_argument("--binary", default=None, help="Override Linux capy binary path")
    parser.add_argument("--config", default=str(_DEFAULT_CONFIG))
    parser.add_argument("--run-id", default="capy-local")
    parser.add_argument("--out-dir", default=str(_DEFAULT_RESULTS_DIR))
    parser.add_argument(
        "--grade",
        action="store_true",
        help="Run official swebench.harness.run_evaluation immediately after generating patches",
    )
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of instances to solve concurrently in Docker (default: 1)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load dataset and print selected instance IDs without starting Docker or LLM calls",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_name, split = DATASETS[args.dataset]
    print(f"Loading {dataset_name} ({split})...", flush=True)
    ds = load_dataset(dataset_name, split=split)
    instances = [dict(row) for row in ds]

    if args.instance_ids:
        wanted = set(args.instance_ids)
        selected = [row for row in instances if row["instance_id"] in wanted]
    elif args.subset > 0:
        selected = stratified_sample(instances, args.subset, args.seed)
    else:
        selected = instances

    print(
        f"Selected {len(selected)} / {len(instances)} instances "
        f"(dataset={args.dataset}, seed={args.seed}).",
        flush=True,
    )

    if args.dry_run:
        repos = sorted({row["repo"] for row in selected})
        print(f"Repos ({len(repos)}): {', '.join(repos[:10])}" + (" ..." if len(repos) > 10 else ""))
        print("First 5 instances:", [row["instance_id"] for row in selected[:5]])
        return 0

    run_dir = Path(args.out_dir).expanduser().resolve() / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = run_dir / "predictions.jsonl"
    errors_path = run_dir / "errors.jsonl"

    done_ids: set[str] = set()
    if predictions_path.exists():
        for lineno, line in enumerate(
            predictions_path.read_text(encoding="utf-8", errors="replace").splitlines(),
            start=1,
        ):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                print(
                    f"WARN: ignoring malformed line {lineno} in {predictions_path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if rec.get("capy_exit_code") != -1 and "instance_id" in rec:
                done_ids.add(rec["instance_id"])
        print(f"Resuming: {len(done_ids)} instances already recorded in {predictions_path}")

    pending = [inst for inst in selected if inst["instance_id"] not in done_ids]
    write_lock = threading.Lock()
    total_selected = len(selected)
    completed_count = len(done_ids)

    import docker

    client = docker.from_env(timeout=max(int(args.instance_timeout) + 120, 300))

    def _run_one(instance: dict[str, Any]) -> dict[str, Any]:
        iid = instance["instance_id"]
        print(f"  starting {iid}...", flush=True)
        try:
            return _run_instance_in_docker(instance, args, run_dir, client)
        except Exception as exc:
            print(f"  ERROR on {iid}: {exc}", file=sys.stderr, flush=True)
            return {
                "instance_id": iid,
                "model_name_or_path": args.run_id,
                "model_patch": "",
                "capy_exit_code": -1,
                "elapsed_sec": 0.0,
                "error": str(exc),
            }

    try:
        with (
            predictions_path.open("a", encoding="utf-8") as out_f,
            errors_path.open("a", encoding="utf-8") as err_f,
        ):
            def _record(record: dict[str, Any]) -> None:
                nonlocal completed_count
                completed_count += 1
                if record.get("capy_exit_code") == -1:
                    err_f.write(json.dumps(record) + "\n")
                    err_f.flush()
                else:
                    out_f.write(json.dumps(record) + "\n")
                    out_f.flush()
                print(
                    f"[{completed_count}/{total_selected}] {record['instance_id']} "
                    f"done in {record['elapsed_sec']}s "
                    f"(exit={record['capy_exit_code']}, patch_bytes={len(record['model_patch'])})",
                    flush=True,
                )

            workers = max(1, int(args.concurrency))
            if workers == 1:
                for instance in pending:
                    _record(_run_one(instance))
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(_run_one, inst) for inst in pending]
                    for fut in as_completed(futures):
                        record = fut.result()
                        with write_lock:
                            _record(record)
    finally:
        client.close()

    eval_cmd = [
        sys.executable,
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        dataset_name,
        "--predictions_path",
        str(predictions_path),
        "--report_dir",
        str(run_dir),
        "--max_workers",
        str(args.max_workers),
        "--run_id",
        args.run_id,
    ]
    print("\nOfficial grading command:")
    print(" ", shlex.join(eval_cmd))

    if args.grade:
        return subprocess.call(eval_cmd, cwd=run_dir, env=os.environ.copy())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

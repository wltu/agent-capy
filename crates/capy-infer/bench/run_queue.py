#!/usr/bin/env python3
"""Serialized GPU queue for macOS (uses fcntl.flock; stdlib only).

  python3 bench/run_queue.py ctl-a cand ctl-b
  BENCH_FLAGS="--long 32768" python3 bench/run_queue.py cand

Run from bench/ (the directory holding configs/ and ledger.jsonl).
"""
import fcntl
import os
import shlex
import subprocess
import sys

SKILL_BENCH = os.path.expanduser(
    "~/.agents/skills/inference-optimisation/scripts/bench.py"
)
LOCK_PATH = os.environ.get("QUEUE_LOCK", "/tmp/inference-hillclimb.lock")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)

    bench_py = os.environ.get("BENCH", SKILL_BENCH)
    extra_flags = shlex.split(os.environ.get("BENCH_FLAGS", ""))

    failed = []
    with open(LOCK_PATH, "w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        for name in sys.argv[1:]:
            log_path = f"runs-{name}.log"
            cmd = [sys.executable, bench_py, "run", f"configs/{name}.json", *extra_flags]
            with open(log_path, "w") as logf:
                res = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, check=False)
            with open(log_path, "r", errors="replace") as logf:
                tail = logf.read()[-300:].replace("\n", " ")[:200]
            status = "ok" if res.returncode == 0 else f"FAILED(rc={res.returncode})"
            if res.returncode != 0:
                failed.append((name, res.returncode))
            print(f"done {name} [{status}]: {tail}", flush=True)
        print("QUEUE_DONE", *sys.argv[1:], flush=True)
    if failed:
        sys.exit(f"queue failures: {failed}")


if __name__ == "__main__":
    main()

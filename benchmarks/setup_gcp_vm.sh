#!/usr/bin/env bash
# One-shot bootstrap script for a fresh Ubuntu/Debian x86_64 GCP VM (Option A: e2-standard-16).
# Run from the repository root after cloning and checking out the `benchmark` branch:
#   bash benchmarks/setup_gcp_vm.sh
set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== 1/5 Installing system packages (Docker, build tools, tmux, curl, git) ==="
sudo apt-get update -y
sudo apt-get install -y \
  build-essential pkg-config libssl-dev ca-certificates curl git tmux jq \
  docker.io docker-compose-v2 docker-buildx

sudo systemctl enable --now docker
if ! id -nG "$USER" | grep -qw docker; then
  sudo usermod -aG docker "$USER"
  echo "NOTE: added $USER to docker group. If 'docker ps' fails below, re-login or run 'newgrp docker'."
fi

echo "=== 2/5 Installing uv (Python package manager) ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

echo "=== 3/5 Installing Rust + zigbuild (glibc 2.28) and building portable Linux capy binary ==="
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
fi
# shellcheck source=/dev/null
[ -f "$HOME/.cargo/env" ] && source "$HOME/.cargo/env"

# Target glibc 2.28 via cargo-zigbuild so the binary runs inside older Debian/Ubuntu
# benchmark containers (not just the host Ubuntu 24.04 glibc 2.39).
if ! command -v zig >/dev/null 2>&1; then
  uv tool install ziglang
  mkdir -p "$HOME/.local/bin"
  if [ -x "$HOME/.local/bin/python-zig" ]; then
    ln -sf "$HOME/.local/bin/python-zig" "$HOME/.local/bin/zig"
  fi
fi
if ! cargo zigbuild --version >/dev/null 2>&1; then
  cargo install --locked cargo-zigbuild
fi

ARCH="$(uname -m)"
mkdir -p benchmarks/bin
if [ "$ARCH" = "x86_64" ]; then
  rustup target add x86_64-unknown-linux-gnu
  cargo zigbuild --release --bin capy --target x86_64-unknown-linux-gnu.2.28
  cp target/x86_64-unknown-linux-gnu/release/capy benchmarks/bin/capy-linux-x86_64
  chmod +x benchmarks/bin/capy-linux-x86_64
  benchmarks/bin/capy-linux-x86_64 --version
elif [ "$ARCH" = "aarch64" ]; then
  rustup target add aarch64-unknown-linux-gnu
  cargo zigbuild --release --bin capy --target aarch64-unknown-linux-gnu.2.28
  cp target/aarch64-unknown-linux-gnu/release/capy benchmarks/bin/capy-linux-aarch64
  chmod +x benchmarks/bin/capy-linux-aarch64
  benchmarks/bin/capy-linux-aarch64 --version
else
  echo "Unsupported architecture: $ARCH" >&2
  exit 1
fi

echo "=== 4/5 Creating Python 3.12 virtualenv for Harbor + SWE-bench ==="
(
  cd benchmarks
  uv venv --python 3.12 .venv
  uv sync --active --python .venv/bin/python || uv pip install --python .venv/bin/python -e .
)
benchmarks/.venv/bin/harbor --version
mkdir -p "$HOME/.local/bin"
ln -sf "$PWD/benchmarks/.venv/bin/harbor" "$HOME/.local/bin/harbor"
if ! grep -qs '\.local/bin' "$HOME/.bashrc"; then
  echo 'export PATH="$HOME/.local/bin:$PATH"' >> "$HOME/.bashrc"
fi

echo "=== 5/5 Verification ==="
echo "Disk space:"
df -h /
echo "Docker:"
sudo docker info --format '{{.ServerVersion}} ({{.Architecture}})' || true
docker compose version || true
echo ""
echo "Setup complete! Next:"
echo "  1. If you were just added to the docker group, run: newgrp docker"
echo "  2. Start a tmux session: tmux new -s bench"
echo "  3. Smoke test 1 task first:"
echo "     OPENAI_API_KEY=\"\$OPENROUTER_API_KEY\" PYTHONPATH=. harbor run \\"
echo "       --dataset terminal-bench/terminal-bench-cpu-only \\"
echo "       --include-task-name terminal-bench/react-lead-form \\"
echo "       --agent benchmarks.harbor_capy_agent:CapyAgent \\"
echo "       --model openai/deepseek/deepseek-v4.1-flash-1214 \\"
echo "       --base-url https://openrouter.ai/api/v1 \\"
echo "       --skip-credential-checks \\"
echo "       --ak max_turns=100 --ak context_window=131072 --ak reserve_output=16384 \\"
echo "       --jobs-dir benchmarks/jobs --job-name smoke-capy-or --yes"
echo "  4. Run the full 489-trial suite:"
echo "     OPENROUTER_API_KEY='sk-or-...' CONCURRENCY=8 bash benchmarks/run_all.sh"

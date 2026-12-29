#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIXTURES_DIR="$REPO_ROOT/crates/capy-wasm/tests/fixtures"
WIT_PATH="$REPO_ROOT/crates/capy-wasm/wit/capy-tools.wit"
EXAMPLES_DIR="$REPO_ROOT/examples/wasm-tools"

mkdir -p "$FIXTURES_DIR"

has_wasip2() {
    command -v rustup >/dev/null 2>&1 \
        && rustup target list --installed | grep -qx 'wasm32-wasip2'
}

if has_wasip2; then
    echo "==> Building Rust WASM guest fixtures (wasm32-wasip2)..."

    (
        cd "$EXAMPLES_DIR/word-count"
        cargo build --target wasm32-wasip2 --release ${CARGO_FLAGS:-}
    )
    cp "$EXAMPLES_DIR/word-count/target/wasm32-wasip2/release/word_count.wasm" \
        "$FIXTURES_DIR/word-count.wasm"

    (
        cd "$EXAMPLES_DIR/hostile-tools"
        cargo build --target wasm32-wasip2 --release ${CARGO_FLAGS:-}
    )
    cp "$EXAMPLES_DIR/hostile-tools/target/wasm32-wasip2/release/hostile_probe.wasm" \
        "$FIXTURES_DIR/hostile-probe.wasm"

    echo "    wrote $FIXTURES_DIR/word-count.wasm ($(wc -c < "$FIXTURES_DIR/word-count.wasm" | tr -d ' ') bytes)"
    echo "    wrote $FIXTURES_DIR/hostile-probe.wasm ($(wc -c < "$FIXTURES_DIR/hostile-probe.wasm" | tr -d ' ') bytes)"
else
    echo "==> Skipping Rust WASM fixtures: rustup target wasm32-wasip2 is not installed."
    echo "    Install with: rustup target add wasm32-wasip2"
fi

COMPONENTIZE_PY_BIN="${COMPONENTIZE_PY:-}"
if [ -z "$COMPONENTIZE_PY_BIN" ] && command -v componentize-py >/dev/null 2>&1; then
    COMPONENTIZE_PY_BIN="$(command -v componentize-py)"
fi

if [ -n "$COMPONENTIZE_PY_BIN" ] && [ -x "$COMPONENTIZE_PY_BIN" ]; then
    PY_DIR="$EXAMPLES_DIR/py-ast-stats"
    mkdir -p "$PY_DIR/dist"
    echo "==> Building Python WASM example (py-ast-stats) with $COMPONENTIZE_PY_BIN..."
    "$COMPONENTIZE_PY_BIN" \
        -d "$WIT_PATH" \
        -w tool \
        componentize \
        -p "$PY_DIR" \
        -o "$PY_DIR/dist/py-ast-stats.wasm" \
        app
    echo "    wrote $PY_DIR/dist/py-ast-stats.wasm ($(wc -c < "$PY_DIR/dist/py-ast-stats.wasm" | tr -d ' ') bytes)"
else
    echo "==> Skipping Python WASM example: componentize-py not found."
    echo "    Set COMPONENTIZE_PY=/path/to/componentize-py or install componentize-py."
fi

#!/usr/bin/env bash
# Ad-hoc codesign a macOS `capy` binary with `com.apple.security.virtualization`
# so `--isolation microvm` can boot Apple Virtualization.framework guests locally.
set -euo pipefail

BIN="${1:-target/debug/capy}"
PLIST="$(cd "$(dirname "$0")" && pwd)/entitlements-vm.plist"

if [[ ! -f "$BIN" ]]; then
  echo "Binary not found: $BIN" >&2
  echo "Build first with: cargo build --features microvm" >&2
  exit 1
fi

codesign --force --sign - --entitlements "$PLIST" "$BIN"
codesign -d --entitlements :- "$BIN" 2>&1 | grep -q "com.apple.security.virtualization"
echo "Signed $BIN with com.apple.security.virtualization"

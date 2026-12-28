#!/usr/bin/env bash
# Print the real unified-memory footprint (bytes) of a macOS process (PID or name) for bench.py's watchdog.
#   bash bench/mem_macos.sh <pid_or_pattern>
# Uses `footprint` (physical footprint including GPU/IOAccelerator wired buffers) when available,
# falling back to sum of RSS (`ps`) + Metal active memory if needed.
set -euo pipefail

target="${1:?usage: mem_macos.sh <pid_or_process_name>}"

if [[ "$target" =~ ^[0-9]+$ ]]; then
  pids="$target"
else
  # Avoid matching our own shell/script
  pids=$(pgrep -x "$target" 2>/dev/null || true)
fi

if [ -z "$pids" ]; then
  echo 0
  exit 0
fi

total_bytes=0
for p in $pids; do
  if ! kill -0 "$p" 2>/dev/null; then
    continue
  fi
  # `ps -o rss=` reports KiB of resident memory; on Apple Silicon unified memory,
  # Metal buffers mapped into the process are reflected in phys_footprint (`footprint`).
  fp_bytes=$(footprint -p "$p" --bytes 2>/dev/null | awk '/phys_footprint:/ { gsub(/[^0-9]/, "", $2); print $2; exit }' || true)
  if [ -n "$fp_bytes" ] && [ "$fp_bytes" -gt 0 ] 2>/dev/null; then
    total_bytes=$((total_bytes + fp_bytes))
  else
    rss_kb=$(ps -o rss= -p "$p" 2>/dev/null | tr -cd '0-9' || true)
    total_bytes=$((total_bytes + ${rss_kb:-0} * 1024))
  fi
done

echo "$total_bytes"

#!/usr/bin/env bash
# Makes a fresh, committed copy of the Gate 2 toy repo and prints its path.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
dest="$(mktemp -d)"

cp -R "$here/toy/." "$dest"
rm -rf "$dest/target"

git -C "$dest" init -q
git -C "$dest" add -A
git -C "$dest" -c user.name=gate2 -c user.email=gate2@example.invalid \
    commit -qm "Starting point"

echo "$dest"

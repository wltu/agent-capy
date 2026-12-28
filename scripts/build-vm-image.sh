#!/usr/bin/env bash
# Reproducible builder for the shared capy microVM Linux kernel + read-only ext4 rootfs.
# Produces:
#   ~/.local/share/capy/vm/vmlinux      (Linux ARM64 Image or x86_64 uncompressed ELF vmlinux)
#   ~/.local/share/capy/vm/rootfs.ext4  (read-only Debian rootfs with git, rustc/cargo,
#                                        python3, and /sbin/init -> capy-vm-agent)
#
# Shared by BOTH Linux Firecracker and macOS Apple Virtualization.framework!
set -euo pipefail

ARCH="${ARCH:-$(uname -m)}"
OUT_DIR="${CAPY_VM_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/capy/vm}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ROOTFS_SIZE_MB="${ROOTFS_SIZE_MB:-1536}"

case "$ARCH" in
  arm64|aarch64)
    DOCKER_PLATFORM="linux/arm64"
    RUST_TARGET="aarch64-unknown-linux-musl"
    ;;
  x86_64|amd64)
    DOCKER_PLATFORM="linux/amd64"
    RUST_TARGET="x86_64-unknown-linux-musl"
    ;;
  *)
    echo "Unsupported arch: $ARCH" >&2
    exit 1
    ;;
esac

mkdir -p "$OUT_DIR"
echo "Building capy microVM image for $DOCKER_PLATFORM into $OUT_DIR ..."

docker run --rm --platform "$DOCKER_PLATFORM" \
  -v "$REPO_ROOT:/src:ro" \
  -v "$OUT_DIR:/out" \
  -e RUST_TARGET="$RUST_TARGET" \
  -e ROOTFS_SIZE_MB="$ROOTFS_SIZE_MB" \
  debian:bookworm-slim bash -euxo pipefail -c '
    apt-get update
    apt-get install -y --no-install-recommends \
      ca-certificates curl file git python3 gcc libc6-dev e2fsprogs \
      linux-image-cloud-$(dpkg --print-architecture) musl-tools binutils xz-utils lz4 zstd

    # 1. Install rustup + musl target to compile static capy-vm-agent.
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
    export PATH="/root/.cargo/bin:$PATH"
    rustup target add "$RUST_TARGET"

    mkdir -p /tmp/crates/capy-sandbox/src
    cp -r /src/crates/capy-vm-agent /tmp/crates/capy-vm-agent
    cp /src/crates/capy-sandbox/src/vm_wire.rs /tmp/crates/capy-sandbox/src/vm_wire.rs
    cd /tmp/crates/capy-vm-agent
    cargo build --release --target "$RUST_TARGET"

    # 2. Extract an uncompressed kernel image suitable for both Firecracker and Apple VZ.
    KIMG=$(ls /boot/vmlinuz-* | head -n1)
    DPKG_ARCH=$(dpkg --print-architecture)
    if [ "$DPKG_ARCH" = "arm64" ]; then
      if file "$KIMG" | grep -qi gzip; then
        zcat "$KIMG" > /out/vmlinux
      else
        cp "$KIMG" /out/vmlinux
      fi
    else
      # Firecracker on x86_64 requires an uncompressed ELF vmlinux (not compressed bzImage).
      python3 - "$KIMG" /out/vmlinux <<'"'"'PY'"'"'
import gzip, lzma, sys, subprocess
data = open(sys.argv[1], "rb").read()
out = sys.argv[2]
def try_extract(magic, decompress):
    pos = 0
    while True:
        idx = data.find(magic, pos)
        if idx < 0:
            return False
        try:
            raw = decompress(data[idx:])
            if raw.startswith(b"\x7fELF"):
                open(out, "wb").write(raw)
                return True
        except Exception:
            pass
        pos = idx + 1
if data.startswith(b"\x7fELF"):
    open(out, "wb").write(data)
elif (
    try_extract(b"\x1f\x8b\x08", gzip.decompress)
    or try_extract(b"\xfd7zXZ\x00", lzma.decompress)
):
    pass
else:
    sys.exit("failed to extract uncompressed ELF vmlinux from " + sys.argv[1])
PY
    fi

    # 3. Assemble rootfs preserving Debian usrmerge symlinks (/bin -> usr/bin, /lib -> usr/lib).
    ROOT=/tmp/rootfs
    rm -rf "$ROOT"
    mkdir -p "$ROOT"/{dev,proc,sys,tmp,workspace,root}
    for d in bin sbin usr lib lib64 etc; do
      if [ -e "/$d" ] || [ -L "/$d" ]; then
        cp -a "/$d" "$ROOT/"
      fi
    done
    cp -a /root/.cargo /root/.rustup "$ROOT/root/"
    # Expose cargo/rustc on standard /usr/local/bin PATH for unprivileged guest commands.
    mkdir -p "$ROOT/usr/local/bin"
    for tool in cargo rustc rustfmt; do
      if [ -x "/root/.cargo/bin/$tool" ]; then
        ln -sf "/root/.cargo/bin/$tool" "$ROOT/usr/local/bin/$tool"
      fi
    done
    install -m 0755 "/tmp/crates/capy-vm-agent/target/$RUST_TARGET/release/capy-vm-agent" "$ROOT/usr/sbin/capy-vm-agent"
    ln -sf /usr/sbin/capy-vm-agent "$ROOT/usr/sbin/init"

    # 4. Pack rootless ext4 image with mke2fs -d (no loop mount / root privileges needed!).
    rm -f /out/rootfs.ext4
    truncate -s "${ROOTFS_SIZE_MB}M" /out/rootfs.ext4
    mke2fs -t ext4 -d "$ROOT" -F /out/rootfs.ext4
    chmod 0644 /out/vmlinux /out/rootfs.ext4
  '

echo "Done! MicroVM artifacts ready:"
ls -lh "$OUT_DIR/vmlinux" "$OUT_DIR/rootfs.ext4"

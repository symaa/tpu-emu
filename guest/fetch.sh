#!/usr/bin/env bash
# Download the prebuilt guest (kernel + initramfs with tpu.ko and the C examples)
# from the GitHub release, instead of building it with guest/build.sh.
set -euo pipefail
TAG=${1:-guest-v1}
HERE=$(cd "$(dirname "$0")" && pwd)
URL=https://github.com/symaa/tpu-emu/releases/download/$TAG
mkdir -p "$HERE/out"
for f in vmlinuz initramfs.cpio.gz SHA256SUMS; do
    curl -fL --progress-bar -o "$HERE/out/$f" "$URL/$f"
done
cd "$HERE/out"
if command -v sha256sum >/dev/null; then sha256sum -c SHA256SUMS; else shasum -a 256 -c SHA256SUMS; fi
echo "ready: run guest/run.sh --selftest"

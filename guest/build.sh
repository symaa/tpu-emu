#!/usr/bin/env bash
# Build the test guest: an Ubuntu kernel, plus an initramfs with busybox,
# the tpu driver and the C examples.  Needs an Ubuntu 24.04 (x86_64) machine
# or container, e.g. on macOS:
#   docker run --rm --platform linux/amd64 -v "$PWD":/w -w /w ubuntu:24.04 guest/build.sh --deps
# Output: guest/out/vmlinuz, guest/out/initramfs.cpio.gz
set -euo pipefail

KVER=${KVER:-6.8.0-155}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
WORK=$HERE/work
OUT=$HERE/out

step() { echo "==> $*"; }

if [ "${1:-}" = "--deps" ]; then
    step "installing build tools (slow under x86 emulation on Apple Silicon: several minutes)"
    apt-get update -qq
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential cpio kmod >/dev/null
fi

step "downloading Ubuntu kernel $KVER, headers and busybox (~35 MB)"
mkdir -p "$WORK/debs" "$OUT"
cd "$WORK/debs"
for pkg in linux-image-$KVER-generic linux-headers-$KVER linux-headers-$KVER-generic busybox-static; do
    ls ${pkg}_*.deb >/dev/null 2>&1 || apt-get download "$pkg"
done
rm -rf "$WORK/x" && mkdir -p "$WORK/x"
for d in *.deb; do dpkg-deb -x "$d" "$WORK/x"; done
KDIR=$WORK/x/usr/src/linux-headers-$KVER-generic

step "building tpu.ko and the C examples"
make -C "$ROOT/driver" KDIR="$KDIR" >/dev/null
# every examples/*.c becomes /bin/<name> in the guest: drop your own program there
mkdir -p "$WORK/bin" && rm -f "$WORK/bin"/*
for src in "$ROOT"/examples/*.c; do
    gcc -O2 -Wall -static -I"$ROOT/lib" -o "$WORK/bin/$(basename "$src" .c)" "$src" "$ROOT/lib/libtpu.c"
done

step "packing the initramfs"
R=$WORK/initramfs
rm -rf "$R" && mkdir -p "$R"/{bin,dev,proc,sys,lib/modules}
cp "$WORK/x/usr/bin/busybox" "$R/bin/busybox"
cp "$ROOT/driver/tpu.ko" "$R/lib/modules/"
cp "$WORK/bin"/* "$R/bin/"
cp "$HERE/init" "$R/init" && chmod +x "$R/init"
(cd "$R" && find . | cpio -o -H newc --quiet | gzip -9) > "$OUT/initramfs.cpio.gz"
cp "$WORK/x/boot/vmlinuz-$KVER-generic" "$OUT/vmlinuz"
ls -la "$OUT"

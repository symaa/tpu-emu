#!/usr/bin/env bash
# Boot the test guest in QEMU with a TPU card attached.
#   guest/run.sh              interactive shell (Ctrl-A X to quit)
#   guest/run.sh --selftest   run hello_tpu and tpu_selftest, then power off
# Env: TPU_QEMU (default ./qemu-src/build/qemu-system-x86_64), TPU_SIZE (8),
#      TPU_MODE (fast|cycle), TPU_CYCLE_NS (0)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
QEMU=${TPU_QEMU:-$ROOT/qemu-src/build/qemu-system-x86_64}
SOCK=$(mktemp -u /tmp/tpu.XXXXXX)
APPEND="console=ttyS0 quiet panic=-1"
[ "${1:-}" = "--selftest" ] && APPEND="$APPEND tpu=selftest"

cd "$ROOT"
python3 -m tpu.backend --socket "$SOCK" --size "${TPU_SIZE:-8}" --mode "${TPU_MODE:-fast}" --once --quiet &
BACKEND=$!
disown $BACKEND   # no "Terminated" notice when we stop it at exit
trap 'kill $BACKEND 2>/dev/null || true; rm -f "$SOCK"' EXIT
for _ in $(seq 50); do [ -S "$SOCK" ] && break; sleep 0.1; done

"$QEMU" -M q35 -m 512M -nographic -no-reboot \
    -kernel "$HERE/out/vmlinuz" -initrd "$HERE/out/initramfs.cpio.gz" -append "$APPEND" \
    -chardev socket,id=tpu0,path="$SOCK" \
    -device tpu-pci,chardev=tpu0,cycle-ns="${TPU_CYCLE_NS:-0}"

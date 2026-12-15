#!/usr/bin/env bash
# Boot the test guest in QEMU with a TPU card attached.
#   guest/run.sh              interactive shell (Ctrl-A X to quit)
#   guest/run.sh --selftest   run hello_tpu and tpu_selftest, then power off
#   guest/run.sh --run PROG   run /bin/PROG (e.g. one added with guest/add.sh), then power off
# Env: TPU_QEMU (default ./qemu-src/build/qemu-system-x86_64), TPU_SIZE (8),
#      TPU_MODE (fast|cycle), TPU_CYCLE_NS (0)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
QEMU=${TPU_QEMU:-$ROOT/qemu-src/build/qemu-system-x86_64}
SOCK=$(mktemp -u /tmp/tpu.XXXXXX)
APPEND="console=ttyS0 quiet panic=-1"
case "${1:-}" in
--selftest) APPEND="$APPEND tpu=selftest" ;;
--run)      APPEND="$APPEND tpu.run=${2:?usage: guest/run.sh --run PROG}" ;;
esac
for f in vmlinuz initramfs.cpio.gz; do
    [ -f "$HERE/out/$f" ] || { echo "missing guest/out/$f: run guest/fetch.sh (or guest/build.sh)" >&2; exit 1; }
done
[ -x "$QEMU" ] || { echo "missing QEMU at $QEMU: run qemu/build.sh (or set TPU_QEMU)" >&2; exit 1; }
# programs added with guest/add.sh ride along as a second cpio archive
INITRD=$HERE/out/initramfs.cpio.gz
if [ -f "$HERE/out/user.cpio.gz" ]; then
    INITRD=$(mktemp /tmp/tpu-initrd.XXXXXX)
    cat "$HERE/out/initramfs.cpio.gz" "$HERE/out/user.cpio.gz" > "$INITRD"
fi

cd "$ROOT"
python3 -m tpu.backend --socket "$SOCK" --size "${TPU_SIZE:-8}" --mode "${TPU_MODE:-fast}" --once --quiet &
BACKEND=$!
disown $BACKEND   # no "Terminated" notice when we stop it at exit
trap 'kill $BACKEND 2>/dev/null || true; rm -f "$SOCK"; [ "$INITRD" = "$HERE/out/initramfs.cpio.gz" ] || rm -f "$INITRD"' EXIT
for _ in $(seq 50); do [ -S "$SOCK" ] && break; sleep 0.1; done

"$QEMU" -M q35 -m 512M -nographic -no-reboot \
    -kernel "$HERE/out/vmlinuz" -initrd "$INITRD" -append "$APPEND" \
    -chardev socket,id=tpu0,path="$SOCK" \
    -device tpu-pci,chardev=tpu0,cycle-ns="${TPU_CYCLE_NS:-0}"

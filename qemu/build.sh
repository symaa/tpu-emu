#!/usr/bin/env bash
# Build QEMU with the tpu-pci device.
#
#   qemu/build.sh [QEMU_SRC_DIR]      (default: ./qemu-src, cloned if missing)
#
# Result: $QEMU_SRC_DIR/build/qemu-system-x86_64
# Needs: git, python3, ninja, a C compiler, pkg-config, glib-2.0 (dev) and pixman (dev).
#   Ubuntu: sudo apt install build-essential ninja-build pkg-config libglib2.0-dev libpixman-1-dev python3-venv
#   macOS:  brew install ninja pkg-config glib pixman
set -euo pipefail

QEMU_TAG=${QEMU_TAG:-v11.1.4}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${1:-$PWD/qemu-src}

if [ ! -d "$SRC" ]; then
    git clone --depth 1 --branch "$QEMU_TAG" https://gitlab.com/qemu-project/qemu.git "$SRC"
fi

# 1. the device source
cp "$HERE/hw/misc/tpu_pci.c" "$SRC/hw/misc/tpu_pci.c"

# 2. Kconfig entry (on by default wherever PCI devices are built)
if ! grep -q '^config TPU_PCI' "$SRC/hw/misc/Kconfig"; then
    cat >> "$SRC/hw/misc/Kconfig" <<'KEOF'

config TPU_PCI
    bool
    default y if PCI_DEVICES
    depends on PCI && MSI_NONBROKEN
KEOF
fi

# 3. meson rule
if ! grep -q 'tpu_pci.c' "$SRC/hw/misc/meson.build"; then
    printf "%s\n" "system_ss.add(when: 'CONFIG_TPU_PCI', if_true: files('tpu_pci.c'))" >> "$SRC/hw/misc/meson.build"
fi

# 4. configure (once) and build just the x86_64 system emulator
cd "$SRC"
if [ ! -f build/build.ninja ]; then
    mkdir -p build
    (cd build && ../configure --target-list=x86_64-softmmu --disable-docs --disable-werror)
fi
ninja -C build qemu-system-x86_64
echo "built: $SRC/build/qemu-system-x86_64"

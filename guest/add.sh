#!/usr/bin/env bash
# Put your own C programs into the test guest, without rebuilding it.
#
#   guest/add.sh my_prog.c [other.c ...]     -> /bin/my_prog in the guest
#   guest/run.sh --run my_prog               boot, run it, power off
#   guest/add.sh --clear                     remove all added programs
#
# Each program is compiled together with lib/libtpu.c into a static x86-64
# Linux binary, so it works on macOS too:
#   Linux x86-64: uses gcc
#   anything else (macOS, Apple Silicon): uses Zig's C compiler, which
#   cross-compiles out of the box:  pip3 install ziglang
# Set CC to override, e.g. CC="zig cc -target x86_64-linux-musl".
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
USER_DIR=$HERE/out/user
mkdir -p "$USER_DIR"

if [ "${1:-}" = "--clear" ]; then
    rm -rf "$USER_DIR" "$HERE/out/user.cpio.gz"
    echo "removed all added programs"
    exit 0
fi
[ $# -gt 0 ] || { sed -n '2,13p' "$0"; exit 1; }

if [ -z "${CC:-}" ]; then
    if [ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] && command -v gcc >/dev/null; then
        CC=gcc
    elif python3 -m ziglang version >/dev/null 2>&1; then
        CC="python3 -m ziglang cc -target x86_64-linux-musl"
    elif command -v zig >/dev/null; then
        CC="zig cc -target x86_64-linux-musl"
    else
        echo "need a compiler for x86-64 Linux: run  pip3 install ziglang  (or brew install zig)" >&2
        exit 1
    fi
fi

for src in "$@"; do
    name=$(basename "$src" .c)
    echo "==> compiling $src -> /bin/$name  ($CC)"
    $CC -O2 -Wall -static -I"$ROOT/lib" -o "$USER_DIR/$name" "$src" "$ROOT/lib/libtpu.c"
done

# the current guest/init goes along too, so an older prebuilt image still
# understands "run.sh --run" (a later cpio archive overrides earlier files)
args=("init=$HERE/init")
for f in "$USER_DIR"/*; do args+=("bin/$(basename "$f")=$f"); done
python3 "$HERE/mkcpio.py" "$HERE/out/user.cpio.gz" "${args[@]}"
echo "guest programs: $(cd "$USER_DIR" && ls | tr '\n' ' ')"
echo "run one with:   guest/run.sh --run $name"

"""Write a gzip'd newc cpio archive (the initramfs format) from files on disk.

    python3 guest/mkcpio.py OUT.cpio.gz DEST=SRC [DEST=SRC ...]

DEST is the path inside the guest (e.g. bin/myprog); SRC is the local file.
Used by guest/add.sh, so adding programs needs no cpio tool (macOS included).
"""
import gzip
import os
import sys


def entry(name: str, data: bytes, mode: int, ino: int) -> bytes:
    name_b = name.encode() + b"\0"
    hdr = "070701" + "".join(f"{v:08X}" for v in (
        ino, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(name_b), 0))
    out = hdr.encode() + name_b
    out += b"\0" * (-len(out) % 4) + data
    return out + b"\0" * (-len(out) % 4)


def main():
    out, pairs = sys.argv[1], sys.argv[2:]
    blob, ino, dirs = b"", 1, set()
    for p in pairs:
        dest, src = p.split("=", 1)
        parts = dest.strip("/").split("/")
        for i in range(1, len(parts)):
            d = "/".join(parts[:i])
            if d not in dirs:
                dirs.add(d)
                blob += entry(d, b"", 0o040755, ino)
                ino += 1
        with open(src, "rb") as f:
            blob += entry(dest.strip("/"), f.read(), 0o100755, ino)
        ino += 1
    blob += entry("TRAILER!!!", b"", 0, 0)
    with gzip.open(out, "wb", 9) as f:
        f.write(blob)


if __name__ == "__main__":
    main()

"""Layer 4 backend: serve the TPU core (layer 5) to the QEMU ``tpu-pci`` device.

QEMU owns the PCI device: registers, interrupts and access to guest RAM.  The
compute lives here, in Python, so the device model and the core stay one
implementation.  The two talk over a stream socket (a QEMU ``-chardev socket``):

    guest driver --MMIO--> tpu-pci (QEMU, C) --socket--> this backend --> TPUCore
                                ^                               |
                                +---- DMA_READ / DMA_WRITE -----+   (guest RAM)

Run it before QEMU (QEMU connects as a client and reconnects if needed):

    python -m tpu.backend --socket /tmp/tpu.sock [--size 16] [--mode fast]

Wire format: every message is ``<u32 type, u32 payload_len>`` then the payload,
all little-endian.  See docs/device.md for the full table.
"""

from __future__ import annotations

import argparse
import os
import socket
import struct
import sys
from typing import Optional

from .core import CATEGORIES, DeviceError, HostMemory, Stats, TPUConfig, TPUCore

PROTO_VERSION = 1
MAX_CHUNK = 64 * 1024  # largest DMA payload in one message (the device's limit)

# backend -> device
MSG_HELLO = 1
MSG_DMA_READ = 3
MSG_DMA_WRITE = 5
MSG_DONE = 7
# device -> backend
MSG_RUN = 2
MSG_DMA_DATA = 4
MSG_DMA_WRITE_ACK = 6
MSG_RESET = 8

DONE_OK = 0
DONE_DEVICE_ERROR = 1   # bad program: unknown opcode, out-of-range rows, FIFO misuse...
DONE_DMA_FAULT = 2      # guest address that does not decode to RAM
DONE_ABORTED = 3        # the device sent RESET while the job was running

HDR = struct.Struct("<II")
HELLO = struct.Struct("<IIIII")          # version, rows, cols, ub_rows, acc_rows
RUN = struct.Struct("<QI")               # program address, instruction count
DMA_READ = struct.Struct("<QI")          # address, length
DMA_WRITE = struct.Struct("<Q")          # address (data follows)
STATUS = struct.Struct("<I")             # DMA_DATA / DMA_WRITE_ACK status (0 = ok)
DONE = struct.Struct("<IIQQ" + "Q" * len(CATEGORIES))  # status, instrs, cycles, macs, per-category


class DmaFault(DeviceError):
    pass


class Channel:
    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buf = b""

    def send(self, mtype: int, payload: bytes = b"") -> None:
        self.sock.sendall(HDR.pack(mtype, len(payload)) + payload)

    def _read_exact(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self.buf)))
            if not chunk:
                raise ConnectionError("device closed the connection")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        mtype, length = HDR.unpack(self._read_exact(HDR.size))
        return mtype, self._read_exact(length)


class GuestMemory(HostMemory):
    """Guest RAM as seen through the QEMU device (pci_dma_read / pci_dma_write)."""

    def __init__(self, ch: Channel):
        self.ch = ch

    def _expect(self, want: int) -> bytes:
        mtype, payload = self.ch.recv()
        if mtype == MSG_RESET:
            raise ConnectionAbortedError("device reset during a job")
        if mtype != want:
            raise ConnectionError(f"protocol error: expected message {want}, got {mtype}")
        return payload

    def read(self, addr: int, n: int) -> bytes:
        out = bytearray()
        while n > 0:
            k = min(n, MAX_CHUNK)
            self.ch.send(MSG_DMA_READ, DMA_READ.pack(addr, k))
            payload = self._expect(MSG_DMA_DATA)
            (status,) = STATUS.unpack_from(payload)
            if status:
                raise DmaFault(f"DMA read of {k} bytes at guest address {addr:#x} failed")
            out += payload[STATUS.size:]
            addr += k
            n -= k
        return bytes(out)

    def write(self, addr: int, data: bytes) -> None:
        data = bytes(data)
        for off in range(0, len(data), MAX_CHUNK):
            part = data[off:off + MAX_CHUNK]
            self.ch.send(MSG_DMA_WRITE, DMA_WRITE.pack(addr + off) + part)
            (status,) = STATUS.unpack(self._expect(MSG_DMA_WRITE_ACK))
            if status:
                raise DmaFault(f"DMA write of {len(part)} bytes at guest address {addr + off:#x} failed")


def done_payload(status: int, stats: Stats, message: str = "") -> bytes:
    return DONE.pack(status, stats.instructions, stats.total_cycles, stats.macs,
                     *(stats.cycles[c] for c in CATEGORIES)) + message.encode()[:200]


def serve_connection(sock: socket.socket, cfg: TPUConfig, log=print) -> None:
    """Serve one QEMU connection until it closes.  The core (UB, accumulators,
    weight FIFO) keeps its state between jobs, like a real device."""
    ch = Channel(sock)
    core = TPUCore(cfg, GuestMemory(ch))
    ch.send(MSG_HELLO, HELLO.pack(PROTO_VERSION, cfg.rows, cfg.cols, cfg.ub_rows, cfg.acc_rows))
    while True:
        try:
            mtype, payload = ch.recv()
        except ConnectionError:
            log("device disconnected")
            return
        if mtype == MSG_RESET:
            core.reset()
            log("reset")
            continue
        if mtype != MSG_RUN:
            log(f"ignoring unexpected message {mtype}")
            continue
        addr, count = RUN.unpack(payload)
        core.stats = Stats()
        try:
            stats = core.run_from_host(addr, count)
            ch.send(MSG_DONE, done_payload(DONE_OK, stats))
            log(f"job @ {addr:#x}: {stats.summary(cfg)}")
        except DmaFault as e:
            ch.send(MSG_DONE, done_payload(DONE_DMA_FAULT, core.stats, str(e)))
            log(f"job @ {addr:#x}: DMA fault: {e}")
        except DeviceError as e:
            ch.send(MSG_DONE, done_payload(DONE_DEVICE_ERROR, core.stats, str(e)))
            log(f"job @ {addr:#x}: device error: {e}")
        except ConnectionAbortedError:
            core.reset()
            ch.send(MSG_DONE, done_payload(DONE_ABORTED, Stats()))
            log("job aborted by device reset")
        except ConnectionError:
            log("device disconnected during a job")
            return


def serve(path: str, cfg: TPUConfig, once: bool = False, log=print) -> None:
    if os.path.exists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(1)
    log(f"TPU backend: {cfg.rows}x{cfg.cols} array, mode={cfg.mode}, listening on {path}")
    try:
        while True:
            conn, _ = srv.accept()
            log("device connected")
            with conn:
                serve_connection(conn, cfg, log)
            if once:
                return
    finally:
        srv.close()
        if os.path.exists(path):
            os.unlink(path)


def main(argv: Optional[list] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--socket", default="/tmp/tpu.sock")
    ap.add_argument("--size", type=int, default=8, help="array size R = C")
    ap.add_argument("--rows", type=int)
    ap.add_argument("--cols", type=int)
    ap.add_argument("--mode", choices=["cycle", "fast"], default="fast")
    ap.add_argument("--no-overlap", action="store_true")
    ap.add_argument("--once", action="store_true", help="exit after the first connection closes")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    cfg = TPUConfig(rows=a.rows or a.size, cols=a.cols or a.size, mode=a.mode, overlap=not a.no_overlap)
    log = (lambda *_: None) if a.quiet else (lambda *m: print(*m, file=sys.stderr, flush=True))
    serve(a.socket, cfg, once=a.once, log=log)


if __name__ == "__main__":
    main()

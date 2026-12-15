"""Drive the QEMU ``tpu-pci`` device without a guest OS, through QEMU's qtest
protocol.  Python plays the role a guest driver will play in layer 3:
find the device on the PCI bus, map its BAR, put a program and data in guest
RAM, ring the doorbell and wait for the interrupt.

    python -m tpu.qtest --qemu path/to/qemu-system-x86_64 [--mnist-size]

The backend (layer 4's Python half) is started in-process on a temporary socket.
"""

from __future__ import annotations

import argparse
import base64
import os
import queue
import subprocess
import tempfile
import threading
import time
from typing import List, Optional

import numpy as np

from .backend import serve
from .compiler import Allocator, build_mlp, mlp_reference
from .core import TPUConfig
from .isa import INSTR_SIZE, Instr, assemble

PCI_VENDOR = 0x1234
PCI_DEVICE = 0x7470

# register offsets (keep in sync with qemu/hw/misc/tpu_pci.c and docs/device.md)
REG = dict(ID=0x00, VERSION=0x04, ARRAY_DIM=0x08, UB_ROWS=0x0C, ACC_ROWS=0x10, STATUS=0x14,
           CTRL=0x18, IRQ_STATUS=0x1C, IRQ_ACK=0x20, IRQ_ENABLE=0x24, PROG_LO=0x28, PROG_HI=0x2C,
           PROG_COUNT=0x30, ERROR=0x34, CYCLES_LO=0x38, CYCLES_HI=0x3C, MACS_LO=0x40, MACS_HI=0x44,
           JOBS_DONE=0x48, INSTRS=0x4C, CYC_CAT=0x50, SCRATCH=0x64)
STATUS_BUSY, STATUS_DONE, STATUS_ERROR, STATUS_READY = 1, 2, 4, 8
CTRL_START, CTRL_RESET = 1, 2
IRQ_DONE, IRQ_ERROR = 1, 2
ERRORS = {0: "NONE", 1: "NO_BACKEND", 2: "BUSY", 3: "BAD_PROGRAM", 4: "DMA_FAULT",
          5: "BACKEND_LOST", 6: "EMPTY_PROGRAM"}
CATEGORIES = ("dma_in", "weights", "matmul", "activate", "dma_out")

BAR0 = 0xE000_0000
SLOT = 4


def find_qemu(explicit: Optional[str] = None) -> Optional[str]:
    for c in (explicit, os.environ.get("TPU_QEMU"), "qemu-src/build/qemu-system-x86_64"):
        if c and os.path.exists(c):
            return os.path.abspath(c)
    return None


class QTest:
    """Minimal client for QEMU's line-based qtest protocol (``-qtest stdio``)."""

    def __init__(self, args: List[str], log_path: Optional[str] = None):
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=open(log_path, "w") if log_path else subprocess.DEVNULL,
                                     text=True, bufsize=1)
        self.lines: "queue.Queue[str]" = queue.Queue()
        self.irq_events: List[str] = []
        self.irq_level = {}
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.proc.stdout:
            line = line.strip()
            if line.startswith("IRQ "):
                _, kind, num = line.split()
                self.irq_events.append(line)
                self.irq_level[int(num)] = kind == "raise"
            else:
                self.lines.put(line)
        self.lines.put("EOF")

    def cmd(self, text: str) -> str:
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()
        resp = self.lines.get(timeout=30)
        if not resp.startswith("OK"):
            raise RuntimeError(f"qtest: {text!r} -> {resp!r}")
        return resp[2:].strip()

    def readl(self, addr: int) -> int:
        return int(self.cmd(f"readl {addr:#x}"), 16)

    def writel(self, addr: int, val: int) -> None:
        self.cmd(f"writel {addr:#x} {val & 0xFFFFFFFF:#x}")

    def outl(self, port: int, val: int) -> None:
        self.cmd(f"outl {port:#x} {val:#x}")

    def inl(self, port: int) -> int:
        return int(self.cmd(f"inl {port:#x}"), 16)

    def memwrite(self, addr: int, data: bytes) -> None:
        for off in range(0, len(data), 1 << 16):
            part = data[off:off + (1 << 16)]
            self.cmd(f"b64write {addr + off:#x} {len(part):#x} {base64.b64encode(part).decode()}")

    def memread(self, addr: int, n: int) -> bytes:
        out = b""
        for off in range(0, n, 1 << 16):
            k = min(1 << 16, n - off)
            out += base64.b64decode(self.cmd(f"b64read {addr + off:#x} {k:#x}"))
        return out

    def clock_step(self, ns: Optional[int] = None) -> int:
        return int(self.cmd("clock_step" + (f" {ns}" if ns else "")))

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


class TpuMachine:
    """QEMU (i440fx PC, qtest accelerator) with one tpu-pci, plus its backend."""

    def __init__(self, qemu: str, cfg: TPUConfig = TPUConfig(), cycle_ns: int = 0,
                 backend="python", mem_mb: int = 128):
        """backend: "python" (start tpu.backend in-process), None (no chardev),
        or the path of a Unix socket some other backend is listening on."""
        self.tmp = tempfile.TemporaryDirectory(prefix="tpu-qtest-")
        sock = os.path.join(self.tmp.name, "tpu.sock") if backend == "python" else backend
        self.backend_log: List[str] = []
        self.backend_thread = None
        dev = f"tpu-pci,addr={SLOT:02x}.0,cycle-ns={cycle_ns}"
        args = [qemu, "-M", "pc", "-accel", "qtest", "-qtest", "stdio", "-display", "none",
                "-nodefaults", "-m", f"{mem_mb}M", "-d", "guest_errors",
                "-D", os.path.join(self.tmp.name, "qemu-guest-errors.log")]
        if backend == "python":
            ready = threading.Event()

            def log(*m):
                self.backend_log.append(" ".join(map(str, m)))
                ready.set()
            self.backend_thread = threading.Thread(target=serve, args=(sock, cfg, True, log), daemon=True)
            self.backend_thread.start()
            ready.wait(5)
        if backend:
            args += ["-chardev", f"socket,id=tpu0,path={sock}"]
            dev += ",chardev=tpu0"
        args += ["-device", dev]
        self.qt = QTest(args, os.path.join(self.tmp.name, "qemu-stderr.log"))
        self.qt.cmd("irq_intercept_in ioapic")
        self._pci_setup()
        if backend:
            self.wait(lambda: self.reg("STATUS") & STATUS_READY, "backend hello")

    # ---------------------------------------------------------------- PCI
    def cfg_read(self, off: int) -> int:
        self.qt.outl(0xCF8, 0x8000_0000 | SLOT << 11 | off)
        return self.qt.inl(0xCFC)

    def cfg_write(self, off: int, val: int) -> None:
        self.qt.outl(0xCF8, 0x8000_0000 | SLOT << 11 | off)
        self.qt.outl(0xCFC, val)

    def _pci_setup(self):
        ids = self.cfg_read(0x00)
        if ids != PCI_DEVICE << 16 | PCI_VENDOR:
            raise RuntimeError(f"no tpu-pci in slot {SLOT}: id {ids:#010x}")
        self.cfg_write(0x10, BAR0)                       # BAR0
        self.cfg_write(0x04, 0x0002 | 0x0004)            # memory space + bus master
        # No firmware runs under qtest, so do the BIOS's job: the PIIX3 bridge
        # (00:01.0) maps PCI interrupt lines PIRQA-D to ISA IRQs.  On i440fx,
        # INTA# of slot N uses PIRQ[N & 3]; route all four to IRQ 11.
        self.qt.outl(0xCF8, 0x8000_0000 | 1 << 11 | 0x60)
        self.qt.outl(0xCFC, 0x0B0B0B0B)
        self.gsi = 11
        self.cfg_write(0x3C, (self.cfg_read(0x3C) & ~0xFF) | self.gsi)

    def reg(self, name: str) -> int:
        return self.qt.readl(BAR0 + REG[name])

    def set(self, name: str, val: int) -> None:
        self.qt.writel(BAR0 + REG[name], val)

    def irq_asserted(self) -> bool:
        return self.qt.irq_level.get(self.gsi, False)

    def wait(self, cond, what: str, timeout: float = 60.0):
        t0 = time.time()
        while not cond():
            if time.time() - t0 > timeout:
                raise TimeoutError(f"timed out waiting for {what}")
            time.sleep(0.001)

    # ---------------------------------------------------------------- jobs
    def submit(self, prog_addr: int, count: int) -> None:
        self.set("PROG_LO", prog_addr & 0xFFFFFFFF)
        self.set("PROG_HI", prog_addr >> 32)
        self.set("PROG_COUNT", count)
        self.set("CTRL", CTRL_START)

    def wait_job(self, timeout: float = 120.0) -> dict:
        self.wait(lambda: not self.reg("STATUS") & STATUS_BUSY, "job completion", timeout)
        return self.result()

    def result(self) -> dict:
        st = self.reg("STATUS")
        return dict(
            status=st, error=ERRORS.get(self.reg("ERROR"), "?"), irq_status=self.reg("IRQ_STATUS"),
            instructions=self.reg("INSTRS"),
            cycles=self.reg("CYCLES_LO") | self.reg("CYCLES_HI") << 32,
            macs=self.reg("MACS_LO") | self.reg("MACS_HI") << 32,
            breakdown={c: self.qt.readl(BAR0 + REG["CYC_CAT"] + 4 * i) for i, c in enumerate(CATEGORIES)},
        )

    def run_mlp(self, X, layers, cfg: TPUConfig, base: int = 0x10_0000):
        """Place an MLP in guest RAM, run it on the device, return (Y, result)."""
        al = Allocator(base)
        inputs, prog, y_addr, shape = build_mlp(X, layers, cfg, al)
        prog_addr = al.alloc(len(prog) * INSTR_SIZE)
        for addr, data in inputs:
            self.qt.memwrite(addr, data)
        self.qt.memwrite(prog_addr, assemble(prog))
        self.submit(prog_addr, len(prog))
        res = self.wait_job()
        Y = np.frombuffer(self.qt.memread(y_addr, shape[0] * shape[1]), dtype=np.int8).reshape(shape)
        return Y, res

    def close(self):
        self.qt.close()
        if self.backend_thread:
            self.backend_thread.join(5)
        self.tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def main():
    ap = argparse.ArgumentParser(description="Run an MLP on the QEMU tpu-pci device via qtest")
    ap.add_argument("--qemu", help="qemu-system-x86_64 with tpu-pci (or set TPU_QEMU)")
    ap.add_argument("--mnist-size", action="store_true")
    ap.add_argument("--cycle-ns", type=int, default=0)
    a = ap.parse_args()
    qemu = find_qemu(a.qemu)
    if not qemu:
        raise SystemExit("QEMU not found: build it with qemu/build.sh, then pass --qemu or set TPU_QEMU")
    if a.mnist_size:
        dims, size, batch = [784, 128, 10], 16, 32
    else:
        dims, size, batch = [24, 16, 10], 8, 6
    rng = np.random.default_rng(0)
    X = rng.integers(-128, 128, (batch, dims[0]))
    layers = [(rng.integers(-16, 16, (dims[i], dims[i + 1])), i < len(dims) - 2, 9)
              for i in range(len(dims) - 1)]
    cfg = TPUConfig(rows=size, cols=size, mode="fast")
    t0 = time.time()
    with TpuMachine(qemu, cfg, cycle_ns=a.cycle_ns) as m:
        m.set("IRQ_ENABLE", IRQ_DONE | IRQ_ERROR)
        Y, res = m.run_mlp(X, layers, cfg)
        print(f"device: {m.reg('ARRAY_DIM') & 0xFFFF}x{m.reg('ARRAY_DIM') >> 16} array, "
              f"error={res['error']}, interrupt={'raised' if m.irq_asserted() else 'not raised'}")
    ok = np.array_equal(Y, mlp_reference(X, layers))
    print(f"MLP {dims}, batch {batch}: matches numpy = {ok}")
    print(f"{res['instructions']} instructions, {res['cycles']} cycles {res['breakdown']}, "
          f"{res['macs']} MACs, wall time {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

"""TPU core model (layer 5): the device behind the PCI interface.

Blocks, after TPU v1 (Jouppi et al., ISCA 2017), scaled down:

    host memory --DMA--> Unified Buffer (int8) ---------> matrix unit (systolic array)
    host memory --DMA--> Weight FIFO (int8 tiles) ------> matrix unit
                         matrix unit --> Accumulators (int32) --> Activation unit --> Unified Buffer
                         Unified Buffer / Accumulators --DMA--> host memory

The core only talks to the outside world through a ``HostMemory`` object
(``read(addr, n)`` / ``write(addr, data)``).  Here it is a bytearray; the QEMU
device will implement it with DMA into guest RAM.

Execution model:

* Instructions run in program order.  A run of consecutive READ_WEIGHTS /
  MATMUL instructions forms one *matrix phase*: its MATMULs go to the
  systolic array scheduler together, so with ``overlap=True`` the next
  tile's weights load while the current tile computes (double buffering),
  as in the hardware.
* ``mode="cycle"`` simulates the systolic array cycle by cycle
  (``systolic.driver.run_jobs``).  ``mode="fast"`` computes the product
  with numpy and takes the cycle count from ``estimate_cycles``, which the
  tests check is identical to the cycle-accurate count.  Use "fast" for
  real models (MNIST); results are bit-identical.
* Cycle costs outside the array are simple models, all in ``TPUConfig``:
  DMA = latency + ceil(bytes / bytes_per_cycle); ACTIVATE = one row per
  cycle.  Weight DMA after the first tile of a phase overlaps the matrix
  work when ``overlap=True``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Union

import numpy as np

from systolic.driver import estimate_cycles, run_jobs

from .isa import INSTR_SIZE, Flag, Func, Instr, Op, disassemble


class DeviceError(RuntimeError):
    """The program asked the device to do something invalid."""


class HostMemory:
    """Memory the device reaches over DMA.  Subclass this for QEMU."""

    def read(self, addr: int, n: int) -> bytes:
        raise NotImplementedError

    def write(self, addr: int, data: bytes) -> None:
        raise NotImplementedError


class RamHostMemory(HostMemory):
    def __init__(self, size: int):
        self.mem = bytearray(size)

    def _check(self, addr, n):
        if addr < 0 or addr + n > len(self.mem):
            raise DeviceError(f"DMA access [{addr:#x}, {addr + n:#x}) outside host memory ({len(self.mem):#x} bytes)")

    def read(self, addr, n):
        self._check(addr, n)
        return bytes(self.mem[addr:addr + n])

    def write(self, addr, data):
        self._check(addr, len(data))
        self.mem[addr:addr + len(data)] = data

    # helpers for tests and the host-side library
    def write_matrix(self, addr: int, m, dtype=np.int8) -> None:
        self.write(addr, np.ascontiguousarray(m, dtype=dtype).tobytes())

    def read_matrix(self, addr: int, shape, dtype=np.int8) -> np.ndarray:
        n = int(np.prod(shape)) * np.dtype(dtype).itemsize
        return np.frombuffer(self.read(addr, n), dtype=dtype).reshape(shape).copy()


@dataclass
class TPUConfig:
    rows: int = 8                 # systolic array R (input width of a MATMUL)
    cols: int = 8                 # systolic array C (output width)
    ub_rows: int = 4096           # Unified Buffer rows (each max(R, C) bytes)
    acc_rows: int = 2048          # accumulator rows (each C int32)
    fifo_depth: int = 4           # Weight FIFO capacity in tiles
    dma_bytes_per_cycle: int = 16
    dma_latency: int = 20
    overlap: bool = True          # weight double buffering between tiles
    mode: str = "fast"            # "cycle" (cycle-accurate array) or "fast"

    @property
    def ub_width(self) -> int:
        return max(self.rows, self.cols)


CATEGORIES = ("dma_in", "weights", "matmul", "activate", "dma_out")


@dataclass
class Stats:
    cycles: Dict[str, int] = field(default_factory=lambda: {c: 0 for c in CATEGORIES})
    instructions: int = 0
    macs: int = 0                 # MACs done by PEs (including zero padding)
    useful_macs: int = 0          # MACs on real (unpadded) data
    matmul_cycles_array: int = 0  # cycles the array itself was busy

    @property
    def total_cycles(self) -> int:
        return sum(self.cycles.values())

    def utilization(self, cfg: TPUConfig) -> float:
        c = self.matmul_cycles_array
        return self.useful_macs / (cfg.rows * cfg.cols * c) if c else 0.0

    def summary(self, cfg: TPUConfig) -> str:
        parts = ", ".join(f"{k} {v}" for k, v in self.cycles.items())
        return (f"{self.instructions} instructions, {self.total_cycles} cycles ({parts}); "
                f"array utilization {self.utilization(cfg):.1%}")


class TPUCore:
    def __init__(self, cfg: TPUConfig, host: HostMemory):
        if cfg.mode not in ("cycle", "fast"):
            raise ValueError("mode must be 'cycle' or 'fast'")
        self.cfg = cfg
        self.host = host
        self.reset()

    def reset(self) -> None:
        cfg = self.cfg
        self.ub = np.zeros((cfg.ub_rows, cfg.ub_width), dtype=np.int8)
        self.acc = np.zeros((cfg.acc_rows, cfg.cols), dtype=np.int64)  # int32 semantics, checked on write
        self.fifo: List[np.ndarray] = []
        self.stats = Stats()

    # ------------------------------------------------------------ helpers
    def _dma_cycles(self, nbytes: int) -> int:
        c = self.cfg
        return c.dma_latency + math.ceil(nbytes / c.dma_bytes_per_cycle)

    def _check_rows(self, what: str, start: int, n: int, limit: int, pc: int) -> None:
        if n <= 0:
            raise DeviceError(f"instr {pc}: {what} needs at least 1 row")
        if start < 0 or start + n > limit:
            raise DeviceError(f"instr {pc}: {what} rows [{start}, {start + n}) out of range (0..{limit})")

    def _read_block(self, addr, rows, cols, stride, pc) -> np.ndarray:
        if cols <= 0 or stride < cols:
            raise DeviceError(f"instr {pc}: bad block shape cols={cols} stride={stride}")
        out = np.empty((rows, cols), dtype=np.int8)
        for r in range(rows):
            out[r] = np.frombuffer(self.host.read(addr + r * stride, cols), dtype=np.int8)
        return out

    # ------------------------------------------------------------ program
    def run(self, program: Union[bytes, Sequence[Instr]]) -> Stats:
        """Execute a program (bytes or a list of Instr) until HALT or the end."""
        if isinstance(program, (bytes, bytearray)):
            try:
                instrs = disassemble(program)
            except ValueError as e:
                raise DeviceError(f"bad instruction: {e}") from None
        else:
            instrs = list(program)
        phase: List[tuple] = []
        for pc, ins in enumerate(instrs):
            self.stats.instructions += 1
            if ins.op in (Op.READ_WEIGHTS, Op.MATMUL):
                self._phase_add(phase, pc, ins)
                continue
            self._flush_phase(phase)
            if ins.op == Op.HALT:
                break
            if ins.op == Op.SYNC:
                continue
            getattr(self, "_" + ins.op.name.lower())(pc, ins)
        self._flush_phase(phase)
        return self.stats

    def run_from_host(self, addr: int, count: int) -> Stats:
        """Fetch ``count`` instructions from host memory and run them (what the
        QEMU device does when the driver rings the doorbell)."""
        return self.run(self.host.read(addr, count * INSTR_SIZE))

    # ------------------------------------------------------------ DMA in/out
    def _read_host_memory(self, pc, ins):
        addr, ub_row, rows, cols, stride = ins.args
        self._check_rows("READ_HOST_MEMORY UB", ub_row, rows, self.cfg.ub_rows, pc)
        if cols > self.cfg.ub_width:
            raise DeviceError(f"instr {pc}: {cols} columns exceed the UB width {self.cfg.ub_width}")
        block = self._read_block(addr, rows, cols, stride, pc)
        self.ub[ub_row:ub_row + rows] = 0
        self.ub[ub_row:ub_row + rows, :cols] = block
        self.stats.cycles["dma_in"] += self._dma_cycles(rows * cols)

    def _write_host_memory(self, pc, ins):
        src, addr, rows, cols, stride = ins.args
        if ins.flags & Flag.FROM_ACC:
            self._check_rows("WRITE_HOST_MEMORY accumulator", src, rows, self.cfg.acc_rows, pc)
            if cols > self.cfg.cols:
                raise DeviceError(f"instr {pc}: {cols} columns exceed the accumulator width {self.cfg.cols}")
            data = self.acc[src:src + rows, :cols].astype("<i4")
            elem = 4
        else:
            self._check_rows("WRITE_HOST_MEMORY UB", src, rows, self.cfg.ub_rows, pc)
            if cols > self.cfg.ub_width:
                raise DeviceError(f"instr {pc}: {cols} columns exceed the UB width")
            data = self.ub[src:src + rows, :cols]
            elem = 1
        if stride < cols * elem:
            raise DeviceError(f"instr {pc}: stride {stride} is smaller than a row ({cols * elem} bytes)")
        for r in range(rows):
            self.host.write(addr + r * stride, data[r].tobytes())
        self.stats.cycles["dma_out"] += self._dma_cycles(rows * cols * elem)

    # ------------------------------------------------------------ activation
    def _activate(self, pc, ins):
        acc_row, ub_row, rows = ins.args
        self._check_rows("ACTIVATE accumulator", acc_row, rows, self.cfg.acc_rows, pc)
        self._check_rows("ACTIVATE UB", ub_row, rows, self.cfg.ub_rows, pc)
        v = self.acc[acc_row:acc_row + rows].copy()
        if ins.func == Func.RELU:
            v = np.maximum(v, 0)
        elif ins.func != Func.NONE:
            raise DeviceError(f"instr {pc}: unknown activation function {ins.func}")
        self.ub[ub_row:ub_row + rows] = 0
        self.ub[ub_row:ub_row + rows, :self.cfg.cols] = requantize(v, ins.shift)
        self.stats.cycles["activate"] += rows

    # ------------------------------------------------------------ matrix phase
    def _phase_add(self, phase, pc, ins):
        cfg = self.cfg
        if ins.op == Op.READ_WEIGHTS:
            addr, rows, cols, stride = ins.args
            if rows > cfg.rows or cols > cfg.cols or rows <= 0 or cols <= 0:
                raise DeviceError(f"instr {pc}: weight block {rows}x{cols} does not fit the {cfg.rows}x{cfg.cols} array")
            if len(self.fifo) >= cfg.fifo_depth:
                raise DeviceError(f"instr {pc}: Weight FIFO full ({cfg.fifo_depth} tiles); MATMUL must consume one first")
            tile = np.zeros((cfg.rows, cfg.cols), dtype=np.int8)
            tile[:rows, :cols] = self._read_block(addr, rows, cols, stride, pc)
            self.fifo.append(tile)
            phase.append(("w", self._dma_cycles(rows * cols), rows * cols))
        else:
            ub_row, acc_row, rows = ins.args
            self._check_rows("MATMUL UB", ub_row, rows, cfg.ub_rows, pc)
            self._check_rows("MATMUL accumulator", acc_row, rows, cfg.acc_rows, pc)
            if not self.fifo:
                raise DeviceError(f"instr {pc}: MATMUL with an empty Weight FIFO (missing READ_WEIGHTS)")
            tile = self.fifo.pop(0)
            a = self.ub[ub_row:ub_row + rows, :cfg.rows].copy()
            phase.append(("m", tile, a, acc_row, bool(ins.flags & Flag.ACCUMULATE)))

    def _flush_phase(self, phase):
        if not phase:
            return
        cfg = self.cfg
        mms = [p for p in phase if p[0] == "m"]
        wdma = [p[1] for p in phase if p[0] == "w"]
        cyc = 0
        if mms:
            if cfg.mode == "cycle":
                jobs = [{"weights": tile.astype(int).tolist(), "a": a.astype(int).tolist()} for _, tile, a, _, _ in mms]
                res = run_jobs(jobs, cfg.rows, cfg.cols, cfg.overlap, record_trace=False)
                outs = [np.array(o, dtype=np.int64) for o in res["outputs"]]
                cyc = res["cycles"]
            else:
                outs = [a.astype(np.int64) @ tile.astype(np.int64) for _, tile, a, _, _ in mms]
                cyc = estimate_cycles([len(a) for _, _, a, _, _ in mms], cfg.rows, cfg.cols, cfg.overlap)
            for (_, tile, a, acc_row, accumulate), out in zip(mms, outs):
                dst = self.acc[acc_row:acc_row + len(a)]
                new = dst + out if accumulate else out
                if new.min() < -2**31 or new.max() >= 2**31:
                    raise DeviceError("accumulator overflow (int32)")
                dst[:] = new
                self.stats.macs += len(a) * cfg.rows * cfg.cols
                nz_k = int(np.any(tile != 0, axis=1).nonzero()[0].max() + 1) if tile.any() else 0
                nz_n = int(np.any(tile != 0, axis=0).nonzero()[0].max() + 1) if tile.any() else 0
                self.stats.useful_macs += len(a) * nz_k * nz_n
            self.stats.matmul_cycles_array += cyc
            self.stats.cycles["matmul"] += cyc
        # weight DMA: the first tile is always exposed; with overlap the rest
        # streams into the FIFO while the array works
        if wdma:
            if cfg.overlap and mms:
                hidden = sum(wdma[1:])
                self.stats.cycles["weights"] += wdma[0] + max(0, hidden - cyc)
            else:
                self.stats.cycles["weights"] += sum(wdma)
        phase.clear()


def requantize(v: np.ndarray, shift: int) -> np.ndarray:
    """int32 -> int8: arithmetic right shift with round-half-up, then clamp."""
    v = v.astype(np.int64)
    if shift > 0:
        v = (v + (1 << (shift - 1))) >> shift
    return np.clip(v, -128, 127).astype(np.int8)

"""Turn matrix operations into TPU programs.

This is a minimal version of layer 2 (the user-space library): enough to
drive and test the core.  It decides where matrices live in host memory and
in the Unified Buffer, splits them into array-sized tiles, and emits
instructions.

Unified Buffer layout of an M x K matrix: K is split into blocks of R columns;
block b occupies UB rows [base + b*M, base + (b+1)*M).  A layer's output
(N-blocks of C columns) has the same layout, so the next layer can read it
directly when R == C.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from .core import RamHostMemory, Stats, TPUConfig, TPUCore, requantize
from .isa import Flag, Func, Instr, Op


def _blocks(n: int, size: int) -> List[Tuple[int, int]]:
    return [(s, min(s + size, n)) for s in range(0, n, size)]


@dataclass
class UBMatrix:
    """An M x K matrix stored in the Unified Buffer in column blocks."""
    base: int
    M: int
    K: int
    block: int

    @property
    def nblocks(self) -> int:
        return len(_blocks(self.K, self.block))

    @property
    def end(self) -> int:
        return self.base + self.nblocks * self.M


def load_matrix(prog: List[Instr], host_addr: int, M: int, K: int, ub_base: int, cfg: TPUConfig) -> UBMatrix:
    """READ_HOST_MEMORY an int8 M x K row-major matrix into the UB."""
    for b, (k0, k1) in enumerate(_blocks(K, cfg.rows)):
        prog.append(Instr(Op.READ_HOST_MEMORY, [host_addr + k0, ub_base + b * M, M, k1 - k0, K]))
    return UBMatrix(ub_base, M, K, cfg.rows)


def dense(prog: List[Instr], x: UBMatrix, w_addr: int, N: int, cfg: TPUConfig,
          acc_base: int = 0, out: Optional[Tuple[str, int]] = None,
          relu: bool = False, shift: int = 0) -> Optional[UBMatrix]:
    """Emit y = act(x @ W) for W (K x N, int8, row-major at w_addr).

    out = ("ub", ub_base): requantize to int8 into the UB (returns its layout)
    out = ("host_int32", addr): write the raw int32 sums to host memory
    """
    M, K = x.M, x.K
    if x.block != cfg.rows:
        raise ValueError("input blocks must be R wide; chain layers on a square array (R == C)")
    kb = _blocks(K, cfg.rows)
    nb = _blocks(N, cfg.cols)
    if len(nb) * M <= cfg.acc_rows - acc_base:
        groups = [list(range(len(nb)))]          # all N-blocks in one matrix phase
    else:
        groups = [[j] for j in range(len(nb))]   # not enough accumulators: one at a time
        if M > cfg.acc_rows - acc_base:
            raise ValueError("M is larger than the accumulators; split the batch")
    result = None
    for g in groups:
        for j in g:
            n0, n1 = nb[j]
            acc = acc_base + (j - g[0]) * M
            for i, (k0, k1) in enumerate(kb):
                prog.append(Instr(Op.READ_WEIGHTS, [w_addr + k0 * N + n0, k1 - k0, n1 - n0, N]))
                prog.append(Instr(Op.MATMUL, [x.base + i * M, acc, M], flags=Flag.ACCUMULATE if i else 0))
        for j in g:
            n0, n1 = nb[j]
            acc = acc_base + (j - g[0]) * M
            if out is None or out[0] == "ub":
                ub_base = out[1] if out else x.end
                prog.append(Instr(Op.ACTIVATE, [acc, ub_base + j * M, M],
                                  func=Func.RELU if relu else Func.NONE, shift=shift))
                result = UBMatrix(ub_base, M, N, cfg.cols)
            elif out[0] == "host_int32":
                if relu or shift:
                    raise ValueError("host_int32 output skips the activation unit")
                prog.append(Instr(Op.WRITE_HOST_MEMORY, [acc, out[1] + n0 * 4, M, n1 - n0, N * 4],
                                  flags=Flag.FROM_ACC))
            else:
                raise ValueError(f"unknown output kind {out[0]}")
    return result


def store_matrix(prog: List[Instr], y: UBMatrix, host_addr: int) -> None:
    """WRITE_HOST_MEMORY an int8 UB matrix back to host memory, row-major."""
    for b, (n0, n1) in enumerate(_blocks(y.K, y.block)):
        prog.append(Instr(Op.WRITE_HOST_MEMORY, [y.base + b * y.M, host_addr + n0, y.M, n1 - n0, y.K]))


# ---------------------------------------------------------------- one-call helpers

class Allocator:
    def __init__(self, start: int = 0x1000):
        self.next = start

    def alloc(self, nbytes: int, align: int = 64) -> int:
        addr = (self.next + align - 1) // align * align
        self.next = addr + nbytes
        return addr


def tpu_matmul(A: np.ndarray, W: np.ndarray, cfg: TPUConfig) -> Tuple[np.ndarray, Stats, List[Instr]]:
    """int8 A (M x K) @ int8 W (K x N) -> int32, run on a fresh device."""
    A = np.asarray(A, dtype=np.int8)
    W = np.asarray(W, dtype=np.int8)
    M, K = A.shape
    N = W.shape[1]
    al = Allocator()
    a_addr, w_addr, c_addr = al.alloc(A.size), al.alloc(W.size), al.alloc(M * N * 4)
    host = RamHostMemory(al.next + 0x1000)
    host.write_matrix(a_addr, A)
    host.write_matrix(w_addr, W)
    prog: List[Instr] = []
    x = load_matrix(prog, a_addr, M, K, 0, cfg)
    dense(prog, x, w_addr, N, cfg, out=("host_int32", c_addr))
    prog.append(Instr(Op.HALT, []))
    core = TPUCore(cfg, host)
    stats = core.run(prog)
    return host.read_matrix(c_addr, (M, N), np.dtype("<i4")), stats, prog


def mlp_reference(X: np.ndarray, layers) -> np.ndarray:
    """numpy model of what the TPU computes for a chain of int8 dense layers.

    layers: list of (W int8 K x N, relu: bool, shift: int)
    """
    h = np.asarray(X, dtype=np.int8)
    for W, relu, shift in layers:
        acc = h.astype(np.int64) @ np.asarray(W, dtype=np.int64)
        if relu:
            acc = np.maximum(acc, 0)
        h = requantize(acc, shift)
    return h


def build_mlp(X: np.ndarray, layers, cfg: TPUConfig, al: Allocator):
    """Plan an MLP for a device whose DMA sees host memory addresses from ``al``.

    Returns (inputs, prog, y_addr, y_shape): ``inputs`` is a list of
    (addr, bytes) the host must place in memory before running ``prog``.
    """
    if cfg.rows != cfg.cols:
        raise ValueError("chaining layers needs a square array")
    X = np.asarray(X, dtype=np.int8)
    M, K = X.shape
    x_addr = al.alloc(X.size)
    w_addrs = [al.alloc(np.asarray(W).size) for W, _, _ in layers]
    N_out = np.asarray(layers[-1][0]).shape[1]
    y_addr = al.alloc(M * N_out)
    inputs = [(x_addr, X.tobytes())]
    inputs += [(addr, np.asarray(W, dtype=np.int8).tobytes()) for (W, _, _), addr in zip(layers, w_addrs)]
    prog: List[Instr] = []
    h = load_matrix(prog, x_addr, M, K, 0, cfg)
    for (W, relu, shift), addr in zip(layers, w_addrs):
        W = np.asarray(W)
        if W.shape[0] != h.K:
            raise ValueError(f"layer expects {W.shape[0]} inputs, got {h.K}")
        # ping-pong between two UB regions so a layer never overwrites its input
        out_base = 0 if h.base != 0 else h.end
        if out_base == 0 and out_base + len(_blocks(W.shape[1], cfg.cols)) * M > h.base:
            out_base = h.end
        h = dense(prog, h, addr, W.shape[1], cfg, out=("ub", out_base), relu=relu, shift=shift)
    store_matrix(prog, h, y_addr)
    prog.append(Instr(Op.HALT, []))
    return inputs, prog, y_addr, (M, N_out)


def tpu_mlp(X: np.ndarray, layers, cfg: TPUConfig) -> Tuple[np.ndarray, Stats, List[Instr]]:
    """Run a chain of int8 dense layers on a fresh device; activations stay on chip."""
    al = Allocator()
    inputs, prog, y_addr, shape = build_mlp(X, layers, cfg, al)
    host = RamHostMemory(al.next + 0x1000)
    for addr, data in inputs:
        host.write(addr, data)
    core = TPUCore(cfg, host)
    stats = core.run(prog)
    return host.read_matrix(y_addr, shape), stats, prog

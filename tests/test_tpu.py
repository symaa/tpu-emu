import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tpu import (DeviceError, Flag, Func, INSTR_SIZE, Instr, Op, RamHostMemory, TPUConfig,  # noqa: E402
                 TPUCore, assemble, disassemble, mlp_reference, requantize, tpu_matmul, tpu_mlp)
from systolic.driver import estimate_cycles, run_jobs  # noqa: E402


# ------------------------------------------------------------------ ISA
def test_encode_decode_roundtrip():
    prog = [Instr(Op.READ_HOST_MEMORY, [0x1000, 3, 4, 8, 64]),
            Instr(Op.READ_WEIGHTS, [0x2000, 8, 8, 32]),
            Instr(Op.MATMUL, [3, 0, 4], flags=Flag.ACCUMULATE),
            Instr(Op.ACTIVATE, [0, 10, 4], func=Func.RELU, shift=7),
            Instr(Op.WRITE_HOST_MEMORY, [0, 0x3000, 4, 8, 32], flags=Flag.FROM_ACC),
            Instr(Op.SYNC, []), Instr(Op.HALT, [])]
    code = assemble(prog)
    assert len(code) == INSTR_SIZE * len(prog)
    assert [str(i) for i in disassemble(code)] == [str(i) for i in prog]


def test_bad_opcode_and_operand_count():
    with pytest.raises(ValueError):
        Instr.decode(bytes([0x7f]) + bytes(31))
    with pytest.raises(ValueError):
        Instr(Op.MATMUL, [1, 2])


# ------------------------------------------------------------------ fast mode timing
@pytest.mark.parametrize("R,C", [(1, 1), (2, 2), (4, 4), (8, 8), (4, 8), (8, 4), (3, 5)])
@pytest.mark.parametrize("overlap", [False, True])
def test_estimate_matches_cycle_accurate(R, C, overlap):
    rng = np.random.default_rng(R * 10 + C)
    for _ in range(15):
        Ms = rng.integers(1, 25, size=rng.integers(1, 7)).tolist()
        jobs = [{"weights": [[1] * C for _ in range(R)], "a": [[1] * R for _ in range(M)]} for M in Ms]
        sim = run_jobs(jobs, R, C, overlap, record_trace=False)["cycles"]
        assert estimate_cycles(Ms, R, C, overlap) == sim


# ------------------------------------------------------------------ results
SHAPES = [(1, 1, 1), (5, 19, 11), (8, 8, 8), (3, 33, 2), (16, 9, 17)]


@pytest.mark.parametrize("mode", ["cycle", "fast"])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("M,K,N", SHAPES)
def test_tpu_matmul_int32(M, K, N, mode, overlap):
    rng = np.random.default_rng(M * K * N)
    A = rng.integers(-128, 128, (M, K))
    W = rng.integers(-128, 128, (K, N))
    C, stats, _ = tpu_matmul(A, W, TPUConfig(rows=4, cols=4, mode=mode, overlap=overlap))
    assert (C == A @ W).all()
    assert stats.total_cycles > 0


def test_cycle_and_fast_modes_agree_on_everything():
    rng = np.random.default_rng(7)
    X = rng.integers(-20, 20, (6, 30))
    layers = [(rng.integers(-8, 8, (30, 20)), True, 6), (rng.integers(-8, 8, (20, 10)), False, 5)]
    outs = [tpu_mlp(X, layers, TPUConfig(rows=8, cols=8, mode=m)) for m in ("cycle", "fast")]
    assert (outs[0][0] == outs[1][0]).all()
    assert outs[0][1].cycles == outs[1][1].cycles


@pytest.mark.parametrize("R", [4, 8])
def test_mlp_matches_reference(R):
    rng = np.random.default_rng(R)
    X = rng.integers(-128, 128, (5, 23))
    layers = [(rng.integers(-16, 16, (23, 17)), True, 8),
              (rng.integers(-16, 16, (17, 12)), True, 7),
              (rng.integers(-16, 16, (12, 3)), False, 6)]
    Y, stats, prog = tpu_mlp(X, layers, TPUConfig(rows=R, cols=R, mode="cycle"))
    assert (Y == mlp_reference(X, layers)).all()
    # the hidden activations never leave the chip: one load, one store
    ops = [i.op for i in prog]
    assert ops.count(Op.WRITE_HOST_MEMORY) == len(range(0, 3, R))
    assert stats.cycles["activate"] > 0


def test_requantize_rounds_and_saturates():
    v = np.array([[-1000, -129, -3, -2, 2, 3, 127, 1000]])
    assert requantize(v, 0).tolist() == [[-128, -128, -3, -2, 2, 3, 127, 127]]
    assert requantize(v, 1).tolist() == [[-128, -64, -1, -1, 1, 2, 64, 127]]


def test_overlap_reduces_cycles():
    rng = np.random.default_rng(3)
    A = rng.integers(-5, 5, (16, 32))
    W = rng.integers(-5, 5, (32, 32))
    seq = tpu_matmul(A, W, TPUConfig(rows=8, cols=8, overlap=False))[1]
    ovl = tpu_matmul(A, W, TPUConfig(rows=8, cols=8, overlap=True))[1]
    assert ovl.cycles["matmul"] < seq.cycles["matmul"]
    assert ovl.total_cycles < seq.total_cycles


def test_program_fetched_from_host_memory():
    host = RamHostMemory(0x4000)
    host.write_matrix(0x100, np.arange(4).reshape(1, 4))
    host.write_matrix(0x200, np.eye(4))
    prog = assemble([Instr(Op.READ_HOST_MEMORY, [0x100, 0, 1, 4, 4]),
                     Instr(Op.READ_WEIGHTS, [0x200, 4, 4, 4]),
                     Instr(Op.MATMUL, [0, 0, 1]),
                     Instr(Op.WRITE_HOST_MEMORY, [0, 0x300, 1, 4, 16], flags=Flag.FROM_ACC),
                     Instr(Op.HALT, [])])
    host.write(0x1000, prog)
    TPUCore(TPUConfig(rows=4, cols=4), host).run_from_host(0x1000, 5)
    assert host.read_matrix(0x300, (1, 4), np.dtype("<i4")).tolist() == [[0, 1, 2, 3]]


# ------------------------------------------------------------------ errors
def _core():
    return TPUCore(TPUConfig(rows=4, cols=4, fifo_depth=2, ub_rows=16, acc_rows=8), RamHostMemory(0x1000))


def test_fifo_overflow():
    with pytest.raises(DeviceError, match="FIFO full"):
        _core().run([Instr(Op.READ_WEIGHTS, [0, 4, 4, 4])] * 3)


def test_matmul_without_weights():
    with pytest.raises(DeviceError, match="empty Weight FIFO"):
        _core().run([Instr(Op.MATMUL, [0, 0, 1])])


def test_out_of_range_rows_and_dma():
    with pytest.raises(DeviceError, match="out of range"):
        _core().run([Instr(Op.READ_HOST_MEMORY, [0, 15, 2, 4, 4])])
    with pytest.raises(DeviceError, match="outside host memory"):
        _core().run([Instr(Op.READ_HOST_MEMORY, [0xffe, 0, 2, 4, 4])])
    with pytest.raises(DeviceError, match="does not fit"):
        _core().run([Instr(Op.READ_WEIGHTS, [0, 5, 4, 4])])

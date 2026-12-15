"""Layer 4: the QEMU tpu-pci device, driven through qtest (no guest OS).

Skipped unless a QEMU built with qemu/build.sh is found (TPU_QEMU=path or
./qemu-src/build/qemu-system-x86_64).
"""

import os
import socket
import struct
import tempfile
import threading

import numpy as np
import pytest

from tpu import backend as B
from tpu.compiler import mlp_reference
from tpu.core import TPUConfig
from tpu.isa import INSTR_SIZE, Instr, Op, assemble
from tpu.qtest import (CTRL_RESET, CTRL_START, IRQ_DONE, IRQ_ERROR, STATUS_BUSY, STATUS_DONE,
                       STATUS_ERROR, STATUS_READY, TpuMachine, find_qemu)

QEMU = find_qemu()
pytestmark = pytest.mark.skipif(QEMU is None, reason="QEMU with tpu-pci not built (see qemu/build.sh)")

CFG = TPUConfig(rows=8, cols=8, mode="fast")


def small_mlp(seed=0, batch=6, dims=(24, 16, 10)):
    rng = np.random.default_rng(seed)
    X = rng.integers(-128, 128, (batch, dims[0]))
    layers = [(rng.integers(-16, 16, (dims[i], dims[i + 1])), i < len(dims) - 2, 9)
              for i in range(len(dims) - 1)]
    return X, layers


@pytest.fixture
def m():
    with TpuMachine(QEMU, CFG) as mach:
        yield mach


def test_identity_registers(m):
    assert m.reg("ID") == 0x54505531
    assert m.reg("VERSION") == 0x00010000
    assert m.reg("ARRAY_DIM") == 8 | 8 << 16
    assert m.reg("UB_ROWS") == CFG.ub_rows
    assert m.reg("ACC_ROWS") == CFG.acc_rows
    assert m.reg("STATUS") == STATUS_READY
    m.set("SCRATCH", 0xDEADBEEF)
    assert m.reg("SCRATCH") == 0xDEADBEEF
    m.set("ID", 0)  # read-only
    assert m.reg("ID") == 0x54505531


def test_mlp_through_qemu_matches_numpy_and_interrupts(m):
    X, layers = small_mlp()
    m.set("IRQ_ENABLE", IRQ_DONE | IRQ_ERROR)
    Y, res = m.run_mlp(X, layers, CFG)
    np.testing.assert_array_equal(Y, mlp_reference(X, layers))
    assert res["error"] == "NONE"
    assert res["status"] & STATUS_DONE and not res["status"] & STATUS_ERROR
    assert res["irq_status"] == IRQ_DONE
    assert m.irq_asserted()
    # same numbers as running the core directly (python -m tpu prints 371)
    assert res["cycles"] == 371 == sum(res["breakdown"].values())
    assert res["instructions"] == 30
    m.set("IRQ_ACK", IRQ_DONE)
    assert m.reg("IRQ_STATUS") == 0
    assert not m.irq_asserted()
    assert m.reg("JOBS_DONE") == 1


def test_interrupt_masked_when_disabled(m):
    X, layers = small_mlp()
    Y, res = m.run_mlp(X, layers, CFG)
    assert res["irq_status"] == IRQ_DONE        # latched...
    assert not m.irq_asserted()                 # ...but the line stays low
    m.set("IRQ_ENABLE", IRQ_DONE)
    assert m.irq_asserted()


def test_back_to_back_jobs(m):
    for seed in range(3):
        X, layers = small_mlp(seed, batch=4 + seed)
        Y, _ = m.run_mlp(X, layers, CFG, base=0x20_0000 + seed * 0x1_0000)
        np.testing.assert_array_equal(Y, mlp_reference(X, layers))
    assert m.reg("JOBS_DONE") == 3


def test_bad_program_reports_error(m):
    m.set("IRQ_ENABLE", IRQ_ERROR)
    bad = bytearray(assemble([Instr(Op.HALT, [])]))
    bad[0] = 0x7F                                # no such opcode
    m.qt.memwrite(0x10_0000, bytes(bad))
    m.submit(0x10_0000, 1)
    res = m.wait_job()
    assert res["error"] == "BAD_PROGRAM"
    assert res["status"] & STATUS_ERROR and not res["status"] & STATUS_DONE
    assert res["irq_status"] == IRQ_ERROR and m.irq_asserted()
    # the device still works afterwards
    m.set("IRQ_ACK", IRQ_ERROR)
    X, layers = small_mlp()
    Y, res = m.run_mlp(X, layers, CFG)
    assert res["error"] == "NONE"
    np.testing.assert_array_equal(Y, mlp_reference(X, layers))


def test_dma_fault_on_unmapped_address(m):
    prog = assemble([Instr(Op.READ_HOST_MEMORY, [0x1000_0000, 0, 1, 8, 8]),  # past 128 MiB of RAM
                     Instr(Op.HALT, [])])
    m.qt.memwrite(0x10_0000, prog)
    m.submit(0x10_0000, 2)
    assert m.wait_job()["error"] == "DMA_FAULT"
    m.submit(0xF0_0000_0000, 4)                  # the program itself is unreachable
    assert m.wait_job()["error"] == "DMA_FAULT"


def test_empty_program(m):
    m.submit(0x10_0000, 0)
    assert m.wait_job()["error"] == "EMPTY_PROGRAM"


def test_no_backend():
    with TpuMachine(QEMU, CFG, backend=None) as mach:
        assert mach.reg("ARRAY_DIM") == 0
        assert not mach.reg("STATUS") & STATUS_READY
        mach.submit(0x10_0000, 1)
        assert mach.wait_job()["error"] == "NO_BACKEND"


def test_cycle_ns_holds_busy_for_modelled_time_and_start_while_busy():
    with TpuMachine(QEMU, CFG, cycle_ns=10) as mach:
        X, layers = small_mlp()
        from tpu.compiler import Allocator, build_mlp
        al = Allocator(0x10_0000)
        inputs, prog, y_addr, shape = build_mlp(X, layers, CFG, al)
        p_addr = al.alloc(len(prog) * INSTR_SIZE)
        for a, d in inputs:
            mach.qt.memwrite(a, d)
        mach.qt.memwrite(p_addr, assemble(prog))
        mach.submit(p_addr, len(prog))
        # the backend finishes at once, but virtual time has not moved
        mach.wait(lambda: mach.reg("CYCLES_LO") == 371, "backend result")
        assert mach.reg("STATUS") & STATUS_BUSY
        mach.set("CTRL", CTRL_START)            # driver bug: start while busy
        assert mach.reg("ERROR") == 2 and mach.reg("STATUS") & STATUS_BUSY
        step = mach.qt.clock_step()             # jump to the next timer: the job's end
        assert step >= 371 * 10
        assert not mach.reg("STATUS") & STATUS_BUSY
        assert mach.reg("STATUS") & STATUS_DONE
        Y = np.frombuffer(mach.qt.memread(y_addr, shape[0] * shape[1]), np.int8).reshape(shape)
        np.testing.assert_array_equal(Y, mlp_reference(X, layers))


def test_reset_clears_pending_completion():
    with TpuMachine(QEMU, CFG, cycle_ns=10) as mach:
        X, layers = small_mlp()
        mach.run_mlp  # noqa: B018 (keep the helper import path exercised)
        prog = assemble([Instr(Op.READ_HOST_MEMORY, [0x20_0000, 0, 1, 8, 8]), Instr(Op.HALT, [])])
        mach.qt.memwrite(0x10_0000, prog)
        mach.set("IRQ_ENABLE", IRQ_DONE)
        mach.submit(0x10_0000, 2)
        mach.wait(lambda: mach.reg("INSTRS") == 2, "backend result")
        assert mach.reg("STATUS") & STATUS_BUSY
        mach.set("CTRL", CTRL_RESET)
        assert mach.reg("STATUS") == STATUS_READY
        mach.qt.clock_step(10_000)
        assert mach.reg("STATUS") == STATUS_READY and not mach.irq_asserted()


# ------------------------------------------------------------- protocol details

class FakeBackend:
    """A scripted backend, to test what the device does mid-job."""

    def __init__(self, path):
        self.srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.srv.bind(path)
        self.srv.listen(1)
        self.conn = None
        self.accepted = threading.Event()
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        self.conn, _ = self.srv.accept()
        self.ch = B.Channel(self.conn)
        self.ch.send(B.MSG_HELLO, B.HELLO.pack(B.PROTO_VERSION, 4, 4, 64, 32))
        self.accepted.set()

    def close(self):
        if self.conn:
            self.conn.close()
        self.srv.close()


def test_reset_mid_job_aborts_backend_and_drops_its_dma():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fake.sock")
        fb = FakeBackend(path)
        with TpuMachine(QEMU, CFG, backend=path) as mach:
            assert fb.accepted.wait(5)
            assert mach.reg("ARRAY_DIM") == 4 | 4 << 16
            mach.qt.memwrite(0x10_0000, b"\x11\x22\x33\x44")
            mach.submit(0x10_0000, 1)
            assert fb.ch.recv() == (B.MSG_RUN, B.RUN.pack(0x10_0000, 1))
            # an ordinary DMA read is answered
            fb.ch.send(B.MSG_DMA_READ, B.DMA_READ.pack(0x10_0000, 4))
            assert fb.ch.recv() == (B.MSG_DMA_DATA, struct.pack("<I", 0) + b"\x11\x22\x33\x44")
            # the driver resets the device while the job is still running
            mach.set("CTRL", CTRL_RESET)
            assert mach.reg("STATUS") & STATUS_BUSY      # held until the backend confirms
            fb.ch.send(B.MSG_DMA_WRITE, B.DMA_WRITE.pack(0x10_0000) + b"\xff" * 4)
            assert fb.ch.recv() == (B.MSG_RESET, b"")   # the write was dropped, not acked
            assert mach.qt.memread(0x10_0000, 4) == b"\x11\x22\x33\x44"
            fb.ch.send(B.MSG_DONE, B.done_payload(B.DONE_ABORTED, B.Stats()))
            mach.wait(lambda: not mach.reg("STATUS") & STATUS_BUSY, "abort confirmed")
            assert mach.reg("STATUS") == STATUS_READY and mach.reg("JOBS_DONE") == 0
        fb.close()


def test_backend_lost_mid_job():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "fake.sock")
        fb = FakeBackend(path)
        with TpuMachine(QEMU, CFG, backend=path) as mach:
            assert fb.accepted.wait(5)
            mach.submit(0x10_0000, 1)
            assert fb.ch.recv()[0] == B.MSG_RUN
            fb.conn.shutdown(socket.SHUT_RDWR)
            fb.conn.close()
            res = mach.wait_job()
            assert res["error"] == "BACKEND_LOST"
            assert not mach.reg("STATUS") & STATUS_READY
        fb.close()

"""Layers 1-3 end to end: boot Linux in QEMU, load the driver, run the C self-test.

Skipped unless QEMU (qemu/build.sh) and the guest image (guest/build.sh) exist.
"""

import os
import subprocess

import numpy as np
import pytest

from tpu.compiler import tpu_mlp
from tpu.core import TPUConfig
from tpu.qtest import find_qemu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QEMU = find_qemu()
IMAGE = os.path.join(ROOT, "guest", "out", "vmlinuz")
pytestmark = pytest.mark.skipif(QEMU is None or not os.path.exists(IMAGE),
                                reason="needs QEMU (qemu/build.sh) and the guest (guest/build.sh)")


def boot(size):
    env = dict(os.environ, TPU_QEMU=QEMU, TPU_SIZE=str(size))
    out = subprocess.run([os.path.join(ROOT, "guest", "run.sh"), "--selftest"], env=env,
                         capture_output=True, text=True, timeout=600, cwd=ROOT).stdout
    return out


@pytest.mark.parametrize("size", [8, 16])
def test_guest_selftest(size):
    out = boot(size)
    assert f"tpu0: {size}x{size} systolic array" in out, out
    assert "[  58   64]" in out, out   # hello_tpu: [1 2 3] . [7 9 11] = 58
    assert "ALL TESTS PASSED" in out, out
    assert "[FAIL]" not in out, out
    # the guest's MNIST-sized MLP takes exactly as many modelled cycles as the Python core
    rng = np.random.default_rng(0)
    X = rng.integers(-128, 128, (32, 784))
    layers = [(rng.integers(-16, 16, (784, 128)), True, 9), (rng.integers(-16, 16, (128, 10)), False, 9)]
    _, stats, _ = tpu_mlp(X, layers, TPUConfig(rows=size, cols=size, mode="fast"))
    line = next(l for l in out.splitlines() if "mlp 784-128-10 b32" in l)
    assert f"error 0, {stats.total_cycles} cycles" in line, line


def test_add_own_program_and_run_it():
    env = dict(os.environ, TPU_QEMU=QEMU)
    g = os.path.join(ROOT, "guest")
    subprocess.run([os.path.join(g, "add.sh"), "examples/my_matmul.c"], env=env, cwd=ROOT,
                   check=True, capture_output=True)
    try:
        out = subprocess.run([os.path.join(g, "run.sh"), "--run", "my_matmul"], env=env, cwd=ROOT,
                             capture_output=True, text=True, timeout=600).stdout
    finally:
        subprocess.run([os.path.join(g, "add.sh"), "--clear"], cwd=ROOT, capture_output=True)
    assert "TPU result == CPU result" in out, out
    assert "--- exit code 0" in out, out

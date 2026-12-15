"""The browser visualizer runs viz/systolic.js; make sure it is exactly the
same model as the Python simulator (identical per-cycle traces)."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from systolic import run_matmul  # noqa: E402

JS = os.path.join(HERE, "..", "viz", "systolic.js")


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("rows,cols,M,K,N", [
    (4, 4, 4, 4, 4), (3, 5, 4, 2, 3), (4, 4, 4, 8, 8), (2, 3, 6, 5, 7), (4, 4, 1, 9, 5),
])
def test_same_trace(rows, cols, M, K, N, overlap):
    rng = np.random.default_rng(M * K * N)
    A = rng.integers(-4, 5, size=(M, K)).tolist()
    W = rng.integers(-4, 5, size=(K, N)).tolist()
    py = json.loads(json.dumps(run_matmul(A, W, rows, cols, overlap=overlap)["trace"]))
    script = (f"const s=require({json.dumps(JS)});"
              f"process.stdout.write(JSON.stringify(s.runMatmul({json.dumps(A)},{json.dumps(W)},"
              f"{rows},{cols},{'true' if overlap else 'false'}).trace))")
    js = json.loads(subprocess.check_output(["node", "-e", script]))
    assert js == py

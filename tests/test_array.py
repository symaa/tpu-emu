import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from systolic import HazardError, SystolicArray, make_token, run_matmul  # noqa: E402

SHAPES = [  # rows, cols, M, K, N
    (1, 1, 1, 1, 1), (2, 2, 2, 2, 2), (4, 4, 4, 4, 4), (4, 4, 7, 3, 2),
    (3, 5, 6, 3, 5), (8, 8, 10, 8, 8), (5, 3, 1, 5, 3),
    # multi-tile
    (4, 4, 4, 8, 8), (4, 4, 1, 16, 4), (4, 4, 9, 10, 7), (3, 2, 5, 7, 5),
    (2, 3, 20, 5, 9), (4, 4, 16, 16, 16),
]


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("rows,cols,M,K,N", SHAPES)
def test_matmul_matches_numpy(rows, cols, M, K, N, overlap):
    rng = np.random.default_rng(rows * 100 + cols * 10 + M + K + N)
    A = rng.integers(-5, 6, size=(M, K))
    W = rng.integers(-5, 6, size=(K, N))
    # the hardware raises HazardError if a tile ever uses the wrong weights
    res = run_matmul(A.tolist(), W.tolist(), rows, cols, overlap=overlap)
    assert res["C"] == (A @ W).tolist()


def test_empty_A():
    res = run_matmul([], [[1, 2], [3, 4]], 2, 2)
    assert res["C"] == [] and res["cycles"] == 0


def test_single_tile_cycle_count():
    # R weight pushes + 1 latch cycle, then M + R + C - 1 to stream and drain
    R = C = 4
    M = 6
    res = run_matmul(np.ones((M, 4)).tolist(), np.ones((4, 4)).tolist(), R, C, overlap=False)
    assert res["cycles"] == R + 1 + (M + R + C - 1)


def test_sequential_is_sum_of_single_tiles():
    R = C = 4
    M = 5
    one = R + 1 + (M + R + C - 1)
    res = run_matmul(np.ones((M, 8)).tolist(), np.ones((8, 8)).tolist(), R, C, overlap=False)
    assert res["cycles"] == 4 * one


def test_overlap_is_faster_and_hides_weight_loads():
    R = C = 4
    M = 16
    A = np.ones((M, 16)).tolist()
    W = np.ones((16, 16)).tolist()
    seq = run_matmul(A, W, R, C, overlap=False)
    ovl = run_matmul(A, W, R, C, overlap=True)
    assert ovl["cycles"] < seq["cycles"]
    # with M >= R the weight loads are fully hidden: A rows are issued back to back
    issues = [c["cycle"] for c in ovl["trace"]["cycles"] if c["issue"]]
    assert issues == list(range(issues[0], issues[0] + 16 * M))
    assert ovl["cycles"] == issues[0] + 16 * M + R + C - 1


def test_values_move_one_pe_per_cycle():
    """A[m][k] issued at cycle s must be in PE(k, n) at cycle s + k + n."""
    R = C = 4
    M = 3
    A = [[10 * m + k + 1 for k in range(R)] for m in range(M)]
    res = run_matmul(A, np.eye(R).tolist(), R, C, overlap=False)
    cyc = res["trace"]["cycles"]
    issued = {tuple(c["issue"]): c["cycle"] for c in cyc if c["issue"]}
    for (t, m), s in issued.items():
        for k in range(R):
            for n in range(C):
                pe = cyc[s + k + n]["pes"][k][n]
                assert pe["act"] == [A[m][k], t, m]


def test_hazard_detected_without_weights():
    sa = SystolicArray(2, 2)
    with pytest.raises(HazardError):
        sa.step([make_token(1, 0, 0), make_token(1, 0, 0)])


def test_weights_stay_in_place():
    W = [[1, 2], [3, 4]]
    res = run_matmul([[1, 1], [2, 2]], W, 2, 2, overlap=False)
    last = res["trace"]["cycles"][-1]
    assert [[pe["bank"][0] for pe in row] for row in last["pes"]] == W


def test_trace_is_json_serialisable():
    res = run_matmul([[1, 2, 3]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]], 3, 3)
    d = json.loads(json.dumps(res["trace"]))
    assert len(d["cycles"]) == res["cycles"]
    assert d["cycles"][-1]["C"] == [[1, 2, 3]]

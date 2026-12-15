"""Tile scheduling on a fixed-size systolic array.

Two layers:

* ``run_jobs(jobs, rows, cols, overlap)`` -- the scheduler.  A *job* is one
  pass through the array: an R x C weight tile plus M rows of R activations.
  Jobs run in order; the scheduler decides on which cycle each weight row is
  pushed and each activation row is issued.  Used by ``run_matmul`` below and
  by the TPU core's MatrixMultiply instructions (``tpu/core.py``).

* ``run_matmul(A, W, rows, cols, overlap)`` -- C = A @ W of any size.  W is
  cut into tiles of at most R x C (block matrix multiplication):

      C[:, nb] = sum over kb of  A[:, kb] @ W[kb, nb]

  and the partial results are summed in accumulators.

Two schedules:

* ``overlap=False`` -- one job at a time: push weights, stream A, wait until
  every output has left the array, then start the next job.
* ``overlap=True``  -- double buffering: the next job's weights are shifted in
  while the current job computes, and its A rows are issued right behind the
  current job's last row.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence

from .array import SystolicArray, make_token

A_LOOKAHEAD = 8  # how many upcoming A rows the trace records (for the visualizer)


def run_jobs(jobs: Sequence[dict], rows: int, cols: int, overlap: bool = True,
             record_trace: bool = True, max_cycles: int = 10_000_000,
             on_output: Optional[Callable[[int, int, int, float], None]] = None) -> dict:
    """Run jobs on an R x C array, cycle by cycle.

    Each job is ``{"weights": R x C list (padded), "a": M x R list (padded)}``.
    Returns ``{"outputs": [M x C per job], "cycles", "macs", "trace_cycles"}``.
    ``on_output(job, m, n, value)`` is called for every partial sum that leaves
    the array (including padded columns).
    """
    sa = SystolicArray(rows, cols)
    T = len(jobs)
    Ms = [len(j["a"]) for j in jobs]
    outputs = [[[0] * cols for _ in range(M)] for M in Ms]
    outputs_left = [M * cols for M in Ms]
    w_next, w_pushed = 0, 0
    a_job, a_m = 0, 0
    if any(M == 0 for M in Ms):
        raise ValueError("every job needs at least one row of A")

    def weight_rows(t):
        """Weight rows of job t in push order (last array row first)."""
        w = jobs[t]["weights"]
        return [list(w[r]) for r in reversed(range(rows))]

    def a_row(t, m):
        M = Ms[t]
        return [make_token(jobs[t]["a"][m][k], t, m, m == M - 1) for k in range(rows)]

    cycles = []
    while any(outputs_left):
        if sa.cycle >= max_cycles:
            raise RuntimeError("simulation did not finish")
        w_row = w_tile = None
        if w_next < T:
            if w_pushed == 0:
                may_start = sa.chain_free()
                if not overlap and w_next > 0:
                    may_start = may_start and outputs_left[w_next - 1] == 0
                if may_start:
                    w_tile = w_next
            else:
                w_tile = w_next
            if w_tile is not None:
                w_row = weight_rows(w_tile)[w_pushed]
        issue = None
        if a_job < T and sa.tile_ready_at_origin(a_job):
            issue = (a_job, a_m)
        w_pending = None
        if record_trace and w_next < T:
            pend = weight_rows(w_next)[w_pushed + (1 if w_row is not None else 0):]
            w_pending = {"tile": w_next, "rows": pend}

        out = sa.step(a_row(*issue) if issue else None, w_row, w_tile)

        if w_row is not None:
            w_pushed += 1
            if w_pushed == rows:
                w_next, w_pushed = w_next + 1, 0
        if issue:
            a_m += 1
            if a_m == Ms[a_job]:
                a_job, a_m = a_job + 1, 0
        done = []
        for n, tok in enumerate(out):
            if tok is None:
                continue
            outputs_left[tok["tile"]] -= 1
            outputs[tok["tile"]][tok["m"]][n] = tok["value"]
            done.append((tok["tile"], tok["m"], n, tok["value"]))
            if on_output:
                on_output(tok["tile"], tok["m"], n, tok["value"])

        if record_trace:
            snap = sa.snapshot()
            pend_a = []
            t, m = a_job, a_m
            while t < T and len(pend_a) < A_LOOKAHEAD:
                pend_a.append([[v["value"] for v in a_row(t, m)], t, m])
                m += 1
                if m == Ms[t]:
                    t, m = t + 1, 0
            snap.update({"cycle": sa.cycle - 1, "w_tile": w_tile,
                         "issue": list(issue) if issue else None,
                         "w_pending": w_pending, "a_pending": pend_a,
                         "_done": done, "macs": sa.total_macs()})
            cycles.append(snap)

    return {"outputs": outputs, "cycles": sa.cycle, "macs": sa.total_macs(), "trace_cycles": cycles}


def estimate_cycles(Ms: Sequence[int], rows: int, cols: int, overlap: bool) -> int:
    """Cycle count of ``run_jobs`` without simulating every PE (fast mode).

    Replays the scheduler's rules at the level of whole tiles:

    * weights of job t are pushed on cycles P_t .. P_t + R - 1;
    * PE(k, n) latches them once the push is complete *and* the last row of
      job t-2 (same bank) has passed it, i.e. at
      max(P_t + R, s_{t-2} + M_{t-2} + k + n);
    * job t's first A row is issued the cycle after PE(0,0) latched, and
      never before job t-1's rows are all issued;
    * the next push starts once every PE latched (overlap) or once every
      output of the previous job left the array (no overlap).

    The tests check it against the cycle-accurate simulation.
    """
    R, C = rows, cols
    T = len(Ms)
    if T == 0:
        return 0
    s = [0] * T          # cycle of each job's first A issue
    push = 0             # cycle the current job's weight push starts
    for t in range(T):
        done_push = push + R
        def latch(k, n):
            if t >= 2:
                return max(done_push, s[t - 2] + Ms[t - 2] + k + n)
            return done_push
        s[t] = latch(0, 0) + 1
        if t > 0:
            s[t] = max(s[t], s[t - 1] + Ms[t - 1])
        last_out = s[t] + Ms[t] + R + C - 2       # cycle the last psum leaves
        if overlap:
            push = latch(R - 1, C - 1) + 1
        else:
            push = last_out + 1
    return s[-1] + Ms[-1] + R + C - 1


def plan_tiles(K: int, N: int, rows: int, cols: int) -> List[dict]:
    tiles = []
    for nb, n0 in enumerate(range(0, N, cols)):
        for kb, k0 in enumerate(range(0, K, rows)):
            tiles.append({"id": len(tiles), "kb": kb, "nb": nb,
                          "k0": k0, "k1": min(k0 + rows, K),
                          "n0": n0, "n1": min(n0 + cols, N)})
    return tiles


def run_matmul(A: Sequence[Sequence[float]], W: Sequence[Sequence[float]],
               rows: int, cols: int, overlap: bool = True,
               record_trace: bool = True, max_cycles: int = 10_000_000) -> dict:
    """Simulate A @ W cycle by cycle.  Returns a dict with C, cycles, trace..."""
    M = len(A)
    K = len(W)
    N = len(W[0]) if K else 0
    if M and len(A[0]) != K:
        raise ValueError(f"A has {len(A[0])} columns but W has {K} rows")
    tiles = plan_tiles(K, N, rows, cols) if M else []

    jobs = []
    for tl in tiles:
        w = [[W[tl["k0"] + r][tl["n0"] + n] if (tl["k0"] + r < tl["k1"] and tl["n0"] + n < tl["n1"]) else 0
              for n in range(cols)] for r in range(rows)]
        a = [[A[m][tl["k0"] + k] if tl["k0"] + k < tl["k1"] else 0 for k in range(rows)] for m in range(M)]
        jobs.append({"weights": w, "a": a})

    C = [[0] * N for _ in range(M)]
    acc_count = [[0] * N for _ in range(M)]
    res = run_jobs(jobs, rows, cols, overlap, record_trace, max_cycles)

    trace = {"rows": rows, "cols": cols, "A": [list(r) for r in A], "W": [list(r) for r in W],
             "overlap": overlap, "tiles": tiles, "cycles": []}
    if record_trace:
        for snap in res["trace_cycles"]:
            written = []
            for t, m, n, v in snap.pop("_done"):
                tl = tiles[t]
                col = tl["n0"] + n
                if col < tl["n1"]:
                    C[m][col] += v
                    acc_count[m][col] += 1
                    written.append([m, col])
            macs = snap.pop("macs")
            snap.update({"acc_written": written, "C": [list(r) for r in C],
                         "acc_count": [list(r) for r in acc_count], "macs": macs})
            trace["cycles"].append(snap)
    else:
        for t, tl in enumerate(tiles):
            for m in range(M):
                for n in range(tl["n1"] - tl["n0"]):
                    C[m][tl["n0"] + n] += res["outputs"][t][m][n]

    cyc = res["cycles"]
    return {"C": C, "cycles": cyc, "macs": res["macs"],
            "utilization": res["macs"] / (rows * cols * cyc) if cyc else 0.0,
            "tiles": tiles, "k_tiles": len(range(0, K, rows)) if K else 0, "trace": trace}

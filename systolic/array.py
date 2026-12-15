"""Cycle-accurate weight-stationary systolic array (TPU-style) -- the hardware.

This module models only the hardware.  Splitting matrices into tiles and
deciding *when* to feed what is the job of ``driver.py``.

Hardware blocks (R rows x C cols of PEs):

* **Weight shift chain**: every PE has a shift register ``w_shift``.  When the
  driver pushes a row of weights in at the top, every column shifts down by
  one PE.  After R pushes, PE(k, n) holds the weight meant for it.
* **Two weight banks per PE (double buffering)**: tile ``t`` uses bank
  ``t % 2``.  Once the shift chain is complete, each PE copies (latches) its
  ``w_shift`` into bank ``t % 2`` *as soon as that bank is free*, i.e. once the
  last activation of tile ``t - 2`` has passed through this PE.  Activations
  sweep the array as a diagonal wavefront, so the latch also happens as a
  wavefront and the next tile can start while the previous one is draining.
* **Systolic data setup (skew)**: the driver hands in one row of A per cycle.
  Row k of the array receives it through a k-cycle delay line, so A[m][k]
  enters array row k at (issue cycle + k).
* **PEs**: activations move right one PE per cycle, partial sums move down one
  PE per cycle; each PE computes ``psum_out = psum_in + a * w[bank]``.
* Partial sums leaving the bottom edge go to the accumulators (in the driver).

Values carry tags (tile, m) so the visualizer can follow them.  ``None`` is an
empty pipeline slot (a bubble), not the value 0.

All registers update in ``step()`` from the previous cycle's state only, so no
value moves more than one PE per cycle.  The hardware checks for hazards: if
an activation of tile t reaches a PE whose bank does not hold tile t's weight,
``HazardError`` is raised.  The tests use this to show the overlapped schedule
is safe.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence


class HazardError(RuntimeError):
    """The driver fed data the hardware could not handle correctly."""


def make_token(value, tile, m, last=False) -> dict:
    return {"value": value, "tile": tile, "m": m, "last": last}


class PE:
    __slots__ = ("bank", "bank_tile", "bank_free", "w_shift", "w_shift_tile",
                 "latched", "act", "psum", "used_bank", "macs")

    def __init__(self):
        self.bank: List[Optional[float]] = [None, None]
        self.bank_tile: List[Optional[int]] = [None, None]
        self.bank_free: List[bool] = [True, True]
        self.w_shift: Optional[float] = None
        self.w_shift_tile: Optional[int] = None
        self.latched = False          # has w_shift been copied into its bank?
        self.act: Optional[dict] = None
        self.psum: Optional[dict] = None
        self.used_bank: Optional[int] = None
        self.macs = 0

    def copy(self) -> "PE":
        p = PE()
        p.bank = list(self.bank)
        p.bank_tile = list(self.bank_tile)
        p.bank_free = list(self.bank_free)
        p.w_shift, p.w_shift_tile, p.latched = self.w_shift, self.w_shift_tile, self.latched
        p.macs = self.macs
        return p


class SystolicArray:
    def __init__(self, rows: int, cols: int):
        if rows < 1 or cols < 1:
            raise ValueError("array must be at least 1x1")
        self.rows, self.cols = rows, cols
        self.reset()

    def reset(self) -> None:
        R, C = self.rows, self.cols
        self.cycle = 0
        self.pes = [[PE() for _ in range(C)] for _ in range(R)]
        # delay line of row k has k slots; slot 0 enters the array next cycle
        self.delay: List[List[Optional[dict]]] = [[None] * k for k in range(R)]
        self.chain_tile: Optional[int] = None   # tile currently in the shift chain
        self.chain_count = 0                    # rows of it pushed so far
        self.left_in: List[Optional[dict]] = [None] * R
        self.top_w: Optional[List[float]] = None
        self.bottom_out: List[Optional[dict]] = [None] * C

    # ------------------------------------------------------------ status
    def chain_complete(self) -> bool:
        return self.chain_tile is not None and self.chain_count == self.rows

    def chain_free(self) -> bool:
        """True when a new tile may start shifting in (previous one fully latched)."""
        if self.chain_tile is None:
            return True
        return self.chain_complete() and all(pe.latched for row in self.pes for pe in row)

    def tile_ready_at_origin(self, tile: int) -> bool:
        """Has PE(0,0) latched this tile's weight?  Then its A rows may be issued."""
        return self.pes[0][0].bank_tile[tile % 2] == tile

    # -------------------------------------------------------- one cycle
    def step(self, a_row: Optional[Sequence[dict]] = None,
             w_row: Optional[Sequence[float]] = None,
             w_tile: Optional[int] = None) -> List[Optional[dict]]:
        """Advance one clock cycle.

        a_row:  one row of A as R tokens (same tile and m), or None for a bubble.
        w_row:  C weights pushed in at the top of the shift chain, or None.
        Returns the partial sums leaving the bottom edge this cycle.
        """
        R, C = self.rows, self.cols
        if w_row is not None:
            if self.chain_tile != w_tile:
                if not self.chain_free():
                    raise HazardError("new weights pushed before the previous tile was latched")
                self.chain_tile, self.chain_count = w_tile, 0
            elif self.chain_count >= R:
                raise HazardError("pushed more than R weight rows for one tile")

        # skew delay lines: what enters each row of the array this cycle
        left_in: List[Optional[dict]] = []
        new_delay: List[List[Optional[dict]]] = []
        for k in range(R):
            incoming = None if a_row is None else a_row[k]
            if k == 0:
                left_in.append(incoming)
                new_delay.append([])
            else:
                line = self.delay[k]
                left_in.append(line[0])
                new_delay.append(line[1:] + [incoming])

        old = self.pes
        new = [[old[k][n].copy() for n in range(C)] for k in range(R)]
        complete = self.chain_complete()
        for k in range(R):
            for n in range(C):
                o, p = old[k][n], new[k][n]
                # 1. MAC: activation from the left, partial sum from above
                a = left_in[k] if n == 0 else old[k][n - 1].act
                p.act, p.psum, p.used_bank = a, None, None
                if a is not None:
                    b = a["tile"] % 2
                    if o.bank_tile[b] != a["tile"]:
                        raise HazardError(
                            f"cycle {self.cycle}: tile {a['tile']} reached PE({k},{n}) "
                            f"before its weight was latched")
                    above = None if k == 0 else old[k - 1][n].psum
                    if above is not None and (above["tile"], above["m"]) != (a["tile"], a["m"]):
                        raise HazardError(f"cycle {self.cycle}: misaligned partial sum at PE({k},{n})")
                    base = above["value"] if above is not None else 0
                    p.psum = make_token(base + a["value"] * o.bank[b], a["tile"], a["m"])
                    p.used_bank = b
                    p.macs += 1
                    if a["last"]:
                        p.bank_free[b] = True       # tile is done with this bank
                # 2. latch the shift register into its bank once that bank is free
                if complete and not o.latched and o.w_shift_tile is not None:
                    b = o.w_shift_tile % 2
                    if o.bank_free[b]:
                        p.bank[b], p.bank_tile[b] = o.w_shift, o.w_shift_tile
                        p.bank_free[b] = False
                        p.latched = True
                # 3. shift the weight chain down
                if w_row is not None:
                    src_val = w_row[n] if k == 0 else old[k - 1][n].w_shift
                    src_tile = w_tile if k == 0 else old[k - 1][n].w_shift_tile
                    p.w_shift, p.w_shift_tile, p.latched = src_val, src_tile, False

        bottom_out = [old[R - 1][n].psum for n in range(C)]
        self.pes, self.delay = new, new_delay
        if w_row is not None:
            self.chain_count += 1
        self.left_in = left_in
        self.top_w = list(w_row) if w_row is not None else None
        self.bottom_out = bottom_out
        self.cycle += 1
        return bottom_out

    # ------------------------------------------------------------ snapshot
    def snapshot(self) -> Dict:
        """State after the last step(), as plain JSON-able data.

        A token is written as [value, tile, m].
        """
        def t(x):
            return None if x is None else [x["value"], x["tile"], x["m"]]
        return {
            "left_in": [t(x) for x in self.left_in],
            "top_w": self.top_w,
            "bottom_out": [t(x) for x in self.bottom_out],
            "delay": [[t(x) for x in line] for line in self.delay],
            "pes": [[{
                "bank": list(pe.bank), "bank_tile": list(pe.bank_tile),
                "w_shift": pe.w_shift, "w_shift_tile": pe.w_shift_tile, "latched": pe.latched,
                "act": t(pe.act), "psum": t(pe.psum), "used_bank": pe.used_bank,
            } for pe in row] for row in self.pes],
        }

    def total_macs(self) -> int:
        return sum(pe.macs for row in self.pes for pe in row)

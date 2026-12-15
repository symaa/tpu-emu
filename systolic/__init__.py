"""TPU-style weight-stationary systolic array emulator.

    from systolic import run_matmul
    res = run_matmul(A, W, rows=4, cols=4, overlap=True)
    res["C"], res["cycles"], res["trace"]
"""

from .array import HazardError, PE, SystolicArray, make_token
from .driver import plan_tiles, run_matmul

__all__ = ["SystolicArray", "PE", "HazardError", "make_token", "run_matmul", "plan_tiles"]

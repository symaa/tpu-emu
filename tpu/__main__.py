"""Demo: run an int8 MLP on the TPU core and print the program and cycle breakdown.

    python -m tpu                          # small 2-layer MLP on an 8x8 array, cycle-accurate
    python -m tpu --mnist-size             # 784 -> 128 -> 10, batch 32, 16x16 array, fast mode
    python -m tpu --show-program           # also print every instruction
"""

import argparse
import time

import numpy as np

from .compiler import mlp_reference, tpu_mlp
from .core import TPUConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mnist-size", action="store_true")
    ap.add_argument("--size", type=int, default=None, help="array size R = C")
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--mode", choices=["cycle", "fast"], default=None)
    ap.add_argument("--no-overlap", action="store_true")
    ap.add_argument("--show-program", action="store_true")
    args = ap.parse_args()

    if args.mnist_size:
        dims, size, batch, mode = [784, 128, 10], 16, 32, "fast"
    else:
        dims, size, batch, mode = [24, 16, 10], 8, 6, "cycle"
    size = args.size or size
    batch = args.batch or batch
    mode = args.mode or mode

    rng = np.random.default_rng(0)
    X = rng.integers(-128, 128, (batch, dims[0]))
    layers = [(rng.integers(-16, 16, (dims[i], dims[i + 1])), i < len(dims) - 2, 9)
              for i in range(len(dims) - 1)]
    cfg = TPUConfig(rows=size, cols=size, mode=mode, overlap=not args.no_overlap)
    t0 = time.time()
    Y, stats, prog = tpu_mlp(X, layers, cfg)
    dt = time.time() - t0

    print(f"MLP {' -> '.join(map(str, dims))}, batch {batch}, {size}x{size} array, mode={mode}, "
          f"overlap={cfg.overlap}")
    if args.show_program:
        for i, ins in enumerate(prog):
            print(f"  {i:4d}  {ins}")
    print(f"  matches numpy reference: {(Y == mlp_reference(X, layers)).all()}")
    print(f"  {stats.summary(cfg)}")
    total = stats.total_cycles
    for k, v in stats.cycles.items():
        print(f"    {k:<9} {v:8d} cycles  {v / total:6.1%}  {'#' * round(40 * v / total)}")
    print(f"  simulated in {dt:.2f} s")


if __name__ == "__main__":
    main()

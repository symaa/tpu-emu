"""Command-line demo.

    python -m systolic                              # 4x4 array, A 4x8, W 8x8 (4 tiles)
    python -m systolic --no-overlap                 # one tile at a time
    python -m systolic -M 6 -K 8 -N 8 --trace trace.json   # for viz/index.html
"""

import argparse
import json
import random

from .driver import run_matmul


def main():
    ap = argparse.ArgumentParser(description="Weight-stationary systolic array demo")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("-M", type=int, default=4, help="rows of A")
    ap.add_argument("-K", type=int, default=8, help="cols of A = rows of W")
    ap.add_argument("-N", type=int, default=8, help="cols of W")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-overlap", action="store_true", help="drain the array between tiles")
    ap.add_argument("--trace", help="write per-cycle trace JSON for viz/index.html")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    A = [[rng.randint(-3, 3) for _ in range(args.K)] for _ in range(args.M)]
    W = [[rng.randint(-3, 3) for _ in range(args.N)] for _ in range(args.K)]
    ref = [[sum(A[m][k] * W[k][n] for k in range(args.K)) for n in range(args.N)] for m in range(args.M)]

    print(f"array {args.rows}x{args.cols}, A {args.M}x{args.K}, W {args.K}x{args.N}")
    results = {}
    for overlap in (False, True):
        r = run_matmul(A, W, args.rows, args.cols, overlap=overlap)
        results[overlap] = r
        name = "overlap (double buffering)" if overlap else "one tile at a time       "
        print(f"  {name}: {r['cycles']:4d} cycles, PE utilization {r['utilization']:.1%}, "
              f"correct: {r['C'] == ref}")
    print(f"  tiles: {len(results[True]['tiles'])}, saved "
          f"{1 - results[True]['cycles'] / results[False]['cycles']:.1%} cycles with overlap")
    if args.trace:
        tr = results[not args.no_overlap]["trace"]
        with open(args.trace, "w", encoding="utf-8") as f:
            json.dump(tr, f)
        print("trace written to", args.trace)


if __name__ == "__main__":
    main()

"""Benchmark of the physics step: time of step_n(k=30) for several batch sizes N.

Run from the repository root:  python scripts\\bench_physics.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.physics import CarParams, make_controls, make_state, step_n  # noqa: E402

DT = 1e-3
K = 30            # frame skip: one agent step = 30 physics steps
BATCH_SIZES = (1, 16, 64, 256)


def bench(n: int, p: CarParams, repeats: int) -> float:
    """Best-of-3 mean time of one step_n(k=K) call for n cars, seconds."""
    rng = np.random.default_rng(0)
    s = make_state(n, vx=30.0, params=p)
    c = make_controls(n, throttle=rng.uniform(0, 1, n), steer=rng.uniform(-0.1, 0.1, n))
    s = step_n(s, c, p, DT, K)  # warm-up
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(repeats):
            s = step_n(s, c, p, DT, K)
        best = min(best, (time.perf_counter() - t0) / repeats)
    return best


def main() -> None:
    p = CarParams()
    print(f"step_n(k={K}), dt = {DT * 1e3:g} ms")
    print(f"{'N':>5} | {'ms / step_n':>11} | {'us / physics step':>17} | {'agent car-steps/s':>17}")
    print("-" * 61)
    for n in BATCH_SIZES:
        t = bench(n, p, repeats=20)
        print(f"{n:>5} | {t * 1e3:>11.2f} | {t / K * 1e6:>17.1f} | {n / t:>17.0f}")


if __name__ == "__main__":
    main()

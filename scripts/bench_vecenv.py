"""Benchmark of the SB3 vector environment: car-steps per second in modes inproc and workers.

Technical track, random actions, autoreset on, no network updates. One car-step is one
agent step of one car. Run from the repository root:  python scripts\\bench_vecenv.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.train.vecenv import CoreVecEnv  # noqa: E402

CASES = (
    ("inproc", 1, 512),
    ("inproc", 1, 1024),
    ("workers", 2, 512),
    ("workers", 3, 512),
    ("workers", 4, 512),
    ("workers", 5, 512),
    ("workers", 6, 512),
)
STEPS = 60
TARGET_CASE, TARGET = ("workers", 5, 512), 40_000.0   # design goal: car-steps/s at M = 5, N = 512


def bench(mode: str, m: int, n: int, steps: int) -> float:
    """Car-steps per second over ``steps`` steps after a warm-up."""
    rng = np.random.default_rng(0)
    with CoreVecEnv("technical", m, n, seed=0, mode=mode) as env:
        env.reset()
        actions = rng.uniform(-1.0, 1.0, (steps + 2, m * n, 3)).astype(np.float32)
        actions[..., 1] = np.abs(actions[..., 1])
        for a in actions[:2]:                      # warm-up
            env.step_async(a)
            env.step_wait()
        t0 = time.perf_counter()
        for a in actions[2:]:
            env.step_async(a)
            env.step_wait()
        dt = time.perf_counter() - t0
    return m * n * steps / dt


def main() -> None:
    print(f"CoreVecEnv, technical track, random actions, {STEPS} steps per case")
    print(f"{'mode':>8} | {'M':>2} | {'N':>5} | {'M*N':>5} | {'car-steps/s':>11}")
    print("-" * 44)
    result = {}
    for mode, m, n in CASES:
        r = bench(mode, m, n, STEPS)
        result[(mode, m, n)] = r
        print(f"{mode:>8} | {m:>2} | {n:>5} | {m * n:>5} | {r:>11.0f}")
    got = result[TARGET_CASE]
    ok = got >= TARGET
    mode, m, n = TARGET_CASE
    print(f"\n{mode} M = {m}, N = {n}: {got:.0f} car-steps/s, goal >= {TARGET:.0f}: {'OK' if ok else 'BELOW GOAL'}")


if __name__ == "__main__":
    main()

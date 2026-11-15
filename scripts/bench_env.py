"""Benchmark of the environment core: car-steps per second for several batch sizes N.

Technical track, random actions, autoreset on. One car-step is one agent step (k = 50
physics steps) of one car. Run from the repository root:  python scripts\\bench_env.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.env import RaceEnvCore  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.track import technical  # noqa: E402

BATCH_SIZES = (1, 64, 256)
STEPS = 200
TARGET_N, TARGET = 256, 5000.0   # design goal: car-steps/s at N = 256


def bench(track, params, n: int, steps: int) -> tuple[float, float]:
    """Best-of-3 mean time of one core step and the share of cars reset per step."""
    core = RaceEnvCore(track, params, n)
    core.reset(seed=0)
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1.0, 1.0, (steps, n, 3)).astype(np.float32)
    actions[..., 1] = np.abs(actions[..., 1])
    core.step(actions[0])  # warm-up
    best, resets = np.inf, 0
    for _ in range(3):
        resets = 0
        t0 = time.perf_counter()
        for a in actions:
            _, _, term, trunc, _ = core.step(a)
            resets += int(np.count_nonzero(term | trunc))
        best = min(best, (time.perf_counter() - t0) / steps)
    return best, resets / (steps * n)


def main() -> None:
    track, params = technical(), CarParams()
    core = RaceEnvCore(track, params, 1)
    print(f"RaceEnvCore.step, k = {core.cfg.k}, T = {core.cfg.T * 1e3:g} ms, technical track, random actions")
    print(f"{'N':>5} | {'ms / step':>9} | {'car-steps/s':>11} | {'resets / car-step':>17}")
    print("-" * 52)
    result = {}
    for n in BATCH_SIZES:
        t, r = bench(track, params, n, STEPS)
        result[n] = n / t
        print(f"{n:>5} | {t * 1e3:>9.2f} | {n / t:>11.0f} | {r:>17.3f}")
    ok = result[TARGET_N] >= TARGET
    print(f"\nN = {TARGET_N}: {result[TARGET_N]:.0f} car-steps/s, goal >= {TARGET:.0f}: {'OK' if ok else 'BELOW GOAL'}")


if __name__ == "__main__":
    main()

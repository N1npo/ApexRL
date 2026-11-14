"""Benchmark of track localization against the physics step on the technical track.

Per agent step and batch size N: hinted projection of the CG, hinted projection of the
4 wheels (track limits), and step_n(k=30) for comparison; plus the time of building the
technical track (make_track with validation).

Run from the repository root:  python scripts\bench_track.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.physics import CarParams, make_controls, make_state, step_n  # noqa: E402
from racing.track import pose_at, project, technical, wheels_on_track  # noqa: E402

DT = 1e-3
K = 30            # frame skip: one agent step = 30 physics steps
BATCH_SIZES = (1, 16, 64, 256)
SHIFT = 4.0       # m moved along the track between agent steps (~ 133 m/s * 30 ms upper bound)


def best_of(fn, repeats: int) -> float:
    """Best-of-3 mean time of fn(), seconds."""
    fn()  # warm-up
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        best = min(best, (time.perf_counter() - t0) / repeats)
    return best


def bench(n: int, track, p: CarParams) -> tuple[float, float, float]:
    rng = np.random.default_rng(0)
    s0 = rng.uniform(0.0, track.L, n)
    e = rng.uniform(-5.0, 5.0, n)
    x0, y0, psi = pose_at(track, s0, e, rng.uniform(-0.3, 0.3, n))
    hint = project(track, x0, y0).seg
    x1, y1, psi1 = pose_at(track, s0 + SHIFT, e, rng.uniform(-0.3, 0.3, n))
    state = make_state(n, params=p)
    state[:, 0], state[:, 1], state[:, 2] = x1, y1, psi1

    t_cg = best_of(lambda: project(track, x1, y1, hint=hint), repeats=200)
    t_wheels = best_of(lambda: wheels_on_track(track, state, p, hint=hint), repeats=200)

    phys = make_state(n, vx=30.0, params=p)
    c = make_controls(n, throttle=rng.uniform(0, 1, n), steer=rng.uniform(-0.1, 0.1, n))
    t_step = best_of(lambda: step_n(phys, c, p, DT, K), repeats=10)
    return t_cg, t_wheels, t_step


def main() -> None:
    t0 = time.perf_counter()
    track = technical()
    t_build = time.perf_counter() - t0
    print(f"make_track(technical): {t_build * 1e3:.0f} ms  (L = {track.L:.1f} m, M = {track.M} points)")
    print()
    p = CarParams()
    print(f"Localization per agent step vs step_n(k={K}), dt = {DT * 1e3:g} ms")
    print(f"{'N':>5} | {'CG, ms':>7} | {'4 wheels, ms':>12} | {'step_n, ms':>10} | {'(CG+wheels)/step_n':>18}")
    print("-" * 66)
    for n in BATCH_SIZES:
        t_cg, t_w, t_s = bench(n, track, p)
        share = (t_cg + t_w) / t_s
        print(f"{n:>5} | {t_cg * 1e3:>7.3f} | {t_w * 1e3:>12.3f} | {t_s * 1e3:>10.2f} | {share * 100:>17.1f}%")


if __name__ == "__main__":
    main()

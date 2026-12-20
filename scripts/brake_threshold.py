"""Front lock-up threshold of the brake and the proposed ``brake_gain`` (design D3 of add-brake-gain).

Physical measurement, no training: ``RaceEnvCore`` on the straight of ``technical``
(s = 50 m, on the centerline along the tangent) with ``brake_gain`` = 1.0, so the pedal
-b gives the physical brake b. Every brake level of the grid is one car of the batch.

- Steering 0.3 and 0.6, v0 = 25 and 50 m/s: the steering target and the pedal -b are held
  for 0.5 s; the metric is the yaw rate r at the end and the ratio r(b) / r(0).
- Steering 0, v0 = 50 m/s: mean deceleration over 1 s for every b.

The threshold of a cell is the largest b whose ratio is >= 0.5 together with every smaller
b. Cells where the car without brake ends its episode (off track, spin) within 0.5 s are
excluded. ``brake_gain`` = smallest threshold minus a 0.05 margin, rounded down to 0.05; it
is checked against the deceleration of >= 1 g.

Run from the repository root:  python scripts\\brake_threshold.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.env import RaceEnvCore  # noqa: E402
from racing.env.config import EnvConfig  # noqa: E402
from racing.env.core import NONE, REASONS  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.physics import state as st  # noqa: E402
from racing.track import technical  # noqa: E402

S0 = 50.0                       # m, start on the start/finish straight
STEERS = (0.3, 0.6)
SPEEDS = (25.0, 50.0)           # m/s
B = np.round(np.arange(0.0, 1.0 + 1e-9, 0.05), 2)
TURN_TIME = 0.5                 # s
DECEL_TIME = 1.0                # s
DECEL_SPEED = 50.0              # m/s
RATIO_MIN = 0.5
MARGIN = 0.05
STEP = 0.05
G = 9.81                        # m/s^2


def hold(track, params, cfg: EnvConfig, steer: float, v0: float, seconds: float):
    """Hold steering target ``steer`` and pedal -b for every b of the grid.

    Returns the yaw rate r (N,), vx (N,) at the end and the end reason of each car (N,)
    (``NONE`` if the episode did not end).
    """
    n = len(B)
    core = RaceEnvCore(track, params, n, cfg)
    core.reset_cars(np.ones(n, dtype=bool), S0, 0.0, 0.0, v0)
    actions = np.column_stack([np.full(n, steer), -B])
    reason = np.full(n, NONE, dtype=np.int8)
    for _ in range(cfg.ticks(seconds)):
        _, _, term, trunc, info = core.step(actions, autoreset=False)
        first = (reason == NONE) & (term | trunc)
        reason[first] = info["reason"][first]
    state = core.session.state
    return state[:, st.R].copy(), state[:, st.VX].copy(), reason


def threshold(ratio: np.ndarray) -> float:
    """Largest b whose ratio is >= RATIO_MIN together with every smaller b."""
    ok = ratio >= RATIO_MIN
    k = len(ok) if ok.all() else int(np.argmin(ok))
    return float(B[k - 1]) if k > 0 else 0.0


def main() -> None:
    track, params = technical(), CarParams()
    cfg = EnvConfig(brake_gain=1.0)
    print(f"technical, s0 = {S0:.0f} m, brake_gain = 1.0, T = {cfg.T * 1e3:.0f} ms\n")

    thresholds: dict[tuple[float, float], float] = {}
    for steer in STEERS:
        print(f"steering {steer}: yaw rate r after {TURN_TIME} s, rad/s (ratio r(b)/r(0))")
        print("   b  " + "".join(f"   v0={v:>4.0f}        " for v in SPEEDS))
        rows = {}
        for v0 in SPEEDS:
            r, _, reason = hold(track, params, cfg, steer, v0, TURN_TIME)
            rows[v0] = (r, reason)
        for i, b in enumerate(B):
            cells = []
            for v0 in SPEEDS:
                r, reason = rows[v0]
                mark = "" if reason[i] == NONE else f" {REASONS[reason[i]]}"
                cells.append(f"{r[i]:6.2f} ({r[i] / r[0]:5.2f}){mark:<6}")
            print(f"{b:5.2f}  " + "  ".join(cells))
        for v0 in SPEEDS:
            r, reason = rows[v0]
            if reason[0] != NONE:
                print(f"  v0={v0:.0f}: excluded, without brake the episode ends ({REASONS[reason[0]]})")
                continue
            thresholds[(steer, v0)] = threshold(r / r[0])
            print(f"  v0={v0:.0f}: lock-up threshold b = {thresholds[(steer, v0)]:.2f}")
        print()

    _, vx, reason = hold(track, params, cfg, 0.0, DECEL_SPEED, DECEL_TIME)
    decel = (DECEL_SPEED - vx) / DECEL_TIME
    print(f"straight, v0 = {DECEL_SPEED:.0f} m/s: mean deceleration over {DECEL_TIME} s")
    for i, b in enumerate(B):
        mark = "" if reason[i] == NONE else f"  {REASONS[reason[i]]}"
        print(f"{b:5.2f}  {decel[i]:6.2f} m/s^2  {decel[i] / G:4.2f} g{mark}")
    print()

    if not thresholds:
        print("no valid cell, no brake_gain proposed")
        return
    (steer_min, v_min), b_min = min(thresholds.items(), key=lambda kv: kv[1])
    gain = math.floor(round((b_min - MARGIN) / STEP, 6)) * STEP
    i = int(np.argmin(np.abs(B - gain)))
    print(f"smallest threshold {b_min:.2f} (steering {steer_min}, v0 = {v_min:.0f} m/s)")
    print(f"proposed brake_gain = {gain:.2f}: deceleration {decel[i]:.2f} m/s^2 = {decel[i] / G:.2f} g", end="")
    print(" (>= 1 g, ok)" if decel[i] >= G else " (< 1 g: threshold and 1 g are not compatible, discuss)")


if __name__ == "__main__":
    main()

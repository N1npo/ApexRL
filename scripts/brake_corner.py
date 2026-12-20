"""Scripted check of the first corner of ``technical`` with the brake scale (design D6 of add-brake-gain).

A simple controller without learning drives one car through ``RaceEnvCore`` with actions in
[-1, 1], so it gets the same ``brake_gain`` as the agent:

- steering: pure pursuit on a centerline point 15-25 m ahead (``pose_at``);
- pedal: P controller towards the safe-speed profile (a_ref = g) at the current s,
  clipped to [-1, 1].

Standing start on the start line. Prints whether the exit of the first corner
(turn(90 deg, R=60)) was passed without leaving the track, the smallest pedal in the
braking zone, the end reason and the lap time when the lap is closed.

Run from the repository root:  python scripts\\brake_corner.py [--brake-gain G]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.env import RaceEnvCore  # noqa: E402
from racing.env.config import EnvConfig  # noqa: E402
from racing.env.core import NONE, REASONS  # noqa: E402
from racing.env.profile import profile_at  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.physics import state as st  # noqa: E402
from racing.track import pose_at, technical, wrap_angle  # noqa: E402

LOOKAHEAD_MIN, LOOKAHEAD_MAX = 15.0, 25.0   # m
LOOKAHEAD_TIME = 0.4                         # s, lookahead = clip(vx * time, min, max)
K_PEDAL = 0.5                                # pedal per m/s of speed error
KAPPA_EPS = 1e-6                             # 1/m, a straight on the grid


def first_corner(track, profile) -> tuple[float, float, float]:
    """(start of the braking zone, entry, exit) of the first corner in s, m.

    The corner is the first run of the grid with |kappa| > KAPPA_EPS; the braking zone
    starts where the safe-speed profile begins to fall before it.
    """
    curved = np.abs(track.kappa) > KAPPA_EPS
    i_in = int(np.argmax(curved))
    i_out = i_in + int(np.argmin(curved[i_in:]))
    i_brake = i_in
    while i_brake > 0 and profile[i_brake - 1] > profile[i_brake]:
        i_brake -= 1
    return float(track.s[i_brake]), float(track.s[i_in]), float(track.s[i_out])


def drive(brake_gain: float | None) -> dict:
    track, params = technical(), CarParams()
    cfg = EnvConfig() if brake_gain is None else EnvConfig(brake_gain=brake_gain)
    core = RaceEnvCore(track, params, 1, cfg)
    s_brake, s_in, s_out = first_corner(track, core.profile)
    core.reset_cars(np.ones(1, dtype=bool), 0.0, 0.0, 0.0, 0.0)

    out = {
        "brake_gain": cfg.brake_gain, "s_brake": s_brake, "s_in": s_in, "s_out": s_out,
        "passed": False, "min_pedal": 0.0, "v_entry": np.nan, "reason": REASONS[NONE], "lap_time": np.nan,
        "s_end": 0.0, "time": 0.0,
    }
    progress_exit = s_out          # progress from the standing start, no lap wrap before the corner
    for _ in range(cfg.eval_limit_ticks):
        sess = core.session
        x, y, psi = sess.state[0, st.X], sess.state[0, st.Y], sess.state[0, st.PSI]
        vx = sess.state[0, st.VX]
        s = sess.s[0]
        ld = float(np.clip(vx * LOOKAHEAD_TIME, LOOKAHEAD_MIN, LOOKAHEAD_MAX))
        tx, ty, _ = pose_at(track, s + ld, 0.0, 0.0)
        alpha = wrap_angle(np.arctan2(ty - y, tx - x) - psi)
        steer = np.arctan2(2.0 * params.L * np.sin(alpha), ld) / params.delta_max
        pedal = K_PEDAL * (float(profile_at(track, core.profile, s)) - vx)
        a = np.clip(np.array([[steer, pedal]], dtype=np.float64), -1.0, 1.0)

        in_zone = not out["passed"] and s_brake <= s <= s_out
        if in_zone:
            out["min_pedal"] = min(out["min_pedal"], float(a[0, 1]))
        if not out["passed"] and np.isnan(out["v_entry"]) and s >= s_in:
            out["v_entry"] = float(vx)

        _, _, term, trunc, info = core.step(a, autoreset=False)
        if not out["passed"] and core.session.progress[0] >= progress_exit and not (term[0] or trunc[0]):
            out["passed"] = True
        if np.isfinite(info["lap_time"][0]):
            out["lap_time"] = float(info["lap_time"][0])
            out["reason"] = "lap"
            break
        if term[0] or trunc[0]:
            out["reason"] = REASONS[int(info["reason"][0])]
            break
    out["s_end"] = float(core.session.s[0])
    out["time"] = float(core.session.time[0])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scripted first corner of technical with the brake scale.")
    ap.add_argument("--brake-gain", type=float, default=None, help="default: EnvConfig().brake_gain")
    a = ap.parse_args(argv)
    r = drive(a.brake_gain)
    print(f"technical, brake_gain = {r['brake_gain']:g}")
    print(f"first corner: braking zone from s = {r['s_brake']:.0f} m, entry {r['s_in']:.0f} m, exit {r['s_out']:.0f} m")
    print(f"exit passed     {'yes' if r['passed'] else 'no'}")
    print(f"min pedal       {r['min_pedal']:.2f} in the braking zone")
    print(f"vx at entry     {r['v_entry']:.1f} m/s")
    print(f"end             {r['reason']} at s = {r['s_end']:.0f} m, t = {r['time']:.2f} s")
    lap = f"{r['lap_time']:.2f} s" if np.isfinite(r["lap_time"]) else "not closed"
    print(f"lap (standing)  {lap}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

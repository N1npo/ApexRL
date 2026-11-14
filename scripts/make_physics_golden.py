"""Record the physics golden file tests/physics/golden_step.npz (design D5 of
optimize-physics-overhead).

The golden file protects the physics against unintended changes: tests compare
step() and step_n(k=30) with it at rtol = atol = 1e-12. Recreate it ONLY when the
physics is changed on purpose, as part of that change:

    python scripts\\make_physics_golden.py

The output is byte-for-byte reproducible (fixed zip timestamps, fixed seed).
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.physics import CarParams, make_controls, make_state, step, step_n  # noqa: E402
from racing.physics import state as st  # noqa: E402

OUT = ROOT / "tests" / "physics" / "golden_step.npz"
DT = 1e-3
K = 30
SEED = 20261114
_ZIP_DATE = (2026, 1, 1, 0, 0, 0)


def scenarios(p: CarParams) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Name -> (state (N, 21), controls (N, 4)); states are kept away from branch thresholds."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # rest, no controls: viscous forces, fade = 1
    out["rest"] = make_state(1, params=p), make_controls(1)

    # launch from standstill, full throttle: MF / viscous blending around v_low
    out["launch"] = make_state(1, params=p), make_controls(1, throttle=1.0)

    # full brake from 30 m/s: brake clamp, lock-up
    out["brake"] = make_state(1, vx=30.0, params=p), make_controls(1, brake=1.0)

    # 50 m/s, steer 0.2, throttle 0.5: combined slip, load transfer, aero
    out["turn"] = make_state(1, vx=50.0, params=p), make_controls(1, throttle=0.5, steer=0.2)

    # drift: vy = 5 m/s, r = 1 rad/s, large slip angles
    s = make_state(1, vx=25.0, params=p)
    s[:, st.VY] = 5.0
    s[:, st.R] = 1.0
    s[:, st.ALPHA] = [-0.25, -0.24, -0.15, -0.14]
    s[:, st.KAPPA] = [0.0, 0.0, 0.08, 0.09]
    s[:, st.AY_F] = -12.0
    out["drift"] = s, make_controls(1, throttle=0.8, steer=-0.1)

    # gear R, full throttle, backwards at 4.5 m/s: reverse torque fade-out
    s = make_state(1, vx=-4.5, params=p)
    s[:, st.GEAR] = st.GEAR_R
    out["reverse"] = s, make_controls(1, throttle=1.0)

    # gear change request at low speed: update_gear
    out["gear_change"] = make_state(1, vx=0.2, params=p), make_controls(1, throttle=0.3, gear_request=-1.0)

    # N = 256 random states and controls in the admissible ranges
    n = 256
    rng = np.random.default_rng(SEED)
    s = make_state(n, params=p)
    s[:, st.X] = rng.uniform(-500.0, 500.0, n)
    s[:, st.Y] = rng.uniform(-500.0, 500.0, n)
    s[:, st.PSI] = rng.uniform(-np.pi, np.pi, n)
    s[:, st.VX] = rng.uniform(-5.0, 80.0, n)
    s[:, st.VY] = rng.uniform(-3.0, 3.0, n)
    s[:, st.R] = rng.uniform(-1.0, 1.0, n)
    s[:, st.OMEGA] = s[:, [st.VX]] / p.wheel_radius * rng.uniform(0.9, 1.1, (n, 4))
    s[:, st.KAPPA] = rng.uniform(-0.3, 0.3, (n, 4))
    s[:, st.ALPHA] = rng.uniform(-0.3, 0.3, (n, 4))
    s[:, st.AX_F] = rng.uniform(-15.0, 10.0, n)
    s[:, st.AY_F] = rng.uniform(-15.0, 15.0, n)
    s[:, st.GEAR] = np.where(rng.uniform(size=n) < 0.2, st.GEAR_R, st.GEAR_D)
    c = make_controls(
        n,
        throttle=rng.uniform(0.0, 1.0, n),
        brake=rng.uniform(0.0, 1.0, n) * (rng.uniform(size=n) < 0.3),
        steer=rng.uniform(-0.5, 0.5, n),  # beyond delta_max too: steer clamp
        gear_request=rng.choice([-1.0, 0.0, 1.0], n, p=[0.1, 0.8, 0.1]),
    )
    out["random256"] = s, c
    return out


def compute(p: CarParams) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {"dt": np.array(DT), "k": np.array(K)}
    for name, (s, c) in scenarios(p).items():
        arrays[f"{name}__state"] = s
        arrays[f"{name}__controls"] = c
        arrays[f"{name}__step1"] = step(s, c, p, DT)
        arrays[f"{name}__step{K}"] = step_n(s, c, p, DT, K)
    return arrays


def save_reproducible(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Like np.savez, but with fixed zip timestamps so reruns give identical bytes."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asarray(arrays[key], order="C"), allow_pickle=False)
            zf.writestr(zipfile.ZipInfo(f"{key}.npy", date_time=_ZIP_DATE), buf.getvalue())


def main() -> None:
    arrays = compute(CarParams())
    save_reproducible(OUT, arrays)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(arrays)} arrays)")


if __name__ == "__main__":
    main()

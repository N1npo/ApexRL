"""Powertrain and brakes: pedals and gear -> wheel torques (design D10).

Abstract drive limited by torque and power (no engine, no gearbox), open
differentials, front/rear split by ``drive_split_front``. Gears: D (+1), R (-1).
"""

from __future__ import annotations

import numpy as np

from .params import CarParams


def update_gear(
    gear: np.ndarray, gear_request: np.ndarray, vx: np.ndarray, p: CarParams
) -> np.ndarray:
    """Apply a D/R request only when |vx| < gear_switch_speed; request 0 keeps the gear."""
    req = np.sign(gear_request)
    switch = (req != 0.0) & (np.abs(vx) < p.gear_switch_speed)
    return np.where(switch, req, gear)


def drive_torques(
    throttle: np.ndarray,
    gear: np.ndarray,
    omega: np.ndarray,
    vx: np.ndarray,
    p: CarParams,
) -> np.ndarray:
    """Drive torques on the wheels [FL, FR, RL, RR], shape (N, 4).

    |T_total| * |omega_eff| <= P_max holds exactly, with omega_eff the
    split-weighted mean speed of the driven wheels.
    """
    th = np.clip(throttle, 0.0, 1.0)
    sf = p.drive_split_front
    omega_eff = sf * 0.5 * (omega[:, 0] + omega[:, 1]) + (1.0 - sf) * 0.5 * (omega[:, 2] + omega[:, 3])
    omega_floor = p.P_max / p.T_max
    p_lim = p.P_max / np.maximum(np.abs(omega_eff), omega_floor)

    t_fwd = th * np.minimum(p.T_max, p_lim)
    fade_r = np.clip((p.v_R_max - np.maximum(0.0, -vx)) / (0.2 * p.v_R_max), 0.0, 1.0)
    t_rev = -th * np.minimum(p.T_max_R, p_lim) * fade_r
    total = np.where(gear < 0.0, t_rev, t_fwd)

    t = np.empty((throttle.shape[0], 4))
    t[:, 0] = t[:, 1] = 0.5 * sf * total
    t[:, 2] = t[:, 3] = 0.5 * (1.0 - sf) * total
    return t


def brake_torques(brake: np.ndarray, p: CarParams) -> np.ndarray:
    """Brake torque magnitudes (>= 0) [FL, FR, RL, RR], shape (N, 4)."""
    total = np.clip(brake, 0.0, 1.0) * p.T_brake_max
    t = np.empty((brake.shape[0], 4))
    t[:, 0] = t[:, 1] = 0.5 * p.brake_bias_front * total
    t[:, 2] = t[:, 3] = 0.5 * (1.0 - p.brake_bias_front) * total
    return t

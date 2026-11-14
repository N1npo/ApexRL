"""Normal wheel loads and the load-transfer acceleration filter (design D7).

Reference: Milliken W.F., Milliken D.L., *Race Car Vehicle Dynamics*, SAE, 1995.
"""

from __future__ import annotations

import math

import numpy as np

from . import state as st
from .params import CarParams


def wheel_loads(state: np.ndarray, p: CarParams) -> np.ndarray:
    """Normal loads [FL, FR, RL, RR] of each car, shape (N, 4), all >= 0.

    Static + downforce (by aero balance) + longitudinal and lateral transfer
    from the filtered accelerations ax_f, ay_f (ay_f > 0 = to the left, loads
    the right-hand wheels).
    """
    vx, vy = state[:, st.VX], state[:, st.VY]
    ax, ay = state[:, st.AX_F], state[:, st.AY_F]
    fz_stat = p.fz_static

    f_aero = 0.5 * p.rho * p.ClA * (vx * vx + vy * vy)
    aero_f = p.aero_balance_front * f_aero / 2.0
    aero_r = (1.0 - p.aero_balance_front) * f_aero / 2.0
    d_long = p.m * ax * p.h_cg / p.L / 2.0
    d_lat_f = p.roll_stiffness_front_frac * p.m * ay * p.h_cg / p.t_f
    d_lat_r = (1.0 - p.roll_stiffness_front_frac) * p.m * ay * p.h_cg / p.t_r

    fz = np.empty((state.shape[0], 4))
    fz[:, 0] = fz_stat[0] + aero_f - d_long - d_lat_f
    fz[:, 1] = fz_stat[1] + aero_f - d_long + d_lat_f
    fz[:, 2] = fz_stat[2] + aero_r + d_long - d_lat_r
    fz[:, 3] = fz_stat[3] + aero_r + d_long + d_lat_r
    return np.maximum(fz, 0.0)


def filter_accel(a_f: np.ndarray, a_cg: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """First-order filter step with exact discretization: a_f += (1 - e^(-dt/tau))(a - a_f)."""
    return a_f + (1.0 - math.exp(-dt / tau)) * (a_cg - a_f)

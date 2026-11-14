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
    # Per wheel: static + downforce 0.5*rho*ClA*v^2 * axle share / 2
    # -/+ longitudinal transfer m*ax*h_cg/L/2 -/+ lateral transfer roll_axle*m*ay*h_cg/t_axle,
    # with the parameter products precomputed in CarParams (load_coef_*).
    v2 = vx * vx + vy * vy
    fz = (p.fz_static + v2[:, None] * p.load_coef_v2
          + ax[:, None] * p.load_coef_ax + ay[:, None] * p.load_coef_ay)
    return np.maximum(fz, 0.0)


def filter_accel(a_f: np.ndarray, a_cg: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """First-order filter step with exact discretization: a_f += (1 - e^(-dt/tau))(a - a_f)."""
    return a_f + (1.0 - math.exp(-dt / tau)) * (a_cg - a_f)

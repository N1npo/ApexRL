"""State layout of N cars: float64 array of shape (N, STATE_DIM).

| index | field                                        |
|-------|----------------------------------------------|
| 0-2   | x, y, psi (world frame, psi counter-clockwise)|
| 3-5   | vx, vy, r (body frame: x forward, y left)    |
| 6-9   | omega [FL, FR, RL, RR], rad/s                |
| 10-13 | kappa [FL, FR, RL, RR] (longitudinal slip)   |
| 14-17 | alpha [FL, FR, RL, RR] (slip angle), rad     |
| 18-19 | ax_f, ay_f (filtered CG acceleration, body)  |
| 20    | gear: +1 = D, -1 = R                         |

Controls: float array (N, 4) = throttle [0, 1], brake [0, 1], steer (rad),
gear_request (+1, -1, or 0 = keep).
"""

from __future__ import annotations

import numpy as np

from .params import CarParams

X, Y, PSI = 0, 1, 2
VX, VY, R = 3, 4, 5
OMEGA = slice(6, 10)
KAPPA = slice(10, 14)
ALPHA = slice(14, 18)
AX_F, AY_F = 18, 19
GEAR = 20
STATE_DIM = 21

OMEGA_IDX = tuple(range(6, 10))
KAPPA_IDX = tuple(range(10, 14))
ALPHA_IDX = tuple(range(14, 18))

THROTTLE, BRAKE, STEER, GEAR_REQUEST = 0, 1, 2, 3
CONTROL_DIM = 4

GEAR_D = 1.0
GEAR_R = -1.0


def make_state(
    n: int,
    x: float = 0.0,
    y: float = 0.0,
    psi: float = 0.0,
    vx: float = 0.0,
    params: CarParams | None = None,
) -> np.ndarray:
    """Initial state of n cars in gear D, rolling straight at ``vx`` (wheels free-rolling)."""
    p = params if params is not None else CarParams()
    s = np.zeros((n, STATE_DIM), dtype=np.float64)
    s[:, X] = x
    s[:, Y] = y
    s[:, PSI] = psi
    s[:, VX] = vx
    s[:, OMEGA] = vx / p.wheel_radius
    s[:, GEAR] = GEAR_D
    return s


def make_controls(n: int, throttle=0.0, brake=0.0, steer=0.0, gear_request=0.0) -> np.ndarray:
    """Constant controls for n cars, shape (n, 4)."""
    c = np.empty((n, CONTROL_DIM), dtype=np.float64)
    c[:, THROTTLE] = throttle
    c[:, BRAKE] = brake
    c[:, STEER] = steer
    c[:, GEAR_REQUEST] = gear_request
    return c

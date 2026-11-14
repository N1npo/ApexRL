"""Test helpers: speed PI controller and slow steering ramp (single car, N = 1)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from racing.physics import make_controls
from racing.physics import state as st


@dataclass
class SpeedPI:
    """PI controller on vx: positive output -> throttle, negative -> brake."""

    target: float
    kp: float = 0.5
    ki: float = 0.5
    integral: float = 0.0

    def __call__(self, s: np.ndarray, dt: float) -> tuple[float, float]:
        err = self.target - float(s[0, st.VX])
        self.integral = float(np.clip(self.integral + err * dt, -2.0, 2.0))
        u = self.kp * err + self.ki * self.integral
        return float(np.clip(u, 0.0, 1.0)), float(np.clip(-u, 0.0, 1.0))


@dataclass
class SteerRamp:
    """Steering angle growing linearly at ``rate`` (rad/s), capped at ``limit``."""

    rate: float = 0.02
    limit: float = 0.4

    def __call__(self, t: float) -> float:
        return min(self.rate * t, self.limit)


def controls(throttle: float, brake: float, steer: float):
    return make_controls(1, throttle=throttle, brake=brake, steer=steer)

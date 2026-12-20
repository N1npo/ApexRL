"""Environment settings: one immutable dataclass, no magic numbers elsewhere (design D1 of add-env).

Comparisons of time limits are done in whole agent steps (design D7): the derived
``stop_ticks``, ``limit_ticks`` and ``eval_limit_ticks`` round the times to steps once.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EnvConfig:
    # --- agent step (design D3) ---
    k: int = 50                         # physics steps per agent step
    dt: float = 1e-3                    # s, physics step
    steer_rate: float = 3.0             # 1/s, rate limit of the steering position u
    brake_gain: float = 0.3             # brake = brake_gain * max(-pedal, 0), in (0, 1] (add-brake-gain D1);
                                        # lock-up threshold measurement: conclusion 7 of docs/experiments.md

    # --- observation (design D4) ---
    n_points: int = 20                  # P, points per edge
    horizon: float = 200.0              # m, H: offset of the last edge point
    edge_scale_min: float = 10.0        # m, smallest scale of an edge point
    r_scale: float = 2.0                # rad/s, scale of the yaw rate

    # --- reward (design D6) ---
    reward_scale: float | None = None   # m per unit reward; None: v_max * T

    # --- end of episode (design D7) ---
    spin_angle: float = math.pi / 2     # rad, |dpsi| above this ends the episode
    stop_speed: float = 1.0             # m/s, vx below this counts as standing
    stop_time: float = 3.0              # s, standing longer than this ends the episode
    time_limit: float = 120.0           # s, episode length (truncated)
    eval_time_limit: float = 300.0      # s, limit of the lap evaluation (design D11)

    # --- starts (design D5, D8) ---
    p_line: float = 0.15                # probability of a standing start on the start line
    start_speed_frac: float = 0.8       # f: random starts roll at vx ~ U(0, f * v_safe(s))
    a_ref: float = 9.81                 # m/s^2, acceleration of the safe-speed profile

    # --- rgb_array frame (design D10) ---
    render_size: tuple[int, int] = (320, 240)   # px, W x H
    render_scale: float = 4.0           # px per m, heading-up camera on the car

    def __post_init__(self) -> None:
        for name in ("k", "n_points"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(f"{name} must be an int, got {v!r}")
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k!r}")
        if self.n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {self.n_points!r}")
        positive = (
            "dt", "steer_rate", "horizon", "edge_scale_min", "r_scale", "stop_speed", "stop_time",
            "time_limit", "eval_time_limit", "a_ref", "render_scale",
        )
        for name in positive:
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} must be > 0, got {v!r}")
        if self.reward_scale is not None and not (math.isfinite(self.reward_scale) and self.reward_scale > 0.0):
            raise ValueError(f"reward_scale must be > 0 or None, got {self.reward_scale!r}")
        if not (math.isfinite(self.brake_gain) and 0.0 < self.brake_gain <= 1.0):
            raise ValueError(f"brake_gain must be in (0, 1], got {self.brake_gain!r}")
        if not 0.0 < self.spin_angle <= math.pi:
            raise ValueError(f"spin_angle must be in (0, pi], got {self.spin_angle!r}")
        if not 0.0 <= self.p_line <= 1.0:
            raise ValueError(f"p_line must be in [0, 1], got {self.p_line!r}")
        if not 0.0 <= self.start_speed_frac <= 1.0:
            raise ValueError(f"start_speed_frac must be in [0, 1], got {self.start_speed_frac!r}")
        if len(self.render_size) != 2 or any(int(v) < 1 for v in self.render_size):
            raise ValueError(f"render_size must be two positive ints, got {self.render_size!r}")

    @property
    def T(self) -> float:
        """Agent step, s."""
        return self.k * self.dt

    def ticks(self, seconds: float) -> int:
        """A time span in whole agent steps."""
        return int(round(seconds / self.T))

    @property
    def stop_ticks(self) -> int:
        return self.ticks(self.stop_time)

    @property
    def limit_ticks(self) -> int:
        return self.ticks(self.time_limit)

    @property
    def eval_limit_ticks(self) -> int:
        return self.ticks(self.eval_time_limit)

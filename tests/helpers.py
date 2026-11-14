"""Shared test helpers: lane-keeping controller vectorized over N cars (design D8 of add-race-session)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from racing.physics import CarParams, make_controls
from racing.physics import state as st
from racing.track import Projection, Track, heading_error, project


@dataclass
class LaneKeeper:
    """Keeps N cars on the centerline at a target speed.

    Steering: ``L * kappa(s) - k_e * e_lat - k_psi * dpsi`` (feed-forward curvature plus
    feedback on the lateral offset and heading error). Speed: PI on vx, positive output ->
    throttle, negative -> brake (same law as ``tests.physics.helpers.SpeedPI``, one
    integrator per car).
    """

    track: Track
    params: CarParams
    target: float | np.ndarray
    k_e: float = 0.06        # rad of steer per m of lateral offset
    k_psi: float = 0.6       # rad of steer per rad of heading error
    kp: float = 0.5
    ki: float = 0.5
    integral: np.ndarray | None = field(default=None)

    def __call__(self, state: np.ndarray, dt: float, proj: Projection | None = None, hint=None) -> np.ndarray:
        """Controls (N, 4) for ``state``; ``dt`` is the agent step (integrator increment).

        ``proj`` is the projection of the CGs; without it the CGs are projected with ``hint``.
        """
        n = state.shape[0]
        if proj is None:
            proj = project(self.track, state[:, st.X], state[:, st.Y], hint=hint)
        dpsi = heading_error(proj, state[:, st.PSI])
        steer = self.params.L * self.track.kappa[proj.seg] - self.k_e * proj.e_lat - self.k_psi * dpsi

        if self.integral is None:
            self.integral = np.zeros(n)
        err = np.broadcast_to(np.asarray(self.target, dtype=np.float64), (n,)) - state[:, st.VX]
        self.integral = np.clip(self.integral + err * dt, -2.0, 2.0)
        u = self.kp * err + self.ki * self.integral
        return make_controls(n, throttle=np.clip(u, 0.0, 1.0), brake=np.clip(-u, 0.0, 1.0), steer=steer)

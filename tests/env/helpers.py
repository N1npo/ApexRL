"""Helpers for environment tests: lane keeping as agent actions."""

from __future__ import annotations

import numpy as np

from racing.env.core import RaceEnvCore
from racing.physics import state as st
from tests.helpers import LaneKeeper


def lane_actions(keeper: LaneKeeper, core: RaceEnvCore) -> np.ndarray:
    """Actions (N, 2) [steer, pedal] of the lane-keeping controller on the core's session (closed on ``core.session``)."""
    sess = core.session
    c = keeper(sess.state, core.cfg.T, hint=sess.hint)
    a = np.empty((sess.n, 2))
    a[:, 0] = c[:, st.STEER] / core.params.delta_max
    a[:, 1] = c[:, st.THROTTLE] - c[:, st.BRAKE]
    return np.clip(a, -1.0, 1.0)


def start(core: RaceEnvCore, s=0.0, e_lat=0.0, dpsi=0.0, vx=0.0) -> np.ndarray:
    """Explicit start of all cars of the core; returns the observations."""
    return core.reset_cars(np.ones(core.n, dtype=bool), s, e_lat, dpsi, vx)

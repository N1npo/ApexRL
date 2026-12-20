"""Full brake without front lock-up with the default config (spec: full brake without lock-up).

Physical check of the default ``brake_gain`` chosen by ``scripts/brake_threshold.py``
(conclusion 7 of docs/experiments.md).
"""

from __future__ import annotations

import numpy as np
import pytest

from racing.env.config import EnvConfig
from racing.env.core import RaceEnvCore
from racing.physics import CarParams
from racing.physics import state as st
from racing.track import technical

P = CarParams()
S0 = 50.0      # m, on the start/finish straight


@pytest.fixture(scope="module")
def tech():
    return technical()


def _hold(track, steer, pedals, v0, seconds):
    """Final state (N, ...) after holding steering target ``steer`` and each pedal of ``pedals``."""
    cfg = EnvConfig()
    n = len(pedals)
    core = RaceEnvCore(track, P, n, cfg)
    core.reset_cars(np.ones(n, dtype=bool), S0, 0.0, 0.0, v0)
    a = np.column_stack([np.full(n, steer), np.asarray(pedals, dtype=np.float64)])
    for _ in range(cfg.ticks(seconds)):
        core.step(a, autoreset=False)
    return core.session.state


@pytest.mark.parametrize("v0", [25.0, 50.0])
def test_steering_with_full_brake(tech, v0):
    state = _hold(tech, 0.3, [0.0, -1.0], v0, 0.5)
    r_free, r_brake = state[:, st.R]
    assert r_free > 0.0
    assert r_brake >= 0.5 * r_free


def test_full_brake_deceleration(tech):
    state = _hold(tech, 0.0, [-1.0], 50.0, 1.0)
    assert (50.0 - state[0, st.VX]) / 1.0 >= 9.81

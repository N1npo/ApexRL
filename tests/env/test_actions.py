"""Actions -> physics controls: steering rate limit, independent pedals, gear D (spec: actions)."""

from __future__ import annotations

import numpy as np
import pytest

from racing.env.config import EnvConfig
from racing.env.core import apply_actions
from racing.physics import CarParams
from racing.physics import state as st

P = CarParams()
CFG = EnvConfig()


def test_steering_ramp():
    u = np.zeros(1)
    a = np.array([[1.0, 0.0, 0.0]])
    expected = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0]
    for i, e in enumerate(expected):
        c, u = apply_actions(a, u, CFG, P)
        assert u[0] == pytest.approx(e, abs=1e-9), i
        assert c[0, st.STEER] == pytest.approx(e * P.delta_max, abs=1e-9)
    c, u = apply_actions(a, u, CFG, P)
    assert u[0] == 1.0 and c[0, st.STEER] == P.delta_max          # full lock, no grip assist


def test_steering_towards_target_both_ways():
    u = np.array([0.5, -0.5, 0.1])
    a = np.array([[-1.0, 0, 0], [1.0, 0, 0], [0.05, 0, 0]])
    _, u_new = apply_actions(a, u, CFG, P)
    np.testing.assert_allclose(u_new, [0.35, -0.35, 0.05], atol=1e-12)


def test_clipping():
    a = np.array([[5.0, 3.0, -7.0], [-2.0, -1.0, 2.0]])
    u = np.array([0.95, -0.95])
    c, u_new = apply_actions(a, u, CFG, P)
    np.testing.assert_array_equal(u_new, [1.0, -1.0])
    np.testing.assert_array_equal(c[:, st.THROTTLE], [1.0, 0.0])
    np.testing.assert_array_equal(c[:, st.BRAKE], [0.0, 1.0])


def test_pedals():
    a = np.array([[0.0, 0.5, 0.5], [0.0, -1.0, -0.3]])
    c, _ = apply_actions(a, np.zeros(2), CFG, P)
    np.testing.assert_array_equal(c[0, [st.THROTTLE, st.BRAKE]], [0.5, 0.5])
    np.testing.assert_array_equal(c[1, [st.THROTTLE, st.BRAKE]], [0.0, 0.0])


def test_gear_request_always_zero_and_inputs_untouched():
    a = np.random.default_rng(0).uniform(-2, 2, (16, 3)).astype(np.float32)
    a0 = a.copy()
    u = np.zeros(16)
    c, _ = apply_actions(a, u, CFG, P)
    assert c.shape == (16, st.CONTROL_DIM) and c.dtype == np.float64
    np.testing.assert_array_equal(c[:, st.GEAR_REQUEST], 0.0)
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(u, 0.0)

"""Actions -> physics controls: steering rate limit, one pedal axis, gear D (spec: actions)."""

from __future__ import annotations

import numpy as np
import pytest

from racing.env.config import EnvConfig
from racing.env.core import ACTION_DIM, apply_actions
from racing.physics import CarParams
from racing.physics import state as st

P = CarParams()
CFG = EnvConfig(brake_gain=1.0)   # brake = -pedal; scaling has its own tests below


def test_action_is_steer_and_pedal():
    assert ACTION_DIM == 2


def test_steering_ramp():
    u = np.zeros(1)
    a = np.array([[1.0, 0.0]])
    expected = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0]
    for i, e in enumerate(expected):
        c, u = apply_actions(a, u, CFG, P)
        assert u[0] == pytest.approx(e, abs=1e-9), i
        assert c[0, st.STEER] == pytest.approx(e * P.delta_max, abs=1e-9)
    c, u = apply_actions(a, u, CFG, P)
    assert u[0] == 1.0 and c[0, st.STEER] == P.delta_max          # full lock, no grip assist


def test_steering_towards_target_both_ways():
    u = np.array([0.5, -0.5, 0.1])
    a = np.array([[-1.0, 0], [1.0, 0], [0.05, 0]])
    _, u_new = apply_actions(a, u, CFG, P)
    np.testing.assert_allclose(u_new, [0.35, -0.35, 0.05], atol=1e-12)


def test_clipping():
    a = np.array([[5.0, 3.0], [-2.0, -7.0]])
    u = np.array([0.95, -0.95])
    c, u_new = apply_actions(a, u, CFG, P)
    np.testing.assert_array_equal(u_new, [1.0, -1.0])
    np.testing.assert_array_equal(c[:, st.THROTTLE], [1.0, 0.0])
    np.testing.assert_array_equal(c[:, st.BRAKE], [0.0, 1.0])


@pytest.mark.parametrize("pedal, throttle, brake", [(0.5, 0.5, 0.0), (-0.3, 0.0, 0.3), (0.0, 0.0, 0.0)])
def test_pedal_axis(pedal, throttle, brake):
    c, _ = apply_actions(np.array([[0.0, pedal]]), np.zeros(1), CFG, P)
    np.testing.assert_allclose(c[0, [st.THROTTLE, st.BRAKE]], [throttle, brake], atol=1e-15)


def test_never_both_pedals():
    a = np.random.default_rng(1).uniform(-2, 2, (200, 2))
    c, _ = apply_actions(a, np.zeros(200), CFG, P)
    assert not np.any((c[:, st.THROTTLE] > 0) & (c[:, st.BRAKE] > 0))


def test_gear_request_always_zero_and_inputs_untouched():
    a = np.random.default_rng(0).uniform(-2, 2, (16, 2)).astype(np.float32)
    a0 = a.copy()
    u = np.zeros(16)
    c, _ = apply_actions(a, u, CFG, P)
    assert c.shape == (16, st.CONTROL_DIM) and c.dtype == np.float64
    np.testing.assert_array_equal(c[:, st.GEAR_REQUEST], 0.0)
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(u, 0.0)


@pytest.mark.parametrize("pedal, brake", [(-1.0, 0.4), (-0.5, 0.2)])
def test_brake_gain_scales_brake(pedal, brake):
    c, _ = apply_actions(np.array([[0.0, pedal]]), np.zeros(1), EnvConfig(brake_gain=0.4), P)
    assert c[0, st.THROTTLE] == 0.0
    assert c[0, st.BRAKE] == pytest.approx(brake, abs=1e-12)


@pytest.mark.parametrize("gain", [1.0, 0.4, 0.1])
def test_brake_gain_leaves_throttle(gain):
    c, _ = apply_actions(np.array([[0.0, 0.5]]), np.zeros(1), EnvConfig(brake_gain=gain), P)
    np.testing.assert_allclose(c[0, [st.THROTTLE, st.BRAKE]], [0.5, 0.0], atol=1e-15)


def test_brake_gain_one_keeps_pedal():
    c, _ = apply_actions(np.array([[0.0, -0.3]]), np.zeros(1), EnvConfig(brake_gain=1.0), P)
    np.testing.assert_allclose(c[0, [st.THROTTLE, st.BRAKE]], [0.0, 0.3], atol=1e-15)

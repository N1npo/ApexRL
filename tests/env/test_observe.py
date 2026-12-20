"""Observation: layout, track edges in car axes, independence of s, normalization (spec: observation).

Geometry scenarios are checked on float64 observations (``dtype=np.float64``): float32
alone rounds a 200 m edge point by ~1e-5 m, above the 1e-6 m tolerance of the spec.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from racing.env.config import EnvConfig
from racing.env.observe import Scales, lookahead_offsets, obs_dim, obs_slices, observe
from racing.env.profile import max_speed
from racing.physics import CarParams
from racing.sim import make_session
from racing.track import circle, stadium

P = CarParams()
CFG = EnvConfig()


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def scales():
    return Scales.make(CFG, P)


def _obs(track, sess, scales, u=None, pedals=None, cfg=CFG, dtype=np.float64):
    n = sess.n
    u = np.zeros(n) if u is None else u
    pedals = np.zeros((n, 2)) if pedals is None else pedals
    return observe(track, P, sess, u, pedals, cfg, scales, dtype=dtype)


def _edges(obs, scales, n_points=CFG.n_points):
    """Unnormalized edge points: left (N, P, 2), right (N, P, 2)."""
    sl = obs_slices(n_points)
    raw = obs * scales.div
    left = np.stack([raw[:, sl["left_x"]], raw[:, sl["left_y"]]], -1)
    right = np.stack([raw[:, sl["right_x"]], raw[:, sl["right_y"]]], -1)
    return left, right


def test_size_and_dtype(track, scales):
    assert obs_dim(20) == 98
    sess = make_session(track, P, np.array([0.0, 300.0]), 0.0, 0.0, 10.0)
    obs = observe(track, P, sess, np.zeros(2), np.zeros((2, 2)), CFG, scales)
    assert obs.shape == (2, 98) and obs.dtype == np.float32
    assert scales.div.shape == (98,)
    assert np.all(np.isfinite(obs))


def test_offsets():
    d = lookahead_offsets(CFG)
    assert d.shape == (20,)
    assert d[0] == 0.0 and d[-1] == CFG.horizon
    assert np.all(np.diff(d) > 0.0)


def test_car_on_straight(track, scales):
    """Bottom straight runs over s in [L - 125, 125]; s = L - 110 keeps every d_i <= 200 on it."""
    sess = make_session(track, P, track.L - 110.0, 0.0, 0.0, 0.0)
    left, right = _edges(_obs(track, sess, scales), scales)
    d = lookahead_offsets(CFG)
    np.testing.assert_allclose(left[0], np.stack([d, np.full_like(d, 6.0)], -1), rtol=0, atol=1e-6)
    np.testing.assert_allclose(right[0], np.stack([d, np.full_like(d, -6.0)], -1), rtol=0, atol=1e-6)


def test_car_turned(track, scales):
    a = 0.1
    base = make_session(track, P, track.L - 110.0, 0.0, 0.0, 0.0)
    turned = make_session(track, P, track.L - 110.0, 0.0, a, 0.0)
    l0, r0 = _edges(_obs(track, base, scales), scales)
    l1, r1 = _edges(_obs(track, turned, scales), scales)
    rot = np.array([[math.cos(-a), -math.sin(-a)], [math.sin(-a), math.cos(-a)]])
    np.testing.assert_allclose(l1[0], l0[0] @ rot.T, rtol=0, atol=1e-6)
    np.testing.assert_allclose(r1[0], r0[0] @ rot.T, rtol=0, atol=1e-6)


def test_two_points_of_circle():
    """R = 150/pi: L = 300 m, ds = 0.5 m, so s = 50 and s = 200 are both grid nodes."""
    tr = circle(R=150.0 / math.pi)
    sc = Scales.make(CFG, P)
    sess = make_session(tr, P, np.array([50.0, 200.0]), 1.5, 0.05, 12.0)
    obs = observe(tr, P, sess, np.zeros(2), np.zeros((2, 2)), CFG, sc)
    np.testing.assert_allclose(obs[0], obs[1], rtol=0, atol=1e-5)


def test_repeatable(track):
    sess = make_session(track, P, np.array([10.0, 400.0]), np.array([1.0, -2.0]), np.array([0.1, -0.2]), 20.0)
    u = np.array([0.3, -0.4])
    ped = np.array([[0.5, 0.0], [0.0, 1.0]])
    a = observe(track, P, sess, u, ped, CFG, Scales.make(CFG, P))
    b = observe(track, P, sess, u, ped, EnvConfig(), Scales.make(EnvConfig(), CarParams()))
    np.testing.assert_array_equal(a, b)


def test_vx_order_of_magnitude(track, scales):
    v = max_speed(P)
    sess = make_session(track, P, 0.0, 0.0, 0.0, v)
    obs = _obs(track, sess, scales)
    vx = obs[0, obs_slices(CFG.n_points)["vx"]]
    assert 0.8 <= float(vx[0]) <= 1.2


def test_pose_and_memory_positions(track, scales):
    sess = make_session(track, P, track.L - 50.0, 2.0, 0.1, 5.0)
    obs = _obs(track, sess, scales, u=np.array([0.25]), pedals=np.array([[0.7, 0.2]]))
    sl = obs_slices(CFG.n_points)
    assert obs[0, sl["e_lat"]][0] == pytest.approx(2.0 / 6.0, abs=1e-9)
    assert obs[0, sl["dpsi"]][0] == pytest.approx(0.1 / math.pi, abs=1e-9)
    np.testing.assert_allclose(obs[0, sl["memory"]], [0.25, 0.7, 0.2 / CFG.brake_gain], atol=1e-12)   # brake / brake_gain
    assert obs[0, sl["vx"]][0] == pytest.approx(5.0 / scales.v, abs=1e-12)


def test_layout_covers_vector():
    sl = obs_slices(7)
    covered = np.zeros(obs_dim(7), dtype=int)
    for s in sl.values():
        covered[s] += 1
    np.testing.assert_array_equal(covered, 1)


def test_brake_memory_scaled_by_brake_gain(track):
    """brake_gain 0.4: physical brake in core.pedals and raw memory, action-sized normalized brake."""
    from racing.env.core import RaceEnvCore
    from tests.env.helpers import start

    cfg = EnvConfig(brake_gain=0.4)
    core = RaceEnvCore(track, P, 1, cfg)
    mem = obs_slices(cfg.n_points)["memory"]
    start(core)
    obs, *_ = core.step(np.array([[1.0, -0.5]]))
    raw = obs[0, mem].astype(np.float64) * core.scales.div[mem]
    np.testing.assert_allclose(raw, [0.15, 0.0, 0.2], atol=1e-6)
    np.testing.assert_allclose(core.pedals[0], [0.0, 0.2], atol=1e-12)
    obs, *_ = core.step(np.array([[1.0, -1.0]]))
    assert obs[0, mem][2] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("gain", [1.0, 0.4])
def test_brake_scale_is_brake_gain(gain):
    cfg = EnvConfig(brake_gain=gain)
    mem = obs_slices(cfg.n_points)["memory"]
    div = Scales.make(cfg, P).div[mem]
    assert div[0] == 1.0 and div[1] == 1.0 and div[2] == gain

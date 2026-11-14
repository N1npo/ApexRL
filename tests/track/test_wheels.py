"""Wheel positions and track limits by wheels (spec track-localization; design D7)."""

from __future__ import annotations

import math

import numpy as np

from racing.physics import CarParams, make_state
from racing.track.layouts import circle
from racing.track.localization import off_track, pose_at, project, wheel_positions, wheels_on_track


def test_wheel_positions_heading_pi_2():
    p = CarParams()
    s = make_state(1, x=10.0, y=5.0, psi=math.pi / 2, params=p)
    w = wheel_positions(s, p)
    assert w.shape == (1, 4, 2)
    np.testing.assert_allclose(w[0, 0], [9.175, 6.4575], atol=1e-9)   # FL
    np.testing.assert_allclose(w[0, 3], [10.8, 3.8075], atol=1e-9)    # RR
    np.testing.assert_allclose(w[0, 1], [10.825, 6.4575], atol=1e-9)  # FR
    np.testing.assert_allclose(w[0, 2], [9.2, 3.8075], atol=1e-9)     # RL


def _car_at(track, s, e, p):
    x, y, psi = pose_at(track, np.array([s]), np.array([e]), np.array([0.0]))
    return make_state(1, x=float(x[0]), y=float(y[0]), psi=float(psi[0]), params=p)


def test_on_centerline_all_wheels_on_track():
    t, p = circle(R=50.0), CarParams()
    st = _car_at(t, 30.0, 0.0, p)
    on, _ = wheels_on_track(t, st, p)
    assert on.shape == (1, 4)
    assert np.all(on)
    assert not off_track(on)[0]


def test_cg_beyond_left_edge_two_wheels_inside():
    t, p = circle(R=50.0), CarParams()
    st = _car_at(t, 30.0, 6.5, p)
    on, proj = wheels_on_track(t, st, p)
    np.testing.assert_array_equal(on[0], [False, True, False, True])  # FL, FR, RL, RR
    assert not off_track(on)[0]
    assert proj.e_lat.shape == (1, 4)


def test_all_wheels_beyond_edge():
    t, p = circle(R=50.0), CarParams()
    st = _car_at(t, 30.0, 9.0, p)
    on, _ = wheels_on_track(t, st, p)
    assert not np.any(on)
    assert off_track(on)[0]


def test_hinted_wheels_match_global():
    t, p = circle(R=50.0), CarParams()
    rng = np.random.default_rng(0)
    n = 16
    s = rng.uniform(0, t.L, n)
    e = rng.uniform(-8, 8, n)
    x, y, psi = pose_at(t, s, e, rng.uniform(-0.5, 0.5, n))
    st = make_state(n, params=p)
    st[:, 0], st[:, 1], st[:, 2] = x, y, psi
    hint = project(t, x, y).seg
    on_g, pg = wheels_on_track(t, st, p)
    on_l, pl = wheels_on_track(t, st, p, hint=hint)
    np.testing.assert_array_equal(on_g, on_l)
    np.testing.assert_allclose(pl.e_lat, pg.e_lat, atol=1e-9)
    assert not np.any(pl.fallback)

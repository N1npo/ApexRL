"""Session state and creation in track coordinates (spec: session state, session creation)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from racing.physics import CarParams, make_controls
from racing.physics import state as st
from racing.sim import advance, make_session, recover
from racing.track import project, stadium, technical

PER_CAR = ("steps", "hint", "s", "e_lat", "theta", "progress", "h", "off", "timed", "valid", "last_lap", "last_valid", "best_lap")


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def params():
    return CarParams()


def test_shapes_and_read_only(track, params):
    n = 5
    sess = make_session(track, params, np.linspace(0.0, 400.0, n), np.zeros(n), np.zeros(n), np.full(n, 10.0))
    k = track.minisector_s.size
    assert sess.state.shape == (5, st.STATE_DIM)
    for name in PER_CAR:
        assert getattr(sess, name).shape[0] == n, name
    assert sess.lap_T.shape == (n, k + 1)
    assert sess.best_T.shape == (n, k + 1)
    for f in dataclasses.fields(sess):
        a = getattr(sess, f.name)
        if isinstance(a, np.ndarray):
            with pytest.raises(ValueError):
                a[0] = a[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        sess.dt = 2e-3


def test_three_cars_placement(track, params):
    s0 = np.array([0.0, 100.0, 200.0])
    e0 = np.array([-2.0, 0.0, 2.0])
    sess = make_session(track, params, s0, e0, np.zeros(3), 10.0)
    proj = project(track, sess.state[:, st.X], sess.state[:, st.Y])
    np.testing.assert_allclose(proj.s, s0, atol=1e-6)
    np.testing.assert_allclose(proj.e_lat, e0, atol=1e-6)
    np.testing.assert_array_equal(sess.progress, s0)
    np.testing.assert_array_equal(sess.h, s0)
    np.testing.assert_array_equal(sess.steps, 0)
    np.testing.assert_array_equal(sess.time, 0.0)
    np.testing.assert_array_equal(sess.state[:, st.VX], 10.0)
    np.testing.assert_allclose(sess.state[:, st.OMEGA], np.tile(10.0 / np.asarray(params.wheel_radius), (3, 1)))
    np.testing.assert_array_equal(sess.state[:, st.GEAR], st.GEAR_D)
    np.testing.assert_array_equal(sess.hint, proj.seg)
    # the car on the start line starts a timed lap, the others drive an out lap
    np.testing.assert_array_equal(sess.timed, [True, False, False])
    assert sess.lap_T[0, 0] == 0.0
    assert np.all(np.isnan(sess.lap_T[0, 1:]))
    assert np.all(np.isnan(sess.lap_T[1:]))
    np.testing.assert_array_equal(sess.valid, True)
    np.testing.assert_array_equal(sess.off, False)
    assert np.all(np.isnan(sess.last_lap)) and np.all(np.isnan(sess.best_lap))
    assert np.all(np.isnan(sess.best_T))


def test_placement_off_track_rejected(track, params):
    with pytest.raises(ValueError, match=r"car 1.*e_lat = 7"):
        make_session(track, params, np.array([0.0, 50.0]), np.array([0.0, 7.0]), 0.0, 0.0)
    with pytest.raises(ValueError, match=r"car 0.*e_lat = -6.5"):
        make_session(track, params, np.array([50.0]), np.array([-6.5]), 0.0, 0.0)


def test_e_lat_and_theta_follow_projection(params):
    """e_lat and theta of the session are those of the CG projection with the previous hint."""
    tr = technical()
    sess = make_session(tr, params, 30.0, 1.0, 0.05, 15.0)
    proj = project(tr, sess.state[:, st.X], sess.state[:, st.Y])
    np.testing.assert_array_equal(sess.e_lat, proj.e_lat)
    np.testing.assert_array_equal(sess.theta, proj.theta)

    rng = np.random.default_rng(11)
    for _ in range(50):
        c = make_controls(1, throttle=rng.uniform(0.0, 0.6), brake=rng.uniform(0.0, 0.1),
                          steer=rng.uniform(-0.05, 0.05))
        prev = sess
        sess, _ = advance(tr, params, sess, c, 30)
        proj = project(tr, sess.state[:, st.X], sess.state[:, st.Y], hint=prev.hint)
        np.testing.assert_array_equal(sess.e_lat, proj.e_lat)
        np.testing.assert_array_equal(sess.theta, proj.theta)

    rec = recover(tr, params, sess, np.array([True]))
    proj = project(tr, rec.state[:, st.X], rec.state[:, st.Y])
    np.testing.assert_array_equal(rec.e_lat, proj.e_lat)
    np.testing.assert_array_equal(rec.theta, proj.theta)

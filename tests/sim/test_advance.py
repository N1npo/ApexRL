"""Advancing the session by k physics steps (spec: advance, boundary times)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from racing.physics import CarParams, make_controls, step_n
from racing.physics import state as st
from racing.sim import advance, make_session
from racing.track import progress_delta, project, stadium
from tests.helpers import LaneKeeper
from tests.sim.drive import boundary_events, drive

DT = 1e-3


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def params():
    return CarParams()


def _copy(sess):
    return dataclasses.replace(sess, **{
        f.name: getattr(sess, f.name).copy()
        for f in dataclasses.fields(sess) if isinstance(getattr(sess, f.name), np.ndarray)
    })


def _assert_sessions_equal(a, b):
    for f in dataclasses.fields(a):
        np.testing.assert_array_equal(getattr(a, f.name), getattr(b, f.name), err_msg=f.name)


def test_matches_manual_composition(track, params):
    k = 30
    sess = make_session(track, params, 0.0, 0.0, 0.0, 15.0)
    ks, km = LaneKeeper(track, params, 25.0), LaneKeeper(track, params, 25.0)

    state = sess.state.copy()
    hint = sess.hint.copy()
    s_track = sess.s.copy()
    progress = sess.progress.copy()
    for _ in range(100):
        sess, _ = advance(track, params, sess, ks(sess.state, k * DT, hint=sess.hint), k)

        c = km(state, k * DT, hint=hint)
        state = step_n(state, c, params, DT, k)
        proj = project(track, state[:, st.X], state[:, st.Y], hint=hint)
        hint = proj.seg
        progress = progress + progress_delta(track, s_track, proj.s)
        s_track = proj.s

    np.testing.assert_array_equal(sess.state, state)
    np.testing.assert_array_equal(sess.hint, hint)
    np.testing.assert_allclose(sess.progress, progress, rtol=0.0, atol=1e-9)
    assert sess.progress[0] > 50.0


def test_exact_time(track, params):
    sess = make_session(track, params, 0.0, 0.0, 0.0, 0.0)
    c = make_controls(1)
    for _ in range(1000):
        sess, _ = advance(track, params, sess, c, 17)
    assert sess.steps[0] == 17000
    assert abs(sess.time[0] - 17.0) <= 1e-12


def test_deterministic_and_input_unchanged(track, params):
    sess = make_session(track, params, np.array([0.0, 300.0]), np.array([1.0, -2.0]), 0.05, np.array([20.0, 30.0]))
    sess, _ = advance(track, params, sess, make_controls(2, throttle=0.4, steer=0.02), 30)
    before = _copy(sess)
    c = make_controls(2, throttle=np.array([1.0, 0.0]), brake=np.array([0.0, 0.5]), steer=0.05)
    a, ea = advance(track, params, sess, c, 30)
    b, eb = advance(track, params, sess, c, 30)
    _assert_sessions_equal(a, b)
    for x, y in zip(ea, eb):
        np.testing.assert_array_equal(x, y)
    _assert_sessions_equal(sess, before)


def _boundary_times(track, params, k):
    sess = make_session(track, params, 0.0, 0.0, 0.0, 30.0)
    c = make_controls(1)
    sess, evs = drive(track, params, sess, lambda _: c, k, 10_000, stop=lambda s: s.progress[0] > 110.0)
    times = {b: t for _, lap, b, t in boundary_events(evs) if lap == 0}
    return times


def test_boundary_time_inside_step(params):
    track = stadium(minisector_s=[0.0, 50.0, 100.0])
    t30 = _boundary_times(track, params, 30)
    t1 = _boundary_times(track, params, 1)
    assert set(t30) == set(t1) == {1, 2}
    for b in (1, 2):
        assert abs(t30[b] - t1[b]) <= 1e-3, (b, t30[b], t1[b])
    assert abs(t30[1] - 50.0 / 30.0) < 0.1


def test_boundary_reported_once_after_rollback(params):
    track = stadium(minisector_s=[0.0, 50.0, 100.0])
    k = 30
    sess = make_session(track, params, 40.0, 0.0, 0.0, 0.0)
    phase = ["fwd"]
    reached = set()

    def control(sess):
        p, vx = sess.progress[0], sess.state[0, st.VX]
        ph = phase[0]
        if ph == "fwd" and p > 60.0:
            ph = "stop1"
        elif ph == "stop1" and abs(vx) < 0.2:
            ph = "back"
        elif ph == "back" and p < 40.0:
            ph = "stop2"
        elif ph == "stop2" and abs(vx) < 0.2:
            ph = "fwd2"
        phase[0] = ph
        reached.add(ph)
        return {
            "fwd": make_controls(1, throttle=0.4),
            "stop1": make_controls(1, brake=1.0),
            "back": make_controls(1, throttle=0.3, gear_request=-1.0),
            "stop2": make_controls(1, brake=1.0),
            "fwd2": make_controls(1, throttle=0.4, gear_request=1.0),
        }[ph]

    sess, evs = drive(track, params, sess, control, k, 5000, stop=lambda s: phase[0] == "fwd2" and s.progress[0] > 70.0)
    assert reached == {"fwd", "stop1", "back", "stop2", "fwd2"}
    assert sess.progress[0] > 70.0
    b50 = [e for e in boundary_events(evs) if e[2] == 1]
    assert len(b50) == 1

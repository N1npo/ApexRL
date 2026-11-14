"""Track limits and invalid laps (spec: track limits, invalid lap)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from racing.physics import CarParams, make_controls
from racing.physics import state as st
from racing.sim import advance, make_session
from racing.track import project, stadium, wheels_on_track

K = 30


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def params():
    return CarParams()


def test_leaving_the_straight(track, params):
    sess = make_session(track, params, 0.0, 4.0, 0.2, 20.0)
    assert sess.timed[0] and sess.valid[0]
    c = make_controls(1)
    went = []
    after = None
    for _ in range(60):
        sess, ev = advance(track, params, sess, c, K)
        went.append(bool(ev.went_off[0]))
        if ev.went_off[0]:
            after = sess
            assert not sess.valid[0]
    assert sum(went) == 1
    assert after.off[0]
    assert np.hypot(after.state[0, st.VX], after.state[0, st.VY]) > 15.0
    # the car is not reset: it keeps moving away from the track
    e_after = project(track, after.state[:, st.X], after.state[:, st.Y]).e_lat[0]
    e_end = project(track, sess.state[:, st.X], sess.state[:, st.Y]).e_lat[0]
    assert e_end > e_after > 6.0
    assert not sess.valid[0] and sess.off[0]


def test_three_wheels_beyond_edge(track, params):
    sess = make_session(track, params, 50.0, 6.0, 0.555, 0.0)
    on, _ = wheels_on_track(track, sess.state, params, hint=sess.hint)
    assert on.sum() == 1
    assert not sess.off[0] and sess.valid[0]
    sess, ev = advance(track, params, sess, make_controls(1, brake=1.0), 1)
    on, _ = wheels_on_track(track, sess.state, params, hint=sess.hint)
    assert on.sum() == 1
    assert not ev.went_off[0] and not sess.off[0] and sess.valid[0]


def _near_line(track, params, lap_open):
    """A car 10 m before the start line on an invalid timed lap, its best lap 30.0 s."""
    sess = make_session(track, params, track.L - 10.0, 0.0, 0.0, 20.0)
    k = track.minisector_s.size
    lap_T = np.full((1, k + 1), np.nan)
    lap_T[0, 0] = lap_open
    best_T = np.linspace(0.0, 30.0, k + 1)[None, :]
    return dataclasses.replace(sess, timed=np.array([True]), valid=np.array([False]), lap_T=lap_T,
                               best_lap=np.array([30.0]), best_T=best_T)


def _to_line(track, params, sess):
    c = make_controls(1)
    for _ in range(100):
        sess, ev = advance(track, params, sess, c, K)
        if ev.lap_car.size:
            return sess, ev
    raise AssertionError("the start line was not reached")


def test_invalid_lap_is_not_best(track, params):
    _, ev = _to_line(track, params, _near_line(track, params, 0.0))
    t_close = float(ev.time[ev.boundary == 0][0])
    sess, ev = _to_line(track, params, _near_line(track, params, t_close - 28.0))
    assert ev.lap_valid.tolist() == [False] and ev.lap_index.tolist() == [0]
    assert abs(ev.lap_time[0] - 28.0) <= 1e-12
    assert sess.last_lap[0] == ev.lap_time[0] and not sess.last_valid[0]
    assert sess.best_lap[0] == 30.0
    np.testing.assert_array_equal(sess.best_T[0], np.linspace(0.0, 30.0, track.minisector_s.size + 1))
    # the next lap opened on the track is valid
    assert sess.timed[0] and sess.valid[0]


def test_lap_opened_beyond_edge_is_invalid(track, params):
    sess = make_session(track, params, track.L - 0.3, 0.0, 0.0, 20.0)
    state = sess.state.copy()
    state[0, st.Y] -= 10.0                         # 10 m to the right of the start straight
    lap_T = sess.lap_T.copy()
    lap_T[0, 0] = -30.0
    sess = dataclasses.replace(sess, state=state, timed=np.array([True]), valid=np.array([True]), lap_T=lap_T)
    sess, ev = advance(track, params, sess, make_controls(1), K)
    assert ev.went_off[0] and sess.off[0]
    # the closed lap keeps its validity, the new one is invalid
    assert ev.lap_valid.tolist() == [True]
    assert sess.last_valid[0] and sess.best_lap[0] == sess.last_lap[0]
    assert sess.timed[0] and not sess.valid[0]

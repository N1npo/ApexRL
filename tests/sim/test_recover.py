"""Recovery onto the track and restart from the start line (spec: recovery, restart)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from racing.physics import CarParams, make_controls
from racing.physics import state as st
from racing.sim import advance, make_session, recover, restart
from racing.track import heading_error, project, stadium
from tests.helpers import LaneKeeper
from tests.sim.drive import drive, keep_lane, lap_events

K = 30
ZEROED = (st.VX, st.VY, st.R, *st.OMEGA_IDX, *st.KAPPA_IDX, *st.ALPHA_IDX, st.AX_F, st.AY_F)


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def params():
    return CarParams()


def _assert_car_unchanged(a, b, i):
    for f in dataclasses.fields(a):
        x = getattr(a, f.name)
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x[i], getattr(b, f.name)[i], err_msg=f"{f.name}, car {i}")


def test_recover_after_leaving(track, params):
    sess = make_session(track, params, np.array([0.0, 320.0]), np.array([4.0, 0.0]), np.array([0.3, 0.0]),
                        np.array([20.0, 10.0]))
    c = make_controls(2)
    for _ in range(200):
        sess, _ = advance(track, params, sess, c, K)
        if project(track, sess.state[:1, st.X], sess.state[:1, st.Y]).e_lat[0] >= 16.0:
            break
    else:
        raise AssertionError("car 0 did not get 10 m beyond the edge")
    assert sess.off[0] and not sess.valid[0]

    rec = recover(track, params, sess, np.array([True, False]))
    proj = project(track, rec.state[:, st.X], rec.state[:, st.Y])
    assert abs(proj.e_lat[0]) <= 1e-6
    assert abs(heading_error(proj, rec.state[:, st.PSI])[0]) <= 1e-9
    np.testing.assert_array_equal(rec.state[0, list(ZEROED)], 0.0)
    assert rec.state[0, st.GEAR] == st.GEAR_D
    assert rec.progress[0] == sess.progress[0] and rec.h[0] == sess.h[0]
    assert rec.steps[0] == sess.steps[0]
    assert not rec.valid[0] and not rec.off[0]
    assert rec.hint[0] == proj.seg[0]
    _assert_car_unchanged(rec, sess, 1)

    # standing on the centerline: the next advance changes progress by at most 1e-6 m
    nxt, ev = advance(track, params, rec, make_controls(2, brake=1.0), K)
    assert abs(nxt.progress[0] - sess.progress[0]) <= 1e-6
    assert not ev.went_off[0] and not nxt.off[0] and not nxt.valid[0]


def test_restart_keeps_best_lap(track, params):
    sess = make_session(track, params, np.array([200.0, 320.0]), 0.0, 0.0, np.array([20.0, 10.0]))
    sess = dataclasses.replace(sess, best_lap=np.array([30.0, np.nan]), last_lap=np.array([31.5, np.nan]),
                               last_valid=np.array([False, False]))
    best_T = sess.best_T.copy()
    keeper = LaneKeeper(track, params, np.array([25.0, 20.0]))
    sess, _ = drive(track, params, sess, keep_lane(keeper, K), K, 20)
    assert sess.steps[0] > 0 and sess.progress[0] > 200.0

    rs = restart(track, params, sess, np.array([True, False]))
    assert rs.steps[0] == 0 and rs.time[0] == 0.0
    assert rs.progress[0] == 0.0 and rs.h[0] == 0.0
    assert rs.timed[0] and rs.valid[0] and not rs.off[0]
    assert rs.lap_T[0, 0] == 0.0 and np.all(np.isnan(rs.lap_T[0, 1:]))
    assert rs.best_lap[0] == 30.0 and rs.last_lap[0] == 31.5 and not rs.last_valid[0]
    np.testing.assert_array_equal(rs.best_T, best_T)
    proj = project(track, rs.state[:1, st.X], rs.state[:1, st.Y])
    assert abs(proj.e_lat[0]) <= 1e-9 and min(proj.s[0], track.L - proj.s[0]) <= 1e-9
    np.testing.assert_array_equal(rs.state[0, list(ZEROED)], 0.0)
    _assert_car_unchanged(rs, sess, 1)

    # the first lap after the restart closes with number 0
    keeper.integral = np.zeros(2)
    rs, evs = drive(track, params, rs, keep_lane(keeper, K), K, 10_000,
                    stop=lambda s: s.progress[0] > track.L + 5.0)
    laps0 = [q for q in lap_events(evs) if q[0] == 0]
    assert len(laps0) == 1 and laps0[0][1] == 0 and laps0[0][3]
    assert rs.best_lap[0] == 30.0 and rs.last_lap[0] == laps0[0][2] > 30.0

"""Cars in a batch evolve independently (spec: batch independence)."""

from __future__ import annotations

import dataclasses

import numpy as np

from racing.physics import CarParams
from racing.physics import state as st
from racing.sim import Session, advance, make_session
from racing.track import stadium
from tests.helpers import LaneKeeper

N = 16
K = 30
N_ADV = 300
WILD = 15          # this car steers off the track to exercise the track-limit events
TIMED = (3, 7)     # these cars get a prepared open lap so that it closes during the run


def _start(track, params) -> Session:
    rng = np.random.default_rng(7)
    s = np.sort(rng.uniform(0.0, track.L, N))
    s[TIMED[0]], s[TIMED[1]] = track.L - 60.0, track.L - 120.0
    e = rng.uniform(-3.0, 3.0, N)
    v = rng.uniform(10.0, 30.0, N)
    sess = make_session(track, params, s, e, rng.uniform(-0.05, 0.05, N), v)
    timed = sess.timed.copy()
    lap_T = sess.lap_T.copy()
    timed[list(TIMED)] = True
    lap_T[list(TIMED), 0] = -30.0
    return dataclasses.replace(sess, timed=timed, lap_T=lap_T), v


def _take(sess: Session, i: int) -> Session:
    return dataclasses.replace(sess, **{
        f.name: getattr(sess, f.name)[i:i + 1].copy()
        for f in dataclasses.fields(sess) if isinstance(getattr(sess, f.name), np.ndarray)
    })


def _run(track, params, sess, targets, wild_mask):
    keeper = LaneKeeper(track, params, targets)
    bnd, laps, off = [], [], []
    for _ in range(N_ADV):
        c = keeper(sess.state, K * sess.dt, hint=sess.hint)
        c[wild_mask, st.STEER] = 0.1
        sess, ev = advance(track, params, sess, c, K)
        bnd.append(ev)
        off.append(ev.went_off)
    return sess, bnd, np.array(off)


def _flat(evs, offset=0):
    b = [(c + offset, l, k, t) for ev in evs for c, l, k, t in
         zip(ev.car.tolist(), ev.lap.tolist(), ev.boundary.tolist(), ev.time.tolist())]
    q = [(c + offset, i, t, v) for ev in evs for c, i, t, v in
         zip(ev.lap_car.tolist(), ev.lap_index.tolist(), ev.lap_time.tolist(), ev.lap_valid.tolist())]
    return b, q


def _assert_events(a, b):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for u, w in zip(x, y):
            if isinstance(u, float):
                np.testing.assert_allclose(u, w, rtol=1e-9)
            else:
                assert u == w, (x, y)


def test_batch_equals_single_runs():
    track = stadium()
    params = CarParams()
    sess, v = _start(track, params)
    wild = np.arange(N) == WILD

    batch, evs, off = _run(track, params, sess, v, wild)
    b_batch, q_batch = _flat(evs)

    b_single, q_single = [], []
    for i in range(N):
        one, evs_i, off_i = _run(track, params, _take(sess, i), v[i:i + 1], wild[i:i + 1])
        for f in dataclasses.fields(one):
            a = getattr(one, f.name)
            if not isinstance(a, np.ndarray):
                continue
            ref = getattr(batch, f.name)[i:i + 1]
            if a.dtype.kind == "f":
                np.testing.assert_allclose(a, ref, rtol=1e-9, atol=1e-12, err_msg=f"{f.name}, car {i}")
            else:
                np.testing.assert_array_equal(a, ref, err_msg=f"{f.name}, car {i}")
        np.testing.assert_array_equal(off_i[:, 0], off[:, i], err_msg=f"went_off, car {i}")
        b, q = _flat(evs_i, offset=i)
        b_single += b
        q_single += q

    _assert_events(sorted(b_batch), sorted(b_single))
    _assert_events(sorted(q_batch), sorted(q_single))
    # the scenario exercises what it is meant to
    assert off[:, WILD].sum() >= 1
    assert len(b_batch) > N

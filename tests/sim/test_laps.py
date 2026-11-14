"""Lap timing: timed laps, out lap, last and best lap (spec: lap timing, out lap, last and best lap)."""

from __future__ import annotations

import numpy as np
import pytest

from racing.physics import CarParams, make_controls
from racing.physics import state as st
from racing.sim import make_session
from racing.track import lap_table, split_times, stadium
from tests.helpers import LaneKeeper
from tests.sim.drive import boundary_events, drive, keep_lane, lap_events

K = 30
V = 25.0


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def params():
    return CarParams()


def test_two_laps_from_standing(track, params):
    sess = make_session(track, params, 0.0, 0.0, 0.0, 0.0)
    sess, evs = drive(track, params, sess, keep_lane(LaneKeeper(track, params, V), K), K, 10_000,
                      stop=lambda s: s.progress[0] > 2.0 * track.L + 5.0)
    laps = lap_events(evs)
    assert [(c, i, v) for c, i, _, v in laps] == [(0, 0, True), (0, 1, True)]
    times = np.array([t for _, _, t, _ in laps])
    assert abs(times[1] - track.L / V) <= 0.1 * track.L / V

    assert sess.last_lap[0] == times[1] and sess.last_valid[0]
    assert sess.best_lap[0] == times.min()

    # boundary times per lap, the standing start contributes boundary 0 of lap 0 at t = 0
    b = [(0, 0, 0.0)] + [(lap, bnd, t) for _, lap, bnd, t in boundary_events(evs)]
    k = track.minisector_s.size
    T, complete = lap_table(*map(np.array, zip(*b)), k)
    assert complete[0] and complete[1]
    ms, _, lap_time = split_times(T[:2], track.sector_start)
    np.testing.assert_allclose(lap_time, times, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(ms.sum(axis=1), times, rtol=0.0, atol=1e-9)
    np.testing.assert_array_equal(sess.best_T[0], T[int(np.argmin(times))])
    ms_best, _, best = split_times(sess.best_T[0], track.sector_start)
    assert abs(ms_best.sum() - best) <= 1e-9 and best == sess.best_lap[0]
    # the third lap is open: its start is the second closing time
    assert sess.timed[0] and sess.lap_T[0, 0] == T[1, k]


def test_out_lap(track, params):
    sess = make_session(track, params, 100.0, 0.0, 0.0, V)
    assert not sess.timed[0]
    sess, evs = drive(track, params, sess, keep_lane(LaneKeeper(track, params, V), K), K, 10_000,
                      stop=lambda s: s.progress[0] > 2.0 * track.L + 5.0)
    starts = [j for j, ev in enumerate(evs) if np.any(ev.boundary == 0)]
    assert len(starts) == 2
    assert evs[starts[0]].lap_car.size == 0          # first crossing opens the first timed lap
    laps = lap_events(evs)
    assert len(laps) == 1 and evs[starts[1]].lap_car.size == 1
    car, index, t, valid = laps[0]
    assert (car, index, valid) == (0, 1, True)
    assert abs(t - track.L / V) <= 0.1 * track.L / V
    t_open = float(evs[starts[0]].time[evs[starts[0]].boundary == 0][0])
    t_close = float(evs[starts[1]].time[evs[starts[1]].boundary == 0][0])
    assert t == t_close - t_open


def test_start_line_backwards_does_not_close_lap(track, params):
    sess = make_session(track, params, 0.0, 0.0, 0.0, 0.0)
    phase = ["fwd"]
    reached = set()

    def control(sess):
        p, vx = sess.progress[0], sess.state[0, st.VX]
        ph = phase[0]
        if ph == "fwd" and p > 20.0:
            ph = "stop1"
        elif ph == "stop1" and abs(vx) < 0.2:
            ph = "back"
        elif ph == "back" and p < -10.0:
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

    sess, evs = drive(track, params, sess, control, K, 5000,
                      stop=lambda s: phase[0] == "fwd2" and s.progress[0] > 30.0)
    assert reached == {"fwd", "stop1", "back", "stop2", "fwd2"}
    assert lap_events(evs) == []
    assert not any(b == 0 for _, _, b, _ in boundary_events(evs))
    assert sess.timed[0] and sess.valid[0] and sess.lap_T[0, 0] == 0.0

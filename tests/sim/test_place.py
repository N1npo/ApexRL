"""Placement of selected cars at track coordinates (spec: placement at track coordinates)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from racing.physics import CarParams
from racing.physics import state as st
from racing.sim import make_session, place, restart
from racing.track import project, stadium
from tests.helpers import LaneKeeper
from tests.sim.drive import drive, keep_lane

K = 30


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def params():
    return CarParams()


@pytest.fixture(scope="module")
def driven(track, params):
    """3 cars after 10 s of lane keeping."""
    sess = make_session(track, params, np.array([0.0, 150.0, 300.0]), 0.0, 0.0, 15.0)
    keeper = LaneKeeper(track, params, 20.0)
    sess, _ = drive(track, params, sess, keep_lane(keeper, K), K, n_max=round(10.0 / (K * sess.dt)))
    return sess


def _assert_equal(a, b, cars):
    for f in dataclasses.fields(a):
        x = getattr(a, f.name)
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x[cars], getattr(b, f.name)[cars], err_msg=f.name)
        else:
            assert x == getattr(b, f.name), f.name


def test_place_one_of_three(track, params, driven):
    mask = np.array([False, True, False])
    out = place(track, params, driven, mask, 100.0, 1.0, 0.0, 20.0)
    proj = project(track, out.state[1:2, st.X], out.state[1:2, st.Y])
    assert abs(proj.s[0] - 100.0) <= 1e-6
    assert abs(proj.e_lat[0] - 1.0) <= 1e-6
    assert out.steps[1] == 0 and out.time[1] == 0.0
    assert out.progress[1] == 100.0 and out.h[1] == 100.0
    assert not out.timed[1]
    assert np.all(np.isnan(out.lap_T[1]))
    assert out.state[1, st.VX] == 20.0
    assert out.state[1, st.GEAR] == st.GEAR_D
    _assert_equal(out, driven, [0, 2])
    # the input session is not modified
    assert driven.steps[1] > 0


def test_place_at_start_equals_restart(track, params, driven):
    mask = np.array([True, False, True])
    _assert_equal(place(track, params, driven, mask, 0.0, 0.0, 0.0, 0.0), restart(track, params, driven, mask),
                  slice(None))


def test_best_lap_kept(track, params, driven):
    k = track.minisector_s.size
    best_T = np.full((3, k + 1), np.nan)
    best_T[0] = np.linspace(0.0, 30.0, k + 1)
    sess = dataclasses.replace(driven, best_lap=np.array([30.0, np.nan, np.nan]), best_T=best_T,
                               last_lap=np.array([31.0, np.nan, np.nan]), last_valid=np.array([False, False, False]))
    out = place(track, params, sess, np.array([True, False, False]), 200.0, 0.0, 0.0, 10.0)
    assert out.best_lap[0] == 30.0
    np.testing.assert_array_equal(out.best_T[0], best_T[0])
    assert out.last_lap[0] == 31.0 and not out.last_valid[0]


def test_place_beyond_edge_rejected(track, params, driven):
    with pytest.raises(ValueError, match=r"car 2.*e_lat = 7"):
        place(track, params, driven, np.array([False, False, True]), 50.0, 7.0, 0.0, 0.0)


def test_per_car_coordinates(track, params, driven):
    mask = np.array([True, False, True])
    out = place(track, params, driven, mask, np.array([10.0, 400.0]), np.array([-2.0, 3.0]), 0.0,
                np.array([5.0, 25.0]))
    proj = project(track, out.state[:, st.X], out.state[:, st.Y])
    np.testing.assert_allclose(proj.s[[0, 2]], [10.0, 400.0], atol=1e-6)
    np.testing.assert_allclose(proj.e_lat[[0, 2]], [-2.0, 3.0], atol=1e-6)
    np.testing.assert_array_equal(out.state[[0, 2], st.VX], [5.0, 25.0])
    with pytest.raises(ValueError, match="selected"):
        place(track, params, driven, mask, np.array([1.0, 2.0, 3.0]), 0.0, 0.0, 0.0)

"""Progress, laps and pose on track (spec track-localization; design D8, D9)."""

from __future__ import annotations

import numpy as np
import pytest

from racing.track.layouts import circle, stadium
from racing.track.localization import heading_error, laps, pose_at, progress_delta, project


@pytest.fixture(scope="module")
def track():
    return circle(R=50.0)


def test_crossing_start_line_forward(track):
    L = track.L
    assert progress_delta(track, L - 1.0, 2.0) == pytest.approx(3.0, abs=1e-9)


def test_crossing_start_line_backward(track):
    L = track.L
    assert progress_delta(track, 2.0, L - 1.0) == pytest.approx(-3.0, abs=1e-9)


def test_progress_delta_vectorized(track):
    L = track.L
    d = progress_delta(track, np.array([10.0, L - 1.0, 5.0]), np.array([14.0, 2.0, 1.0]))
    np.testing.assert_allclose(d, [4.0, 3.0, -4.0], atol=1e-9)


def test_swinging_over_the_line_gives_no_laps(track):
    L = track.L
    s = L - 5.0
    progress = 0.0
    for k in range(10):
        s_new = 2.0 if k % 2 == 0 else L - 5.0
        progress += progress_delta(track, s, s_new)
        s = s_new
        assert laps(track, progress) == 0


def test_full_lap(track):
    L = track.L
    s = 0.0
    progress = 0.0
    for s_new in np.append(np.arange(4.0, L, 4.0), 1.0):
        progress += progress_delta(track, s, s_new)
        s = s_new
    assert progress == pytest.approx(L + 1.0, abs=1e-9)
    assert laps(track, progress) == 1
    np.testing.assert_array_equal(laps(track, np.array([-3.0, 0.0, L - 1e-6, 2.5 * L])), [0, 0, 0, 2])


def test_pose_reversibility_on_stadium():
    t = stadium()
    rng = np.random.default_rng(7)
    n = 1000
    s = rng.uniform(0.0, t.L, n)
    e = rng.uniform(-6.0, 6.0, n)
    dpsi = rng.uniform(-1.0, 1.0, n)
    x, y, psi = pose_at(t, s, e, dpsi)
    p = project(t, x, y)
    d = np.abs(p.s - s)
    d = np.minimum(d, t.L - d)
    assert np.max(d) <= 0.01
    assert np.max(np.abs(p.e_lat - e)) <= 0.01
    assert np.max(np.abs(heading_error(p, psi) - dpsi)) <= 1e-3
    assert np.all((psi > -np.pi) & (psi <= np.pi))


def test_pose_at_matches_exact_geometry_on_circle(track):
    s = np.array([0.0, 10.0, 157.0, track.L - 0.1])
    x, y, psi = pose_at(track, s, np.full(4, 2.0), np.zeros(4))
    np.testing.assert_allclose(np.hypot(x, y), 48.0, atol=1e-3)
    np.testing.assert_allclose(np.arctan2(y, x) % (2 * np.pi), s / 50.0, atol=1e-6)

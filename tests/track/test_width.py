"""Track width at s: the same interpolation as the projection (design D4 of add-env)."""

from __future__ import annotations

import numpy as np
import pytest

from racing.track import make_track, pose_at, project, technical, width_at
from racing.track.primitives import Arc, Straight


@pytest.fixture(scope="module")
def track():
    """Technical layout with a variable width, so the interpolation is not trivially constant."""
    base = technical()
    return make_track(base.centerline, (lambda s: 5.0 + np.sin(s / 40.0), lambda s: 6.0 + 0.5 * np.cos(s / 25.0)))


def test_matches_projection_on_edges(track):
    rng = np.random.default_rng(3)
    s = rng.uniform(0.0, track.L, 500)
    wl, wr = width_at(track, s)
    # points slightly inside each edge project to the same s, the projection's widths are the reference
    for e in (0.999 * wl, -0.999 * wr):
        x, y, _ = pose_at(track, s, e, 0.0)
        proj = project(track, x, y)
        wl_p, wr_p = width_at(track, proj.s)
        np.testing.assert_allclose(wl_p, proj.w_left, rtol=0, atol=1e-9)
        np.testing.assert_allclose(wr_p, proj.w_right, rtol=0, atol=1e-9)


def test_periodic_outside_lap(track):
    s = np.array([0.0, 17.3, 0.5 * track.L, track.L - 1e-3])
    wl, wr = width_at(track, s)
    for shift in (track.L, -track.L, 3.0 * track.L):
        wl2, wr2 = width_at(track, s + shift)
        np.testing.assert_allclose(wl2, wl, rtol=0, atol=1e-9)
        np.testing.assert_allclose(wr2, wr, rtol=0, atol=1e-9)


def test_shape_and_constant_width():
    tr = make_track([Straight(100.0), Arc(np.pi * 20.0, 1.0 / 20.0), Straight(100.0), Arc(np.pi * 20.0, 1.0 / 20.0)],
                    (4.0, 7.0))
    s = np.linspace(-50.0, 500.0, 12).reshape(3, 4)
    wl, wr = width_at(tr, s)
    assert wl.shape == (3, 4) and wr.shape == (3, 4)
    np.testing.assert_allclose(wl, 4.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(wr, 7.0, rtol=0, atol=1e-12)

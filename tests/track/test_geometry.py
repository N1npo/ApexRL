"""Track tables, immutability and edges (spec track-geometry; design D4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from racing.track.config import TrackConfig
from racing.track.geometry import edges, make_track
from racing.track.primitives import Arc, build_centerline

TABLES = ("s", "x", "y", "theta", "kappa", "w_left", "w_right", "nx", "ny")


def _circle(R=50.0, ccw=True, widths=(6.0, 6.0), config=None):
    """Circle centred at the origin, starting at (R, 0)."""
    sgn = 1.0 if ccw else -1.0
    center = build_centerline([Arc(2.0 * math.pi * R, sgn / R)], start_pose=(R, 0.0, sgn * math.pi / 2))
    return make_track(center, widths, config)


def test_circle_tables():
    t = _circle(50.0, config=TrackConfig(ds_max=0.5))
    assert abs(t.L - 100.0 * math.pi) <= 1e-6
    np.testing.assert_allclose(np.hypot(t.x, t.y), 50.0, atol=1e-6)
    np.testing.assert_allclose(t.kappa, 0.02, atol=1e-9)
    steps = np.diff(t.s)
    assert t.ds <= 0.5
    np.testing.assert_allclose(steps, t.ds, atol=1e-9)
    assert abs(t.s[-1] + t.ds - t.L) <= 1e-9  # no duplicate closing point
    assert t.s[0] == 0.0
    assert len(t.s) == math.ceil(t.L / 0.5)
    assert t.direction == 1


def test_tables_follow_exact_geometry():
    t = _circle(50.0)
    phi = t.s / 50.0
    np.testing.assert_allclose(t.x, 50.0 * np.cos(phi), atol=1e-9)
    np.testing.assert_allclose(t.y, 50.0 * np.sin(phi), atol=1e-9)
    np.testing.assert_allclose(t.theta, phi + math.pi / 2, atol=1e-12)  # unwrapped
    np.testing.assert_allclose(t.nx, -np.sin(t.theta), atol=0)
    np.testing.assert_allclose(t.ny, np.cos(t.theta), atol=0)


@pytest.mark.parametrize("name", TABLES)
def test_tables_are_read_only(name):
    t = _circle(50.0)
    arr = getattr(t, name)
    before = arr.copy()
    with pytest.raises(ValueError):
        arr[0] = 123.0
    np.testing.assert_array_equal(getattr(t, name), before)


def test_track_is_frozen():
    t = _circle(50.0)
    with pytest.raises(AttributeError):
        t.L = 1.0  # type: ignore[misc]


def test_circle_edges_asymmetric_width():
    t = _circle(50.0, widths=(4.0, 8.0))
    left, right = edges(t)
    np.testing.assert_allclose(np.hypot(left[:, 0], left[:, 1]), 46.0, atol=1e-6)
    np.testing.assert_allclose(np.hypot(right[:, 0], right[:, 1]), 58.0, atol=1e-6)


def test_width_may_vary_along_s():
    t = _circle(50.0, widths=(lambda s: 4.0 + s / 1000.0, 6.0))
    np.testing.assert_allclose(t.w_left, 4.0 + t.s / 1000.0, atol=1e-12)
    left, _ = edges(t)
    np.testing.assert_allclose(np.hypot(left[:, 0], left[:, 1]), 50.0 - t.w_left, atol=1e-6)


def test_non_positive_width_rejected():
    with pytest.raises(ValueError, match="w_right"):
        _circle(50.0, widths=(6.0, 0.0))


def test_clockwise_circle_is_valid_inner_edge_right():
    t = _circle(50.0, ccw=False, widths=(4.0, 8.0))
    assert t.direction == -1
    np.testing.assert_allclose(t.kappa, -0.02, atol=1e-9)
    left, right = edges(t)
    # turning right: the right edge is inside the circle
    np.testing.assert_allclose(np.hypot(right[:, 0], right[:, 1]), 42.0, atol=1e-6)
    np.testing.assert_allclose(np.hypot(left[:, 0], left[:, 1]), 54.0, atol=1e-6)

"""Centerline primitives, builder and closure (spec track-geometry; design D2, D3)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from racing.track.config import TrackConfig
from racing.track.primitives import Arc, Clothoid, Straight, build_centerline, turn


def _reference_endpoint(length: float, k0: float, k1: float, h: float = 1e-4):
    """Midpoint-rule integral of (cos theta, sin theta) with step h (independent of the code)."""
    n = int(round(length / h))
    u = (np.arange(n) + 0.5) * (length / n)
    th = k0 * u + (k1 - k0) * u**2 / (2.0 * length)
    return np.cos(th).sum() * (length / n), np.sin(th).sum() * (length / n)


def test_quarter_circle():
    c = build_centerline([Arc(25.0 * math.pi, 1.0 / 50.0)])
    x, y, th = c.end_pose
    assert abs(x - 50.0) <= 1e-6
    assert abs(y - 50.0) <= 1e-6
    assert abs(th - math.pi / 2) <= 1e-9


def test_clothoid():
    c = build_centerline([Clothoid(40.0, 0.0, 0.02)])
    x, y, th = c.end_pose
    assert abs(th - 0.4) <= 1e-9
    xr, yr = _reference_endpoint(40.0, 0.0, 0.02)
    assert math.hypot(x - xr, y - yr) <= 1e-3


def test_straight():
    c = build_centerline([Straight(12.0)], start_pose=(1.0, 2.0, math.pi / 6))
    x, y, th = c.end_pose
    assert abs(x - (1.0 + 12.0 * math.cos(math.pi / 6))) <= 1e-12
    assert abs(y - (2.0 + 12.0 * math.sin(math.pi / 6))) <= 1e-12
    assert th == math.pi / 6
    assert c.length == 12.0


def test_points_at_arbitrary_s_follow_exact_geometry():
    c = build_centerline([Straight(10.0), Arc(25.0 * math.pi, 1.0 / 50.0)])
    s = np.array([0.0, 5.0, 10.0, 10.0 + 25.0 * math.pi / 2])
    x, y, th, k = c.evaluate(s)
    phi = math.pi / 4
    np.testing.assert_allclose(x, [0.0, 5.0, 10.0, 10.0 + 50.0 * math.sin(phi)], atol=1e-9)
    np.testing.assert_allclose(y, [0.0, 0.0, 0.0, 50.0 - 50.0 * math.cos(phi)], atol=1e-9)
    np.testing.assert_allclose(th, [0.0, 0.0, 0.0, phi], atol=1e-12)
    np.testing.assert_allclose(k, [0.0, 0.0, 0.02, 0.02], atol=1e-15)


def test_clothoid_points_inside_match_reference():
    c = build_centerline([Clothoid(40.0, 0.0, 0.02)])
    for s in (3.3, 17.25, 39.9):
        x, y, th, k = c.evaluate(np.array([s]))
        # reference: a clothoid of length s with the same sharpness
        xr, yr = _reference_endpoint(s, 0.0, 0.02 * s / 40.0)
        assert math.hypot(x[0] - xr, y[0] - yr) <= 1e-3
        assert abs(th[0] - 0.02 * s**2 / 80.0) <= 1e-12
        assert abs(k[0] - 0.02 * s / 40.0) <= 1e-15


def test_curvature_continuous_at_joints():
    R = 37.0
    prims = [Straight(20.0), Clothoid(25.0, 0.0, 1.0 / R), Arc(30.0, 1.0 / R)]
    c = build_centerline(prims)
    eps = 1e-9
    for joint in (20.0, 45.0):
        _, _, _, k = c.evaluate(np.array([joint - eps, joint + eps]))
        assert abs(k[1] - k[0]) <= 1e-12 + eps * (1.0 / R) / 25.0
    # values at the joints from both primitives coincide exactly
    for a, b in zip(prims[:-1], prims[1:]):
        assert abs(a.k1 - b.k0) <= 1e-12


@pytest.mark.parametrize("angle, R, l", [(math.pi, 50.0, 30.0), (-math.pi / 3, 150.0, 40.0), (0.7, 30.0, 10.0)])
def test_turn_rotates_exactly(angle, R, l):
    prims = turn(angle, R, l)
    total = sum(p.turn for p in prims)
    assert abs(total - angle) <= 1e-12
    assert prims[0].k0 == 0.0 and prims[-1].k1 == 0.0
    assert max(abs(p.k0) for p in prims) == pytest.approx(1.0 / R, abs=1e-15)
    c = build_centerline(prims)
    assert abs(c.end_pose[2] - angle) <= 1e-12


def test_turn_without_clothoids_is_an_arc():
    prims = turn(math.pi, 8.0, 0.0)
    assert len(prims) == 1
    assert prims[0].k0 == prims[0].k1 == 1.0 / 8.0


@pytest.mark.parametrize("angle, R, l", [(0.5, 20.0, 10.0), (0.4, 20.0, 10.0), (-0.3, 20.0, 10.0)])
def test_turn_too_short_for_clothoids(angle, R, l):
    with pytest.raises(ValueError):
        turn(angle, R, l)


# --- closure (design D3) ---


def _open_loop():
    """Total turn 2*pi; the end misses the start by 7 m (straight 1 is 7 m too long)."""
    return [
        Straight(107.0),
        *turn(math.pi / 2, 40.0, 20.0),
        Straight(60.0),
        *turn(math.pi / 2, 40.0, 20.0),
        Straight(100.0),
        *turn(math.pi / 2, 40.0, 20.0),
        Straight(60.0),
        *turn(math.pi / 2, 40.0, 20.0),
    ]


def test_closing_straights_close_the_loop():
    prims = _open_loop()
    open_c = build_centerline(prims)
    assert abs(open_c.gap - 7.0) <= 1e-6
    closing = (0, 4)  # first straight (east) and the 60 m straight (north)
    c = build_centerline(prims, closing=closing)
    assert c.gap <= 1e-6
    for i, (p_old, p_new) in enumerate(zip(prims, c.primitives)):
        if i not in closing:
            assert p_new == p_old
    assert c.primitives[0].length == pytest.approx(100.0, abs=1e-6)
    assert c.primitives[4].length == pytest.approx(60.0, abs=1e-6)


def test_parallel_closing_straights():
    prims = _open_loop()
    with pytest.raises(ValueError, match="parallel"):
        build_centerline(prims, closing=(0, 8))


def test_closing_straight_below_minimum():
    # the west straight is only 3 m long, so closing shortens the east straight to 3 m
    prims = _open_loop()
    prims[8] = Straight(3.0)
    with pytest.raises(ValueError, match="min_closing_length"):
        build_centerline(prims, closing=(0, 4))
    # the closed length 100 m is fine by default but below a stricter minimum
    prims = _open_loop()
    build_centerline(prims, closing=(0, 4))
    with pytest.raises(ValueError, match="min_closing_length"):
        build_centerline(prims, closing=(0, 4), config=TrackConfig(min_closing_length=100.5))


def test_closing_primitive_must_be_straight():
    prims = _open_loop()
    with pytest.raises(ValueError, match="straight"):
        build_centerline(prims, closing=(0, 1))

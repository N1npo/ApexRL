"""Projection to track coordinates, heading error and hinted search (spec track-localization; design D6)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from racing.track.layouts import circle, stadium, technical
from racing.track.localization import heading_error, project


@pytest.fixture(scope="module")
def tech():
    return technical()


def _cyc(a, b, L):
    d = np.abs(np.asarray(a) - np.asarray(b)) % L
    return np.minimum(d, L - d)


def _points_on(track, s, e):
    """p = centerline(s) + e * normal(s) from the exact primitive geometry."""
    x, y, th, _ = track.centerline.evaluate(s)
    return x - e * np.sin(th), y + e * np.cos(th), th


def _random_corridor(track, n, rng):
    s = rng.uniform(0.0, track.L, n)
    i = np.minimum((s / track.ds).astype(int), track.M - 1)
    e = rng.uniform(-track.w_right[i], track.w_left[i])
    return s, e


# --- 5.1: global mode ---


def test_accuracy_on_circle():
    t = circle(R=50.0)
    rng = np.random.default_rng(1)
    n = 10_000
    phi = rng.uniform(0.0, 2.0 * math.pi, n)
    r = rng.uniform(44.0, 56.0, n)
    p = project(t, r * np.cos(phi), r * np.sin(phi))
    assert np.max(_cyc(p.s, 50.0 * phi, t.L)) <= 0.01
    assert np.max(np.abs(p.e_lat - (50.0 - r))) <= 0.01
    assert np.all((p.s >= 0.0) & (p.s < t.L))


def test_reversibility_on_technical(tech):
    rng = np.random.default_rng(2)
    s, e = _random_corridor(tech, 5000, rng)
    x, y, _ = _points_on(tech, s, e)
    p = project(tech, x, y)
    assert np.max(_cyc(p.s, s, tech.L)) <= 0.01
    assert np.max(np.abs(p.e_lat - e)) <= 0.01


def test_s_continuous_at_inner_edge():
    R, e = 15.0, 5.9
    t = circle(R=R)
    r = R - e
    arc = np.arange(3001) * 1e-3          # 3 m along the track at radius r, step 1 mm
    phi = 1.0 + arc / r                   # away from the start line
    p = project(t, r * np.cos(phi), r * np.sin(phi))
    ds = np.diff(p.s)
    assert np.all(ds > 0.0)
    assert np.max(np.abs(ds - 1e-3 / (1.0 - e / R))) <= 1e-5
    np.testing.assert_allclose(p.e_lat, e, atol=0.01)


def test_heading_error():
    t = circle(R=50.0)
    s = np.array([10.0, 100.0, 250.0])
    x, y, th = _points_on(t, s, np.zeros(3))
    p = project(t, x, y)
    np.testing.assert_allclose(heading_error(p, th + 0.1), 0.1, atol=1e-3)
    np.testing.assert_allclose(heading_error(p, th + 3.2), 3.2 - 2.0 * math.pi, atol=1e-3)
    np.testing.assert_allclose(heading_error(p, th - 3.2), 2.0 * math.pi - 3.2, atol=1e-3)
    d = heading_error(p, th + np.array([math.pi, -math.pi, 7.0 * math.pi]))
    assert np.all((d > -math.pi) & (d <= math.pi))


# --- 5.3: hinted (local) search ---


def test_local_matches_global_after_shift(tech):
    rng = np.random.default_rng(3)
    s, e = _random_corridor(tech, 1000, rng)
    x, y, _ = _points_on(tech, s, e)
    first = project(tech, x, y)
    s2 = (s + rng.uniform(-4.0, 4.0, s.shape)) % tech.L
    x2, y2, _ = _points_on(tech, s2, e * 0.9)
    loc = project(tech, x2, y2, hint=first.seg)
    glob = project(tech, x2, y2)
    assert not np.any(loc.fallback)
    assert np.max(_cyc(loc.s, glob.s, tech.L)) <= 1e-9
    assert np.max(np.abs(loc.e_lat - glob.e_lat)) <= 1e-9
    assert np.all(loc.seg >= 0) and np.all(loc.seg < tech.M)


def test_hint_keeps_point_beyond_the_edge():
    # straights 16 m apart (R = 8 half circles): a point 9 m left of the bottom straight is
    # 7 m from the top straight's centerline
    t = stadium(straight=200.0, R=8.0, l_clothoid=0.0, w=6.0)
    x, y = np.array([0.0]), np.array([9.0])
    glob = project(t, x, y)
    assert abs(glob.e_lat[0] - 7.0) <= 0.01               # global picks the top straight B (heading west)
    assert abs(glob.s[0] - t.L / 2) <= 0.01
    on_a = project(t, np.array([0.0]), np.array([0.0]))
    loc = project(t, x, y, hint=on_a.seg)
    assert not loc.fallback[0]
    assert _cyc(loc.s, 0.0, t.L)[0] <= 0.01                # still on the bottom straight (A)
    assert loc.e_lat[0] == pytest.approx(9.0, abs=0.01)
    assert abs(loc.e_lat[0]) > t.w_left[0]


@pytest.mark.parametrize("offset_m", [100.0, -100.0, 500.0])
def test_far_hint_falls_back_to_global(tech, offset_m):
    rng = np.random.default_rng(4)
    s, e = _random_corridor(tech, 500, rng)
    x, y, _ = _points_on(tech, s, e)
    glob = project(tech, x, y)
    bad = (glob.seg + int(round(offset_m / tech.ds))) % tech.M
    loc = project(tech, x, y, hint=bad)
    assert np.all(loc.fallback)
    assert np.max(_cyc(loc.s, glob.s, tech.L)) <= 1e-9
    assert np.max(np.abs(loc.e_lat - glob.e_lat)) <= 1e-9
    np.testing.assert_array_equal(loc.seg, glob.seg)


def test_returns_updated_hints(tech):
    s = np.array([100.0, 900.0, 1500.0])
    x, y, _ = _points_on(tech, s, np.zeros(3))
    hint = project(tech, x, y).seg
    s2 = s + 3.0
    x2, y2, _ = _points_on(tech, s2, np.zeros(3))
    p = project(tech, x2, y2, hint=hint)
    np.testing.assert_array_equal(p.seg, np.floor(s2 / tech.ds).astype(int))
    assert np.all(p.seg != hint)


def test_inputs_not_modified(tech):
    rng = np.random.default_rng(5)
    s, e = _random_corridor(tech, 64, rng)
    x, y, _ = _points_on(tech, s, e)
    hint = project(tech, x, y).seg
    xc, yc, hc = x.copy(), y.copy(), hint.copy()
    project(tech, x, y, hint=hint)
    project(tech, x, y)
    assert x.tobytes() == xc.tobytes() and y.tobytes() == yc.tobytes() and hint.tobytes() == hc.tobytes()
    assert hint.dtype == hc.dtype


@pytest.mark.parametrize("local", [False, True])
def test_batch_matches_one_by_one(tech, local):
    rng = np.random.default_rng(6)
    s, e = _random_corridor(tech, 64, rng)
    x, y, _ = _points_on(tech, s, e)
    hint = project(tech, x, y).seg if local else None
    batch = project(tech, x, y, hint=hint)
    for i in range(64):
        h = None if hint is None else hint[i : i + 1]
        one = project(tech, x[i : i + 1], y[i : i + 1], hint=h)
        for name in ("s", "e_lat", "theta", "t", "seg", "fallback"):
            assert getattr(one, name)[0] == getattr(batch, name)[i], name


def test_shape_preserved(tech):
    x = np.zeros((3, 4)) + 50.0
    y = np.zeros((3, 4))
    p = project(tech, x, y)
    assert p.s.shape == (3, 4) and p.seg.shape == (3, 4)

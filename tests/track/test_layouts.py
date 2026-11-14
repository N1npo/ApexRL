"""Analytic tracks: circle, stadium, technical (spec track-geometry; design D10).

Composition features of the technical track are extracted from the kappa(s) table.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from racing.track.layouts import circle, stadium, technical


def _corners(track):
    """Maximal cyclic runs of same-sign non-zero curvature: (turn, min radius, s of the peak, sign)."""
    k = track.kappa
    sign = np.sign(k).astype(int)
    m = len(k)
    # rotate so that index 0 starts a new run (a straight point or a sign change)
    starts = [i for i in range(m) if sign[i] != 0 and sign[i] != sign[i - 1]]
    out = []
    for i0 in starts:
        idx = [i0]
        j = (i0 + 1) % m
        while sign[j] == sign[i0] and j != i0:
            idx.append(j)
            j = (j + 1) % m
        idx = np.array(idx)
        kk = k[idx]
        peak = idx[int(np.argmax(np.abs(kk)))]
        out.append((float(kk.sum() * track.ds), 1.0 / float(np.max(np.abs(kk))), float(track.s[peak]), int(sign[i0])))
    return out


def _inner_load(track):
    return np.maximum(np.maximum(track.kappa * track.w_left, -track.kappa * track.w_right), 0.0)


def test_stadium():
    t = stadium(straight=250.0, R=50.0, l_clothoid=30.0)
    assert abs(t.direction * 2 * math.pi - t.centerline.total_turn) <= 1e-9
    assert abs(t.centerline.total_turn - 2.0 * math.pi) <= 1e-9
    assert abs(np.max(np.abs(t.kappa)) - 0.02) <= 1e-9
    jumps = np.abs(np.diff(np.append(t.kappa, t.kappa[0])))
    assert np.max(jumps) <= t.ds * 0.02 / 30.0 + 1e-9
    np.testing.assert_array_equal(t.w_left, 6.0)
    np.testing.assert_array_equal(t.w_right, 6.0)


def test_circle_layout():
    t = circle(R=50.0)
    assert abs(t.L - 100.0 * math.pi) <= 1e-6
    np.testing.assert_allclose(np.hypot(t.x, t.y), 50.0, atol=1e-6)
    np.testing.assert_allclose(t.x[0], 50.0, atol=1e-12)
    tc = circle(R=50.0, ccw=False)
    assert tc.direction == -1


def test_technical_length():
    t = technical()
    assert 1500.0 <= t.L <= 3500.0


def test_technical_hairpin():
    corners = _corners(technical())
    assert any(abs(turn) >= math.radians(160.0) and r_min <= 20.0 for turn, r_min, _, _ in corners)


def test_technical_chicane():
    t = technical()
    tight = [(s, sg) for _, r_min, s, sg in _corners(t) if r_min <= 40.0]
    found = False
    for s1, sg1 in tight:
        for s2, sg2 in tight:
            d = abs(s1 - s2)
            d = min(d, t.L - d)
            if sg1 != sg2 and d <= 100.0:
                found = True
    assert found


def test_technical_fast_arc():
    corners = _corners(technical())
    assert any(r_min >= 100.0 and abs(turn) >= math.radians(30.0) for turn, r_min, _, _ in corners)


def test_technical_kappa_continuous():
    t = technical()
    jumps = np.abs(np.diff(np.append(t.kappa, t.kappa[0])))
    # the steepest clothoid of the layout bounds the jump between neighbouring points
    assert np.max(jumps) <= 0.01


@pytest.mark.parametrize("make", [circle, stadium, technical])
def test_all_layouts_valid_with_default_width(make):
    t = make()
    np.testing.assert_array_equal(t.w_left, 6.0)
    np.testing.assert_array_equal(t.w_right, 6.0)
    assert np.max(_inner_load(t)) <= 0.9
    assert t.centerline.gap <= 1e-6

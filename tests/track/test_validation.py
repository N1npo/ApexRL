"""Track validators on synthetic tables and primitives (spec track-geometry; design D5)."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from racing.track.config import TrackConfig
from racing.track.geometry import make_track, sample_centerline, validate_overlap, validate_turn
from racing.track.primitives import Arc, Straight, build_centerline, turn


def _circle_center(R, ccw=True):
    sgn = 1.0 if ccw else -1.0
    return build_centerline([Arc(2.0 * math.pi * R, sgn / R)], start_pose=(R, 0.0, sgn * math.pi / 2))


def test_open_track_reports_gap():
    prims = [
        Straight(100.01),
        *turn(math.pi / 2, 40.0, 20.0),
        Straight(60.0),
        *turn(math.pi / 2, 40.0, 20.0),
        Straight(100.0),
        *turn(math.pi / 2, 40.0, 20.0),
        Straight(60.0),
        *turn(math.pi / 2, 40.0, 20.0),
    ]
    with pytest.raises(ValueError, match="gap") as exc:
        make_track(prims)
    gap = float(re.search(r"gap ([0-9.eE+-]+)", str(exc.value)).group(1))
    assert gap == pytest.approx(0.01, abs=1e-6)


def test_total_turn_must_be_two_pi():
    # a closed figure-of-eight-like loop is hard to build; check the validator directly
    with pytest.raises(ValueError, match="turn"):
        validate_turn(4.0 * math.pi, 1e-9)
    with pytest.raises(ValueError, match="turn"):
        validate_turn(2.0 * math.pi + 1e-6, 1e-9)
    assert validate_turn(2.0 * math.pi, 1e-9) == 1
    assert validate_turn(-2.0 * math.pi, 1e-9) == -1


def test_turn_checked_by_make_track():
    # two full circles: closed, but the heading turns by 4*pi
    center = build_centerline([Arc(4.0 * math.pi * 50.0, 0.02)], start_pose=(50.0, 0.0, math.pi / 2))
    with pytest.raises(ValueError, match="turn"):
        make_track(center)


def test_curvature_invariant_inner_width_ok():
    make_track(_circle_center(10.0), (8.9, 6.0))


def test_curvature_invariant_violation_reports_s():
    with pytest.raises(ValueError, match=r"kappa \* w_inner") as exc:
        make_track(_circle_center(10.0), (9.1, 6.0))
    assert re.search(r"s = [0-9.]+", str(exc.value))


def test_outer_side_not_limited():
    make_track(_circle_center(10.0), (5.0, 30.0), TrackConfig())


def test_curvature_invariant_clockwise_uses_right_width():
    make_track(_circle_center(10.0, ccw=False), (30.0, 8.9))
    with pytest.raises(ValueError, match=r"kappa \* w_inner"):
        make_track(_circle_center(10.0, ccw=False), (6.0, 9.1))


def _parallel_tables(gap: float, width: float = 6.0):
    """Two parallel 200 m straights ``gap`` m apart joined by half circles (tables only)."""
    r = gap / 2.0
    center = build_centerline([Straight(200.0), Arc(math.pi * r, 1.0 / r), Straight(200.0), Arc(math.pi * r, 1.0 / r)])
    s, x, y, _, _ = sample_centerline(center, 0.5)
    w = np.full_like(s, width)
    return s, x, y, w, w, center.length


def test_close_parallel_straights_overlap():
    s, x, y, wl, wr, L = _parallel_tables(10.0)
    with pytest.raises(ValueError, match="overlap") as exc:
        validate_overlap(s, x, y, wl, wr, L, 4.0)
    vals = [float(v) for v in re.findall(r"s = ([0-9.]+)", str(exc.value))]
    assert len(vals) == 2
    first, second = sorted(vals)
    assert 0.0 <= first <= 200.0  # on the first straight
    assert 200.0 + 5.0 * math.pi <= second <= 400.0 + 5.0 * math.pi  # on the second straight


def test_parallel_straights_with_enough_clearance():
    s, x, y, wl, wr, L = _parallel_tables(15.0)
    validate_overlap(s, x, y, wl, wr, L, 4.0)

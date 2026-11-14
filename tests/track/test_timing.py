"""Minisectors, sectors, boundary crossings and lap analysis (spec track-timing; design D12-D14)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from racing.track.config import TrackConfig
from racing.track.layouts import circle
from racing.track.timing import crossings, delta_to_reference, ideal_lap, lap_table, split_times


def test_config_defaults_and_validation():
    c = TrackConfig()
    assert c.minisector_length == 100.0
    assert c.n_sectors == 3
    with pytest.raises(ValueError, match="minisector_length"):
        TrackConfig(minisector_length=0.0)
    with pytest.raises(ValueError, match="n_sectors"):
        TrackConfig(n_sectors=0)


# --- 7.1: boundaries and sectors ---


def test_equal_minisectors_on_circle():
    t = circle(R=50.0, config=TrackConfig(minisector_length=100.0))
    np.testing.assert_allclose(t.minisector_s, [0.0, 100.0 * math.pi / 3, 200.0 * math.pi / 3], atol=1e-9)
    np.testing.assert_array_equal(t.sector_start, [0, 1, 2])


def test_explicit_boundaries_kept():
    t = circle(R=100.0, minisector_s=[0.0, 120.0, 400.0])
    np.testing.assert_array_equal(t.minisector_s, [0.0, 120.0, 400.0])


@pytest.mark.parametrize(
    "bounds, reason",
    [([10.0, 120.0, 300.0], "start with 0"), ([0.0, 300.0, 200.0], "increasing"), ("beyond", r"\[0, L\)")],
)
def test_invalid_boundaries(bounds, reason):
    L = 2.0 * math.pi * 100.0
    if bounds == "beyond":
        bounds = [0.0, 100.0, L + 5.0]
    with pytest.raises(ValueError, match=reason):
        circle(R=100.0, minisector_s=bounds)


def test_ten_minisectors_three_sectors():
    t = circle(R=100.0, minisector_s=np.arange(10) * 50.0)
    np.testing.assert_array_equal(t.sector_start, [0, 3, 7])
    sizes = np.diff(np.append(t.sector_start, len(t.minisector_s)))
    np.testing.assert_array_equal(sizes, [3, 4, 3])


def test_fewer_minisectors_than_sectors():
    with pytest.raises(ValueError, match="sectors"):
        circle(R=100.0, minisector_s=[0.0, 120.0])


def test_boundary_arrays_read_only():
    t = circle(R=100.0)
    with pytest.raises(ValueError):
        t.minisector_s[1] = 5.0
    with pytest.raises(ValueError):
        t.sector_start[1] = 5


# --- 7.3: crossings ---


@pytest.fixture(scope="module")
def track5():
    """Circle L = 200*pi ~ 628 m with boundaries 0, 10, 20, 100, 300."""
    return circle(R=100.0, minisector_s=[0.0, 10.0, 20.0, 100.0, 300.0])


def _one(track, p_old, p_new, h_old):
    return crossings(track, np.array([p_old]), np.array([p_new]), np.array([h_old]))


def test_alpha_of_single_crossing(track5):
    c = _one(track5, 95.0, 105.0, 95.0)
    np.testing.assert_array_equal(c.car, [0])
    np.testing.assert_array_equal(c.lap, [0])
    np.testing.assert_array_equal(c.boundary, [3])
    np.testing.assert_allclose(c.alpha, [0.5], atol=1e-12)
    np.testing.assert_array_equal(c.h_new, [105.0])


def test_two_crossings_in_one_step(track5):
    c = _one(track5, 5.0, 25.0, 5.0)
    np.testing.assert_array_equal(c.boundary, [1, 2])
    np.testing.assert_allclose(c.alpha, [0.25, 0.75], atol=1e-12)


def test_rollback_does_not_count_twice(track5):
    h = np.array([95.0])
    seq = [95.0, 105.0, 98.0, 106.0]
    counted = []
    for k, (a, b) in enumerate(zip(seq[:-1], seq[1:])):
        c = crossings(track5, np.array([a]), np.array([b]), h)
        h = c.h_new
        counted += [(k, int(bd)) for bd in c.boundary]
    assert counted == [(0, 3)]
    np.testing.assert_array_equal(h, [106.0])


def test_start_line_and_laps(track5):
    L = track5.L
    c = _one(track5, L - 2.0, L + 3.0, L - 2.0)
    np.testing.assert_array_equal(c.boundary, [0])
    np.testing.assert_array_equal(c.lap, [1])
    np.testing.assert_allclose(c.alpha, [0.4], atol=1e-12)


def test_backward_step_no_crossings(track5):
    c = _one(track5, 105.0, 95.0, 105.0)
    assert c.car.size == 0
    np.testing.assert_array_equal(c.h_new, [105.0])


def test_crossing_times_uniform_motion():
    t = circle(R=50.0)
    v, dt = 50.0, 0.03
    p_old, h, time = np.array([0.0]), np.array([0.0]), 0.0
    got = []
    for _ in range(int(1.5 * t.L / (v * dt)) + 1):
        p_new = p_old + v * dt
        c = crossings(t, p_old, p_new, h)
        for lap, b, a in zip(c.lap, c.boundary, c.alpha):
            got.append((int(lap), int(b), time + a * dt))
        p_old, h, time = p_new, c.h_new, time + dt
    assert len(got) >= len(t.minisector_s) + 1
    for lap, b, tc in got:
        exact = (lap * t.L + t.minisector_s[b]) / v
        assert abs(tc - exact) <= 1e-9


def test_batch_matches_single(track5):
    rng = np.random.default_rng(0)
    n = 64
    p_old = rng.uniform(-50.0, 3.0 * track5.L, n)
    p_new = p_old + rng.uniform(-5.0, 120.0, n)
    h_old = p_old + rng.choice([0.0, 0.0, 3.0, 50.0], n)
    copies = [a.copy() for a in (p_old, p_new, h_old)]
    batch = crossings(track5, p_old, p_new, h_old)
    for a, b in zip((p_old, p_new, h_old), copies):
        assert a.tobytes() == b.tobytes()
    rows = []
    for i in range(n):
        c = _one(track5, p_old[i], p_new[i], h_old[i])
        rows += [(i, int(l_), int(b), float(a)) for l_, b, a in zip(c.lap, c.boundary, c.alpha)]
        assert c.h_new[0] == batch.h_new[i]
    got = [(int(c_), int(l_), int(b), float(a)) for c_, l_, b, a in zip(batch.car, batch.lap, batch.boundary, batch.alpha)]
    assert got == rows
    assert len(rows) >= 20 and len({r[0] for r in rows}) < n  # crossings exist, not every car crosses


# --- 7.5: analysis ---


def test_split_times():
    ms, sec, lap = split_times(np.array([0.0, 10.0, 25.0, 31.0, 45.0]), np.array([0, 2]))
    np.testing.assert_allclose(ms, [10.0, 15.0, 6.0, 14.0], atol=1e-12)
    np.testing.assert_allclose(sec, [25.0, 20.0], atol=1e-12)
    assert lap == pytest.approx(45.0, abs=1e-12)


def test_split_times_batch_of_laps():
    T = np.array([[0.0, 10.0, 25.0, 31.0, 45.0], [45.0, 56.0, 69.0, 76.0, 89.0]])
    ms, sec, lap = split_times(T, np.array([0, 2]))
    np.testing.assert_allclose(ms, [[10, 15, 6, 14], [11, 13, 7, 13]], atol=1e-12)
    np.testing.assert_allclose(sec, [[25, 20], [24, 20]], atol=1e-12)
    np.testing.assert_allclose(lap, [45, 44], atol=1e-12)


def test_delta_to_reference():
    d = delta_to_reference(np.array([0.0, 10.0, 25.0, 31.0, 45.0]), np.array([0.0, 11.0, 24.0, 30.0, 44.0]))
    np.testing.assert_allclose(d, [0.0, -1.0, 1.0, 1.0, 1.0], atol=1e-12)
    # times are measured from each lap's own start line crossing
    d2 = delta_to_reference(np.array([100.0, 110.0, 125.0, 131.0, 145.0]), np.array([0.0, 11.0, 24.0, 30.0, 44.0]))
    np.testing.assert_allclose(d2, d, atol=1e-12)


def test_ideal_lap():
    ideal, best, diff = ideal_lap(np.array([[10.0, 15.0, 6.0, 14.0], [11.0, 13.0, 7.0, 13.0]]))
    assert ideal == pytest.approx(42.0, abs=1e-12)
    assert best == pytest.approx(44.0, abs=1e-12)
    assert diff == pytest.approx(-2.0, abs=1e-12)


def test_incomplete_first_lap_excluded(track5):
    L, v, dt = track5.L, 50.0, 0.03
    p_old, h, time = np.array([150.0]), np.array([150.0]), 0.0
    lap_l, b_l, t_l = [], [], []
    while p_old[0] < 150.0 + 3.2 * L:
        p_new = p_old + v * dt
        c = crossings(track5, p_old, p_new, h)
        lap_l += list(c.lap)
        b_l += list(c.boundary)
        t_l += list(time + c.alpha * dt)
        p_old, h, time = p_new, c.h_new, time + dt
    T, complete = lap_table(np.array(lap_l), np.array(b_l), np.array(t_l), len(track5.minisector_s))
    assert T.shape[1] == len(track5.minisector_s) + 1
    assert not complete[0]
    assert np.isnan(T[0, :4]).all() and np.isfinite(T[0, 4])  # only the boundary at 300 m on lap 0
    assert complete[1] and complete[2]
    np.testing.assert_allclose(T[1, -1] - T[1, 0], L / v, atol=1e-9)
    ms, _, laps_t = split_times(T, track5.sector_start)
    ideal, best, diff = ideal_lap(ms)
    assert best == pytest.approx(L / v, abs=1e-9)
    assert ideal <= best + 1e-12
    assert np.isnan(laps_t[0])

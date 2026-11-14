"""Timing: minisector boundary crossings and lap analysis (design D12-D14).

The track knows no time. Crossings are found on the accumulated progress (design D8) and
reported with the step fraction alpha; the caller gets the crossing time t_old + alpha*dt
and any other quantity at the boundary by linear interpolation.

Minisectors are an analysis tool. The best minisector time is not a training target:
neighbouring minisectors are coupled through the car state at the boundary, so the sum of
best parts is in general not drivable (``ideal_lap`` is a diagnostic only).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .geometry import Track, minisector_bounds, sector_groups


class Crossings(NamedTuple):
    """Flat list of crossings, sorted by car and then by the order of passing."""

    car: np.ndarray        # (C,) int64, car index
    lap: np.ndarray        # (C,) int64, lap number of the boundary (0 = the first lap)
    boundary: np.ndarray   # (C,) int64, minisector boundary index on the lap (0 = start line)
    alpha: np.ndarray      # (C,) step fraction in (0, 1] at which the boundary was passed
    h_new: np.ndarray      # (N,) updated maximum progress


def _count_le(x: np.ndarray, L: float, bounds: np.ndarray) -> np.ndarray:
    """Number of boundaries P_n = (n // K) * L + bounds[n % K] with n >= 0 and P_n <= x (negative for x < 0)."""
    k = bounds.size
    q = np.floor(x / L)
    r = x - q * L
    lo = r < 0.0
    q = np.where(lo, q - 1.0, q)
    r = np.where(lo, r + L, r)
    hi = r >= L
    q = np.where(hi, q + 1.0, q)
    r = np.where(hi, r - L, r)
    return q.astype(np.int64) * k + np.searchsorted(bounds, r, side="right")


def crossings(track: Track, p_old, p_new, h_old) -> Crossings:
    """Boundaries passed for the first time during a step, for N cars at once.

    ``p_old``, ``p_new``: accumulated progress before and after the step, (N,).
    ``h_old``: the largest progress reached before the step (the caller stores it; start
    with the initial progress). Boundaries in (h_old, p_new] are counted, so moving back
    and forth never counts a boundary twice. Inputs are not modified.
    """
    p0 = np.asarray(p_old, dtype=np.float64).reshape(-1)
    p1 = np.asarray(p_new, dtype=np.float64).reshape(-1)
    h0 = np.asarray(h_old, dtype=np.float64).reshape(-1)
    bounds = track.minisector_s
    k = bounds.size
    L = track.L

    first = _count_le(h0, L, bounds)
    count = np.where(p1 > h0, _count_le(p1, L, bounds) - first, 0)
    count = np.maximum(count, 0)
    total = int(count.sum())
    car = np.repeat(np.arange(p0.size, dtype=np.int64), count)
    offsets = np.cumsum(count) - count
    n = np.repeat(first, count) + (np.arange(total, dtype=np.int64) - np.repeat(offsets, count))
    lap = np.floor_divide(n, k)
    boundary = n - lap * k
    P = lap * L + bounds[boundary]
    alpha = (P - p0[car]) / (p1[car] - p0[car])
    return Crossings(car, lap, boundary, alpha, np.maximum(h0, p1))


def lap_table(lap, boundary, time, n_minisectors: int) -> tuple[np.ndarray, np.ndarray]:
    """Crossing times of one car arranged per lap.

    Returns ``T`` (Q, K + 1) with T[q, j] = time of boundary j on lap q and T[q, K] = time of
    the start line of lap q + 1 (NaN where not crossed), and ``complete`` (Q,): all K + 1
    boundaries of the lap are recorded. A lap started away from the start line is incomplete.
    """
    lap = np.asarray(lap, dtype=np.int64).reshape(-1)
    boundary = np.asarray(boundary, dtype=np.int64).reshape(-1)
    time = np.asarray(time, dtype=np.float64).reshape(-1)
    k = n_minisectors
    q_max = int(lap.max()) if lap.size else 0
    T = np.full((q_max + 1, k + 1), np.nan)
    T[lap, boundary] = time
    start_next = boundary == 0
    prev = lap[start_next] - 1
    ok = prev >= 0
    T[prev[ok], k] = time[start_next][ok]
    complete = np.all(np.isfinite(T), axis=1)
    return T, complete


def split_times(T, sector_start) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minisector, sector and lap times from boundary times T (..., K + 1).

    minisector = diff(T), sector = sums of minisectors from ``sector_start``,
    lap = T[K] - T[0]. Rows with missing crossings give NaN.
    """
    T = np.asarray(T, dtype=np.float64)
    ms = np.diff(T, axis=-1)
    sec = np.add.reduceat(ms, np.asarray(sector_start, dtype=np.int64), axis=-1)
    lap = T[..., -1] - T[..., 0]
    return ms, sec, lap


def delta_to_reference(T, T_ref) -> np.ndarray:
    """Delta at each boundary: (T - T[0]) - (T_ref - T_ref[0]); > 0 means behind the reference."""
    T = np.asarray(T, dtype=np.float64)
    R = np.asarray(T_ref, dtype=np.float64)
    return (T - T[..., :1]) - (R - R[..., :1])


def ideal_lap(minisector_times) -> tuple[float, float, float]:
    """Sum of best minisector times over complete laps, the best real lap and their difference.

    Rows with NaN (incomplete laps) are ignored. The ideal lap never exceeds the best lap;
    it is a diagnostic of inconsistency, not a drivable target.
    """
    ms = np.atleast_2d(np.asarray(minisector_times, dtype=np.float64))
    ms = ms[np.all(np.isfinite(ms), axis=1)]
    if ms.shape[0] == 0:
        raise ValueError("no complete laps")
    ideal = float(ms.min(axis=0).sum())
    best = float(ms.sum(axis=1).min())
    return ideal, best, ideal - best


__all__ = [
    "Crossings", "crossings", "lap_table", "split_times", "delta_to_reference", "ideal_lap",
    "minisector_bounds", "sector_groups",
]

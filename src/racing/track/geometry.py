"""Track tables, edges and validation (design D4, D5).

A track is immutable data: dense tables over the arc length s in [0, L) with a uniform
step and no duplicate closing point (indices are taken modulo M). The centerline is
only the coordinate axis of the track, not a preferred line.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from .config import TrackConfig
from .primitives import Centerline, Primitive, build_centerline

Width = float | Callable[[np.ndarray], np.ndarray]

_OVERLAP_BLOCK = 512  # rows per block of the O(M^2) overlap check


@dataclass(frozen=True, eq=False)
class Track:
    """Immutable dense tables of a closed track (all arrays are read-only).

    ``theta`` is unwrapped (it grows continuously by ``direction * 2*pi`` over a lap),
    ``(nx, ny)`` is the unit left normal. ``direction`` is +1 for a counter-clockwise
    track (total turn +2*pi) and -1 for a clockwise one.
    """

    L: float
    ds: float
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    kappa: np.ndarray
    w_left: np.ndarray
    w_right: np.ndarray
    nx: np.ndarray
    ny: np.ndarray
    direction: int
    minisector_s: np.ndarray   # (K,) minisector boundaries in s, minisector_s[0] = 0 (start line)
    sector_start: np.ndarray   # (n_sectors,) index of the first minisector of each sector
    centerline: Centerline
    config: TrackConfig

    @property
    def M(self) -> int:
        """Number of table points (= number of segments of the closed polyline)."""
        return self.s.shape[0]

    @property
    def total_turn(self) -> float:
        return self.direction * 2.0 * math.pi


def sample_centerline(center: Centerline, ds_max: float):
    """Uniform samples of the exact centerline: s, x, y, theta, kappa (M points, no closing duplicate)."""
    L = center.length
    m = max(1, math.ceil(L / ds_max - 1e-9))
    ds = L / m
    s = np.arange(m) * ds
    x, y, th, k = center.evaluate(s)
    return s, x, y, th, k


def _width_table(w: Width, s: np.ndarray, name: str) -> np.ndarray:
    vals = w(s) if callable(w) else np.full_like(s, float(w))
    vals = np.broadcast_to(np.asarray(vals, dtype=np.float64), s.shape).copy()
    if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
        bad = int(np.argmax(~(np.isfinite(vals) & (vals > 0.0))))
        raise ValueError(f"{name} must be positive, got {vals[bad]!r} at s = {s[bad]:.3f} m")
    return vals


def validate_closure(gap: float, tol: float) -> None:
    """Distance between end and start of the centerline must not exceed ``tol``."""
    if not gap <= tol:
        raise ValueError(f"track is not closed: gap {gap:.6g} m between end and start > tolerance {tol:g} m")


def validate_turn(total_turn: float, tol: float) -> int:
    """Total heading change must be +-2*pi; returns the direction (+1 ccw, -1 cw)."""
    for sign in (1, -1):
        if abs(total_turn - sign * 2.0 * math.pi) <= tol:
            return sign
    raise ValueError(f"total turn {total_turn:.12g} rad differs from +-2*pi by more than {tol:g} rad")


def validate_curvature(s, kappa, w_left, w_right, kappa_w_max: float) -> None:
    """kappa * w_inner <= kappa_w_max at every table point (w_left for kappa > 0, w_right for kappa < 0)."""
    load = np.maximum(np.maximum(kappa * w_left, -kappa * w_right), 0.0)
    bad = load > kappa_w_max
    if np.any(bad):
        i = int(np.argmax(load))
        raise ValueError(
            f"kappa * w_inner = {load[i]:.6g} > {kappa_w_max:g} at s = {s[i]:.3f} m "
            f"(kappa = {kappa[i]:.6g} 1/m): the inner edge degenerates"
        )


def validate_overlap(s, x, y, w_left, w_right, L: float, sep_factor: float) -> None:
    """Corridors of points farther apart than ``sep_factor * w_max`` along s must not overlap.

    For such pairs |c_i - c_j| > max(w_l, w_r)_i + max(w_l, w_r)_j. Checked in blocks of
    rows so that memory stays O(block * M).
    """
    w = np.maximum(w_left, w_right)
    sep = sep_factor * float(np.max(w))
    m = s.shape[0]
    for i0 in range(0, m, _OVERLAP_BLOCK):
        i1 = min(i0 + _OVERLAP_BLOCK, m)
        d_s = np.abs(s[i0:i1, None] - s[None, :])
        d_s = np.minimum(d_s, L - d_s)
        dist = np.hypot(x[i0:i1, None] - x[None, :], y[i0:i1, None] - y[None, :])
        bad = (d_s > sep) & (dist <= w[i0:i1, None] + w[None, :])
        if np.any(bad):
            bi, bj = np.unravel_index(int(np.argmax(bad)), bad.shape)
            i, j = i0 + int(bi), int(bj)
            raise ValueError(
                f"track corridors overlap: s = {s[i]:.3f} m and s = {s[j]:.3f} m are "
                f"{dist[bi, bj]:.3f} m apart (<= {w[i] + w[j]:.3f} m)"
            )


def minisector_bounds(L: float, config: TrackConfig, explicit=None) -> np.ndarray:
    """Minisector boundaries (design D12).

    Default: K = max(n_sectors, round(L / minisector_length)) equal minisectors,
    boundaries k * L / K. An explicit list must start with 0, be strictly increasing and
    lie in [0, L).
    """
    if explicit is None:
        k = max(config.n_sectors, int(math.floor(L / config.minisector_length + 0.5)))
        return np.arange(k) * (L / k)
    b = np.asarray(explicit, dtype=np.float64).reshape(-1).copy()
    if b.size == 0 or b[0] != 0.0:
        raise ValueError("minisector boundaries must start with 0 (the start line)")
    if np.any(np.diff(b) <= 0.0):
        raise ValueError("minisector boundaries must be strictly increasing")
    if b[-1] >= L:
        raise ValueError(f"minisector boundaries must lie in [0, L) with L = {L:.6g} m, got {b[-1]:.6g}")
    return b


def sector_groups(n_minisectors: int, n_sectors: int) -> np.ndarray:
    """First minisector of each sector: round(j * K / n_sectors); sizes differ by at most 1."""
    if n_minisectors < n_sectors:
        raise ValueError(
            f"{n_minisectors} minisectors cannot be grouped into {n_sectors} sectors (need at least one each)"
        )
    j = np.arange(n_sectors)
    return np.floor(j * n_minisectors / n_sectors + 0.5).astype(np.int64)


def make_track(
    centerline: Centerline | Sequence[Primitive],
    widths: tuple[Width, Width] = (6.0, 6.0),
    config: TrackConfig | None = None,
    minisector_s=None,
) -> Track:
    """Validate and sample a closed track.

    ``centerline``: a built :class:`Centerline` (e.g. with closing straights) or a sequence
    of primitives chained from the origin. ``widths = (w_left, w_right)``: each a positive
    number or a function of s. ``minisector_s``: optional explicit minisector boundaries
    (default: equal division, design D12). Raises ``ValueError`` if the track is invalid.
    """
    cfg = config if config is not None else TrackConfig()
    center = centerline if isinstance(centerline, Centerline) else build_centerline(centerline, config=cfg)

    validate_closure(center.gap, cfg.closure_tol)
    direction = validate_turn(center.total_turn, cfg.turn_tol)

    s, x, y, th, k = sample_centerline(center, cfg.ds_max)
    wl = _width_table(widths[0], s, "w_left")
    wr = _width_table(widths[1], s, "w_right")

    validate_curvature(s, k, wl, wr, cfg.kappa_w_max)
    validate_overlap(s, x, y, wl, wr, center.length, cfg.overlap_sep_factor)

    bounds = minisector_bounds(center.length, cfg, minisector_s)
    sectors = sector_groups(bounds.size, cfg.n_sectors)

    nx = -np.sin(th)
    ny = np.cos(th)
    arrays = (s, x, y, th, k, wl, wr, nx, ny, bounds, sectors)
    for a in arrays:
        a.flags.writeable = False
    return Track(
        L=center.length,
        ds=center.length / s.shape[0],
        s=s, x=x, y=y, theta=th, kappa=k, w_left=wl, w_right=wr, nx=nx, ny=ny,
        direction=direction,
        minisector_s=bounds,
        sector_start=sectors,
        centerline=center,
        config=cfg,
    )


def edges(track: Track) -> tuple[np.ndarray, np.ndarray]:
    """Left and right edges, each (M, 2): c + n * w_left and c - n * w_right."""
    left = np.stack([track.x + track.nx * track.w_left, track.y + track.ny * track.w_left], axis=1)
    right = np.stack([track.x - track.nx * track.w_right, track.y - track.ny * track.w_right], axis=1)
    return left, right

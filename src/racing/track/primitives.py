"""Centerline primitives (straight, arc, clothoid), exact evaluation and closure (design D2, D3).

Every primitive has a length ``l`` and curvatures ``k0``, ``k1`` at its ends; inside it
(sigma in [0, l]) the curvature is linear and the heading is exact:

    kappa(sigma) = k0 + (k1 - k0) * sigma / l
    theta(sigma) = theta0 + k0 * sigma + (k1 - k0) * sigma^2 / (2 l)

Positions are closed-form for straights and arcs and use composite Gauss-Legendre
quadrature (no scipy) for clothoids. Positive curvature turns left (counter-clockwise).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .config import TrackConfig

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(8)
_PARALLEL_DET = 1e-6  # |det [t_a t_b]| below this: closing straights are parallel (design D3)


@dataclass(frozen=True)
class Primitive:
    """Piece of centerline with linear curvature: k0 at the start, k1 at the end."""

    length: float
    k0: float
    k1: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.length) and self.length > 0.0):
            raise ValueError(f"primitive length must be > 0, got {self.length!r}")
        if not (math.isfinite(self.k0) and math.isfinite(self.k1)):
            raise ValueError("primitive curvature must be finite")

    @property
    def turn(self) -> float:
        """Heading change over the primitive, rad."""
        return 0.5 * (self.k0 + self.k1) * self.length

    @property
    def is_straight(self) -> bool:
        return self.k0 == 0.0 and self.k1 == 0.0


class Straight(Primitive):
    def __init__(self, length: float) -> None:
        super().__init__(float(length), 0.0, 0.0)


class Arc(Primitive):
    """Arc of constant curvature ``kappa`` (> 0 turns left)."""

    def __init__(self, length: float, kappa: float) -> None:
        if kappa == 0.0:
            raise ValueError("arc curvature must be non-zero (use Straight)")
        super().__init__(float(length), float(kappa), float(kappa))


class Clothoid(Primitive):
    """Euler spiral: curvature changes linearly from ``k0`` to ``k1``."""

    def __init__(self, length: float, k0: float, k1: float) -> None:
        if k0 == k1:
            raise ValueError("clothoid needs k0 != k1 (use Arc or Straight)")
        super().__init__(float(length), float(k0), float(k1))


def turn(angle: float, R: float, l_clothoid: float = 0.0) -> list[Primitive]:
    """Corner of total heading change ``angle`` (> 0 left): clothoid 0 -> +-1/R, arc, clothoid +-1/R -> 0.

    Each clothoid turns by l_clothoid / (2R), so the arc turns by |angle| - l_clothoid / R,
    which must be positive. With ``l_clothoid = 0`` the corner is a single arc.
    """
    if not R > 0.0:
        raise ValueError(f"turn radius must be > 0, got {R!r}")
    if not l_clothoid >= 0.0:
        raise ValueError(f"clothoid length must be >= 0, got {l_clothoid!r}")
    arc_angle = abs(angle) - l_clothoid / R
    if not arc_angle > 0.0:
        raise ValueError(
            f"turn angle {abs(angle):.6g} rad must exceed l_clothoid/R = {l_clothoid / R:.6g} rad"
        )
    k = math.copysign(1.0 / R, angle)
    arc = Arc(arc_angle * R, k)
    if l_clothoid == 0.0:
        return [arc]
    return [Clothoid(l_clothoid, 0.0, k), arc, Clothoid(l_clothoid, k, 0.0)]


@dataclass(frozen=True, eq=False)
class Centerline:
    """Exact centerline geometry of a sequence of primitives, evaluated at arbitrary s."""

    primitives: tuple[Primitive, ...]
    start_pose: tuple[float, float, float]
    s0: np.ndarray            # (n + 1,) arc length at the start of each primitive; s0[-1] = length
    poses: np.ndarray         # (n + 1, 3) x, y, theta (unwrapped) at the start of each primitive
    _knots: tuple             # per primitive: None or (h, (n_panels + 1, 2) displacements at panel knots)

    @property
    def length(self) -> float:
        return float(self.s0[-1])

    @property
    def total_turn(self) -> float:
        return float(self.poses[-1, 2] - self.poses[0, 2])

    @property
    def end_pose(self) -> tuple[float, float, float]:
        x, y, th = self.poses[-1]
        return float(x), float(y), float(th)

    @property
    def gap(self) -> float:
        """Distance between the end and the start of the centerline, m."""
        return float(math.hypot(self.poses[-1, 0] - self.poses[0, 0], self.poses[-1, 1] - self.poses[0, 1]))

    def evaluate(self, s) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """x, y, theta (unwrapped), kappa at arc lengths s in [0, length]."""
        s = np.asarray(s, dtype=np.float64)
        n = len(self.primitives)
        idx = np.clip(np.searchsorted(self.s0, s, side="right") - 1, 0, n - 1)
        x = np.empty_like(s)
        y = np.empty_like(s)
        th = np.empty_like(s)
        k = np.empty_like(s)
        for i in np.unique(idx):
            m = idx == i
            sig = s[m] - self.s0[i]
            xi, yi, thi, ki = _eval_primitive(self.primitives[i], self.poses[i], self._knots[i], sig)
            x[m], y[m], th[m], k[m] = xi, yi, thi, ki
        return x, y, th, k


def _heading(p: Primitive, theta0: float, sig: np.ndarray) -> np.ndarray:
    return theta0 + p.k0 * sig + (p.k1 - p.k0) * sig**2 / (2.0 * p.length)


def _clothoid_disp(p: Primitive, theta0: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Integral of (cos theta, sin theta) over [a, b] by one 8-node Gauss-Legendre panel, (..., 2)."""
    half = 0.5 * (b - a)
    mid = 0.5 * (b + a)
    u = mid[..., None] + half[..., None] * _GL_NODES
    th = _heading(p, theta0, u)
    dx = half * (np.cos(th) @ _GL_WEIGHTS)
    dy = half * (np.sin(th) @ _GL_WEIGHTS)
    return np.stack([dx, dy], axis=-1)


def _clothoid_knots(p: Primitive, theta0: float, max_step: float):
    n_pan = max(1, math.ceil(p.length / max_step))
    h = p.length / n_pan
    a = np.arange(n_pan) * h
    disp = _clothoid_disp(p, theta0, a, a + h)
    knots = np.zeros((n_pan + 1, 2))
    knots[1:] = np.cumsum(disp, axis=0)
    return h, knots


def _eval_primitive(p: Primitive, pose0: np.ndarray, knots, sig: np.ndarray):
    x0, y0, th0 = (float(v) for v in pose0)
    th = _heading(p, th0, sig)
    k = p.k0 + (p.k1 - p.k0) * sig / p.length
    if p.is_straight:
        x = x0 + sig * math.cos(th0)
        y = y0 + sig * math.sin(th0)
    elif p.k0 == p.k1:
        # arc: (sin(th0 + k*sig) - sin th0)/k written without cancellation
        half = 0.5 * p.k0 * sig
        chord = 2.0 * np.sin(half) / p.k0
        x = x0 + chord * np.cos(th0 + half)
        y = y0 + chord * np.sin(th0 + half)
    else:
        h, kn = knots
        n_pan = kn.shape[0] - 1
        j = np.clip(np.floor(sig / h).astype(np.int64), 0, n_pan - 1)
        d = kn[j] + _clothoid_disp(p, th0, j * h, sig)
        x = x0 + d[..., 0]
        y = y0 + d[..., 1]
    return x, y, th, np.broadcast_to(k, sig.shape).astype(np.float64)


def _assemble(prims: tuple[Primitive, ...], start_pose, config: TrackConfig) -> Centerline:
    n = len(prims)
    s0 = np.zeros(n + 1)
    poses = np.zeros((n + 1, 3))
    poses[0] = start_pose
    knots = []
    for i, p in enumerate(prims):
        kn = None if p.k0 == p.k1 else _clothoid_knots(p, float(poses[i, 2]), config.quad_max_step)
        knots.append(kn)
        x, y, th, _ = _eval_primitive(p, poses[i], kn, np.array([p.length]))
        poses[i + 1] = (x[0], y[0], poses[i, 2] + p.turn)  # exact heading accumulation
        s0[i + 1] = s0[i] + p.length
        del th
    for a in (s0, poses):
        a.flags.writeable = False
    return Centerline(prims, tuple(float(v) for v in start_pose), s0, poses, tuple(knots))


def build_centerline(
    primitives: Sequence[Primitive],
    start_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    closing: tuple[int, int] | None = None,
    config: TrackConfig | None = None,
) -> Centerline:
    """Chain primitives from ``start_pose`` (x, y, theta).

    ``closing = (a, b)``: indices of two straights whose lengths are fitted so that the end
    of the centerline meets the start (design D3). Other primitives are not changed.
    """
    cfg = config if config is not None else TrackConfig()
    prims = tuple(primitives)
    if not prims:
        raise ValueError("centerline needs at least one primitive")
    for p in prims:
        if not isinstance(p, Primitive):
            raise TypeError(f"not a primitive: {p!r}")
    center = _assemble(prims, start_pose, cfg)
    if closing is None:
        return center
    return _close(center, closing, cfg)


def _close(center: Centerline, closing: tuple[int, int], cfg: TrackConfig) -> Centerline:
    """Fit the lengths of straights a and b: dl_a * t_a + dl_b * t_b = -(p_end - p_start)."""
    a, b = closing
    prims = list(center.primitives)
    for i in (a, b):
        if not 0 <= i < len(prims):
            raise ValueError(f"closing index {i} out of range")
        if not prims[i].is_straight:
            raise ValueError(f"closing primitive {i} must be a straight, got {prims[i]!r}")
    if a == b:
        raise ValueError("closing straights must be two different primitives")
    ta = np.array([math.cos(center.poses[a, 2]), math.sin(center.poses[a, 2])])
    tb = np.array([math.cos(center.poses[b, 2]), math.sin(center.poses[b, 2])])
    det = ta[0] * tb[1] - ta[1] * tb[0]
    if abs(det) < _PARALLEL_DET:
        raise ValueError(
            f"closing straights {a} and {b} are parallel (|det| = {abs(det):.3g}), the gap cannot be fitted"
        )
    g = center.poses[-1, :2] - center.poses[0, :2]
    # Cramer's rule for [ta tb] [dla, dlb]^T = -g
    dla = (-g[0] * tb[1] + g[1] * tb[0]) / det
    dlb = (ta[0] * -g[1] - ta[1] * -g[0]) / det
    for i, dl in ((a, dla), (b, dlb)):
        new_len = prims[i].length + dl
        if new_len < cfg.min_closing_length:
            raise ValueError(
                f"closing straight {i} would get length {new_len:.6g} m "
                f"< min_closing_length = {cfg.min_closing_length:g} m"
            )
        prims[i] = Straight(new_len)
    return _assemble(tuple(prims), center.start_pose, cfg)

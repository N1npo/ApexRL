"""Localization: projection to track coordinates (s, e_lat, dpsi), wheels, progress, pose (design D6-D9).

All functions are pure. Search hints (segment indices) are passed in and returned; the
caller (the environment) stores them, the track has no state.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from .geometry import Track

_T_TOL = 1e-9          # accepted root range: t in [-_T_TOL, 1 + _T_TOL]
_A_EPS = 1e-12         # |A| below this: the quadratic in t is treated as linear
_GLOBAL_BLOCK = 1 << 20  # elements of the (points x segments) matrix per block of the global search


class Projection(NamedTuple):
    """Projection of points onto the track; all fields have the shape of the input points."""

    s: np.ndarray          # arc length in [0, L)
    e_lat: np.ndarray      # lateral offset, > 0 to the left of the centerline
    theta: np.ndarray      # tangent heading at the projection (unwrapped table heading)
    t: np.ndarray          # position inside the segment, [0, 1]
    seg: np.ndarray        # segment index (int64) = updated search hint
    w_left: np.ndarray     # track width to the left at the projection
    w_right: np.ndarray    # track width to the right at the projection
    fallback: np.ndarray   # bool: local search fell back to the global one (always False in global mode)


def _seg_data(track: Track, seg: np.ndarray):
    """Gather node data of segments seg -> seg + 1 (any shape)."""
    m = track.M
    j = seg + 1
    j = np.where(j == m, 0, j)
    cx, cy = track.x[seg], track.y[seg]
    nxi, nyi = track.nx[seg], track.ny[seg]
    return cx, cy, track.x[j] - cx, track.y[j] - cy, nxi, nyi, track.nx[j] - nxi, track.ny[j] - nyi


def _solve(px, py, data):
    """Roots t of cross(p - c(t), n(t)) = 0 per segment; returns (t, e) of the best root and validity.

    p is broadcast against the segment data. With d = p - c_i:
    -cross(dc, dn) t^2 + [cross(d, dn) - cross(dc, n_i)] t + cross(d, n_i) = 0.
    """
    cx, cy, dcx, dcy, nxi, nyi, dnx, dny = data
    dx = px - cx
    dy = py - cy
    a = -(dcx * dny - dcy * dnx)
    b = (dx * dny - dy * dnx) - (dcx * nyi - dcy * nxi)
    c = dx * nyi - dy * nxi
    disc = b * b - 4.0 * a * c
    real = disc >= 0.0
    sq = np.sqrt(np.where(real, disc, 0.0))
    q = -0.5 * (b + np.where(b >= 0.0, sq, -sq))
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(q != 0.0, c / q, np.nan)
        t2 = np.where(np.abs(a) >= _A_EPS, q / a, np.nan)

    def finish(t):
        ok = real & (t >= -_T_TOL) & (t <= 1.0 + _T_TOL)
        tc = np.clip(np.where(ok, t, 0.0), 0.0, 1.0)
        ntx = nxi + tc * dnx
        nty = nyi + tc * dny
        ex = dx - tc * dcx
        ey = dy - tc * dcy
        e = (ex * ntx + ey * nty) / np.sqrt(ntx * ntx + nty * nty)
        return tc, e, ok

    ta, ea, oka = finish(t1)
    tb, eb, okb = finish(t2)
    use_b = okb & (~oka | (np.abs(eb) < np.abs(ea)))
    t = np.where(use_b, tb, ta)
    e = np.where(use_b, eb, ea)
    return t, e, oka | okb


def _pick(t, e, ok, seg):
    """Per row: the valid candidate with the smallest |e| (first one on ties)."""
    score = np.where(ok, np.abs(e), np.inf)
    k = np.argmin(score, axis=1)
    rows = np.arange(t.shape[0])
    seg_k = seg[rows, k] if seg.shape[0] == t.shape[0] else seg[0, k]
    return t[rows, k], e[rows, k], seg_k, ok[rows, k]


def _global(track: Track, px: np.ndarray, py: np.ndarray):
    m = track.M
    seg_all = np.arange(m, dtype=np.int64)[None, :]
    data = _seg_data(track, seg_all)
    n = px.shape[0]
    t = np.empty(n)
    e = np.empty(n)
    seg = np.empty(n, dtype=np.int64)
    block = max(1, _GLOBAL_BLOCK // m)
    for i0 in range(0, n, block):
        i1 = min(i0 + block, n)
        tb, eb, okb = _solve(px[i0:i1, None], py[i0:i1, None], data)
        tt, ee, ss, ok = _pick(tb, eb, okb, seg_all)
        if not np.all(ok):
            # no admissible root on any segment (far outside the track): nearest node
            bad = np.nonzero(~ok)[0]
            d2 = (px[i0 + bad, None] - track.x[None, :]) ** 2 + (py[i0 + bad, None] - track.y[None, :]) ** 2
            nn = np.argmin(d2, axis=1)
            ss[bad] = nn
            tt[bad] = 0.0
            ee[bad] = (px[i0 + bad] - track.x[nn]) * track.nx[nn] + (py[i0 + bad] - track.y[nn]) * track.ny[nn]
        t[i0:i1], e[i0:i1], seg[i0:i1] = tt, ee, ss
    return t, e, seg


def _window(track: Track) -> np.ndarray:
    cfg = track.config
    back = math.ceil(cfg.window_back / track.ds - 1e-9)
    fwd = math.ceil(cfg.window_fwd / track.ds - 1e-9)
    return np.arange(-back, fwd + 1, dtype=np.int64)


def _interp(track: Track, seg: np.ndarray, t: np.ndarray, table: np.ndarray) -> np.ndarray:
    j = seg + 1
    j = np.where(j == track.M, 0, j)
    return table[seg] + t * (table[j] - table[seg])


def project(track: Track, x, y, hint=None) -> Projection:
    """Project world points (x, y) of any shape onto the track.

    ``hint=None``: global search over all segments. Otherwise ``hint`` (int, same shape as
    x) are segment indices from the previous call; only the window
    [hint - window_back, hint + window_fwd] is searched, with a fallback to the global
    search when the window has no admissible root or e_lat is farther than
    ``fallback_margin`` beyond an edge. Inputs are not modified.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"x and y shapes differ: {x.shape} vs {y.shape}")
    shape = x.shape
    px = x.reshape(-1)
    py = y.reshape(-1)
    m = track.M

    if hint is None:
        t, e, seg = _global(track, px, py)
        fallback = np.zeros(px.shape, dtype=bool)
    else:
        h = np.asarray(hint)
        if h.shape != shape:
            raise ValueError(f"hint shape {h.shape} differs from points shape {shape}")
        h = h.reshape(-1).astype(np.int64) % m
        # preselection: the nearest centerline node in the window, then the D6 equation
        # only on the two segments adjacent to it (node - 1 -> node, node -> node + 1)
        cand = (h[:, None] + _window(track)[None, :]) % m
        d2 = (px[:, None] - track.x[cand]) ** 2 + (py[:, None] - track.y[cand]) ** 2
        node = cand[np.arange(cand.shape[0]), np.argmin(d2, axis=1)]
        pair = np.stack([np.where(node == 0, m - 1, node - 1), node], axis=1)
        tb, eb, okb = _solve(px[:, None], py[:, None], _seg_data(track, pair))
        t, e, seg, ok = _pick(tb, eb, okb, pair)
        wl = _interp(track, seg, t, track.w_left)
        wr = _interp(track, seg, t, track.w_right)
        margin = track.config.fallback_margin
        fallback = ~ok | (e < -wr - margin) | (e > wl + margin)
        if np.any(fallback):
            idx = np.nonzero(fallback)[0]
            t[idx], e[idx], seg[idx] = _global(track, px[idx], py[idx])

    s = track.s[seg] + t * track.ds
    s = np.where(s >= track.L, s - track.L, s)
    j = seg + 1
    j = np.where(j == m, 0, j)
    dth = track.theta[j] - track.theta[seg]
    dth = np.where(seg == m - 1, dth + track.direction * 2.0 * math.pi, dth)
    theta = track.theta[seg] + t * dth
    wl = _interp(track, seg, t, track.w_left)
    wr = _interp(track, seg, t, track.w_right)
    return Projection(
        s=s.reshape(shape),
        e_lat=e.reshape(shape),
        theta=theta.reshape(shape),
        t=t.reshape(shape),
        seg=seg.reshape(shape),
        w_left=wl.reshape(shape),
        w_right=wr.reshape(shape),
        fallback=fallback.reshape(shape),
    )


def wrap_angle(a):
    """Angle wrapped to (-pi, pi]."""
    a = np.asarray(a, dtype=np.float64)
    return math.pi - np.mod(math.pi - a, 2.0 * math.pi)


def heading_error(proj: Projection, psi) -> np.ndarray:
    """dpsi = psi - tangent heading at the projection, wrapped to (-pi, pi]."""
    return wrap_angle(np.asarray(psi, dtype=np.float64) - proj.theta)


# --- wheels and track limits (design D7) ---


def wheel_positions(state, params) -> np.ndarray:
    """World positions of the 4 contact patch centres, (N, 4, 2), order FL, FR, RL, RR.

    P_w = [x, y] + Rot(psi) [wheel_x, wheel_y] with the body axes x forward, y left.
    """
    st = np.asarray(state, dtype=np.float64)
    x, y, psi = st[:, 0:1], st[:, 1:2], st[:, 2:3]
    c, s = np.cos(psi), np.sin(psi)
    bx = np.asarray(params.wheel_x)[None, :]
    by = np.asarray(params.wheel_y)[None, :]
    return np.stack([x + c * bx - s * by, y + s * bx + c * by], axis=-1)


def wheels_on_track(track: Track, state, params, hint=None) -> tuple[np.ndarray, Projection]:
    """Per-wheel flag -w_right(s) <= e_lat <= w_left(s), (N, 4), and the wheel projections.

    ``hint`` (N,) is the search hint of the car (e.g. of the CG); it is shared by its 4 wheels.
    A wheel is a point (the contact patch centre); the tire width is not taken into account.
    """
    w = wheel_positions(state, params)
    h = None
    if hint is not None:
        h = np.repeat(np.asarray(hint).reshape(-1, 1), 4, axis=1)
    proj = project(track, w[..., 0], w[..., 1], hint=h)
    on = (proj.e_lat >= -proj.w_right) & (proj.e_lat <= proj.w_left)
    return on, proj


def off_track(on_track) -> np.ndarray:
    """A car has left the track only when all 4 wheels are beyond the edge, (N,) bool."""
    return ~np.asarray(on_track, dtype=bool).any(axis=-1)


# --- progress and laps (design D8) ---


def progress_delta(track: Track, s_old, s_new):
    """Progress increment over the start line: ((s_new - s_old + L/2) mod L) - L/2.

    Correct while the real displacement along s is below L/2.
    """
    L = track.L
    return np.mod(np.asarray(s_new, dtype=np.float64) - s_old + 0.5 * L, L) - 0.5 * L


def laps(track: Track, progress):
    """Completed laps from the accumulated progress: max(0, floor(progress / L))."""
    n = np.maximum(np.floor(np.asarray(progress, dtype=np.float64) / track.L), 0.0).astype(np.int64)
    return int(n) if n.ndim == 0 else n


# --- pose on track (design D9) ---


def width_at(track: Track, s) -> tuple[np.ndarray, np.ndarray]:
    """Track widths (w_left, w_right) at s of any shape and any value (taken modulo L).

    Same interpolation of the width tables as :func:`project` and :func:`pose_at`.
    """
    u = np.mod(np.asarray(s, dtype=np.float64), track.L) / track.ds
    seg = np.minimum(np.floor(u).astype(np.int64), track.M - 1)
    t = u - seg
    return _interp(track, seg, t, track.w_left), _interp(track, seg, t, track.w_right)


def pose_at(track: Track, s, e_lat, dpsi):
    """World pose (x, y, psi) at track coordinates; exact inverse of :func:`project`.

    Uses the same parametrization as the projection: p = c(t) + e * n(t)/|n(t)|,
    psi = theta(t) + dpsi (wrapped to (-pi, pi]).
    """
    s = np.mod(np.asarray(s, dtype=np.float64), track.L)
    e = np.asarray(e_lat, dtype=np.float64)
    m = track.M
    u = s / track.ds
    seg = np.minimum(np.floor(u).astype(np.int64), m - 1)
    t = u - seg
    j = seg + 1
    j = np.where(j == m, 0, j)
    cx = track.x[seg] + t * (track.x[j] - track.x[seg])
    cy = track.y[seg] + t * (track.y[j] - track.y[seg])
    nx = track.nx[seg] + t * (track.nx[j] - track.nx[seg])
    ny = track.ny[seg] + t * (track.ny[j] - track.ny[seg])
    nn = np.sqrt(nx * nx + ny * ny)
    dth = track.theta[j] - track.theta[seg]
    dth = np.where(seg == m - 1, dth + track.direction * 2.0 * math.pi, dth)
    theta = track.theta[seg] + t * dth
    return cx + e * nx / nn, cy + e * ny / nn, wrap_angle(theta + dpsi)

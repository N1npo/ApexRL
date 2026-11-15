"""Maximum speed of the car and a conservative safe-speed profile of the track (design D5 of add-env)."""

from __future__ import annotations

import numpy as np

from racing.physics import CarParams
from racing.track import Track

_V_BRACKET = (1.0, 200.0)   # m/s, bisection interval of the maximum speed
_BISECT_ITERS = 100
_KAPPA_EPS = 1e-9           # 1/m, |kappa| below this counts as a straight
_PASSES = 2                 # cyclic passes per direction; the second closes the ring through the minimum


def max_speed(params: CarParams) -> float:
    """v_max: root of P_max = (1/2 rho CdA v^2 + c_rr (m g + 1/2 rho ClA v^2)) v, by bisection."""
    p = params

    def excess(v: float) -> float:
        q = 0.5 * p.rho * v * v
        return (q * p.CdA + p.c_rr * (p.m * p.g + q * p.ClA)) * v - p.P_max

    lo, hi = _V_BRACKET
    if excess(lo) >= 0.0 or excess(hi) <= 0.0:
        raise ValueError(f"maximum speed is outside [{lo:g}, {hi:g}] m/s for these car parameters")
    for _ in range(_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        if excess(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def safe_speed_profile(track: Track, params: CarParams, a_ref: float) -> np.ndarray:
    """v_safe on the track grid, (M,).

    Starts from min(v_max, sqrt(a_ref / |kappa|)), then limits braking (backward pass) and
    acceleration (forward pass) between neighbouring points to a_ref, each pass going
    cyclically around the lap twice.
    """
    v_max = max_speed(params)
    k = np.maximum(np.abs(np.asarray(track.kappa)), _KAPPA_EPS)
    v2 = np.minimum(v_max, np.sqrt(a_ref / k)) ** 2
    m = track.M
    step = 2.0 * a_ref * track.ds
    v2 = v2.tolist()                   # plain floats: the passes are sequential
    for _ in range(_PASSES):
        for j in range(m - 1, -1, -1):
            v2[j] = min(v2[j], v2[(j + 1) % m] + step)
    for _ in range(_PASSES):
        for j in range(m):
            v2[j] = min(v2[j], v2[j - 1] + step)
    return np.sqrt(np.array(v2))


def profile_at(track: Track, v: np.ndarray, s) -> np.ndarray:
    """Profile ``v`` (M,) interpolated linearly at s of any value (taken modulo L)."""
    u = np.mod(np.asarray(s, dtype=np.float64), track.L) / track.ds
    seg = np.minimum(np.floor(u).astype(np.int64), track.M - 1)
    t = u - seg
    j = np.where(seg + 1 == track.M, 0, seg + 1)
    return v[seg] + t * (v[j] - v[seg])


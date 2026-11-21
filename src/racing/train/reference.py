"""Reference lap time of a track and the success criterion (design D9).

The reference is the flying lap along the centerline at the safe-speed profile of the
environment with a_ref = g: the integral of ds / v_safe(s) around the closed lap.
"""

from __future__ import annotations

import numpy as np

from racing.env import EnvConfig, EvalResult, safe_speed_profile
from racing.physics import CarParams
from racing.track import Track


def reference_lap_time(track: Track, params: CarParams, cfg: EnvConfig | None = None) -> float:
    """Sum of ds / v over the closed grid, v the harmonic mean of the segment ends (exact for constant v).

    ``a_ref`` is ``params.g`` (1 g); ``cfg`` is accepted for a uniform signature and is
    not otherwise used.
    """
    v = safe_speed_profile(track, params, a_ref=params.g)
    inv = 1.0 / v
    inv_next = np.roll(inv, -1)            # the last segment closes the lap to the start
    return float(np.sum(0.5 * (inv + inv_next)) * track.ds)


def is_success(result: EvalResult, t_ref: float) -> bool:
    """The flying lap is closed, valid and strictly faster than the reference."""
    return bool(result.lap2_valid and result.lap2 is not None and result.lap2 < t_ref)

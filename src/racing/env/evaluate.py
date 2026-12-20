"""Deterministic lap evaluation of a policy (design D11 of add-env).

Car 0 of the core starts standing on the start line; the policy maps its observation
(1, D) to an action (1, 2) every agent step. Leaving the track, a spin or a standstill
ends the evaluation; the time limit of the core is replaced by ``eval_time_limit`` and
there is no autoreset. The other cars of the core, if any, get zero actions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .core import ACTION_DIM, OFF, REASONS, SPIN, STOP, TIME, RaceEnvCore

_LAPS = 2   # the standing-start lap and the flying lap


@dataclass(frozen=True)
class EvalResult:
    """Lap times of the evaluation (None if the lap was not closed) and why it stopped.

    ``reason``: "done" after both laps, otherwise "off", "spin", "stop" or "time".
    """

    lap1: float | None          # standing-start lap, s
    lap1_valid: bool
    lap2: float | None          # flying lap, s
    lap2_valid: bool
    reason: str
    distance_m: float = 0.0


def evaluate(
    core: RaceEnvCore,
    policy: Callable[[np.ndarray], np.ndarray],
    time_limit: float | None = None,
) -> EvalResult:
    """Run ``policy`` on car 0 from a standing start until two laps are closed or the episode ends.

    ``time_limit`` (s) defaults to ``core.cfg.eval_time_limit``. The core's episode state is
    changed; reset it before further training steps.
    """
    cfg = core.cfg
    limit = cfg.ticks(cfg.eval_time_limit if time_limit is None else time_limit)
    if core.session is None:
        core.reset(seed=0)
    mask = np.zeros(core.n, dtype=bool)
    mask[0] = True
    obs = core.reset_cars(mask, 0.0, 0.0, 0.0, 0.0)
    start = float(core.session.progress[0])
    distance_m = 0.0

    laps: list[tuple[float, bool]] = []
    reason = REASONS[TIME]
    actions = np.zeros((core.n, ACTION_DIM))
    for _ in range(limit):
        actions[0] = np.asarray(policy(obs[0:1]), dtype=np.float64).reshape(ACTION_DIM)
        obs, _, _, _, info = core.step(actions, autoreset=False)
        distance_m = max(distance_m, float(core.session.progress[0]) - start)
        if np.isfinite(info["lap_time"][0]):
            laps.append((float(info["lap_time"][0]), bool(info["lap_valid"][0])))
            if len(laps) == _LAPS:
                reason = "done"
                break
        code = int(info["reason"][0])
        if code in (OFF, SPIN, STOP):
            reason = REASONS[code]
            break
    laps += [(None, False)] * (_LAPS - len(laps))
    (t1, v1), (t2, v2) = laps
    return EvalResult(lap1=t1, lap1_valid=v1, lap2=t2, lap2_valid=v2, reason=reason, distance_m=distance_m)

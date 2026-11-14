"""Driving loop for session tests: advance a session with a controller until a condition holds."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from racing.physics import CarParams
from racing.sim import Events, Session, advance
from racing.track import Track
from tests.helpers import LaneKeeper


def keep_lane(keeper: LaneKeeper, k: int) -> Callable[[Session], np.ndarray]:
    """Controller adapter: lane keeping on the session's own hints, agent step k * dt."""
    return lambda sess: keeper(sess.state, k * sess.dt, hint=sess.hint)


def drive(
    track: Track,
    params: CarParams,
    sess: Session,
    control: Callable[[Session], np.ndarray],
    k: int,
    n_max: int,
    stop: Callable[[Session], bool] | None = None,
) -> tuple[Session, list[Events]]:
    """Up to ``n_max`` advances by k steps; stops after the advance where ``stop`` is True."""
    events = []
    for _ in range(n_max):
        sess, ev = advance(track, params, sess, control(sess), k)
        events.append(ev)
        if stop is not None and stop(sess):
            break
    return sess, events


def boundary_events(events: list[Events]) -> list[tuple[int, int, int, float]]:
    """All boundary crossings as (car, lap, boundary, time)."""
    out = []
    for ev in events:
        out += list(zip(ev.car.tolist(), ev.lap.tolist(), ev.boundary.tolist(), ev.time.tolist()))
    return out


def lap_events(events: list[Events]) -> list[tuple[int, int, float, bool]]:
    """All closed laps as (car, lap index, lap time, valid)."""
    out = []
    for ev in events:
        out += list(zip(ev.lap_car.tolist(), ev.lap_index.tolist(), ev.lap_time.tolist(), ev.lap_valid.tolist()))
    return out

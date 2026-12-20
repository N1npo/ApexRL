"""Deterministic lap evaluation from a standing start on the start line (spec: lap evaluation)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from racing.env.core import RaceEnvCore
from racing.env.evaluate import EvalResult, evaluate
from racing.physics import CarParams
from racing.track import stadium
from tests.env.helpers import lane_actions
from tests.helpers import LaneKeeper

P = CarParams()


@pytest.fixture(scope="module")
def track():
    return stadium()


def test_lane_keeper_two_laps(track):
    core = RaceEnvCore(track, P, 1)
    keeper = LaneKeeper(track, P, 25.0)
    seen = []

    def policy(obs):
        assert obs.shape == (1, core.obs_dim) and obs.dtype == np.float32
        seen.append(core.session.last_lap[0])
        return lane_actions(keeper, core)

    res = evaluate(core, policy)
    assert isinstance(res, EvalResult)
    assert res.reason == "done"
    assert res.distance_m == core.session.progress[0]
    assert res.distance_m >= 2 * track.L
    assert res.lap1 is not None and res.lap2 is not None
    assert res.lap1_valid and res.lap2_valid
    assert abs(res.lap2 - track.L / 25.0) <= 0.1 * track.L / 25.0
    assert res.lap1 > res.lap2                        # the standing start costs time
    first = next(t for t in seen if np.isfinite(t))
    assert res.lap1 == first
    assert res.lap2 == core.session.last_lap[0]


def test_leaving_on_first_lap(track):
    core = RaceEnvCore(track, P, 1)
    res = evaluate(core, lambda obs: np.array([[0.6, 1.0]]))
    assert res.reason == "off"
    assert res.distance_m == core.session.progress[0] > 0
    assert res.lap1 is None and res.lap2 is None
    assert not res.lap1_valid and not res.lap2_valid


def test_time_limit(track):
    core = RaceEnvCore(track, P, 1)
    keeper = LaneKeeper(track, P, 25.0)
    res = evaluate(core, lambda obs: lane_actions(keeper, core), time_limit=10.0)
    assert res.reason == "time" and res.lap1 is None
    assert core.session.time[0] == pytest.approx(10.0, abs=1e-9)


def test_starts_on_line_after_random_episode(track):
    core = RaceEnvCore(track, P, 3)
    core.reset(seed=5)
    for _ in range(20):
        core.step(np.tile([0.3, 1.0], (3, 1)))
    res = evaluate(core, lambda obs: np.zeros((1, 2)), time_limit=1.0)
    assert res.reason == "time"
    assert core.session.timed[0] and core.session.progress[0] == 0.0
    assert res.distance_m == 0.0


def test_peak_relative_to_start(monkeypatch, track):
    core = RaceEnvCore(track, P, 2)
    reset = core.reset_cars
    step = core.step
    positions = iter([8, 15, 12])

    def reset_at_offset(*args, **kwargs):
        obs = reset(*args, **kwargs)
        core.session = replace(core.session, progress=np.array([10., 100.]))
        return obs

    def move(*args, **kwargs):
        result = step(*args, **kwargs)
        core.session = replace(core.session, progress=np.array([next(positions), 200.]))
        return result

    monkeypatch.setattr(core, "reset_cars", reset_at_offset)
    monkeypatch.setattr(core, "step", move)
    assert evaluate(core, lambda obs: np.zeros((1, 2)), time_limit=3 * core.cfg.T).distance_m == 5

"""End of episode: leaving the track, spin, standstill, time limit (spec: end of episode)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from racing.env.config import EnvConfig
from racing.env.core import OFF, SPIN, STOP, TIME, RaceEnvCore, apply_actions
from racing.physics import CarParams
from racing.physics import state as st
from racing.sim import advance, make_session
from racing.track import stadium, wheels_on_track
from tests.env.helpers import lane_actions, start
from tests.helpers import LaneKeeper

P = CarParams()


@pytest.fixture(scope="module")
def track():
    return stadium()


def test_leaving_straight(track):
    """Terminated exactly in the step where the session first reports the car off the track."""
    cfg = EnvConfig()
    core = RaceEnvCore(track, P, 1, cfg)
    s0, dpsi = track.L - 120.0, 0.2
    start(core, s=s0, dpsi=dpsi, vx=15.0)
    ref = make_session(track, P, s0, 0.0, dpsi, 15.0, dt=cfg.dt)
    a = np.array([[0.0, 0.3, 0.0]])
    u = np.zeros(1)
    for tick in range(1, 200):
        c, u = apply_actions(a, u, cfg, P)
        ref, _ = advance(track, P, ref, c, cfg.k)
        _, r, term, trunc, info = core.step(a)
        assert np.isfinite(r[0])
        assert term[0] == ref.off[0], tick
        if ref.off[0]:
            assert info["reason"][0] == OFF and not trunc[0]
            assert info["_final_obs"][0]
            break
    else:
        raise AssertionError("the car did not leave the track")
    assert tick > 5


def test_three_wheels_beyond_edge(track):
    core = RaceEnvCore(track, P, 1)
    start(core, s=track.L - 60.0, dpsi=1.0)
    # shift the car 7 m to the left: FL, FR, RL beyond the 6 m edge, RR still on the track
    state = core.session.state.copy()
    state[0, st.Y] += 7.0
    core.session = dataclasses.replace(core.session, state=state)
    _, _, term, trunc, info = core.step(np.zeros((1, 3)))
    on, _ = wheels_on_track(track, core.session.state, P, hint=core.session.hint)
    assert on.sum() == 1 and on[0, 3]
    assert not term[0] and not trunc[0] and info["reason"][0] == 0


def test_spin(track):
    core = RaceEnvCore(track, P, 2)
    start(core, s=np.array([300.0, 300.0]), dpsi=np.array([2.0, 0.0]), vx=5.0)
    _, _, term, trunc, info = core.step(np.zeros((2, 3)))
    np.testing.assert_array_equal(term, [True, False])
    assert not trunc.any()
    assert info["reason"][0] == SPIN and info["reason"][1] == 0


def test_standstill_on_start_line(track):
    cfg = EnvConfig()
    core = RaceEnvCore(track, P, 1, cfg)
    start(core)
    for tick in range(1, 61):
        _, _, term, trunc, _ = core.step(np.zeros((1, 3)))
        assert not term[0] and not trunc[0], tick
    _, _, term, trunc, info = core.step(np.zeros((1, 3)))
    assert term[0] and not trunc[0]
    assert info["reason"][0] == STOP
    assert info["episode_time"][0] == pytest.approx(61 * cfg.T, abs=1e-12)


def test_standstill_counter_restarts(track):
    """Rolling at the threshold resets the count: 40 steps standing, a push, 40 steps standing."""
    core = RaceEnvCore(track, P, 1)
    start(core)
    for _ in range(40):
        assert not core.step(np.zeros((1, 3)))[2][0]
    while core.session.state[0, st.VX] < core.cfg.stop_speed:
        assert not core.step(np.array([[0.0, 1.0, 0.0]]))[2][0]
    for _ in range(40):
        assert not core.step(np.array([[0.0, 0.0, 1.0]]))[2][0]


def _limit_run(track, cfg, n_ticks):
    core = RaceEnvCore(track, P, 1, cfg)
    start(core)
    keeper = LaneKeeper(track, P, 25.0)
    for tick in range(1, n_ticks):
        _, _, term, trunc, _ = core.step(lane_actions(keeper, core))
        assert not term[0] and not trunc[0], tick
    _, _, term, trunc, info = core.step(lane_actions(keeper, core))
    assert trunc[0] and not term[0]
    assert info["reason"][0] == TIME


def test_time_limit_short(track):
    _limit_run(track, EnvConfig(time_limit=5.0), 100)


@pytest.mark.slow
def test_time_limit_default(track):
    _limit_run(track, EnvConfig(), 2400)


def test_terminated_wins_over_truncated(track):
    core = RaceEnvCore(track, P, 1, EnvConfig(time_limit=0.05))
    start(core, s=300.0, dpsi=2.0, vx=5.0)
    _, _, term, trunc, info = core.step(np.zeros((1, 3)))
    assert term[0] and not trunc[0]
    assert info["reason"][0] == SPIN

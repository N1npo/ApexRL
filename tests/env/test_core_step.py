"""Core step: shapes, agent step, control memory, gear D, reward (spec: configuration, actions,
agent step, control memory, gear D, progress reward)."""

from __future__ import annotations

import numpy as np
import pytest

from racing.env.config import EnvConfig
from racing.env.core import RaceEnvCore
from racing.env.observe import obs_slices
from racing.env.profile import max_speed
from racing.physics import CarParams
from racing.physics import state as st
from racing.track import stadium, technical
from tests.env.helpers import lane_actions, start
from tests.helpers import LaneKeeper

P = CarParams()


@pytest.fixture(scope="module")
def tech():
    return technical()


@pytest.fixture(scope="module")
def stad():
    return stadium()


def test_shapes_by_default(tech):
    core = RaceEnvCore(tech, P, 8)
    assert core.cfg.T == pytest.approx(0.05, abs=1e-15)
    obs = core.reset(seed=0)
    assert obs.shape == (8, core.obs_dim) and obs.dtype == np.float32
    assert core.obs_dim == 98
    obs, rew, term, trunc, info = core.step(np.zeros((8, 3), dtype=np.float32))
    assert obs.shape == (8, 98) and obs.dtype == np.float32
    assert rew.shape == (8,) and rew.dtype == np.float64
    assert term.shape == (8,) and term.dtype == bool
    assert trunc.shape == (8,) and trunc.dtype == bool
    for key in ("lap_time", "lap_valid", "reason", "episode_time", "_final_obs"):
        assert info[key].shape == (8,), key
    assert info["final_obs"].shape == (8, 98)


def test_invalid_config_rejected(tech):
    with pytest.raises(ValueError, match="k"):
        RaceEnvCore(tech, P, 2, EnvConfig(k=0))
    with pytest.raises(ValueError, match="n"):
        RaceEnvCore(tech, P, 0)


def test_action_shape_checked(tech):
    core = RaceEnvCore(tech, P, 4)
    core.reset(seed=0)
    core.step(np.zeros((4, 3)))
    for shape in ((3, 3), (4, 2), (4,), (12,)):
        with pytest.raises(ValueError, match="shape"):
            core.step(np.zeros(shape))


def test_step_before_reset_rejected(tech):
    with pytest.raises(RuntimeError):
        RaceEnvCore(tech, P, 1).step(np.zeros((1, 3)))


def test_session_time_after_ten_steps(stad):
    core = RaceEnvCore(stad, P, 2)
    start(core)
    for _ in range(10):
        core.step(np.array([[0.0, 0.5, 0.0], [0.2, 1.0, 0.0]]))
    np.testing.assert_allclose(core.session.time, 0.5, rtol=0, atol=1e-12)


def test_control_memory(stad):
    core = RaceEnvCore(stad, P, 1)
    obs = start(core)
    mem = obs_slices(core.cfg.n_points)["memory"]
    np.testing.assert_array_equal(obs[0, mem], 0.0)
    obs, *_ = core.step(np.array([[1.0, 0.7, 0.2]]))
    np.testing.assert_allclose(obs[0, mem], [0.15, 0.7, 0.2], atol=1e-6)     # float32
    np.testing.assert_allclose(core.u, [0.15], atol=1e-9)


def test_gear_d_standing_with_brake_and_full_lock(stad):
    core = RaceEnvCore(stad, P, 2)
    start(core)
    for _ in range(40):
        core.step(np.array([[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]))
        np.testing.assert_array_equal(core.session.state[:, st.GEAR], st.GEAR_D)


def test_reward_sums_to_progress(stad):
    core = RaceEnvCore(stad, P, 1)
    start(core)
    keeper = LaneKeeper(stad, P, 25.0)
    p0 = core.session.progress[0]
    total = 0.0
    for _ in range(600):
        _, r, term, trunc, _ = core.step(lane_actions(keeper, core))
        assert not (term[0] or trunc[0])
        total += float(r[0]) * core.reward_scale
    assert total == pytest.approx(core.session.progress[0] - p0, abs=1e-6)


def test_default_reward_scale(stad):
    core = RaceEnvCore(stad, P, 1)
    assert core.reward_scale == pytest.approx(max_speed(P) * 0.05)
    assert RaceEnvCore(stad, P, 1, EnvConfig(reward_scale=2.0)).reward_scale == 2.0


def test_rolling_back_gives_negative_reward(stad):
    core = RaceEnvCore(stad, P, 1)
    start(core, s=50.0, vx=-3.0)
    _, r, *_ = core.step(np.zeros((1, 3)))
    assert r[0] < 0.0

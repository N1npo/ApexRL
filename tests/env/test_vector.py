"""Gymnasium vector environment over the core (spec: Gymnasium vector wrapper, autoreset in the batch)."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.vector import AutoresetMode, VectorEnv

from racing.env.config import EnvConfig
from racing.env.core import TIME
from racing.env.vector import RaceVectorEnv
from racing.physics import CarParams
from racing.track import stadium, technical

P = CarParams()


@pytest.fixture(scope="module")
def tech():
    return technical()


def test_interface(tech):
    env = RaceVectorEnv(tech, P, 6)
    assert isinstance(env, VectorEnv)
    assert env.num_envs == 6
    assert env.metadata["autoreset_mode"] == AutoresetMode.SAME_STEP
    assert env.single_observation_space.shape == (98,)
    assert env.single_action_space.shape == (3,)
    assert env.observation_space.shape == (6, 98)
    assert env.action_space.shape == (6, 3)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)
    env.action_space.seed(0)
    for _ in range(100):
        obs, rew, term, trunc, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs)
        assert rew.shape == (6,) and term.shape == (6,) and trunc.shape == (6,)
        assert np.all(np.isfinite(obs))
    env.close()


def test_final_obs_and_final_info():
    env = RaceVectorEnv(stadium(), P, 3, EnvConfig(time_limit=0.5))
    env.reset(seed=1)
    a = np.zeros((3, 3), dtype=np.float32)
    a[:, 1] = 0.5
    for t in range(9):
        _, _, term, trunc, info = env.step(a)
        assert not (term | trunc).any(), t
        assert "final_obs" not in info or not info["_final_obs"].any()
    obs, _, term, trunc, info = env.step(a)
    np.testing.assert_array_equal(trunc, True)
    np.testing.assert_array_equal(term, False)
    fo = info["final_obs"]
    assert fo.dtype == object and fo.shape == (3,)
    np.testing.assert_array_equal(info["_final_obs"], True)
    for i in range(3):
        assert fo[i].shape == (98,) and fo[i].dtype == np.float32
        assert not np.array_equal(fo[i], obs[i])            # obs is the first one of the new episode
    fi = info["final_info"]
    np.testing.assert_array_equal(fi["reason"], TIME)
    np.testing.assert_array_equal(fi["_reason"], True)
    np.testing.assert_allclose(fi["episode_time"], 0.5, atol=1e-12)
    np.testing.assert_array_equal(info["episode_time"], 0.0)  # the new episodes have just started


def test_final_obs_only_for_finished():
    env = RaceVectorEnv(stadium(), P, 2, EnvConfig(time_limit=0.1))
    env.reset(seed=2)
    env.unwrapped.core.reset_cars(np.array([True, False]), 300.0, 0.0, 2.0, 5.0)   # car 0 spins at once
    _, _, term, trunc, info = env.step(np.zeros((2, 3), dtype=np.float32))
    np.testing.assert_array_equal(term, [True, False])
    np.testing.assert_array_equal(info["_final_obs"], [True, False])
    assert info["final_obs"][1] is None
    np.testing.assert_array_equal(info["final_info"]["_reason"], [True, False])


def test_lap_info_masked():
    env = RaceVectorEnv(stadium(), P, 2)
    env.reset(seed=3)
    _, _, _, _, info = env.step(np.zeros((2, 3), dtype=np.float32))
    np.testing.assert_array_equal(info["_lap_time"], False)
    assert "reason" not in info                             # reasons belong to finished episodes
    np.testing.assert_allclose(info["episode_time"], 0.05, atol=1e-12)


def test_action_shape_checked(tech):
    env = RaceVectorEnv(tech, P, 2)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.zeros((3, 3), dtype=np.float32))

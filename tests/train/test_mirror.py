"""Observation and episode reflection tests."""

from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from gymnasium.spaces import Box
from stable_baselines3.common.vec_env import VecEnv

from racing.env.observe import obs_dim
from racing.train.mirror import MirrorEpisodes, mirror_observations


def test_mirror_observations():
    obs = np.arange(1, 27, dtype=np.float32)[None, :]
    batch = np.concatenate([obs, 2 * obs])
    original = batch.copy()
    expected = np.array([[5, 6, -7, -8, 1, 2, -3, -4, -9, -10,
                          11, -12, -13, 14, -15, 17, 16, 19, 18,
                          -21, -20, -23, -22, -24, 25, 26]])
    result = mirror_observations(batch, 2)
    assert result.dtype == batch.dtype
    assert not np.shares_memory(result, batch)
    np.testing.assert_array_equal(batch, original)
    np.testing.assert_array_equal(result, np.concatenate([expected, 2 * expected]))
    np.testing.assert_array_equal(mirror_observations(result, 2), original)


def test_episode_boundaries():
    base = Mock(spec=VecEnv)
    base.num_envs = 3
    base.get_attr.return_value = [None] * 3
    base.observation_space = Box(-np.inf, np.inf, (obs_dim(3),))
    base.action_space = Box(-1.0, 1.0, (2,))
    obs = np.ones((3, obs_dim(3)), dtype=np.float32)
    base.reset.return_value = obs
    env = MirrorEpisodes(base, 3, seed=0)
    # Seed 0 draws .637, .270, .041, then .017 and .813 for the two resets.
    np.testing.assert_array_equal(env.reset()[:, -3], [1, -1, -1])
    actions = np.array([[0.5, -0.25]] * 3, dtype=np.float32)
    original = actions.copy()
    rewards = np.arange(3)
    base.step_wait.return_value = obs, rewards, np.zeros(3, bool), [{}, {}, {}]
    current, _, _, _ = env.step(actions)
    np.testing.assert_array_equal(current[:, -3], [1, -1, -1])
    np.testing.assert_array_equal(actions, original)
    forwarded = base.step_async.call_args.args[0]
    np.testing.assert_array_equal(forwarded[:, 0], [0.5, -0.5, -0.5])
    np.testing.assert_array_equal(forwarded[:, 1], original[:, 1])

    dones = np.array([True, False, True])
    terminal = 2 * obs[0]
    infos = [{"terminal_observation": terminal}, {}, {"terminal_observation": terminal}]
    base.step_wait.return_value = obs, rewards, dones, infos
    current, reward, done, info = env.step(actions)
    np.testing.assert_array_equal(reward, rewards)
    np.testing.assert_array_equal(done, dones)
    np.testing.assert_array_equal(current[:, -3], [-1, -1, 1])
    np.testing.assert_array_equal(info[0]["terminal_observation"], terminal)
    np.testing.assert_array_equal(info[2]["terminal_observation"],
                                  mirror_observations(terminal[None], 3)[0])
    assert terminal[-3] == 2
    assert np.all(obs == 1)
    env.step_async(actions)
    np.testing.assert_array_equal(base.step_async.call_args.args[0][:, 0], [-0.5, -0.5, 0.5])

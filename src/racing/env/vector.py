"""Gymnasium vector environment over the batched core (design D9 of add-env).

Autoreset happens in the same step (``AutoresetMode.SAME_STEP``). The info follows the
layout of Gymnasium's own vector environments: every key has a boolean mask ``_key``;
the top level describes the current episode after the step (``lap_time`` and
``lap_valid`` of a lap closed in it, ``episode_time``), while for cars whose episode
ended ``final_obs`` holds the last observation (an object array, None elsewhere) and
``final_info`` the info of that last step (``reason``, ``episode_time``, ``lap_time``,
``lap_valid``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from racing.physics import CarParams
from racing.track import Track

from .config import EnvConfig
from .core import ACTION_DIM, RaceEnvCore


def single_spaces(obs_dim: int) -> tuple[spaces.Box, spaces.Box]:
    """Observation and action space of one car."""
    obs = spaces.Box(-np.inf, np.inf, shape=(obs_dim,), dtype=np.float32)
    act = spaces.Box(-1.0, 1.0, shape=(ACTION_DIM,), dtype=np.float32)
    return obs, act


class RaceVectorEnv(VectorEnv):
    """N cars on one track as a Gymnasium vector environment."""

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(self, track: Track, params: CarParams, num_envs: int, cfg: EnvConfig | None = None) -> None:
        self.core = RaceEnvCore(track, params, num_envs, cfg)
        self.num_envs = self.core.n
        self.single_observation_space, self.single_action_space = single_spaces(self.core.obs_dim)
        self.observation_space = batch_space(self.single_observation_space, self.num_envs)
        self.action_space = batch_space(self.single_action_space, self.num_envs)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed, options=options)
        obs = self.core.reset(seed=seed)
        return obs, {}

    def step(self, actions):
        obs, reward, terminated, truncated, core_info = self.core.step(actions)
        done = core_info["_final_obs"]
        closed = np.isfinite(core_info["lap_time"])
        info: dict[str, Any] = {
            "lap_time": core_info["lap_time"],
            "_lap_time": closed & ~done,
            "lap_valid": core_info["lap_valid"],
            "_lap_valid": closed & ~done,
            "episode_time": self.core.session.time.copy(),
            "_episode_time": np.ones(self.num_envs, dtype=bool),
        }
        if done.any():
            final_obs = np.full(self.num_envs, None, dtype=object)
            for i in np.nonzero(done)[0]:
                final_obs[i] = core_info["final_obs"][i]
            info["final_obs"] = final_obs
            info["_final_obs"] = done.copy()
            info["final_info"] = {
                "reason": core_info["reason"],
                "_reason": done.copy(),
                "episode_time": core_info["episode_time"],
                "_episode_time": done.copy(),
                "lap_time": core_info["lap_time"],
                "_lap_time": done & closed,
                "lap_valid": core_info["lap_valid"],
                "_lap_valid": done & closed,
            }
            info["_final_info"] = done.copy()
        return obs, reward, terminated, truncated, info

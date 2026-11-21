"""stable-baselines3 VecEnv over M batches of N cars (design D3, D4, D5).

``num_envs = M * N``. In mode ``inproc`` the M :class:`~racing.train.batch.BatchCore`
objects step one after another in the main process; in mode ``workers`` each lives in its
own spawned process and they step in parallel while the main process waits.

Autoreset of the core happens in the same step, as stable-baselines3 expects: the
returned observation of a finished car is the first one of its new episode, the last one
is in ``info["terminal_observation"]``, and ``info["TimeLimit.truncated"]`` is True only
for the time limit, so that PPO bootstraps the value of truncated episodes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from racing.env import REASONS, EnvConfig
from racing.env.core import ACTION_DIM
from racing.env.vector import single_spaces
from racing.physics import CarParams

from .batch import BatchCore, BatchStep, batch_seeds
from .config import MODES, TrainConfig


class CoreVecEnv(VecEnv):
    """M batches of N cars of one track as one VecEnv.

    ``seed`` is the run seed: batch i gets the i-th seed of ``SeedSequence(seed).spawn(M)``
    on the first ``reset()`` and after every ``seed()`` call; other resets continue the
    generators of the cores.
    """

    def __init__(
        self,
        track: str,
        n_procs: int,
        n_cars: int,
        seed: int = 0,
        mode: str = "inproc",
        env_cfg: EnvConfig | None = None,
        car: CarParams | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.n_procs = int(n_procs)
        self.n_cars = int(n_cars)
        self.track_name = track
        self.env_cfg = env_cfg if env_cfg is not None else EnvConfig()
        self.car = car if car is not None else CarParams()
        self._pending_seed: int | None = seed
        self._actions: list[np.ndarray] | None = None
        self.closed = False
        self.batches: list[BatchCore] = []
        self.workers = None
        if mode == "inproc":
            self.batches = [BatchCore(track, n_cars, self.env_cfg, self.car) for _ in range(self.n_procs)]
            obs_dim = self.batches[0].obs_dim
        else:
            from .worker import WorkerPool

            self.workers = WorkerPool(track, self.n_procs, self.n_cars, self.env_cfg, self.car)
            obs_dim = self.workers.obs_dim
        self.obs_dim = obs_dim
        obs_space, act_space = single_spaces(obs_dim)
        super().__init__(self.n_procs * self.n_cars, obs_space, act_space)

    @classmethod
    def from_config(cls, cfg: TrainConfig, env_cfg: EnvConfig | None = None, car: CarParams | None = None) -> CoreVecEnv:
        return cls(cfg.track, cfg.n_procs, cfg.n_cars, cfg.seed, cfg.mode, env_cfg, car)

    # --- VecEnv interface ---
    def reset(self) -> np.ndarray:
        seeds: Sequence[int | None]
        if self._pending_seed is not None:
            seeds = batch_seeds(self._pending_seed, self.n_procs)
            self._pending_seed = None
        else:
            seeds = [None] * self.n_procs
        if self.workers is not None:
            parts = self.workers.reset(seeds)
        else:
            parts = [b.reset(s) for b, s in zip(self.batches, seeds)]
        self._reset_seeds()
        self._reset_options()
        return np.concatenate(parts, axis=0)

    def seed(self, seed: int | None = None) -> Sequence[int | None]:
        """Remember the run seed until the next ``reset()`` (design D5)."""
        if seed is None:
            return [None] * self.num_envs
        self._pending_seed = int(seed)
        return batch_seeds(self._pending_seed, self.n_procs)

    def step_async(self, actions: np.ndarray) -> None:
        a = np.asarray(actions)
        if a.shape != (self.num_envs, ACTION_DIM):
            raise ValueError(f"actions must have shape ({self.num_envs}, {ACTION_DIM}), got {a.shape}")
        chunks = np.split(a, self.n_procs, axis=0)
        if self.workers is not None:
            self.workers.step_async(chunks)
        else:
            self._actions = chunks

    def step_wait(self):
        if self.workers is not None:
            results = self.workers.step_wait()
        else:
            if self._actions is None:
                raise RuntimeError("step_wait() without step_async()")
            results = [b.step(a) for b, a in zip(self.batches, self._actions)]
            self._actions = None
        return self._merge(results)

    def _merge(self, results: list[BatchStep]):
        obs = np.concatenate([r.obs for r in results], axis=0)
        reward = np.concatenate([r.reward for r in results])
        done = np.concatenate([r.done for r in results])
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]
        for b, r in enumerate(results):
            base = b * self.n_cars
            for j, i in enumerate(r.end_idx):
                info = infos[base + int(i)]
                info["terminal_observation"] = r.final_obs[j]
                info["TimeLimit.truncated"] = bool(r.truncated[i])
                info["reason"] = REASONS[int(r.reason[j])]
            for j, i in enumerate(r.lap_idx):
                info = infos[base + int(i)]
                info["lap_time"] = float(r.lap_time[j])
                info["lap_valid"] = bool(r.lap_valid[j])
        return obs, reward, done, infos

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.workers is not None:
            self.workers.close()

    def __enter__(self) -> CoreVecEnv:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # --- service methods (minimal, design D3) ---
    def get_attr(self, attr_name: str, indices=None) -> list[Any]:
        if attr_name == "render_mode":
            return [None] * len(self._indices(indices))
        raise NotImplementedError(f"CoreVecEnv.get_attr({attr_name!r}) is not supported: the cars are not separate envs")

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        raise NotImplementedError(f"CoreVecEnv.set_attr({attr_name!r}) is not supported: the cars are not separate envs")

    def env_method(self, method_name: str, *args, indices=None, **kwargs) -> list[Any]:
        raise NotImplementedError(f"CoreVecEnv.env_method({method_name!r}) is not supported: the cars are not separate envs")

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False] * len(self._indices(indices))

    def _indices(self, indices) -> list[int]:
        if indices is None:
            return list(range(self.num_envs))
        if isinstance(indices, int):
            return [indices]
        return list(indices)

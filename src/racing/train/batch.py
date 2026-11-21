"""One batch of N cars for the vector environment: plain arrays and sparse end events (design D3).

The same :class:`BatchCore` runs in the main process (mode ``inproc``) and in a worker
process (mode ``workers``), so both modes give bitwise equal results by construction.
Only numpy arrays cross the process boundary; the per-car info dicts of the learning
library are built in the main process (:mod:`racing.train.vecenv`).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from racing.env import EnvConfig, RaceEnvCore
from racing.physics import CarParams

from .config import make_track_by_name


class BatchStep(NamedTuple):
    """Result of one step of a batch; the sparse parts are indexed by car within the batch."""

    obs: np.ndarray          # (N, D) float32, first observation of a new episode for finished cars
    reward: np.ndarray       # (N,) float32
    done: np.ndarray         # (N,) bool, terminated or truncated
    truncated: np.ndarray    # (N,) bool, time limit only
    end_idx: np.ndarray      # (k,) int64, cars whose episode ended
    final_obs: np.ndarray    # (k, D) float32, last observation of the finished episode
    reason: np.ndarray       # (k,) int8, end codes of racing.env.REASONS
    lap_idx: np.ndarray      # (j,) int64, cars that closed a lap
    lap_time: np.ndarray     # (j,) float64, s
    lap_valid: np.ndarray    # (j,) bool


def batch_seeds(seed: int, n_batches: int) -> list[int]:
    """One integer seed per batch, derived from the run seed and the batch number (design D5)."""
    return [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_batches)]


class BatchCore:
    """N cars of one :class:`RaceEnvCore`; the track is built here by name (design D2)."""

    def __init__(self, track: str, n: int, env_cfg: EnvConfig | None = None, car: CarParams | None = None) -> None:
        self.core = RaceEnvCore(make_track_by_name(track), car if car is not None else CarParams(), n, env_cfg)
        self.n = self.core.n
        self.obs_dim = self.core.obs_dim

    def reset(self, seed: int | None = None) -> np.ndarray:
        return self.core.reset(seed=seed).astype(np.float32, copy=False)

    def step(self, actions: np.ndarray) -> BatchStep:
        obs, reward, terminated, truncated, info = self.core.step(actions, autoreset=True)
        done = terminated | truncated
        end_idx = np.flatnonzero(done)
        lap_idx = np.flatnonzero(np.isfinite(info["lap_time"]))
        return BatchStep(
            obs=obs.astype(np.float32, copy=False),
            reward=reward.astype(np.float32),
            done=done,
            truncated=truncated.copy(),
            end_idx=end_idx,
            final_obs=info["final_obs"][end_idx].astype(np.float32, copy=False),
            reason=info["reason"][end_idx],
            lap_idx=lap_idx,
            lap_time=info["lap_time"][lap_idx],
            lap_valid=info["lap_valid"][lap_idx],
        )

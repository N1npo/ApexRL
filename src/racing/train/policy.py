"""Loading a run's checkpoint on any device and the policy as a function (design D11).

The track, the car and the environment config come from the run's ``config.json``, so a
checkpoint trained on CUDA is evaluated and watched on a CPU-only machine with the same
rules.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from racing.env import EnvConfig
from racing.env.core import ACTION_DIM
from racing.physics import CarParams
from racing.track import Track

from .config import TrainConfig, from_dict, make_track_by_name


class LoadedRun(NamedTuple):
    model: Any                  # stable_baselines3.PPO
    track: Track
    params: CarParams
    env_cfg: EnvConfig
    train_cfg: TrainConfig
    checkpoint: Path
    reference_lap: float | None
    name: str


def _last_step(folder: Path) -> Path | None:
    steps = []
    for p in folder.glob("step_*.zip"):
        m = re.fullmatch(r"step_(\d+)\.zip", p.name)
        if m:
            steps.append((int(m.group(1)), p))
    return max(steps)[1] if steps else None


def resolve_checkpoint(run_dir: Path, checkpoint: str = "best") -> Path:
    """``best`` | ``furthest`` | ``final`` | ``interrupted`` | a file (absolute or relative to the run folder).

    ``best`` falls back to ``final.zip`` and then to the last ``step_*.zip`` with a warning.
    """
    ckpt = run_dir / "checkpoints"
    named = {"best": run_dir / "best.zip", "final": ckpt / "final.zip", "interrupted": ckpt / "interrupted.zip"}
    named["furthest"] = run_dir / "furthest.zip"
    if checkpoint in named:
        path = named[checkpoint]
        if path.is_file():
            return path
        if checkpoint == "best":
            for fallback in (ckpt / "final.zip", _last_step(ckpt)):
                if fallback is not None and fallback.is_file():
                    warnings.warn(f"{path.name} not found in {run_dir}, using {fallback.name}", UserWarning, stacklevel=3)
                    return fallback
        raise FileNotFoundError(f"checkpoint {checkpoint!r} not found in {run_dir}")
    for path in (Path(checkpoint), run_dir / checkpoint, ckpt / checkpoint):
        if path.is_file():
            return path
    raise FileNotFoundError(f"checkpoint file {checkpoint!r} not found (also looked in {run_dir})")


def load_run(run_dir, checkpoint: str = "best", device: str = "cpu") -> LoadedRun:
    """The model of a run's checkpoint on ``device`` with the run's track, car and environment config."""
    run_dir = Path(run_dir)
    cfg_file = run_dir / "config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"run folder not found or without config.json: {run_dir}")
    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    train_cfg, env_cfg, params = from_dict(raw)
    path = resolve_checkpoint(run_dir, checkpoint)
    model = load_ppo(path, device)
    return LoadedRun(
        model=model, track=make_track_by_name(train_cfg.track), params=params, env_cfg=env_cfg,
        train_cfg=train_cfg, checkpoint=path, reference_lap=raw.get("reference_lap"), name=run_dir.name,
    )


def as_policy(model) -> Callable[[np.ndarray], np.ndarray]:
    """Deterministic policy: observations (1, D) -> actions (1, 2) [steer, pedal] in [-1, 1]."""

    def policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(np.asarray(obs, dtype=np.float32), deterministic=True)
        return np.clip(action, -1.0, 1.0)

    return policy


def load_ppo(path: Path, device: str = "cpu"):
    """Load exactly this file without resolving aliases or building a track."""
    from stable_baselines3 import PPO

    model = PPO.load(path, device=device)
    n_actions = model.action_space.shape[0]
    if model.action_space.shape != (ACTION_DIM,):
        raise ValueError(
            f"{path.name} has {n_actions} actions, the environment expects {ACTION_DIM} (steer, pedal); "
            "the run was trained with separate throttle and brake: retrain the run"
        )
    return model

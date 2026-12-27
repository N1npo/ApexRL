"""One PPO training run with its run folder (design D6-D8).

::

    runs\\<name>\\
      config.json      {"train", "env", "car", "device", "reference_lap", "versions"}
      checkpoints\\     step_<n>.zip, final.zip, interrupted.zip
      best.zip         + best.json
      tb\\              tensorboard logs

Everything that can be rejected (config, reserved algorithm, device, busy name) is
checked before the folder and the worker processes are created. The vector environment
is closed in ``finally``, so workers stop on success, on an exception and on Ctrl+C.
"""

from __future__ import annotations

import datetime as _dt
import os
import platform
import warnings
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecMonitor

from racing import __version__
from racing.env import EnvConfig
from racing.physics import CarParams

from .control import Control, StopRequested, publish
from .callbacks import LapEvalCallback, MetricsCallback, PeriodicCheckpoint
from .config import TrainConfig, make_track_by_name, resolve_device, resume_config, to_json
from .reference import reference_lap_time
from .vecenv import CoreVecEnv


def default_threads(cfg: TrainConfig) -> int:
    """torch threads of the main process: max(1, cpu_count // 2 - M) unless set (design D4)."""
    if cfg.torch_threads is not None:
        return cfg.torch_threads
    return max(1, (os.cpu_count() or 2) // 2 - cfg.n_procs)


def run_name(cfg: TrainConfig) -> str:
    return cfg.name or f"{_dt.datetime.now():%Y%m%d-%H%M%S}-{cfg.track}"


def versions() -> dict[str, str]:
    return {
        "apexrl": __version__,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sb3": stable_baselines3.__version__,
        "numpy": np.__version__,
    }


def make_model(cfg: TrainConfig, env, device: str) -> PPO:
    policy_kwargs = dict(
        net_arch=dict(pi=list(cfg.net_arch), vf=list(cfg.net_arch)),
        activation_fn=torch.nn.Tanh,
        log_std_init=cfg.log_std_init,
    )
    with warnings.catch_warnings():
        # SB3 advises CPU for MlpPolicy; with batches of 16k on a GPU that is not the case (design D7)
        warnings.filterwarnings("ignore", message=".*GPU.*", category=UserWarning)
        return PPO(
            "MlpPolicy", env,
            n_steps=cfg.n_steps, batch_size=cfg.batch_size, n_epochs=cfg.n_epochs,
            learning_rate=cfg.learning_rate, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda,
            clip_range=cfg.clip_range, ent_coef=cfg.ent_coef, vf_coef=cfg.vf_coef,
            max_grad_norm=cfg.max_grad_norm, policy_kwargs=policy_kwargs,
            device=device, seed=cfg.seed, verbose=0,
        )


def _check_resume(checkpoint: Path, cfg: TrainConfig, env_cfg: EnvConfig, car: CarParams) -> None:
    old_cfg, old_env, old_car = resume_config(checkpoint)
    mutable = {"track", "name", "runs_dir", "total_steps", "checkpoint_every", "eval_every", "device", "torch_threads", "mirror"}
    for section, old, new in (("train", old_cfg, cfg), ("env", old_env, env_cfg), ("car", old_car, car)):
        for field in fields(old):
            if section == "train" and field.name in mutable:
                continue
            if getattr(old, field.name) != getattr(new, field.name):
                raise ValueError(f"Incompatible {section}.{field.name} with {checkpoint}")


def train(
    cfg: TrainConfig,
    env_cfg: EnvConfig | None = None,
    car: CarParams | None = None,
    callbacks: Sequence[BaseCallback] = (),
    verbose: int = 0,
    *,
    resume_from: Path | None = None,
    control_dir: Path | None = None,
) -> Path:
    """Train PPO by ``cfg``; returns the run folder.

    A trusted resume checkpoint restores policy and optimizer for a fresh stage
    of ``cfg.total_steps`` additional steps with its own step counter.

    Raises ``NotImplementedError`` for ``algo="sac"``, ``RuntimeError`` for an unavailable
    device and ``FileExistsError`` for a busy run name, all before anything is created.
    On ``KeyboardInterrupt`` the model is saved to ``checkpoints/interrupted.zip`` and the
    exception is re-raised.
    """
    env_cfg = env_cfg if env_cfg is not None else EnvConfig()
    car = car if car is not None else CarParams()
    if resume_from is not None:
        resume_from = resume_from.resolve()
        _check_resume(resume_from, cfg, env_cfg, car)
    if cfg.algo != "ppo":
        raise NotImplementedError(f"algo {cfg.algo!r} is reserved but not implemented; use 'ppo'")
    device = resolve_device(cfg.device)
    track = make_track_by_name(cfg.track)
    t_ref = reference_lap_time(track, car, env_cfg)

    run_dir = Path(cfg.runs_dir) / run_name(cfg)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    control = Control(control_dir, run_dir, cfg.total_steps, device) if control_dir else None
    torch.set_num_threads(default_threads(cfg))

    env = CoreVecEnv.from_config(cfg, env_cfg, car)
    try:
        if cfg.mirror:
            from .mirror import MirrorEpisodes

            env = MirrorEpisodes(env, env_cfg.n_points, cfg.seed)
        venv = VecMonitor(env)
        extra = {}
        if resume_from is None:
            model = make_model(cfg, venv, device)
        else:
            try:
                model = PPO.load(resume_from, env=venv, device=device)
            except Exception as exc:
                raise ValueError(f"Cannot load PPO checkpoint {resume_from}: {exc}") from exc
            extra["resume"] = {"checkpoint": str(resume_from), "step": model.num_timesteps}

        run_dir.mkdir(parents=True, exist_ok=False)
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir()
        (run_dir / "config.json").write_text(
            to_json(cfg, env_cfg, car, device=device, reference_lap=t_ref, versions=versions(), **extra),
            encoding="utf-8",
        )
        formats = ["stdout", "tensorboard"] if verbose else ["tensorboard"]
        model.set_logger(configure(str(run_dir / "tb"), formats))
        eval_cb = LapEvalCallback(run_dir, cfg.eval_every, track, car, env_cfg, t_ref)
        eval_cb.verbose = verbose
        if control:
            callbacks = [control, *callbacks]
        cb = CallbackList([
            MetricsCallback(), PeriodicCheckpoint(ckpt_dir, cfg.checkpoint_every), eval_cb, *callbacks,
        ])
        try:
            model.learn(total_timesteps=cfg.total_steps, callback=cb, reset_num_timesteps=True)
        except StopRequested:
            if not control:
                raise
            outcome = "stopped"
            checkpoint = ckpt_dir / "interrupted.zip"
        except KeyboardInterrupt:
            publish(model, ckpt_dir / "interrupted.zip")
            raise
        else:
            outcome = "finished"
            checkpoint = ckpt_dir / "final.zip"
            if control:
                control.send("evaluating", step=model.num_timesteps)
            if eval_cb.last_eval_step != model.num_timesteps:
                eval_cb.evaluate_now()
        if control:
            control.send("saving", step=model.num_timesteps)
        publish(model, checkpoint)
    finally:
        env.close()
    if control:
        control.send(outcome, path=str(checkpoint.resolve()))
    return run_dir

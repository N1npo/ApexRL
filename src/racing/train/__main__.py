"""Training: ``python -m racing.train [--name NAME] [--track technical|stadium|circle]
[--device auto|cpu|cuda] [--steps N] [--procs M] [--cars N] [--seed S] [--mode inproc|workers]
[--runs-dir DIR] [--lr LR] [--ent-coef C] [--epochs E] [--batch-size B] [--brake-gain G] [--resume FILE] [--mirror]``
(design D4, D6; D5 of add-brake-gain).

Worker processes are spawned, and a spawned process re-imports this module, so the module
level imports only the light config; everything else runs inside
``if __name__ == "__main__":``.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

from racing.env.config import EnvConfig
from racing.train.config import DEVICES, MODES, TRACKS, TrainConfig, resume_config


def parse_args(argv=None) -> argparse.Namespace:
    d = TrainConfig()
    ap = argparse.ArgumentParser(prog="python -m racing.train", description="Train the hotlap agent with PPO.")
    ap.add_argument("--name", default=None, help="run folder name (default: YYYYMMDD-HHMMSS-<track>)")
    ap.add_argument("--track", choices=sorted(TRACKS))
    ap.add_argument("--device", choices=DEVICES)
    ap.add_argument("--steps", type=int, help="budget of car steps")
    ap.add_argument("--procs", type=int, help="M, batches / worker processes")
    ap.add_argument("--cars", type=int, help="N, cars per batch")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--runs-dir", help="folder of the run folders")
    ap.add_argument("--lr", type=float, help="PPO learning rate")
    ap.add_argument("--ent-coef", type=float, help="PPO entropy bonus")
    ap.add_argument("--epochs", type=int, help="PPO epochs per rollout")
    ap.add_argument("--batch-size", type=int, default=None, help="PPO minibatch (default: %d)" % d.batch_size)
    ap.add_argument(
        "--brake-gain", type=float, default=None,
        help="brake = gain * max(-pedal, 0), in (0, 1] (default: %g)" % EnvConfig().brake_gain,
    )
    ap.add_argument("--resume", type=Path, help="start a new stage from a trusted PPO checkpoint (.zip)")
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=None,
                    help="randomly reflect half the training episodes (default: off, inherited on resume)")
    return ap.parse_args(argv)


def config_from_args(argv=None) -> tuple[TrainConfig, EnvConfig]:
    """Training and environment configs from the command line; ValueError naming the field.

    Without --batch-size, a default batch size that does not fit into one rollout (small
    M * N) is lowered to the rollout size M * N * n_steps.
    """
    a = parse_args(argv)
    cfg, env, _ = _settings(a)
    return cfg, env


def _settings(a):
    if a.resume is None:
        d, env, car = TrainConfig(), EnvConfig(), None
    else:
        d, env, car = resume_config(a.resume)
    kw = dict(name=a.name)
    fields = dict(mirror="mirror", track="track", device="device", steps="total_steps", procs="n_procs", cars="n_cars",
                  seed="seed", mode="mode", runs_dir="runs_dir", lr="learning_rate", ent_coef="ent_coef",
                  epochs="n_epochs", batch_size="batch_size")
    for arg, field in fields.items():
        value = getattr(a, arg)
        if value is not None:
            kw[field] = value
    rollout = kw.get("n_procs", d.n_procs) * kw.get("n_cars", d.n_cars) * d.n_steps
    if a.resume is None and a.batch_size is None and 0 < rollout < d.batch_size:
        kw["batch_size"] = rollout
        print(f"note: batch_size lowered to M*N*n_steps = {rollout}", file=sys.stderr)
    if a.brake_gain is not None:
        env = replace(env, brake_gain=a.brake_gain)
    return replace(d, **kw), env, car


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
        cfg, env_cfg, car = _settings(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from racing.train.run import train          # heavy imports only in the main process

    try:
        options = {}
        if folder := os.environ.pop("APEXRL_CONTROL", None):
            options["control_dir"] = Path(folder)
        run_dir = train(cfg, env_cfg=env_cfg, car=car, verbose=1, resume_from=args.resume, **options)
    except (NotImplementedError, RuntimeError, FileExistsError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted: checkpoint saved to checkpoints/interrupted.zip", file=sys.stderr)
        return 130
    print(f"run saved to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

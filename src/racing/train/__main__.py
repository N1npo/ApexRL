"""Training: ``python -m racing.train [--name NAME] [--track technical|stadium|circle]
[--device auto|cpu|cuda] [--steps N] [--procs M] [--cars N] [--seed S] [--mode inproc|workers]
[--runs-dir DIR] [--lr LR] [--ent-coef C] [--epochs E] [--batch-size B] [--brake-gain G]``
(design D4, D6; D5 of add-brake-gain).

Worker processes are spawned, and a spawned process re-imports this module, so the module
level imports only the light config; everything else runs inside
``if __name__ == "__main__":``.
"""

from __future__ import annotations

import argparse
import sys

from racing.env.config import EnvConfig
from racing.train.config import DEVICES, MODES, TRACKS, TrainConfig


def parse_args(argv=None) -> argparse.Namespace:
    d = TrainConfig()
    ap = argparse.ArgumentParser(prog="python -m racing.train", description="Train the hotlap agent with PPO.")
    ap.add_argument("--name", default=None, help="run folder name (default: YYYYMMDD-HHMMSS-<track>)")
    ap.add_argument("--track", choices=sorted(TRACKS), default=d.track)
    ap.add_argument("--device", choices=DEVICES, default=d.device)
    ap.add_argument("--steps", type=int, default=d.total_steps, help="budget of car steps")
    ap.add_argument("--procs", type=int, default=d.n_procs, help="M, batches / worker processes")
    ap.add_argument("--cars", type=int, default=d.n_cars, help="N, cars per batch")
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--mode", choices=MODES, default=d.mode)
    ap.add_argument("--runs-dir", default=d.runs_dir, help="folder of the run folders")
    ap.add_argument("--lr", type=float, default=d.learning_rate, help="PPO learning rate")
    ap.add_argument("--ent-coef", type=float, default=d.ent_coef, help="PPO entropy bonus")
    ap.add_argument("--epochs", type=int, default=d.n_epochs, help="PPO epochs per rollout")
    ap.add_argument("--batch-size", type=int, default=None, help="PPO minibatch (default: %d)" % d.batch_size)
    ap.add_argument(
        "--brake-gain", type=float, default=None,
        help="brake = gain * max(-pedal, 0), in (0, 1] (default: %g)" % EnvConfig().brake_gain,
    )
    return ap.parse_args(argv)


def config_from_args(argv=None) -> tuple[TrainConfig, EnvConfig]:
    """Training and environment configs from the command line; ValueError naming the field.

    Without --batch-size, a default batch size that does not fit into one rollout (small
    M * N) is lowered to the rollout size M * N * n_steps.
    """
    a = parse_args(argv)
    d = TrainConfig()
    kw = dict(
        name=a.name, track=a.track, device=a.device, total_steps=a.steps, n_procs=a.procs,
        n_cars=a.cars, seed=a.seed, mode=a.mode, runs_dir=a.runs_dir,
        learning_rate=a.lr, ent_coef=a.ent_coef, n_epochs=a.epochs,
    )
    rollout = a.procs * a.cars * d.n_steps
    if a.batch_size is not None:
        kw["batch_size"] = a.batch_size
    elif 0 < rollout < d.batch_size:
        kw["batch_size"] = rollout
        print(f"note: batch_size lowered to M*N*n_steps = {rollout}", file=sys.stderr)
    env = EnvConfig() if a.brake_gain is None else EnvConfig(brake_gain=a.brake_gain)
    return TrainConfig(**kw), env


def main(argv=None) -> int:
    try:
        cfg, env_cfg = config_from_args(argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from racing.train.run import train          # heavy imports only in the main process

    try:
        run_dir = train(cfg, env_cfg=env_cfg, verbose=1)
    except (NotImplementedError, RuntimeError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted: checkpoint saved to checkpoints/interrupted.zip", file=sys.stderr)
        return 130
    print(f"run saved to {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

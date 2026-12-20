"""Evaluation of a run: ``python -m racing.train.eval RUN [--checkpoint best|furthest|final|interrupted|FILE]
[--device cpu|cuda]`` (design D9).

Prints the standing-start lap, the flying lap, the reference, the end reason and the
verdict of the success criterion. Exit code: 0 successful, 1 not successful, 2 bad
arguments or no run folder / checkpoint.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _fmt(t: float | None, valid: bool) -> str:
    if t is None:
        return "not closed"
    return f"{t:.3f} s ({'valid' if valid else 'INVALID'})"


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(prog="python -m racing.train.eval", description="Evaluate a training run.")
    ap.add_argument("run", type=Path, help="run folder, e.g. runs\\tech-s0")
    ap.add_argument("--checkpoint", default="best", help="best | furthest | final | interrupted | a .zip file")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:                     # argparse: --help or bad arguments
        return 0 if exc.code == 0 else 2

    from racing.env import RaceEnvCore, evaluate

    from .policy import as_policy, load_run
    from .reference import is_success, reference_lap_time

    try:
        run = load_run(args.run, args.checkpoint, device=args.device)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    t_ref = run.reference_lap
    if t_ref is None:
        t_ref = reference_lap_time(run.track, run.params, run.env_cfg)
    core = RaceEnvCore(run.track, run.params, 1, run.env_cfg)
    res = evaluate(core, as_policy(run.model))
    ok = is_success(res, t_ref)
    print(f"run        {run.name} ({run.train_cfg.track}), checkpoint {run.checkpoint.name}")
    print(f"lap1       {_fmt(res.lap1, res.lap1_valid)}   standing start")
    print(f"lap2       {_fmt(res.lap2, res.lap2_valid)}   flying lap")
    print(f"distance   {res.distance_m:.2f} m")
    print(f"reference  {t_ref:.2f} s")
    print(f"reason     {res.reason}")
    print(f"verdict    {'successful' if ok else 'NOT successful'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Training callbacks: end-of-episode metrics, periodic checkpoints, lap evaluation and best.zip (design D8)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from racing.env import EnvConfig, EvalResult, RaceEnvCore, evaluate
from racing.env.core import ACTION_DIM
from racing.physics import CarParams
from racing.track import Track

from .policy import as_policy
from .reference import is_success

END_REASONS = ("off", "spin", "stop", "time")


# --- best result ---

def best_key(result: EvalResult) -> tuple[int, float]:
    """Smaller is better: (0, lap2) with a valid flying lap, (1, lap1) with only a valid standing lap, else (2, inf)."""
    if result.lap2_valid and result.lap2 is not None:
        return (0, float(result.lap2))
    if result.lap1_valid and result.lap1 is not None:
        return (1, float(result.lap1))
    return (2, math.inf)


def is_better(result: EvalResult, best: tuple[int, float] | None) -> bool:
    """The result replaces the best one so far (any result replaces none)."""
    return best is None or best_key(result) < best


def _lap(t: float | None) -> float:
    return float("nan") if t is None else float(t)


# --- callbacks ---

class MetricsCallback(BaseCallback):
    """Shares of end reasons, valid lap times and pedal use of the cars, logged once per rollout.

    ``actions/throttle_on`` and ``actions/brake_on`` are the shares of sampled actions (before
    clipping) with the pedal > 0 and < 0 (design D8, D14); a brake share near zero means the
    agent stopped exploring the brake.
    """

    def __init__(self) -> None:
        super().__init__()
        self._clear()

    def _clear(self) -> None:
        self.reasons = dict.fromkeys(END_REASONS, 0)
        self.laps: list[float] = []
        self.pedal_on = np.zeros(2)
        self.n_actions = 0

    def _on_step(self) -> bool:
        actions = self.locals.get("actions")
        if actions is not None and np.ndim(actions) == 2 and np.shape(actions)[1] == ACTION_DIM:
            pedal = np.asarray(actions)[:, 1]
            self.pedal_on += (np.count_nonzero(pedal > 0), np.count_nonzero(pedal < 0))
            self.n_actions += len(pedal)
        for info in self.locals["infos"]:
            if info:
                r = info.get("reason")
                if r is not None:
                    self.reasons[r] += 1
                if info.get("lap_valid"):
                    self.laps.append(info["lap_time"])
        return True

    def _on_rollout_end(self) -> None:
        total = sum(self.reasons.values())
        if total:
            for r, c in self.reasons.items():
                self.logger.record(f"episodes/reason_{r}", c / total)
            self.logger.record("episodes/count", total)
        self.logger.record("laps/count", len(self.laps))
        if self.laps:
            self.logger.record("laps/valid_time_mean", float(np.mean(self.laps)))
            self.logger.record("laps/valid_time_min", float(np.min(self.laps)))
        if self.n_actions:
            self.logger.record("actions/throttle_on", self.pedal_on[0] / self.n_actions)
            self.logger.record("actions/brake_on", self.pedal_on[1] / self.n_actions)
        self._clear()


class PeriodicCheckpoint(BaseCallback):
    """``checkpoints/step_<n>.zip`` every ``every`` car steps."""

    def __init__(self, folder: Path, every: int) -> None:
        super().__init__()
        self.folder = Path(folder)
        self.every = int(every)
        self.next = self.every

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.model.save(self.folder / f"step_{self.num_timesteps}.zip")
            while self.next <= self.num_timesteps:
                self.next += self.every
        return True


class LapEvalCallback(BaseCallback):
    """Deterministic lap evaluation every ``every`` car steps; keeps ``best.zip`` and ``best.json``."""

    def __init__(
        self, run_dir: Path, every: int, track: Track, car: CarParams, env_cfg: EnvConfig, t_ref: float,
    ) -> None:
        super().__init__()
        self.run_dir = Path(run_dir)
        self.every = int(every)
        self.next = self.every
        self.core = RaceEnvCore(track, car, 1, env_cfg)
        self.t_ref = t_ref
        self.best: tuple[int, float] | None = None
        self.best_distance_m: float | None = None
        self.last_eval_step: int | None = None
        self.last: EvalResult | None = None

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next:
            self.evaluate_now()
            while self.next <= self.num_timesteps:
                self.next += self.every
        return True

    def evaluate_now(self) -> EvalResult:
        res = evaluate(self.core, as_policy(self.model))
        self.last, self.last_eval_step = res, self.num_timesteps
        success = is_success(res, self.t_ref)
        rec = self.logger.record
        rec("eval/lap1", _lap(res.lap1))
        rec("eval/lap2", _lap(res.lap2))
        rec("eval/valid", float(res.lap2_valid))
        rec("eval/reason", res.reason)
        rec("eval/success", float(success))
        if self.best_distance_m is None or res.distance_m > self.best_distance_m:
            self.best_distance_m = res.distance_m
            self.model.save(self.run_dir / "furthest.zip")
            record = {"step": self.num_timesteps, "distance_m": res.distance_m, "reason": res.reason}
            (self.run_dir / "furthest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        rec("eval/distance_m", res.distance_m)
        rec("eval/best_distance_m", self.best_distance_m)
        # Multiple evaluations can fall within one rollout.
        self.logger.dump(self.num_timesteps)
        if is_better(res, self.best):
            self.best = best_key(res)
            self.model.save(self.run_dir / "best.zip")
            info = {
                "step": self.num_timesteps, "lap1": res.lap1, "lap1_valid": res.lap1_valid,
                "lap2": res.lap2, "valid": res.lap2_valid, "reason": res.reason, "success": success,
            }
            (self.run_dir / "best.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        if self.verbose:
            print(
                f"eval @ {self.num_timesteps}: lap1 {_lap(res.lap1):.3f}, lap2 {_lap(res.lap2):.3f} "
                f"(valid {res.lap2_valid}), reason {res.reason}, success {success}, "
                f"distance_m {res.distance_m:.3f}, best_distance_m {self.best_distance_m:.3f}"
            )
        return res

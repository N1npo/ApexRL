"""Training config: one immutable dataclass, track registry, JSON and device (design D2, D6, D7).

The config is plain data (strings, numbers, tuples), so workers receive it over a Pipe
and build the track themselves by name, and ``config.json`` of a run does not depend on
pickle.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from racing.env import EnvConfig
from racing.physics import CarParams
from racing.track import Track, circle, stadium, technical

TRACKS: dict[str, Callable[[], Track]] = {
    "technical": technical,
    "stadium": stadium,
    "circle": circle,
}
ALGOS = ("ppo", "sac")          # sac is reserved: valid in the config, not implemented
DEVICES = ("auto", "cpu", "cuda")
MODES = ("inproc", "workers")


def make_track_by_name(name: str) -> Track:
    """The track of the registry by name."""
    try:
        return TRACKS[name]()
    except KeyError:
        raise ValueError(f"track must be one of {sorted(TRACKS)}, got {name!r}") from None


@dataclass(frozen=True)
class TrainConfig:
    # --- task ---
    track: str = "technical"
    algo: str = "ppo"
    device: str = "auto"                # auto | cpu | cuda (design D7)

    # --- vector environment (design D3, D4) ---
    n_procs: int = 5                    # M, batches (worker processes in mode "workers")
    n_cars: int = 512                   # N, cars per batch
    mode: str = "workers"               # inproc | workers
    torch_threads: int | None = None    # None: max(1, cpu_count // 2 - M)

    # --- PPO (design D6) ---
    n_steps: int = 64
    batch_size: int = 16_384
    n_epochs: int = 5
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    net_arch: tuple[int, ...] = (256, 256)
    log_std_init: float = -0.5

    # --- budget, checkpoints, evaluation (car steps) ---
    total_steps: int = 30_000_000
    checkpoint_every: int = 2_000_000
    eval_every: int = 3_000_000
    seed: int = 0

    # --- run folder (design D8) ---
    name: str | None = None             # None: YYYYMMDD-HHMMSS-<track>
    runs_dir: str = "runs"

    mirror: bool = False                # random reflection for each training episode

    def __post_init__(self) -> None:
        if not isinstance(self.mirror, bool):
            raise ValueError(f"mirror must be a bool, got {self.mirror!r}")
        if self.track not in TRACKS:
            raise ValueError(f"track must be one of {sorted(TRACKS)}, got {self.track!r}")
        if self.algo not in ALGOS:
            raise ValueError(f"algo must be one of {ALGOS}, got {self.algo!r}")
        if self.device not in DEVICES:
            raise ValueError(f"device must be one of {DEVICES}, got {self.device!r}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        ints = (
            ("n_procs", "M"), ("n_cars", "N"), ("n_steps", None), ("batch_size", None), ("n_epochs", None),
            ("total_steps", None), ("checkpoint_every", None), ("eval_every", None),
        )
        for name, alias in ints:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                label = f"{name} ({alias})" if alias else name
                raise ValueError(f"{label} must be an int >= 1, got {v!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"seed must be an int >= 0, got {self.seed!r}")
        if self.torch_threads is not None and (
            isinstance(self.torch_threads, bool) or not isinstance(self.torch_threads, int) or self.torch_threads < 1
        ):
            raise ValueError(f"torch_threads must be an int >= 1 or None, got {self.torch_threads!r}")
        for name in ("gamma", "gae_lambda"):
            v = getattr(self, name)
            if not 0.0 < v < 1.0 and not (name == "gae_lambda" and v == 1.0):
                raise ValueError(f"{name} must be in (0, 1), got {v!r}")
        for name in ("learning_rate", "clip_range", "max_grad_norm"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} must be > 0, got {v!r}")
        for name in ("ent_coef", "vf_coef"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be >= 0, got {v!r}")
        if not math.isfinite(self.log_std_init):
            raise ValueError(f"log_std_init must be finite, got {self.log_std_init!r}")
        object.__setattr__(self, "net_arch", tuple(int(v) for v in self.net_arch))
        if not self.net_arch or any(v < 1 for v in self.net_arch):
            raise ValueError(f"net_arch must be a non-empty tuple of ints >= 1, got {self.net_arch!r}")
        rollout = self.num_envs * self.n_steps
        if self.batch_size > rollout:
            raise ValueError(
                f"batch_size must be <= M*N*n_steps = {rollout}, got {self.batch_size!r}"
            )
        if self.name is not None and (not self.name or any(c in self.name for c in '\\/:*?"<>|')):
            raise ValueError(f"name must be a plain folder name, got {self.name!r}")

    @property
    def num_envs(self) -> int:
        """M * N, cars seen by the learning library."""
        return self.n_procs * self.n_cars


def resolve_device(device: str) -> str:
    """``auto`` -> ``cuda`` if available, else ``cpu``; explicit ``cuda`` without CUDA is an error (design D7)."""
    import torch

    if device not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}, got {device!r}")
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' requested, but CUDA is not available (install the CUDA build of torch)")
    return device


# --- JSON ---

def config_dict(train: TrainConfig, env: EnvConfig, car: CarParams, **extra: Any) -> dict:
    """``{"train": ..., "env": ..., "car": ..., **extra}`` with plain JSON values."""
    return {
        "train": dataclasses.asdict(train),
        "env": dataclasses.asdict(env),
        "car": dataclasses.asdict(car),
        **extra,
    }


def from_dict(d: dict) -> tuple[TrainConfig, EnvConfig, CarParams]:
    """Configs from :func:`config_dict`; lists become tuples again.

    An env config without ``brake_gain`` (saved before add-brake-gain) loads with 1.0, not
    with the current default, so old runs are evaluated and watched as before.
    """
    train = dict(d["train"])
    train["net_arch"] = tuple(train["net_arch"])
    env = dict(d["env"])
    env["render_size"] = tuple(env["render_size"])
    env.setdefault("brake_gain", 1.0)   # runs saved before add-brake-gain: brake = -pedal (design D4)
    return TrainConfig(**train), EnvConfig(**env), CarParams(**d["car"])


def to_json(train: TrainConfig, env: EnvConfig, car: CarParams, **extra: Any) -> str:
    return json.dumps(config_dict(train, env, car, **extra), indent=2, ensure_ascii=False)


def from_json(text: str) -> tuple[TrainConfig, EnvConfig, CarParams]:
    return from_dict(json.loads(text))


def resume_config(checkpoint: Path) -> tuple[TrainConfig, EnvConfig, CarParams]:
    """Read the config paired with a run-level or periodic checkpoint."""
    checkpoint = checkpoint.resolve()
    if checkpoint.suffix.lower() != ".zip" or not checkpoint.is_file():
        raise ValueError(f"Expected a checkpoint .zip file: {checkpoint}")
    source = checkpoint.parent
    if source.name == "checkpoints" and not (source / "config.json").is_file():
        source = source.parent
    config = source / "config.json"
    try:
        return from_json(config.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"Cannot read resume config {config}: {exc}") from exc

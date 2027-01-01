"""Ordered slots. None denotes the optional driver. Browsing never loads weights."""

from dataclasses import dataclass
from pathlib import Path

from racing.env import EnvConfig
from racing.env.observe import obs_dim
from racing.physics import CarParams

from .catalog import catalog


@dataclass(frozen=True)
class Slot:
    run: str
    path: Path


@dataclass(frozen=True)
class Setup:
    track: str
    cfg: EnvConfig
    params: CarParams


def valid(slots):
    return 2 <= len(slots) <= 4 and slots.count(None) <= 1


def inspect_slots(root, slots):
    from racing.train.config import from_json

    if not valid(slots):
        raise ValueError("2–4")
    files, _ = catalog(root)
    setups = []
    first = None
    for number, slot in enumerate(slots, 1):
        if slot is None:
            setups.append(None)
            continue
        try:
            if slot.path not in files.get(slot.run, ()):
                raise FileNotFoundError(slot.path)
            train, cfg, params = from_json((root / slot.run / "config.json").read_text(encoding="utf8"))
            if train.algo != "ppo":
                raise ValueError("PPO")
            if cfg.dt != 0.001:
                raise ValueError(f"dt = {cfg.dt} ≠ 0.001")
            if 2000 % cfg.k or first and first.cfg.k != cfg.k:
                raise ValueError(f"k = {cfg.k}")
            if first and first.params != params:
                raise ValueError("CarParams")
            setup = Setup(train.track, cfg, params)
            first = first or setup
            setups.append(setup)
        except Exception as exc:
            raise ValueError(f"#{number} {slot.path.name} — {exc}") from None
    return setups


def differences(setups, track):
    agents = [s for s in setups if s]
    keys = ("steer_rate", "brake_gain", "n_points", "horizon", "edge_scale_min",
            "r_scale", "spin_angle", "stop_speed", "stop_time")
    fields = [key for key in keys if len({getattr(s.cfg, key) for s in agents}) > 1]
    if any(s.track != track for s in agents):
        fields.insert(0, "track")
    return fields


def load_grid(root, slots, track, expected):
    from racing.train.config import make_track_by_name
    from racing.train.policy import as_policy, load_ppo

    setups = inspect_slots(root, slots)
    policies = []
    for number, (slot, setup, before) in enumerate(zip(slots, setups, expected, strict=True), 1):
        if slot is None:
            policies.append(None)
            continue
        try:
            if setup != before:
                raise ValueError("config.json changed")
            model = load_ppo(slot.path)
            for name, space, dim in (("observation", model.observation_space, obs_dim(setup.cfg.n_points)),
                                     ("action", model.action_space, 2)):
                if space.shape != (dim,):
                    raise ValueError(f"{name} {space.shape} ≠ ({dim},)")
            policies.append(as_policy(model))
            del model
        except Exception as exc:
            policies.clear()
            model = None
            raise ValueError(f"#{number} {slot.path.name} — {exc}") from None
    return make_track_by_name(track), next(s.params for s in setups if s), policies

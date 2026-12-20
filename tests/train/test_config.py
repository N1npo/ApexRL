"""Training config: defaults, validation by field name, JSON round trip, device (spec rl-training)."""

import dataclasses

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

import torch  # noqa: E402

from racing.env import EnvConfig  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.train.config import (  # noqa: E402
    TRACKS, TrainConfig, config_dict, from_dict, from_json, make_track_by_name, resolve_device, to_json,
)


def test_defaults():
    c = TrainConfig()
    assert c.track == "technical"
    assert c.algo == "ppo"
    assert c.device == "auto"
    assert c.n_procs == 5
    assert c.n_cars == 512
    assert c.gamma == 0.995
    assert c.mode == "workers"
    # the rest of the table of design D6
    assert c.n_steps == 64
    assert c.batch_size == 16_384
    assert c.n_epochs == 5
    assert c.learning_rate == 3e-4
    assert c.gae_lambda == 0.95
    assert c.clip_range == 0.2
    assert c.ent_coef == 0.0
    assert c.vf_coef == 0.5
    assert c.max_grad_norm == 0.5
    assert c.net_arch == (256, 256)
    assert c.log_std_init == -0.5
    assert c.total_steps == 30_000_000
    assert c.checkpoint_every == 2_000_000
    assert c.eval_every == 3_000_000
    assert c.seed == 0
    assert c.num_envs == 5 * 512


def test_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        TrainConfig().n_cars = 3


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"n_cars": 0}, "n_cars"),
        ({"n_procs": 0}, "n_procs"),
        ({"algo": "dqn"}, "algo"),
        ({"track": "moon"}, "track"),
        ({"gamma": 0.0}, "gamma"),
        ({"gamma": 1.0}, "gamma"),
        ({"gamma": 1.5}, "gamma"),
        ({"n_procs": 1, "n_cars": 8, "n_steps": 4, "batch_size": 64}, "batch_size"),
        ({"device": "tpu"}, "device"),
        ({"mode": "threads"}, "mode"),
        ({"total_steps": 0}, "total_steps"),
        ({"eval_every": 0}, "eval_every"),
    ],
)
def test_invalid_names_field(kwargs, field):
    with pytest.raises(ValueError, match=field):
        TrainConfig(**kwargs)


def test_sac_is_a_valid_config_value():
    assert TrainConfig(algo="sac").algo == "sac"


def test_track_registry():
    assert set(TRACKS) == {"technical", "stadium", "circle"}
    t = make_track_by_name("circle")
    assert t.L > 0


def test_json_round_trip():
    train = TrainConfig(n_procs=2, n_cars=16, n_steps=32, batch_size=128, seed=7, name="x", track="circle")
    env = EnvConfig(render_size=(200, 100), time_limit=60.0)
    car = CarParams(m=1250.0)
    text = to_json(train, env, car, device="cpu", reference_lap=12.5)
    train2, env2, car2 = from_json(text)
    assert train2 == train
    assert env2 == env
    assert isinstance(env2.render_size, tuple)
    assert isinstance(train2.net_arch, tuple)
    assert car2 == car


def test_resolve_device_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    assert resolve_device("cpu") == "cpu"
    with pytest.raises(RuntimeError, match="cuda"):
        resolve_device("cuda")


def test_resolve_device_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"
    assert resolve_device("cuda") == "cuda"


def test_old_config_without_brake_gain_loads_with_one():
    """Runs saved before add-brake-gain keep brake = -pedal (design D4)."""
    d = config_dict(TrainConfig(), EnvConfig(time_limit=60.0, n_points=12), CarParams())
    del d["env"]["brake_gain"]
    _, env, _ = from_dict(d)
    assert env.brake_gain == 1.0
    assert env.time_limit == 60.0 and env.n_points == 12


def test_brake_gain_round_trip():
    text = to_json(TrainConfig(), EnvConfig(brake_gain=0.4), CarParams())
    assert from_json(text)[1].brake_gain == 0.4

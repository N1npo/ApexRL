"""Training command line: arguments -> (TrainConfig, EnvConfig), invalid values name the field."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.env import EnvConfig  # noqa: E402
from racing.train.__main__ import config_from_args, main  # noqa: E402
from racing.train.config import TrainConfig  # noqa: E402


def test_defaults():
    assert config_from_args([])[0] == TrainConfig()


def test_flags():
    c, _ = config_from_args([
        "--name", "x", "--track", "circle", "--device", "cpu", "--steps", "20000", "--procs", "2",
        "--cars", "64", "--seed", "3", "--mode", "inproc", "--runs-dir", "out",
    ])
    assert c == TrainConfig(
        name="x", track="circle", device="cpu", total_steps=20000, n_procs=2, n_cars=64, seed=3,
        mode="inproc", runs_dir="out", batch_size=2 * 64 * 64,     # lowered to one rollout
    )


def test_zero_cars_names_field(capsys):
    with pytest.raises(ValueError, match="n_cars"):
        config_from_args(["--cars", "0"])
    assert main(["--cars", "0"]) == 2
    assert "n_cars" in capsys.readouterr().err


def test_ppo_flags():
    c, _ = config_from_args(["--lr", "1e-3", "--ent-coef", "0.01", "--epochs", "8", "--batch-size", "8192"])
    assert c == TrainConfig(learning_rate=1e-3, ent_coef=0.01, n_epochs=8, batch_size=8192)


def test_explicit_batch_size_is_not_lowered():
    with pytest.raises(ValueError, match="batch_size"):
        config_from_args(["--procs", "1", "--cars", "8", "--batch-size", "100000"])


def test_brake_gain_flag_reaches_train(monkeypatch):
    cfg, env = config_from_args(["--brake-gain", "0.3"])
    assert env == EnvConfig(brake_gain=0.3) and cfg == TrainConfig()
    seen = {}

    def fake_train(cfg, env_cfg=None, **kw):
        seen["env_cfg"] = env_cfg
        return "runs/x"

    monkeypatch.setattr("racing.train.run.train", fake_train)
    assert main(["--brake-gain", "0.3"]) == 0
    assert seen["env_cfg"].brake_gain == 0.3


def test_brake_gain_default():
    _, env = config_from_args([])
    assert env == EnvConfig() and env.brake_gain == EnvConfig().brake_gain


def test_invalid_brake_gain_before_run_folder(tmp_path, capsys):
    runs = tmp_path / "runs"
    assert main(["--brake-gain", "0", "--runs-dir", str(runs), "--name", "x"]) == 2
    assert "brake_gain" in capsys.readouterr().err
    assert not runs.exists()

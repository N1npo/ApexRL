"""Training command line: arguments -> TrainConfig, invalid values name the field."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.train.__main__ import config_from_args, main  # noqa: E402
from racing.train.config import TrainConfig  # noqa: E402


def test_defaults():
    assert config_from_args([]) == TrainConfig()


def test_flags():
    c = config_from_args([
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
    c = config_from_args(["--lr", "1e-3", "--ent-coef", "0.01", "--epochs", "8", "--batch-size", "8192"])
    assert c == TrainConfig(learning_rate=1e-3, ent_coef=0.01, n_epochs=8, batch_size=8192)


def test_explicit_batch_size_is_not_lowered():
    with pytest.raises(ValueError, match="batch_size"):
        config_from_args(["--procs", "1", "--cars", "8", "--batch-size", "100000"])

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


def test_resume_cli(smoke_run, tmp_path, capsys):
    import json
    from racing.train.eval import main as evaluate
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    src = smoke_run / "checkpoints" / "final.zip"
    original = src.read_bytes()
    args = ["--resume", str(src), "--steps", "512", "--runs-dir", str(tmp_path), "--name", "next"]
    dest = tmp_path / "next"
    assert main(args + ["--brake-gain", "0.9"]) == 2
    assert "brake_gain" in capsys.readouterr().err
    assert not dest.exists()
    assert main(args + ["--mirror"]) == 0
    data = json.loads((dest / "config.json").read_text(encoding="utf-8"))
    assert data["train"]["mirror"] is True
    resumed = ["--resume", str(dest / "furthest.zip")]
    assert config_from_args(resumed)[0].mirror
    assert not config_from_args(resumed + ["--no-mirror"])[0].mirror
    assert data["resume"]["step"] == 2048
    assert data["train"]["total_steps"] == 512
    assert src.read_bytes() == original
    record = json.loads((dest / "furthest.json").read_text(encoding="utf-8"))
    events = EventAccumulator(str(dest / "tb")).Reload()
    for tag in ("eval/distance_m", "eval/best_distance_m"):
        event = events.Scalars(tag)[-1]
        assert event.step == 512
        assert event.value == pytest.approx(record["distance_m"])
    capsys.readouterr()
    assert evaluate([str(dest), "--checkpoint", "furthest"]) == 1
    assert f"{record['distance_m']:.2f} m" in capsys.readouterr().out


def test_resume_missing_file(tmp_path, capsys):
    assert main(["--resume", str(tmp_path / "missing.zip")]) == 2
    assert "missing.zip" in capsys.readouterr().err

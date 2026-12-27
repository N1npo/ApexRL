"""Smoke training run: run folder, metrics log, busy name, reserved SAC, Ctrl+C (spec rl-training)."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from racing.train.run import train  # noqa: E402
from tests.train.smoke import ENV_CFG, smoke_config  # noqa: E402


def _scalars(tb_dir):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    acc = EventAccumulator(str(tb_dir))
    acc.Reload()
    return {tag: [e.value for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


@pytest.fixture(scope="module")
def run_dir(smoke_run):
    return smoke_run


def test_run_folder(run_dir):
    assert run_dir.name == "smoke"
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["device"] == "cpu"
    assert cfg["train"]["n_cars"] == 8
    assert cfg["env"]["eval_time_limit"] == ENV_CFG.eval_time_limit
    assert "m" in cfg["car"]
    assert cfg["reference_lap"] > 0
    assert set(cfg["versions"]) >= {"apexrl", "python", "torch", "sb3", "numpy"}
    ckpt = run_dir / "checkpoints"
    assert sorted(p.name for p in ckpt.glob("step_*.zip")) == ["step_1024.zip", "step_2048.zip"]
    assert (ckpt / "final.zip").is_file()
    assert (run_dir / "best.zip").is_file()
    best = json.loads((run_dir / "best.json").read_text(encoding="utf-8"))
    assert {"step", "lap1", "lap2", "valid", "reason"} <= set(best)
    assert any((run_dir / "tb").iterdir())


def test_metrics_log(run_dir):
    s = _scalars(run_dir / "tb")
    reasons = [f"episodes/reason_{r}" for r in ("off", "spin", "stop", "time")]
    for tag in reasons:
        assert tag in s, tag
    for values in zip(*(s[t] for t in reasons)):
        assert sum(values) == pytest.approx(1.0)
    assert "eval/lap2" in s and "eval/lap1" in s
    assert "rollout/ep_rew_mean" in s
    for tag in ("actions/brake_on", "actions/throttle_on"):
        assert tag in s and all(0.0 <= v <= 1.0 for v in s[tag]), tag


def test_busy_name_changes_nothing(run_dir):
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in run_dir.rglob("*")}
    with pytest.raises(FileExistsError):
        train(smoke_config(run_dir.parent), ENV_CFG)
    after = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in run_dir.rglob("*")}
    assert after == before


def test_sac_not_implemented(tmp_path):
    with pytest.raises(NotImplementedError):
        train(smoke_config(tmp_path, algo="sac"), ENV_CFG)
    assert not (tmp_path / "smoke").exists()


class _Interrupt(BaseCallback):
    def __init__(self, at: int) -> None:
        super().__init__()
        self.at = at

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.at:
            raise KeyboardInterrupt
        return True


def test_ctrl_c_saves_checkpoint(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        train(smoke_config(tmp_path, name="cut"), ENV_CFG, callbacks=[_Interrupt(600)])
    assert (tmp_path / "cut" / "checkpoints" / "interrupted.zip").is_file()
    assert not (tmp_path / "cut" / "checkpoints" / "final.zip").exists()


def test_early_stop(tmp_path):
    from stable_baselines3 import PPO
    (tmp_path / "stop").touch()
    run = train(smoke_config(tmp_path), ENV_CFG, control_dir=tmp_path)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["phase"] == "stopped" and state["step"] == 0
    assert PPO.load(run / "checkpoints/interrupted.zip").num_timesteps == 0


def test_late_stop(tmp_path, monkeypatch):
    from racing.train.control import Control
    send = Control.send
    def late(self, phase, **fields):
        if phase == "evaluating":
            (tmp_path / "stop").touch()
        send(self, phase, **fields)
    monkeypatch.setattr(Control,"send",late)
    train(smoke_config(tmp_path,total_steps=512), ENV_CFG, control_dir=tmp_path)
    assert json.loads((tmp_path / "state.json").read_text())["phase"] == "finished"


def test_failed_publication(tmp_path):
    from racing.train.control import publish
    class Broken:
        def save(self,path):
            path.write_bytes(b"partial")
            raise OSError
    path = tmp_path / "final.zip"
    path.write_bytes(b"previous")
    with pytest.raises(OSError):
        publish(Broken(),path)
    assert path.read_bytes() == b"previous"
    assert not path.with_suffix(".pending.zip").exists()

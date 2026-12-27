"""Resume a real PPO checkpoint into an independent training stage."""

import json
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402

from racing.physics import CarParams  # noqa: E402
from racing.train.run import train  # noqa: E402
from tests.train.smoke import ENV_CFG, make_old_run, smoke_config  # noqa: E402


class _CheckStart(BaseCallback):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def _on_training_start(self):
        assert self.model.num_timesteps == 0
        assert self.model.get_env() is not None
        torch.testing.assert_close(self.model.get_parameters(), self.source.get_parameters())

    def _on_step(self):
        assert self.num_timesteps == self.n_calls * self.model.n_envs
        return True


@pytest.mark.parametrize("filename", ["checkpoints/final.zip", "best.zip"])
def test_resume(smoke_run, tmp_path, filename):
    checkpoint = smoke_run / filename
    source = PPO.load(checkpoint, device="cpu")
    assert source.policy.optimizer.state
    callback = _CheckStart(source)
    cfg = smoke_config(tmp_path, name="next", total_steps=512, checkpoint_every=512, eval_every=512)
    run = train(cfg, ENV_CFG, callbacks=[callback], resume_from=checkpoint)
    data = json.loads((run / "config.json").read_text(encoding="utf-8"))
    assert data["resume"] == {"checkpoint": str(checkpoint.resolve()), "step": source.num_timesteps}
    assert callback.n_calls == cfg.n_steps
    assert (run / "checkpoints/step_512.zip").is_file()
    final = PPO.load(run / "checkpoints/final.zip", device="cpu")
    assert final.num_timesteps == 512
    assert final._n_updates == source._n_updates + cfg.n_epochs


@pytest.mark.parametrize("key", ["gamma", "time_limit", "m"])
def test_incompatible(smoke_run, tmp_path, key):
    cfg = smoke_config(tmp_path, **({"gamma": 0.9} if key == "gamma" else {}))
    env = replace(ENV_CFG, time_limit=6.0) if key == "time_limit" else ENV_CFG
    car = CarParams()
    if key == "m":
        car = replace(car, m=car.m + 1)
    with pytest.raises(ValueError, match=key):
        train(cfg, env, car, resume_from=smoke_run / "best.zip")
    assert not (tmp_path / "smoke").exists()


def test_old_action_space(smoke_run, tmp_path):
    old = make_old_run(smoke_run, tmp_path / "old")
    with pytest.raises(ValueError, match="checkpoint"):
        train(smoke_config(tmp_path), ENV_CFG, resume_from=old / "best.zip")
    assert not (tmp_path / "smoke").exists()


def test_controlled_budget(smoke_run, tmp_path):
    cfg = smoke_config(tmp_path, name="next", total_steps=513)
    checkpoint = smoke_run / "checkpoints/final.zip"
    before = checkpoint.read_bytes()
    train(cfg, ENV_CFG, callbacks=[_CheckStart(PPO.load(checkpoint, device="cpu"))],
          resume_from=checkpoint, control_dir=tmp_path)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["budget"] == 513 and state["step"] == 1024
    assert state["phase"] == "finished" and checkpoint.read_bytes() == before

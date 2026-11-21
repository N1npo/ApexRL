"""Loading a run's checkpoint and the deterministic policy function (spec rl-training «Загрузка политики»)."""

import shutil

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.physics import CarParams  # noqa: E402
from racing.track import technical  # noqa: E402
from racing.train.policy import as_policy, load_run  # noqa: E402
from tests.train.smoke import ENV_CFG, make_old_run  # noqa: E402


def test_load_restores_configs(smoke_run):
    run = load_run(smoke_run, "best", device="cpu")
    assert run.checkpoint == smoke_run / "best.zip"
    assert run.params == CarParams()
    assert run.env_cfg == ENV_CFG
    assert isinstance(run.env_cfg.render_size, tuple)
    ref = technical()
    assert run.track.L == ref.L
    np.testing.assert_array_equal(run.track.x, ref.x)
    assert str(run.model.device) == "cpu"
    assert run.reference_lap > 0


def test_policy_is_deterministic(smoke_run):
    run = load_run(smoke_run, device="cpu")
    policy = as_policy(run.model)
    obs = np.random.default_rng(0).normal(size=(1, 98)).astype(np.float32) * 3.0
    a = policy(obs)
    assert a.shape == (1, 2)
    assert np.all(a >= -1.0) and np.all(a <= 1.0)
    np.testing.assert_array_equal(policy(obs), a)


def test_without_best_falls_back_to_final(smoke_run, tmp_path):
    copy = tmp_path / "run"
    shutil.copytree(smoke_run, copy)
    (copy / "best.zip").unlink()
    with pytest.warns(UserWarning, match="final.zip"):
        run = load_run(copy, "best", device="cpu")
    assert run.checkpoint == copy / "checkpoints" / "final.zip"


def test_missing_folder():
    with pytest.raises(FileNotFoundError):
        load_run("no/such/run")


def test_old_three_action_checkpoint_rejected(smoke_run, tmp_path):
    old = make_old_run(smoke_run, tmp_path / "old")
    with pytest.raises(ValueError, match="3 actions.*steer, pedal"):
        load_run(old)


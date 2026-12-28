"""A short PPO run and checkpoint evaluation need no graphical resources."""

import pygame
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.train.eval import main  # noqa: E402
from racing.train.run import train  # noqa: E402
from tests.train.smoke import ENV_CFG, smoke_config  # noqa: E402


def test_headless_training_and_evaluation(tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("Headless training or evaluation attempted to open a display or load an image")

    monkeypatch.setattr(pygame.display, "set_mode", forbidden)
    monkeypatch.setattr(pygame.image, "load", forbidden)
    cfg = smoke_config(tmp_path, total_steps=512, checkpoint_every=512, eval_every=512)
    run = train(cfg, ENV_CFG)
    capsys.readouterr()
    # A smoke policy cannot finish two laps within the five-second evaluation.
    assert main([str(run), "--checkpoint", "final", "--device", "cpu"]) == 1
    output = capsys.readouterr().out
    for item in ("final.zip", "lap1", "lap2", "reason", "verdict"):
        assert item in output


def test_audio_forbidden_including_spawn(tmp_path):
    import os
    import subprocess
    import sys

    subprocess.run([sys.executable, "-m", "tests.train.audio_guard"], check=True,
                   env={**os.environ, "APPDATA": str(tmp_path), "APEXRL_TEST_AUDIO_DIR": str(tmp_path)}, timeout=180)
    assert len(list(tmp_path.glob("guard-*"))) >= 3
    assert not (tmp_path / "audio-attempt").exists()

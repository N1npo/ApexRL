"""Viewer command line without a display (spec agent-viewer «Запуск просмотра»)."""

import os
import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from tests.train.smoke import make_old_run  # noqa: E402


def _run(*args):
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy"}
    return subprocess.run(
        [sys.executable, "-m", "racing.train.watch", *map(str, args)], capture_output=True, text=True, env=env,
    )


def test_max_frames_exits_zero(smoke_run):
    r = _run(smoke_run, "--max-frames", 30, "--size", "320x240")
    assert r.returncode == 0, r.stderr


def test_missing_folder(tmp_path):
    r = _run(tmp_path / "nope", "--max-frames", 1)
    assert r.returncode != 0
    assert "not found" in r.stderr


def test_old_checkpoint_exit_2(smoke_run, tmp_path):
    r = _run(make_old_run(smoke_run, tmp_path / "old"), "--max-frames", 1)
    assert r.returncode == 2
    assert "retrain" in r.stderr

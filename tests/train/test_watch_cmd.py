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


@pytest.mark.parametrize("fps", [0, 60])
def test_presentation_waits_only_before_flip(monkeypatch, fps):
    from racing.train import watch

    calls = []
    now = 0.0

    def wait(seconds):
        nonlocal now
        calls.append("wait")
        now += seconds

    pacer = watch.FramePacer
    monkeypatch.setattr(watch, "FramePacer", lambda *a, **kw: pacer(*a, clock=lambda: now, **kw))
    monkeypatch.setattr(watch, "_wait", wait)
    monkeypatch.setattr(watch.pygame.display, "flip", lambda: calls.append("flip"))
    present, limit = watch._presentation(fps)
    assert limit is None
    present()
    now += 0.004
    present()
    assert calls == (["flip", "wait", "flip"] if fps else ["flip", "flip"])
    assert now == pytest.approx(1 / fps if fps else 0.004)


def test_low_fps_close_interrupts_wait(monkeypatch):
    from racing.train import watch

    sleeps = []
    monkeypatch.setattr(watch.time, "sleep", sleeps.append)
    monkeypatch.setattr(watch.pygame.event, "peek", lambda kind: kind == watch.pygame.QUIT)
    with pytest.raises(watch._WindowClosed):
        watch._wait(1.0)
    assert sleeps == [0.05]


@pytest.mark.parametrize("enabled,volume", [(False, 50), (True, 0)])
def test_muted_watch(smoke_run, monkeypatch, enabled, volume):
    import pygame
    from racing import preferences
    from racing.train import watch

    monkeypatch.setattr(preferences, "read", lambda: dict(engine_enabled=enabled, engine_volume=volume,
                                                          language="en"))
    monkeypatch.setattr(pygame.mixer, "init", lambda *a, **k: pytest.fail("opened mixer"))
    monkeypatch.setattr(pygame, "init", lambda: pytest.fail("global init"))
    assert watch.main([str(smoke_run), "--size", "320x240", "--max-frames", "2"]) == 0

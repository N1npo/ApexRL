"""Run the real supervised CLI, then hand the saved policy to the viewer."""

import time

import pygame
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.launcher.app import load_demo
from racing.launcher.catalog import arguments
from racing.launcher.job import Job


def wait(job, stop=False):
    deadline = time.monotonic() + 180
    while not job.done and time.monotonic() < deadline:
        job.poll()
        if stop and job.state["step"] > 0:
            job.stop()
            job.stop()
        time.sleep(0.05)
    if not job.done:
        job.stop()
    assert job.done and job.result, list(job.log)[-20:]
    return job.result


def test_workers_resume_and_view(tmp_path, monkeypatch):
    from racing import preferences
    monkeypatch.setattr(preferences, "location", lambda: tmp_path / "settings.json")
    pygame.mixer.quit()
    root = tmp_path.resolve()
    args = arguments(root, "first", "10000000", "cpu")
    args.extend(
        ["--procs", "2", "--cars", "4", "--mode", "workers", "--batch-size", "256", "--track", "circle"]
    )
    first = Job(root / "first", args)
    interrupted = wait(first, stop=True)
    assert interrupted.name == "interrupted.zip"
    before = interrupted.read_bytes()
    second = Job(root / "second", arguments(root, "second", "513", "cpu", interrupted))
    final = wait(second)
    assert final.name == "final.zip" and second.state["step"] == 1024
    assert interrupted.read_bytes() == before
    watch, options, run = load_demo(final, 4.0)
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((1280, 720))
    options.max_frames = 3
    watch.watch(screen, options, run, 1.0, with_exit=True)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    watch.watch(screen, options, run, 1.0, with_exit=True)
    assert pygame.display.get_surface() is screen
    assert not pygame.mixer.get_init()

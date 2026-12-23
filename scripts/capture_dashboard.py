"""Capture both dashboard clients at reproducible simulation times on Technical."""
import os
import sys
from itertools import count
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pygame
from racing.physics import CarParams
from racing.render.app import ManualDriving
from racing.render.devices import Action, Command
from racing.track import technical
from racing.train.policy import as_policy, load_run
from racing.train.watch import AgentViewer

OUT = ROOT / "docs" / "design"


class Straight:
    def command(self, dt):
        return Command(1.0, 0.0, 0.0)

    def poll(self):
        return []


def capture():
    frames = count()
    manual = ManualDriving(technical(), CarParams(), pygame.Surface((1280, 720)), Straight(),
                           track_name="technical", wall_clock=lambda: next(frames) / 60)
    manual.run(180)
    pygame.image.save(manual.surface, OUT / "dashboard-manual.png")

    run = load_run(ROOT / "runs" / "mirror-scratch-05", "step_12001280.zip", device="cpu")
    now = 0.
    viewer = AgentViewer(run.track, run.params, run.env_cfg, as_policy(run.model), pygame.Surface((1600, 900)),
                         wall_clock=lambda: now, run_name=run.name, track_name=run.train_cfg.track,
                         checkpoint=run.checkpoint.name, reference=run.reference_lap)
    # Fast-forward physics only. Settle the camera at 60 Hz before taking the shot.
    for _ in range(round(84.5 / viewer.T)):
        viewer._tick()
    viewer._apply(Action.CAMERA)
    for _ in range(5):
        viewer._apply(Action.ZOOM_IN)
    for i in range(1, 151):
        now = i / 60
        viewer.frame()
    if viewer.reason:
        raise RuntimeError(viewer.reason)
    pygame.image.save(viewer.surface, OUT / "dashboard-hairpin.png")
    viewer._apply(Action.PAUSE)
    viewer._apply(Action.VIEW)
    for _ in range(7):
        viewer._apply(Action.ZOOM_IN)
    viewer.frame()
    pygame.image.save(viewer.surface, OUT / "dashboard-paused.png")


if __name__ == "__main__":
    pygame.init()
    try:
        capture()
    finally:
        pygame.quit()

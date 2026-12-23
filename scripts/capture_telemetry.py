"""Capture full 20-second telemetry windows on Technical with both clients."""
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


class Launch:
    def __init__(self):
        self.elapsed = 0.0

    def command(self, dt):
        self.elapsed += dt
        # Exercise both pedals on the start straight before the final launch.
        if self.elapsed > 18:
            return Command(1.0, 0.0, 0.0)
        phase = self.elapsed % 6
        throttle = max(0.0, .6 - .5 * abs(phase - 1.2))
        brake = max(0.0, .35 - .25 * abs(phase - 4.5))
        return Command(throttle, brake, 0.0)

    def poll(self):
        return []


def save(client, name):
    history = client.dashboard.telemetry
    if history is None:
        raise RuntimeError(f"{name}: missing telemetry")
    data = history.data
    if not len(data) or data[-1, 0] - data[0, 0] < 20.0 - 1e-9:
        raise RuntimeError(f"{name}: incomplete 20-second telemetry window")
    pygame.image.save(client.surface, OUT / f"telemetry-{name}.png")


def capture():
    frames = count()
    manual = ManualDriving(technical(), CarParams(), pygame.Surface((1280, 720)), Launch(),
                           track_name="technical", wall_clock=lambda: next(frames) / 60)
    manual.run(21 * 60)
    save(manual, "manual")

    run = load_run(ROOT / "runs" / "mirror-scratch-05", "step_12001280.zip", device="cpu")
    now = 0.0
    viewer = AgentViewer(run.track, run.params, run.env_cfg, as_policy(run.model), pygame.Surface((1600, 900)),
                         wall_clock=lambda: now, run_name=run.name, track_name=run.train_cfg.track,
                         checkpoint=run.checkpoint.name, reference=run.reference_lap)
    # Keep every policy tick, rendering only the approach to settle the second camera.
    for _ in range(round(84.5 / viewer.T)):
        viewer._tick()
        if viewer.reason:
            raise RuntimeError(viewer.reason)
    viewer._apply(Action.CAMERA)
    for i in range(1, 151):
        now = i / 60
        viewer.frame()
        if viewer.reason:
            raise RuntimeError(viewer.reason)
    save(viewer, "hairpin")

    # Inspect the same 1x hairpin frame at 4x without advancing the simulation.
    viewer._apply(Action.PAUSE)
    viewer._apply(Action.VIEW)
    while viewer.camera.zoom < viewer.rcfg.zoom_max:
        viewer._apply(Action.ZOOM_IN)
    viewer.frame()
    save(viewer, "paused")


if __name__ == "__main__":
    pygame.init()
    try:
        capture()
    finally:
        pygame.quit()

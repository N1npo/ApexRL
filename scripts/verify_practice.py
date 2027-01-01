"""Compare live CPU policies to the single viewer, without opening a window."""
from pathlib import Path
import sys

import pygame

from racing.train.policy import load_run, as_policy
from racing.train.watch import AgentViewer
from racing.practice import Practice
from racing.render.devices import Command


def compare(track, params, cfg, policy, demo_policy=None):
    pygame.font.init()
    demo = AgentViewer(track, params, cfg, demo_policy or policy, pygame.Surface((800, 600)))
    while len(demo.laps) < 2 and demo.ticks < cfg.eval_limit_ticks:
        demo._tick()
        assert not demo.reason, demo.reason
    assert len(demo.laps) == 2 and all(valid for _, valid in demo.laps)
    ref = [t for t, _ in demo.laps]
    print("demo", ref, demo.ticks, flush=True)
    for fps, policies in [(30, [policy, policy]), (60, [None, policy])]:
        race = Practice(track, params, policies, [cfg, cfg])
        laps = []
        for frame in range(round(demo.ticks * cfg.T * fps) + 2):
            if race.driver is not None:
                if frame in (80, 120):
                    race.toggle_assist()
                if frame == 160:
                    race.restore(0)
            race.frame(min(1 / fps, demo.ticks * cfg.T - frame / fps), Command(float(frame < 60), float(frame >= 60), .2))
            if race.laps[1] > len(laps):
                assert race.sessions[1].last_valid[0]
                laps.append(float(race.sessions[1].last_lap[0]))
            if len(laps) == 2:
                break
        errors = [abs(a - b) for a, b in zip(ref, laps, strict=True)]
        print(fps, laps, errors, flush=True)
        assert max(errors) <= .001


if __name__ == "__main__":
    path = Path(sys.argv[1]).resolve()
    run = load_run(path.parent, str(path))
    compare(run.track, run.params, run.env_cfg, as_policy(run.model))

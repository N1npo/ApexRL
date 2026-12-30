"""Real Windows flip intervals, with the clients' own clocks and presentation.

Run with python -m scripts.bench_night OUTPUT.json TRACK manual|agent.
For clients predating lighting omit --time-of-day. Use the same input and
checkpoints for each comparison. The timed client runs unpaused, at 1x.
"""
import argparse
import json
import math
import platform
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pygame

from racing.env import safe_speed_profile
from racing.physics import state as st
from racing.render import __main__ as manual
from racing.render.devices import Command
from racing.track import pose_at
from racing.train import watch
from scripts.preview_forest import rss

RUNS = {"technical": "mirror-scratch-05", "stadium": "stadium-gain", "circle": "circle-pedal-10m"}


def seed_marks(v, session):
    car = session.state.copy()
    strength = np.full(4, .55)
    for i, s in enumerate(np.linspace(0, v.track.L, 4001)):
        car[0, [st.X, st.Y, st.PSI]] = pose_at(v.track, s, .7 * math.sin(s * .04), 0.)
        v.tyre_marks.sample(car, (i - 4001) * .012, strength)
    v.tyre_marks.disconnect()


def driver(v):
    profile = safe_speed_profile(v.track, v.params, a_ref=9.5)
    v.assist = False

    def command(dt):
        # Same pursuit controller as scripts.runtime_input, sampled on the live clock.
        s = v.session.s[0]
        car = v.session.state[0]
        speed = car[st.VX]
        ahead = min(25., max(10., speed * .46))
        x, y, _ = pose_at(v.track, s + ahead, 0., 0.)
        angle = math.atan2(y - car[st.Y], x - car[st.X]) - car[st.PSI]
        target = math.atan2(2 * v.params.L * math.sin(angle), ahead) / v.params.delta_max
        pedal = np.interp(s + max(0., speed * .12), v.track.s, profile, period=v.track.L) - speed
        return Command(np.clip(pedal * .55, 0, 1), np.clip(-pedal * .12, 0, .32), target)
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("track", choices=RUNS)
    parser.add_argument("client", choices=["manual", "agent"])
    parser.add_argument("--time-of-day", choices=["day", "night"])
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("--seconds must be finite and positive")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    human = args.client == "manual"
    flip = pygame.display.flip
    times = []

    def present():
        flip()
        times.append(perf_counter())

    def run(v, max_frames):
        if pygame.display.get_driver() != "windows" or v.surface.get_size() != (1600, 900):
            raise RuntimeError("Use the Windows display driver and a 1600x900 window")

        def frame():
            if not v.frame() or v.paused or (not human and v.reason):
                raise RuntimeError("Interrupted drive")

        def ticks():
            return int(v.session.steps[0]) if human else v.ticks

        if human:
            v.inputs.command = driver(v)
        seed_marks(v, v.session if human else v.core.session)
        v.camera = replace(v.camera, mode="heading")
        v._last = perf_counter()
        start = v._last
        while perf_counter() - start < 5:
            frame()
        pygame.image.save(v.surface, args.output.with_suffix(".jpg"))
        for _ in range(10):
            frame()
        times[:] = times[-1:]
        initial = v.tyre_marks.count
        t0 = ticks()
        memory = [rss()]
        while times[-1] - times[0] < args.seconds:
            frame()
            if len(times) % 30 == 0:
                memory.append(rss())
        dt = np.diff(times) * 1000
        result = dict(track=args.track, client=args.client, mode=args.time_of_day or "base",
                      cpu=platform.processor(), os=platform.platform(), size=v.surface.get_size(),
                      camera=v.camera.mode, zoom=v.camera.zoom, marks=[initial, v.tyre_marks.count],
                      input="pursuit" if human else [RUNS[args.track], v.checkpoint],
                      rt=(ticks()-t0)*(.001 if human else v.T)/(times[-1]-times[0]),
                      median=float(np.median(dt)), p95=float(np.percentile(dt, 95)),
                      late=float(np.mean(dt > 25)*100), rss=memory, intervals=dt.tolist())
        for z in (.25, 4., 1.) * 2:
            v.camera = replace(v.camera, zoom=z)
            for _ in range(5):
                frame()
            memory.append(rss())
        args.output.write_text(json.dumps(result), encoding="utf8")
        print(args.output, result["median"], result["p95"], result["late"], flush=True)

    cls = manual.ManualDriving if human else watch.AgentViewer
    options = ["--track", args.track, "--no-pad"] if human else [str(Path("runs") / RUNS[args.track])]
    if not human and args.track == "technical":
        options.extend(["--checkpoint", "step_12001280.zip"])
    if args.time_of_day:
        options.extend(["--time-of-day", args.time_of_day])
    with patch.object(cls, "run", run), patch.object(pygame.display, "flip", present):
        (manual if human else watch).main(options)


if __name__ == "__main__":
    main()

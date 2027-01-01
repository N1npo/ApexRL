"""Paired, untimed CPU/GL snapshots of the same Practice frame on Windows."""

import argparse
import ctypes
import itertools
import json
import math
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pygame

from racing.physics import state as st
from racing.render import draw
from racing.render.camera import Camera, follow, toggle_mode, world_to_screen
from racing.render.practice import Software
from racing.render.tyre_marks import CAPACITY
from racing.track import pose_at
from scripts.bench_practice import CHECKPOINT, RUN, build, display, load_run, steering
from scripts.bench_practice_gl import events, phase, seed


def read(g):
    pixels = np.empty((900, 1600, 4), np.uint8)
    g.lib.glReadPixels(0, 0, 1600, 900, 0x1908, 0x1401, ctypes.c_void_p(pixels.ctypes.data))
    g.check()
    return pixels[::-1, :, :3].copy()


def alpha(v):
    """Infer effective coverage by subtracting renders against black and white."""
    g = v.output.gl
    cam = Camera(0, 0, 0, 33, 1224, 629)
    states = np.array([[-6.0, 0.0, 1.4], [6.0, 0.0, 0.75]])
    surface = pygame.Surface((cam.W, cam.H))
    result = {}
    for focus in (0, 1, None):
        pair = []
        for value in (0, 255):
            events()
            surface.fill((value,) * 3)
            g.lib.glClearColor(*[ctypes.c_float(value / 255)] * 4)
            g.lib.glClear(0x4000)
            p = v.race.params
            zeros = np.zeros(2)
            length = v.cfg.body_length * cam.scale
            if focus is None:
                v.art.gt3.draw(surface, cam, states[:1], p, length, zeros[:1], smooth=True)
                x, y, heading = states[0]
                offset = (p.a - p.b) * 0.5
                centre = world_to_screen(cam, x + offset * math.cos(heading), y + offset * math.sin(heading))
                g.UseProgram(v.output.car[0])
                g.Uniform4f(v.output.car[1], 0, 0, 0, 1)
                g.quad(0, *centre, length * 7 / 15, length, math.pi / 2 - heading, (1, 771))
                g.UseProgram(0)
            else:
                draw._grid(surface, cam, v.art, states, p, zeros, zeros, True, focus, False, False)
                v.output.cars(cam, states, p, length, zeros, focus, False)
            pair.append(
                np.stack((pygame.surfarray.array3d(surface).transpose(1, 0, 2), read(g)[: cam.H, : cam.W]))
            )
        cpu, gl = 255 - (pair[1].astype(float) - pair[0]).mean(axis=3)
        result[str(focus)] = [
            [float(np.median(im[304:324, x - 10 : x + 10])) for im in (cpu, gl)] for x in (414, 810)
        ]
        # Exclude the coloured outline and measure the soft outer shadow.
        halo = (
            (cpu >= 3)
            & (cpu <= 100)
            & (cv2.dilate((cpu > 110).astype(np.uint8), np.ones((5, 5), np.uint8)) == 0)
        )
        halo[:, 612:] = False
        if focus is None and halo.any():
            result["shadow"] = [int(halo.sum()), float(abs(cpu[halo] - gl[halo]).mean())]
    return result


def compare(v, directory):
    cpu = pygame.Surface((1600, 900))
    overlay = v.surface
    report = {}

    def snapshot(name, save=True):
        events()
        v.bind(cpu)
        Software().draw(v)
        ref = pygame.surfarray.array3d(cpu).transpose(1, 0, 2).copy()
        v.bind(overlay)
        # Read the active GL transform before the first road primitive.
        errors = []
        original = v.output.mesh

        def check_mesh(data, mode, width, colour):
            matrix = np.empty((4, 4), np.float64)
            v.output.gl.lib.glGetDoublev(0x0BA6, ctypes.c_void_p(matrix.ctypes.data))
            projected = data @ matrix[:2, :2] + matrix[3, :2]
            projected[:, 0] = (projected[:, 0] + 1) * 800
            projected[:, 1] = (1 - projected[:, 1]) * 450 - 39
            expected = np.column_stack(world_to_screen(v.camera, *data.T))
            errors.append(float(np.max(abs(expected - projected))))
            original(data, mode, width, colour)

        with patch.object(v.output, "mesh", check_mesh):
            v.output.draw(v)
        snap = read(v.output.gl)
        v.present()
        diff = cv2.absdiff(ref, snap)
        world = diff[39:668, :1224]
        report[name] = {
            "projection_px": max(errors),
            "world": float(world.mean()),
            "bad": float((world.max(axis=2) > 15).mean()),
            "hud": [
                int(np.count_nonzero(x))
                for x in (
                    diff[:39],
                    diff[39:, 1224:],
                    diff[668:, :1224],
                    diff[624 - 25 * (len(v.names) + 2) : 612, 710:1208],
                )
            ],
        }
        if save:
            for label, image in (("cpu", ref), ("gl", snap)):
                cv2.imwrite(str(directory / f"{name}-{label}.png"), image[:, :, ::-1])
        return ref, snap

    v.frame(0, [])
    snapshot("start")
    race = v.race
    for _ in range(230):
        events()
        race.frame(0.05, steering(race) if race.driver is not None else None)
        v.marks.sample(race)
    if race.driver is None:
        v.events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_2)])
    v.camera = follow(v.camera, race.state[v.focus], v.cfg, math.inf)
    v.frame(0, [])
    snapshot("curve")
    brakes = race.controls[:, st.BRAKE].copy()
    for slot in range(len(race.state)):
        phase(v, 1, True)
        race.controls[:, st.BRAKE] = 0
        race.controls[slot, st.BRAKE] = 1.0
        snapshot(f"brake-{slot}")
    race.controls[:, st.BRAKE] = brakes
    for mode in range(2):
        for z, night, headlights in itertools.product((0.25, 1, 4), (False, True), (False, True)):
            phase(v, z, night)
            v.headlights = headlights
            v.camera = follow(v.camera, race.state[v.focus], v.cfg, math.inf)
            snapshot(f"{v.camera.mode}-{z}-{int(night)}-{int(headlights)}")
        v.camera = toggle_mode(v.camera)
    seed(v, CAPACITY)
    for z, night in itertools.product((0.25, 1, 4), (False, True)):
        phase(v, z, night)
        v.camera = follow(v.camera, race.state[v.focus], v.cfg, math.inf)
        snapshot(f"full-{z}-{int(night)}")
    v.marks.clear()
    phase(v, 1, False)
    x, y, a = pose_at(race.track, 50.0, 0.0, 0.0)
    v.camera = Camera(x, y, 0, 23, 1224, 629)
    blank = snapshot("blank")
    m = v.marks.rows[0]
    m.segments[:, 0] = 0
    m.segments[0, 0] = [x - 3 * math.cos(a), y - 3 * math.sin(a), x + 3 * math.cos(a), y + 3 * math.sin(a), 1]
    m.times[0] = 0
    m.count = m.head = 1
    m.bounds[:, 0] = [x - 3, -y - 3, x + 3, -y + 3]
    for age in (0, 90, 105, 120, 121):
        m.now = age
        frames = snapshot(f"age-{age}")
        roi = np.s_[260:450, 510:710]
        report[f"age-{age}"]["contrast"] = [
            int(cv2.absdiff(a[roi], b[roi]).sum()) for a, b in zip(frames, blank)
        ]
    if race.driver is None and len(v.names) == 4:
        # A moving sequence on both surfaces. Follow every slot through a bend
        # and retain the crop around the selected car, outside the timing run.
        v.marks.clear()
        phase(v, 1, False)
        frames = []
        for i in range(80):
            if i % 20 == 0:
                v.events([pygame.event.Event(pygame.KEYDOWN, key=pygame.K_1 + i // 20)])
            v.frame(1 / 60, [])
            pair = snapshot(f"motion-{i}", save=False)
            x, y = world_to_screen(v.camera, *race.state[v.focus, :2])
            x, y = round(float(x)), round(float(y)) + 39
            if i % 5 == 0:
                frames.append(np.hstack([frame[y - 54 : y + 54, x - 54 : x + 54] for frame in pair]))
        montage = np.vstack([np.hstack(frames[i : i + 4]) for i in range(0, len(frames), 4)])
        cv2.imwrite(str(directory / "motion.png"), montage[:, :, ::-1])
    report["alpha"] = alpha(v)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--count", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--driver", action="store_true")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    v, _ = build(display(), load_run(RUN, CHECKPOINT), args.count, args.driver)
    try:
        v.enable_gl(mode=display)
        if not hasattr(v.output, "gl"):
            raise RuntimeError(v.notice)
        report = compare(v, args.directory)
        (args.directory / "quality.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        print(args.directory, report["alpha"], report["age-0"], report["age-105"])
    finally:
        v.output.close()
        pygame.quit()


if __name__ == "__main__":
    main()

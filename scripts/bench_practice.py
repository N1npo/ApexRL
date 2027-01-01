"""Windows, real SDL display. Run separately from tests: python -m scripts.bench_practice."""
import argparse
import ctypes
import gc
import json
import math
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import pygame

from racing.physics import state as st
from racing.practice import Practice
from racing.render import dpi, practice
from racing.render.camera import HEADING_UP, toggle_mode
from racing.render.controls import delta_cap
from racing.render.devices import Command, InputDevices
from racing.render.pacing import FramePacer
from racing.track import pose_at
from racing.train import watch
from racing.train.policy import as_policy, load_run, load_ppo
from scripts.preview_forest import rss
from scripts.runtime_input import RUN, CHECKPOINT
from scripts.runtime_report import Timers, summarize


def display(size=(1600, 900), flags=0):
    dpi.enable_dpi_awareness()
    pygame.display.init()
    pygame.font.init()
    user = ctypes.windll.user32
    if pygame.display.get_driver() != "windows":
        raise RuntimeError("Requires a Windows desktop")
    screen = pygame.display.set_mode(size, flags | pygame.HIDDEN)
    pygame.display.set_caption("ApexRL | Practice benchmark")
    hwnd = pygame.display.get_wm_info()["window"]
    # WS_EX_NOACTIVATE also prevents activation on subsequent SDL updates.
    style = user.GetWindowLongW(hwnd, -20)
    user.SetWindowLongW(hwnd, -20, style | 0x08000000 | 0x80)
    if not user.GetWindowLongW(hwnd, -20) & 0x08000000:
        raise RuntimeError("Cannot prevent focus changes")
    user.EnableWindow(hwnd, False)
    if user.IsWindowEnabled(hwnd):
        raise RuntimeError("Cannot disable activation")
    # HWND_BOTTOM, SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOSIZE | SWP_NOMOVE.
    if not user.SetWindowPos(hwnd, 1, 0, 0, 0, 0, 0x53) or not user.IsWindowVisible(hwnd):
        raise RuntimeError("Cannot show benchmark in background")
    if user.GetForegroundWindow() == hwnd:
        raise RuntimeError("Unexpected focus")
    dc = user.GetDC(0)
    try:
        hz = ctypes.windll.gdi32.GetDeviceCaps(dc, 116)
    finally:
        user.ReleaseDC(0, dc)
    print("Display", pygame.display.get_desktop_sizes(), "Hz", hz, flush=True)
    return screen


def steering(race):
    """Script the human axes from the start-of-frame pose, with ESP and ABS on."""
    s = race.sessions[0].s[0]
    car = race.state[0]
    v = car[st.VX]
    x, y, _ = pose_at(race.track, s + max(9., v * .55), 0., 0.)
    angle = math.atan2(y - car[st.Y], x - car[st.X]) - car[st.PSI]
    target = math.atan2(2 * race.params.L * math.sin(angle), max(9., v * .55)) / delta_cap(v, race.params, race.drive)
    return Command(min(1., max(0., 18 - v)), min(.3, max(0., v - 18)), max(-1., min(1., target)))


def build(screen, run, n, driver):
    cfg = run.env_cfg
    solo = n == 1
    scale = dpi.ui_scale()
    if solo:
        v = watch.AgentViewer(run.track, run.params, cfg, as_policy(run.model), screen,
                              track_name="technical", forest_preview=True, ui_scale=scale,
                              run_name=run.name, checkpoint=CHECKPOINT, events=lambda: [])
    else:
        extra = ["step_14000128.zip", "step_16001024.zip", "step_18001920.zip"]
        files = [CHECKPOINT, *extra[:n-1-driver]]
        policies = [as_policy(run.model)] + [as_policy(load_ppo(run.checkpoint.with_name(name))) for name in files[1:]]
        if driver:
            policies.insert(0, None)
        race = Practice(run.track, run.params, policies, [cfg]*n)
        inputs = InputDevices(use_pad=False)
        if driver:
            inputs.command = lambda dt: steering(race)
        v = practice.PracticeViewer(race, (["Driver"] if driver else []) + files,
                                    screen, inputs, "technical", scale)
    if v.camera.mode != HEADING_UP:
        v.camera = toggle_mode(v.camera)
    if not v.art.forest:
        raise RuntimeError("No scenery")
    return v, [CHECKPOINT] if solo else files


def measure(screen, run, n, driver, seconds):
    v, files = build(screen, run, n, driver)
    cfg = run.env_cfg
    solo = n == 1
    if not solo:
        race = v.race
    rows = []
    present = FramePacer(60, pygame.display.flip)
    with Timers() as timer:
        timer.wrap(watch if solo else practice, "draw_frame", "world")
        timer.wrap(v.dashboard, "draw", "dashboard")
        if not solo:
            timer.wrap(v, "table", "table")
            timer.wrap(race, "_decide", "decision")
        start = last = v._last = clock()
        while True:
            if ctypes.windll.user32.GetForegroundWindow() == pygame.display.get_wm_info()["window"]:
                raise RuntimeError("Unexpected focus")
            if any(e.type == pygame.QUIT for e in pygame.event.get()):
                raise KeyboardInterrupt
            timer.values.clear()
            timer.nested = 0.
            now = clock()
            v.night = v.headlights = now - start >= seconds / 2
            if solo:
                old = v.ticks
                if not v.frame() or v.reason:
                    raise RuntimeError(v.reason)
                ticks = v.ticks - old
                sim = v.ticks * cfg.T
            else:
                v.frame(now - last, [])
                ticks = int("decision" in timer.values)
                sim = race.steps * race.dt
            work = clock() - now
            last = now
            present()
            shown = clock() - start
            draw = sum(timer.values.get(key, 0.) for key in ("world", "dashboard", "table"))
            rows.append(dict(work=1000*work, shown=1000*shown, ticks=ticks, draw=1000*draw))
            if sim >= seconds:
                break
    marks = [v.tyre_marks] if solo else v.marks.rows
    split = next(i for i, row in enumerate(rows) if row["shown"] >= seconds * 500)
    return dict(n=n, driver=driver, rt=sim/shown, rss=rss(), marks=[m.count for m in marks],
                fps=len(rows)/shown, files=[CHECKPOINT] if solo else files,
                distance=[float(s.progress[0]) for s in ([v.core.session] if solo else race.sessions)],
                all=summarize(rows), day=summarize(rows[:split]), night=summarize(rows[split:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--counts", type=int, nargs="+", default=[1, 2, 3, 4], choices=range(1, 5))
    args = parser.parse_args()
    run = load_run(RUN, CHECKPOINT)
    screen = display()
    results = []
    for n in args.counts:
        for driver in ([False] if n == 1 else [False, True]):
            gc.collect()
            result = measure(screen, run, n, driver, args.seconds)
            results.append(result)
            args.output.write_text(json.dumps(results, indent=2), encoding="utf8")
            print(n, driver, result["rt"], result["all"]["with_tick"], result["marks"], flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()

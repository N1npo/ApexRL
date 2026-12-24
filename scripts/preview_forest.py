"""Technical preview, matched captures and paired Windows measurements."""
import argparse
import ctypes
import gc
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from time import perf_counter as clock

import numpy as np
import pygame

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from racing.render import dpi
from racing.render.window import set_app_icon
from racing.render.camera import follow, HEADING_UP, NORTH_UP
from racing.render.forest import Forest, Hairpin
from racing.train.watch import Action
from racing.train.policy import as_policy, load_run
from racing.train.watch import AgentViewer, _presentation, _WindowClosed

OUT = ROOT / "docs/design"


def rss():
    # PROCESS_MEMORY_COUNTERS starts with two DWORDs followed by eight SIZE_Ts.
    fields = (ctypes.c_size_t * 10)()
    size = ctypes.sizeof(fields)
    fields[0] = size
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), fields, size):
        raise ctypes.WinError()
    return round(fields[8 // ctypes.sizeof(ctypes.c_size_t) + 1] / 2**20, 2)


def prepare(run, screen, seconds):
    v = AgentViewer(run.track, run.params, run.env_cfg, as_policy(run.model), screen,
                    run_name=run.name, track_name=run.train_cfg.track, checkpoint=run.checkpoint.name,
                    reference=run.reference_lap, ui_scale=dpi.ui_scale(), fps=60)
    for i in range(round(seconds / v.T)):
        if i % 30 == 0 and Action.QUIT in v.poll():
            raise _WindowClosed
        v._tick()
    v.camera = follow(replace(v.camera, mode=HEADING_UP), v.prev[0], v.rcfg, math.inf)
    return v


def capture(run):
    scene = Forest(run.track)
    pygame.image.save(scene.levels[1], OUT / "technical-forest.png")
    print("Map MiB", scene.cache_bytes / 2**20)
    for width in (1600, 1280):
        v = prepare(run, pygame.display.set_mode((width, width * 9 // 16)), 34.6)
        v.wall_clock = lambda: v._last
        print(width, v.core.session.progress[0])
        for mode in (HEADING_UP, NORTH_UP):
            for zoom in (1, 4):
                v.camera = follow(replace(v.camera, mode=mode, zoom=zoom), v.prev[0], v.rcfg, math.inf)
                for label, layer in (("plain", None), ("forest", scene)):
                    v.art.forest = layer
                    v.frame()
                    pygame.image.save(v.surface, OUT / f"{label}-{width}-{mode}-{zoom}.png")
                    pixels = pygame.surfarray.array3d(v.surface)
                    if layer is None:
                        plain = pixels
                    else:
                        changed = np.any(plain != pixels, axis=2)
                        assert changed.any()
                        r = v.dashboard.layout.world
                        changed[r.left:r.right, r.top:r.bottom] = False
                        assert not changed.any(), "dashboard changed"


def lap(run):
    v = prepare(run, pygame.display.set_mode((1280, 720)), 0)
    v.art.forest = Forest(run.track)
    v.wall_clock = lambda: v._last
    for distance in (40, 355, 615, 1070, 1400, 1610, 2110, run.track.L+5):
        while v.core.session.progress[0] < distance:
            if v.reason or v.ticks*v.T > 120:
                raise RuntimeError(f"Drive ended at {v.core.session.progress[0]} m")
            v._tick()
        v.camera = follow(v.camera, v.prev[0], v.rcfg, math.inf)
        v.frame()
        print(distance, v.ticks*v.T, flush=True)
        if distance in (355, 615, 1610):
            pygame.image.save(v.surface, OUT / f"technical-{distance}.png")


def stats(rows):
    a = np.array(rows)
    def pair(values):
        return [round(float(x), 3) for x in (values.mean(), np.percentile(values, 95))]
    return dict(n=len(a), draw=pair(a[:, 0]), physics_frame=pair(a[a[:, 3] > 0, 1]),
                interval=[round(float(x), 3) for x in np.percentile(a[:, 2], [50, 95])],
                late_pct=round(float(np.mean(a[:, 2] > 25) * 100), 3))


def measure(run, screen, enabled, full=False):
    v = prepare(run, screen, 0 if full else 25)
    before = rss()
    start = clock()
    if enabled:
        v.art.forest = Forest(run.track)
    setup = round((clock() - start) * 1000, 2)
    bend = Hairpin.locate(run.track)
    tick = v._tick
    paced, _ = _presentation(60)

    def timed_tick():
        nonlocal physics
        t = clock()
        tick()
        physics += clock() - t

    def present():
        nonlocal ready
        ready = clock()
        paced()

    v._tick, v.present = timed_tick, present
    rows = []
    initial = v.ticks
    start = last = v._last = clock()
    peak = 0
    while v.ticks * v.T < (60 if full else 43):
        physics = ready = 0.
        previous = v.ticks
        if not v.frame() or v.paused:
            raise _WindowClosed
        now = clock()
        s = float(v.core.session.progress[0])
        if full or v.ticks * v.T >= 26:
            total = ready - v._last
            rows.append(((total - physics)*1000, total*1000, (now-last)*1000,
                         v.ticks-previous, bend.contains(s), s))
        last = now
        if enabled:
            peak = max(peak, v.art.forest.cache_bytes)
    return dict(forest=enabled, setup_ms=setup, cache_bytes=peak, rss_mib=[before, rss()],
                progress=[rows[0][-1], s], tick_error=round(v.ticks-initial-(v._last-start)/v.T, 3),
                all=stats(rows), section=stats([r for r in rows if r[4]]))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--capture", action="store_true")
    group.add_argument("--lap", action="store_true")
    group.add_argument("--bench", action="store_true")
    group.add_argument("--bench-lap", action="store_true")
    args = parser.parse_args()
    run = load_run(ROOT / "runs/mirror-scratch-05", "step_12001280.zip", device="cpu")
    dpi.enable_dpi_awareness()
    pygame.init()
    set_app_icon()
    if args.capture:
        capture(run)
        return
    if args.lap:
        lap(run)
        return
    screen = pygame.display.set_mode((1600, 900), 0 if args.bench or args.bench_lap else pygame.RESIZABLE)
    if args.bench_lap:
        print(json.dumps(measure(run, screen, True, full=True)), flush=True)
        return
    if args.bench:
        results = []
        for i in range(6):
            # Release the previous viewer and its instrumented tick closure.
            gc.collect()
            pygame.display.set_caption(f"ApexRL benchmark {i+1}/6")
            results.append(measure(run, screen, bool(i % 2)))
            print(results[-1], flush=True)
            (OUT / "forest-bench.json").write_text(json.dumps(results, indent=2), encoding="utf8")
        return
    pygame.display.set_caption("ApexRL | Technical forest | C camera | +/- zoom | F11 fullscreen")
    v = prepare(run, screen, 26)
    v.art.forest = Forest(run.track)
    v.present, v.limit = _presentation(60)
    v._last = clock()
    v.run()


if __name__ == "__main__":
    try:
        main()
    except _WindowClosed:
        pass
    finally:
        pygame.quit()

"""One Windows Practice run per process. See docs/design/practice-gl.md."""

import argparse
import ctypes
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from time import perf_counter as clock
from time import process_time

import numpy as np
import pygame

from racing.physics import state as st
from racing.render.camera import follow
from racing.render.pacing import FramePacer
from racing.render.tyre_marks import CAPACITY
from racing.track import pose_at
from scripts.bench_practice import (
    CHECKPOINT,
    RUN,
    build,
    display,
    load_run,
    rss,
    steering,
)

PHASES = [
    (30, "day", 1, False),
    (60, "night", 1, True),
    (70, "wideDay", 0.25, False),
    (80, "wideNight", 0.25, True),
    (90, "nearNight", 4, True),
    (100, "nearDay", 4, False),
    (120, "fade", 1, False),
    (135, "expiry", 1, True),
]


def seed(viewer, count):
    race = viewer.race
    for i, marks in enumerate(viewer.marks.rows):
        marks.clear()
        car = race.state[i : i + 1].copy()
        strength = np.full(4, 0.55)
        for j, s in enumerate(np.linspace(0, race.track.L, count + 1)):
            car[0, [st.X, st.Y, st.PSI]] = pose_at(race.track, s, 0.65 * i + 0.7 * math.sin(0.04 * s), 0.0)
            marks.sample(
                car, (j - count) * (0.01 if count == CAPACITY else 0.012) + race.steps * race.dt, strength
            )
        marks.disconnect()
        if marks.count != count:
            raise RuntimeError(f"Only {marks.count} rows")
    viewer.marks.groups = list(range(len(viewer.names)))


def phase(v, z, night):
    v.camera = replace(v.camera, zoom=z, scale=v.camera.scale * z / v.camera.zoom)
    v.night = v.headlights = night


def stats(rows):
    if len(rows) < 2:
        return None
    t = np.array([r["wall"] for r in rows])
    ms = np.diff(t) * 1000
    elapsed = t[-1] - t[0]
    return {
        "n": len(ms),
        "fps": len(ms) / elapsed,
        "p50": float(np.median(ms)),
        "p95": float(np.percentile(ms, 95)),
        "late": float(np.mean(ms > 25) * 100),
        "rt": (rows[-1]["sim"] - rows[0]["sim"]) / elapsed,
        "cpu": 100 * (rows[-1]["cpu"] - rows[0]["cpu"]) / elapsed,
    }


def events():
    if ctypes.windll.user32.GetForegroundWindow() == pygame.display.get_wm_info()["window"]:
        raise RuntimeError("Unexpected focus")
    if any(e.type == pygame.QUIT for e in pygame.event.get()):
        raise KeyboardInterrupt


class Boundaries:
    """Observe decisions in fixed replay only, outside the live A/B benchmark."""

    def __init__(self, race):
        self.digest = hashlib.sha256()
        self.calls = 0
        self.race = race
        self.original = race._decide

    def decide(self, i):
        self.original(i)
        race = self.race
        self.calls += 1
        self.digest.update(f"{race.steps},{i},{race.laps};".encode())
        for data in (
            race.state,
            race.controls,
            race.u,
            race.sessions[i].progress,
            race.sessions[i].best_lap,
            race.sessions[i].lap_T,
        ):
            self.digest.update(data.tobytes())


def run_case(v, case, gl, sync, lose=False):
    race = v.race
    pacer = FramePacer(60, v.present)
    short = case in ("day", "wide")
    fixed = case == "fixed"
    if short:
        phase(v, 0.25 if case == "wide" else 1, case == "wide")
        warm = clock()
        while clock() - warm < 5:
            events()
            v.frame(0.0, [])
            pacer()
        seed(v, CAPACITY if case == "wide" else 4000)
    if fixed:
        boundaries = Boundaries(race)
        race._decide = boundaries.decide
        for i in range(42 * 60):
            if i % 15 == 0:
                events()
            race.frame(1 / 60, steering(race) if race.driver is not None else None)
            v.marks.sample(race)
            v.camera = follow(v.camera, race.state[0], v.cfg, 1 / 60)
        phase(v, 1, True)
    result = {
        "initial": [m.count for m in v.marks.rows],
        "rss_before": rss(),
        "device": v.output.gl.device if gl else "CPU",
        "gpu_busy": None,
        "gpu_reason": "No per-process GPU engine counter in this harness",
    }
    rows = []
    digest = hashlib.sha256()
    start = last = clock()
    for i in range(1080 if fixed else 100000):
        events()
        sim = race.steps * race.dt
        tag = case
        if case == "long":
            _, tag, z, night = next(p for p in PHASES if sim < p[0])
            phase(v, z, night)
        now = clock()
        v.frame(1 / 60 if fixed else now - last, [])
        last = now
        if lose and i == 540:
            # Exercise the real automatic redraw without touching the driver.
            def lost():
                raise RuntimeError("Injected swap failure")

            v.output.present = lost
        if gl and not hasattr(v.output, "gl") and not lose:
            raise RuntimeError(v.notice)
        submit = clock()
        if hasattr(v.output, "gl") and (sync or fixed):
            v.output.gl.Finish()
        ready = clock()
        if fixed:
            v.present()
            for a in (race.state, race.controls):
                digest.update(a.tobytes())
            digest.update(repr(v.camera).encode())
        else:
            pacer()
        shown = clock() - start
        rows.append(
            dict(
                wall=shown,
                sim=race.steps * race.dt,
                tag=tag,
                cpu=process_time(),
                work=1000 * (ready - now),
                wait=1000 * (ready - submit),
                **getattr(v.output, "stats", {}),
            )
        )
        if not fixed and race.steps * race.dt >= (35 if short else 135):
            break
    if fixed:
        for m in v.marks.rows:
            for a, b in m.blocks():
                digest.update(a.tobytes())
                digest.update(b.tobytes())
        result.update(
            decisions=boundaries.calls,
            boundary_digest=boundaries.digest.hexdigest(),
            fallback=lose,
            final_backend=type(v.output).__name__,
        )
        del race._decide
        result.update(digest=digest.hexdigest(), fixed_ms=float(np.mean([r["work"] for r in rows[120:]])))
    windows = (
        {name: stats([r for r in rows if r["tag"] == name]) for _, name, _, _ in PHASES}
        if case == "long"
        else {}
    )
    windows["standard"] = stats([r for r in rows if 5 <= r["sim"] < 60])
    windows["all"] = stats(rows)
    counters = (ctypes.c_size_t * 10)()
    ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), counters, ctypes.sizeof(counters))
    result.update(
        windows=windows,
        rss=rss(),
        peak=counters[8 // ctypes.sizeof(ctypes.c_size_t)] / 2**20,
        distance=[float(s.progress[0]) for s in race.sessions],
        steps=race.steps,
        final=[m.count for m in v.marks.rows],
        first=1000 * rows[0]["wall"],
    )
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("case", choices=("long", "wide", "day", "fixed"))
    parser.add_argument("--gl", action="store_true")
    parser.add_argument("--lose", action="store_true")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--count", type=int, choices=(2, 3, 4), default=4)
    args = parser.parse_args()
    args.path.parent.mkdir(parents=True, exist_ok=True)
    run = load_run(RUN, CHECKPOINT)
    v, files = build(display(), run, args.count, args.driver)
    try:
        start = clock()
        if args.gl:
            v.enable_gl(mode=display)
            if not hasattr(v.output, "gl"):
                raise RuntimeError(v.notice)
        setup = (clock() - start) * 1000
        if args.lose and (not args.gl or args.case != "fixed"):
            parser.error("--lose requires fixed --gl")
        result, rows = run_case(v, args.case, args.gl, args.sync, args.lose)
        result.update(setup_ms=setup, files=files, driver=args.driver, case=args.case, sync=args.sync)
        args.path.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf8")
        args.path.with_suffix(".jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
        )
        print(args.path, result["windows"]["standard"], result["rss"], flush=True)
    finally:
        v.output.close()
        pygame.quit()


if __name__ == "__main__":
    main()

"""Paired Technical benchmark. Run with python -m scripts.bench_runtime."""
import argparse
import hashlib
import json
import platform
import subprocess
import warnings
from importlib import import_module
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import pygame

from scripts.runtime_input import CHECKPOINT, ROOT, RUN, TRACE, Replay
from scripts.runtime_report import Timers, summarize
from scripts.preview_forest import rss
from racing.physics import CarParams
from racing.render import app, dpi, forest
from racing.render.camera import HEADING_UP, toggle_mode
from racing.render.window import set_app_icon
from racing.track import technical
from racing.train import watch
from racing.train.pacing import FramePacer


def instrument(t, v, manual, detail):
    module = app if manual else watch
    t.wrap(module, "draw_frame", "world")
    t.wrap(v.dashboard, "draw", "instruments")
    if manual:
        t.wrap(module, "advance", "tick")
    else:
        t.wrap(v, "_tick", "tick")
    if not detail:
        return
    if manual:
        t.wrap(v.inputs, "command", "input")
        t.wrap(v.inputs, "poll", "input")
    else:
        t.wrap(v, "policy", "policy")
        t.wrap(v.core, "step", "environment")
        t.wrap(import_module("racing.env.core"), "advance", "session")
    t.wrap(import_module("racing.sim.session"), "step_n", "physics")
    t.wrap(v.dashboard, "sample", "sample")
    t.wrap(module, "hud_model", "readings")
    t.wrap(v.dashboard.plot, "draw", "graphs")
    if v.art.forest:
        t.wrap(v.art.forest, "draw", "forest")


def scenery(track, plain):
    before = rss()
    start = clock()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scene = None if plain else forest.load_forest(track, "technical")
    return scene, dict(setup_ms=round((clock()-start)*1000, 3), rss_before_mib=before,
                       requested="plain" if plain else "forest",
                       actual="forest" if scene else "plain", valid=plain or scene is not None,
                       warnings=[str(w.message) for w in caught],
                       renderer="OpenCV" if scene and scene._cv else "pygame")


def drive(v, manual, detail, seconds, *, warmup=0):
    rows = []
    scene = v.art.forest or getattr(v.art, "stadium", None)
    peak = 0
    count = 0
    dt = .001 if manual else v.T
    limit = round(seconds/dt)
    steps = 0
    off = False

    def flip():
        nonlocal flip_start, shown
        flip_start = clock()
        pygame.display.flip()
        shown = clock()

    # Fixed manual input sampling, real presentation and elapsed time.
    if manual:
        v.wall_clock = lambda: (len(rows)+1)/60
    paced = FramePacer(60, flip, sleep=watch._wait)

    def present():
        nonlocal ready
        ready = clock()
        paced()

    v.present = present
    with Timers() as timer:
        instrument(timer, v, manual, detail)
        start = clock()
        v._last = 0. if manual else start
        while count < limit:
            timer.values.clear()
            timer.nested = 0.
            ready = flip_start = shown = 0.
            frame = clock()
            if not v.frame() or (not manual and (v.reason or v.paused)):
                raise RuntimeError("Interrupted replay")
            session = v.session if manual else v.core.session
            steps = int(session.steps[0])
            off |= bool(session.off[0])
            ticks = (steps if manual else v.ticks) - count
            count += ticks
            values = {k: 1000*x for k, x in timer.values.items()}
            work = (ready-frame)*1000
            values["other"] = work-sum(values.values())
            values["draw"] = sum(values.get(k, 0.) for k in ("world", "forest", "instruments", "graphs"))
            if not manual:
                values["outside_tick"] = work-sum(values.get(k, 0.) for k in
                    ("tick", "policy", "environment", "session", "physics", "sample"))
            rows.append(dict(values, shown=(shown-start)*1000, work=work, ticks=ticks,
                             wait=(flip_start-ready)*1000, flip=(shown-flip_start)*1000,
                             progress=float(session.progress[0])))
            if scene:
                peak = max(peak, scene.cache_bytes)
    elapsed = shown-start
    sim = steps*.001
    split = next((i for i, r in enumerate(rows) if r["shown"] >= 20000), len(rows))
    finish = next((i for i, r in enumerate(rows) if r["progress"] >= v.track.L), None)
    if manual and seconds >= 60:
        # Keep the scored window at 60 s and still verify the recorded finish.
        while v.inputs.ms < len(v.inputs.commands)*1000//60:
            v.wall_clock = lambda: (v.frames+1)/60
            if not v.frame():
                raise RuntimeError("Interrupted finish")
            off |= bool(v.session.off[0])
        session = v.session
    if warmup:
        rows = rows[next(i for i, r in enumerate(rows) if r["shown"] >= warmup*1000):]
        elapsed = (rows[-1]["shown"]-rows[0]["shown"])*.001
        sim = sum(r["ticks"] for r in rows[1:])*dt
        return dict(wall_s=elapsed, rt=sim/elapsed, fps=(len(rows)-1)/elapsed,
                    distance=rows[-1]["progress"]-rows[0]["progress"],
                    finish_m=rows[-1]["progress"], off=off, cache_bytes=peak,
                    all=summarize(rows))
    report = summarize(rows)
    if manual:
        report["stages"]["policy"] = None
    return dict(seconds=sim, wall_s=elapsed, rt=sim/elapsed, steps=steps,
                tick_error=(sim-(elapsed if manual else v._last-start))/dt,
                presentation_drift_ms=(sim-elapsed)*1000,
                off=off, finish_m=float(session.progress[0]), cache_bytes=peak,
                first_frame_ms=rows[0]["shown"], scored_m=rows[-1]["progress"],
                rss_after_mib=rss(), all=report,
                first20=summarize(rows[:split]), filled=summarize(rows[split:]),
                start_section=summarize([r for r in rows if r["progress"] < 180]),
                repeat_section=summarize([r for r in rows if v.track.L <= r["progress"] < v.track.L+180]),
                repeat=summarize(rows[finish:]) if finish is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client", choices=["manual", "agent"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--seconds", type=int, default=60, choices=range(1, 61), metavar="1..60")
    args = parser.parse_args()
    manual = args.client == "manual"
    if not manual:
        from racing.train.policy import as_policy, load_run
        run = load_run(RUN, CHECKPOINT, device="cpu")
    dpi.enable_dpi_awareness()
    scale = dpi.ui_scale()
    pygame.init()
    set_app_icon()
    screen = pygame.display.set_mode((1600, 900))
    pygame.display.set_caption(f"ApexRL | {args.client} | {args.output.stem}")
    if manual:
        v = app.ManualDriving(technical(), CarParams(), screen, Replay(), assist=False,
                              track_name="technical", ui_scale=scale)
    else:
        v = watch.AgentViewer(run.track, run.params, run.env_cfg, as_policy(run.model), screen,
                              run_name=run.name, track_name="technical", checkpoint=CHECKPOINT,
                              reference=run.reference_lap, ui_scale=scale)
    if v.camera.mode != HEADING_UP:
        v.camera = toggle_mode(v.camera)
    v.art.forest, meta = scenery(v.track, args.plain)
    source = TRACE if manual else run.checkpoint
    source_dir = Path(app.__file__).resolve().parents[1]
    code = hashlib.sha256()
    for path in sorted(source_dir.rglob("*.py")):
        code.update(path.relative_to(source_dir).as_posix().encode())
        code.update(path.read_bytes().replace(b"\r\n", b"\n"))
    meta.update(client=args.client, source=source.name, detail=args.detail,
                code_sha256=code.hexdigest(), simulation_clock="60Hz trace" if manual else "wall",
                source_sha256=hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")
                                             if manual else source.read_bytes()).hexdigest(),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                os=platform.platform(), cpu=platform.processor(), python=platform.python_version(),
                pygame=pygame.version.ver, numpy=np.__version__, ui_scale=scale, fps=60,
                size=screen.get_size(), track="technical", camera=v.camera.mode, device="cpu")
    if v.art.forest and v.art.forest._cv:
        meta["opencv"] = v.art.forest._cv.__version__
    if not manual:
        import torch
        meta["torch"] = str(torch.__version__)
    meta.update(drive(v, manual, args.detail, args.seconds))
    if args.seconds == 60 and (meta["finish_m"] < v.track.L or meta["off"]):
        meta["valid"] = False
        meta["warnings"].append("Incomplete or off-track lap")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(meta, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(args.output, meta["valid"], meta["finish_m"], meta["all"]["late_pct"])


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()

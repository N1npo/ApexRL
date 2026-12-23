"""Benchmark of frame drawing on the technical track at 1600 x 900 (design D14 of add-render).

Compare diagnostic and GT3 in both camera modes over the same 200 centerline
poses, varying zoom and controls after 20 warm-up frames. Draw includes 20 s of telemetry.
Full frame also includes 17 physics steps and HUD model construction, without
display.flip. Mean targets are 6 ms for drawing and 16.7 ms for a full frame.

Run from the repository root:  python scripts\\bench_render.py
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from dataclasses import replace
from itertools import product
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np  # noqa: E402
import pygame  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.physics import CarParams, make_controls  # noqa: E402
from racing.render.camera import HEADING_UP, NORTH_UP, Camera, follow  # noqa: E402
from racing.render.config import RenderConfig  # noqa: E402
from racing.render.dashboard import Dashboard  # noqa: E402
from racing.render.draw import TrackArt, draw_frame  # noqa: E402
from racing.render.hud import TextCache, draw_hud, hud_model  # noqa: E402
from racing.sim import advance, make_session  # noqa: E402
from racing.track import technical  # noqa: E402

W, H = 1600, 900
N_CAMERAS = 200
SPEED = 40.0      # m/s
K = 17            # physics steps per frame at 60 FPS
UI_SCALE = 1.25


def stats(ms: list[float]) -> tuple[float, float]:
    a = np.asarray(ms)
    return float(a.mean()), float(np.percentile(a, 95))


def prime_history(panel, session, params):
    """Populate one full rolling window before timing each independent mode."""
    panel.reset(session, params, 0)
    step = K * session.dt
    for t in np.arange(step, 20.0, step):
        pedal = np.cos(t * 1.5)
        panel.telemetry.sample(t, 145 + 65 * np.sin(t * .75), max(0, pedal),
                               max(0, -.3 * pedal), .4 * np.sin(2 * t))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["legacy", "smooth", "both"], default="both")
    parser.add_argument("--output", type=Path, help="save per-mode results as JSON")
    args = parser.parse_args()
    modes = ["legacy", "smooth"] if args.mode == "both" else [args.mode]
    supports_mode = "smooth" in inspect.signature(draw_frame).parameters
    if "smooth" in modes and not supports_mode:
        parser.error("draw_frame lacks smooth. Use --mode legacy on baseline.")
    results = []
    pygame.init()
    cfg = RenderConfig()
    p = CarParams()
    track = technical()
    t0 = time.perf_counter()
    art = TrackArt(track, cfg)
    t_art = (time.perf_counter() - t0) * 1e3
    surf = pygame.Surface((W, H))
    panel = Dashboard(surf, UI_SCALE, "technical")
    cache = TextCache(cfg.hud_cache_size)
    s_all = np.arange(N_CAMERAS) * track.L / N_CAMERAS

    print(f"technical track, {W} x {H}, {N_CAMERAS} cameras per mode, car at {SPEED:g} m/s")
    print(f"TrackArt build: {t_art:.1f} ms ({len(art.poly)} chunks)\n")
    print(f"{'path':<9}{'view':<12}{'camera':<10}{'draw mean':>11}{'draw p95':>10}"
          f"{'frame mean':>12}{'frame p95':>11}{'chunks':>8}")
    for mode, gt3, path in product((NORTH_UP, HEADING_UP), (False, True), modes):
        options = {"smooth": path == "smooth"} if supports_mode else {}
        draw_ms, frame_ms, chunks = [], [], []
        initial = make_session(track, p, 0.0, 0.0, 0.0, SPEED)
        prime_history(panel, initial, p)
        start_step = round(20.0 / initial.dt)
        for i in range(-20, N_CAMERAS):
            throttle, brake = (0.0, 0.15) if i % 2 else (0.5, 0.0)
            u = float(.5 * np.sin(.12 * i))
            delta = u * p.delta_max
            controls = make_controls(1, throttle=throttle, brake=brake, steer=delta)
            sess = make_session(track, p, s_all[i], 0.0, 0.0, SPEED)
            sess = replace(sess, steps=np.array([K * (i + 20) + start_step]))
            zoom = 1.0 + (cfg.zoom_max - 1.0) * (i % 50) / 49
            cam = replace(panel.camera(sess.state[0]), mode=mode, zoom=zoom)
            cam = follow(cam, sess.state[0], cfg, 1e3)

            t0 = time.perf_counter()
            sess2, _ = advance(track, p, sess, controls, K)
            panel.sample(sess2, p, 0, u, delta, throttle, brake)
            model = hud_model(track, sess2, 0, u, throttle, brake, True, 60.0, 1.0, False)
            t_draw = time.perf_counter()
            draw_frame(panel.world, art, sess2, cam, steer=(delta,), params=p, gt3=gt3,
                       brakes=(brake,), minimap=False, **options)
            panel.draw(art, sess2.state, model)
            end = time.perf_counter()
            if i >= 0:
                draw_ms.append((end - t_draw) * 1e3)
                frame_ms.append((end - t0) * 1e3)
                chunks.append(art.visible_chunks(cam).size)
        dm, dp = stats(draw_ms)
        fm, fp = stats(frame_ms)
        view = "GT3" if gt3 else "diagnostic"
        results.append(dict(smooth=path == "smooth", view=view, camera=mode,
                            draw_mean_ms=dm, draw_p95_ms=dp, frame_mean_ms=fm, frame_p95_ms=fp))
        print(f"{path:<9}{view:<12}{mode:<10}{dm:>9.2f}ms{dp:>8.2f}ms"
              f"{fm:>10.2f}ms{fp:>9.2f}ms{np.mean(chunks):>8.1f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = dict(size=[W, H], dashboard=True, telemetry_seconds=20, frames=N_CAMERAS,
                      warmup_frames=20, results=results)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if "legacy" not in modes:
        pygame.quit()
        return

    # breakdown of the drawing in one typical frame
    sess = make_session(track, p, 500.0, 0.0, 0.0, SPEED)
    cam = follow(Camera(0.0, 0.0, 0.0, 1.0, W, H), sess.state[0], cfg, 1e3)
    model = hud_model(track, sess, 0, 0.1, 0.5, 0.0, True, 60.0, 1.0, False)
    from racing.render.draw import draw_cars, draw_minimap, draw_track

    parts = {
        "fill": lambda: surf.fill(cfg.background),
        "track": lambda: draw_track(surf, art, cam),
        "cars": lambda: draw_cars(surf, cam, sess.state, p, cfg),
        "minimap": lambda: draw_minimap(surf, art, sess.state),
        "hud": lambda: draw_hud(surf, model, UI_SCALE, cfg, cache),
    }
    print("\nlegacy diagnostic breakdown (s = 500 m, north up, mean of 200):")
    for name, fn in parts.items():
        fn()
        t0 = time.perf_counter()
        for _ in range(200):
            fn()
        print(f"  {name:<8}{(time.perf_counter() - t0) / 200 * 1e3:>7.3f} ms")
    pygame.quit()


if __name__ == "__main__":
    main()

"""Measure D4 flip completion intervals in the actual clients. Leave controls idle.

Run with no arguments for both renderers, or --mode legacy on baseline 4953d93.
Headless wiring check: --dummy --mode legacy --seconds 1 --warmup .2 --repeats 1
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class Finished(Exception):
    """Unwind through the client's pygame.quit() after the final flip."""


def stats(samples):
    if not samples:
        return None
    return dict(count=len(samples), mean_ms=float(np.mean(samples)),
                median_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))


def measure(args, client, smooth):
    import pygame

    argv = ["--fps", "60", "--size", "1600x900"]
    if client == "manual":
        from racing.render import __main__ as entry, app
        argv.extend(["--track", "technical", "--no-pad"])
    else:
        from racing.train import policy, watch as entry
        app = entry
        argv.extend([str(args.run), "--checkpoint", args.checkpoint, "--speed", "1",
                     "--device", args.device])

    draw = app.draw_frame
    supports_mode = "smooth" in inspect.signature(draw).parameters
    if smooth and not supports_mode:
        raise RuntimeError("draw_frame lacks smooth. Use --mode legacy on baseline.")
    draws = 0

    def draw_frame(*a, **kw):
        nonlocal draws
        if supports_mode:
            kw["smooth"] = smooth
        draws += 1
        return draw(*a, **kw)

    flip = pygame.display.flip
    intervals, inference = [], []
    tick_times, tick_frames, other_frames = [], [], []
    tick_count = 0
    first = start = previous = None
    driver = None

    def present():
        nonlocal first, start, previous, driver, tick_count
        flip()
        now = perf_counter()
        if first is None:
            first = now
            driver = pygame.display.get_driver()
        if start is None:
            if now - first >= args.warmup:
                start = previous = now
            return
        intervals.append((now - previous) * 1000)
        if client == "watch":
            group = tick_frames if len(tick_times) > tick_count else other_frames
            group.append(intervals[-1])
            tick_count = len(tick_times)
        previous = now
        if now - start >= args.seconds:
            raise Finished

    with ExitStack() as stack:
        stack.enter_context(patch.object(app, "draw_frame", draw_frame))
        stack.enter_context(patch.object(pygame.display, "flip", present))
        if client == "watch":
            as_policy = policy.as_policy
            tick = app.AgentViewer._tick

            def timed_tick(viewer):
                before = perf_counter()
                result = tick(viewer)
                if start is not None:
                    tick_times.append((perf_counter() - before) * 1000)
                return result

            stack.enter_context(patch.object(app.AgentViewer, "_tick", timed_tick))

            def timed_policy(model):
                predict = as_policy(model)

                def call(obs):
                    before = perf_counter()
                    result = predict(obs)
                    if start is not None:
                        inference.append((perf_counter() - before) * 1000)
                    return result

                return call

            stack.enter_context(patch.object(policy, "as_policy", timed_policy))
        try:
            code = entry.main(argv)
        except Finished:
            pass
        else:
            raise SystemExit(f"{client} exited early ({code}), measurement incomplete")
    if not draws:
        raise RuntimeError("draw_frame wrapper was bypassed")
    return dict(client=client, smooth=smooth, driver=driver, argv=argv,
                elapsed_s=previous - start, flip=stats(intervals),
                tick=stats(tick_times), flip_with_tick=stats(tick_frames),
                flip_without_tick=stats(other_frames),
                fraction_over_25ms=sum(t > 25 for t in intervals) / len(intervals),
                inference=stats(inference), flip_intervals_ms=intervals, inference_ms=inference)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client", choices=["manual", "watch", "both"], default="both")
    parser.add_argument("--mode", choices=["legacy", "smooth", "both"], default="both")
    parser.add_argument("--warmup", type=float, default=5)
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "mirror-scratch-05")
    parser.add_argument("--checkpoint", default="step_12001280.zip")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dummy", action="store_true", help="smoke only, no real display")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not (0 <= args.warmup < math.inf and 0 < args.seconds < math.inf and args.repeats > 0):
        parser.error("use finite nonnegative warmup, positive seconds and repeats")
    if args.dummy:
        os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    elif os.getenv("SDL_VIDEODRIVER") in ("dummy", "offscreen"):
        parser.error("unset SDL_VIDEODRIVER for display measurements or use --dummy")
    output = args.output or Path("bench_windows_dummy.json" if args.dummy else "bench_windows.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    clients = ["manual", "watch"] if args.client == "both" else [args.client]
    modes = ["legacy", "smooth"] if args.mode == "both" else [args.mode]
    results = []
    report = dict(warmup_s=args.warmup, seconds=args.seconds, repeats=args.repeats,
                  dummy=args.dummy, results=results)
    for client in clients:
        for repeat in range(1, args.repeats + 1):
            for mode in modes:
                print(client, repeat, mode, flush=True)
                row = measure(args, client, mode == "smooth")
                row["repeat"] = repeat
                results.append(row)
                print(row["flip"], ">25ms", row["fraction_over_25ms"], "inference", row["inference"])
                if mode == "smooth" and len(modes) == 2:
                    delta = row["flip"]["p95_ms"] - results[-2]["flip"]["p95_ms"]
                    row["p95_delta_ms"] = delta
                    if delta > 1:
                        print(f"Investigate flip p95 increase of {delta:.2f} ms")
                output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()

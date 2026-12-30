"""Manual driving: ``python -m racing.render [--track technical|stadium|circle] [--size 1600x900]
[--fps 60] [--max-frames N] [--no-pad]`` (design D12 of add-render)."""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from racing.render.forest import add_forest_options, use_forest  # noqa: E402

from racing.physics import CarParams  # noqa: E402
from racing.sim import make_session  # noqa: E402
from racing.track import circle, stadium, technical  # noqa: E402

from . import dpi, language  # noqa: E402
from .window import set_app_icon, enter_fullscreen  # noqa: E402
from .app import ManualDriving  # noqa: E402
from .config import DriveConfig  # noqa: E402
from .pacing import FramePacer  # noqa: E402
from .devices import InputDevices  # noqa: E402

TRACKS = {"technical": technical, "stadium": stadium, "circle": circle}


def _size(text: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"size must look like 1600x900, got {text!r}") from None
    if w < 100 or h < 100:
        raise argparse.ArgumentTypeError(f"size must be at least 100x100, got {text!r}")
    return w, h


def parse_args(argv=None) -> argparse.Namespace:
    from racing import preferences

    d = DriveConfig()
    ap = argparse.ArgumentParser(prog="python -m racing.render", description="Manual driving on a race track.")
    ap.add_argument("--track", choices=sorted(TRACKS), default="technical")
    ap.add_argument("--size", type=_size, default=d.window_size, help="window size in physical pixels, WxH")
    ap.add_argument("--time-of-day", choices=preferences.TIMES, default=preferences.read().get("time_of_day", "day"),
                    help="override saved lighting for this session")
    add_forest_options(ap)
    ap.add_argument("--fps", type=int, default=d.fps, help="frame cap")
    ap.add_argument("--max-frames", type=int, default=None, help="quit with code 0 after N frames")
    ap.add_argument("--no-pad", action="store_true", help="ignore gamepads (keyboard only)")
    ap.add_argument("--clock-report", type=Path, help="save live clock statistics and exit after a lap")
    return ap.parse_args(argv)


def drive(screen, args, scale, fullscreen=False):
    inputs = None
    try:
        pygame.display.set_caption(f"ApexRL - {language.label('Manual driving')} - {language.label(args.track.upper())}")
        track = TRACKS[args.track]()
        params = CarParams()
        cfg = replace(DriveConfig(), fps=args.fps, window_size=args.size)
        inputs = InputDevices(cfg, use_pad=not args.no_pad)
        if inputs.module is not None and hasattr(inputs.module, "get_count"):
            for i in range(inputs.module.get_count()):
                inputs._open(i)
        from .audio import engine_output

        with engine_output(params) as output:
            app = ManualDriving(
                track, params, screen, inputs,
                session=make_session(track, params, 0.0, 0.0, 0.0, 0.0),   # standing on the start line
                night=args.time_of_day == "night",
                forest_preview=use_forest(args.track, args.forest_preview),
                present=FramePacer(cfg.fps, pygame.display.flip),
                drive_cfg=cfg,
                track_name=args.track,
                ui_scale=scale,
            )
            if fullscreen:
                enter_fullscreen(app)
            app.audio = output
            if args.clock_report is None:
                app.run(args.max_frames)
            else:
                from .clock_report import measure_lap
                measure_lap(app, args.clock_report, args.max_frames)
    finally:
        if inputs is not None:
            for iid in list(inputs.pads):
                inputs._close(iid)


def main(argv=None) -> int:
    language.activate()
    args = parse_args(argv)
    dpi.enable_dpi_awareness()                          # before the display is initialised
    scale = dpi.ui_scale()
    pygame.display.init()
    pygame.font.init()
    try:
        set_app_icon()
        screen = pygame.display.set_mode(args.size, pygame.RESIZABLE)
        drive(screen, args, scale)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

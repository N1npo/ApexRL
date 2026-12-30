"""CLI smoke run without a display and DPI helpers (spec manual-driving: launch; design D11, D12)."""

import os
import subprocess
import sys

import pytest

from racing.render import dpi
from racing.render.__main__ import parse_args


def test_smoke_run_stadium():
    env = dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy")
    r = subprocess.run(
        [sys.executable, "-m", "racing.render", "--track", "stadium", "--max-frames", "120", "--no-pad"],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert r.returncode == 0, r.stderr


def test_parse_args():
    a = parse_args([])
    assert (a.track, a.size, a.fps, a.max_frames, a.no_pad) == ("technical", (1600, 900), 60, None, False)
    a = parse_args(["--track", "circle", "--size", "800x600", "--fps", "30", "--max-frames", "5", "--no-pad"])
    assert (a.track, a.size, a.fps, a.max_frames, a.no_pad) == ("circle", (800, 600), 30, 5, True)
    with pytest.raises(SystemExit):
        parse_args(["--size", "big"])


def test_ui_scale_off_windows(monkeypatch):
    monkeypatch.setattr(dpi.sys, "platform", "linux")
    assert dpi.ui_scale() == 1.0
    assert dpi.enable_dpi_awareness() is False


class _NoApi:
    """windll without the DPI functions (old Windows)."""

    def __getattr__(self, name):
        raise AttributeError(name)


def test_ui_scale_api_unavailable():
    assert dpi.ui_scale(windll=_NoApi()) == 1.0
    assert dpi.enable_dpi_awareness(windll=_NoApi()) is False


def test_ui_scale_from_api():
    class User32:
        @staticmethod
        def GetDpiForSystem():
            return 120

    class Windll:
        user32 = User32()

    assert dpi.ui_scale(windll=Windll()) == 1.25


@pytest.mark.parametrize("period", ["day", "night"])
def test_manual_cli_paces_before_flip(monkeypatch, period):
    from racing import preferences
    from racing.render import __main__ as manual
    from racing.render.pacing import FramePacer

    now = 0.
    shown = []

    def sleep(seconds):
        nonlocal now
        now += seconds

    def inspect(app, max_frames):
        nonlocal now
        assert app.limit is None
        assert app.headlights == (period == "night")
        for work in (.010, .013, .004):
            now += work
            app.present()

    monkeypatch.setattr(preferences, "read", lambda: dict(engine_enabled=False, engine_volume=0, language="en"))
    monkeypatch.setattr(manual.pygame.display, "flip", lambda: shown.append(now))
    monkeypatch.setattr(manual, "FramePacer", lambda fps, flip: FramePacer(fps, flip, clock=lambda: now, sleep=sleep))
    monkeypatch.setattr(manual.ManualDriving, "run", inspect)
    manual.main(["--track", "circle", "--time-of-day", period, "--no-pad", "--fps", "60"])
    assert shown == pytest.approx([.010 + i/60 for i in range(3)])

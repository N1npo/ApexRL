"""Watching a trained policy in real time: ``python -m racing.train.watch RUN [--checkpoint best]
[--speed 1.0] [--size 1600x900] [--fps 60] [--max-frames N] [--device cpu]`` (design D10).

Frame::

    events -> acc += wall_dt * speed (unless paused or the episode has ended)
    while acc >= T (at most 20 steps):  prev = state; obs -> policy -> core.step(autoreset=False); acc -= T
                                         off / spin / stop: show the reason, restart on the line after end_pause
    alpha = acc / T; draw the car interpolated prev -> current (x, y linear, psi wrapped), HUD, overlay
    wait for the presentation deadline, then flip once

The car is driven by the same ``RaceEnvCore(n=1)`` with the run's environment config and
the same standing start as ``racing.env.evaluate``, so lap times match the evaluation;
the interpolation is only for drawing (the screen lags one agent step). Like evaluate,
the episode time limit does not end the drive. Wall clock, events, surface, ``present``
and the frame cap are injected for tests.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

from racing.render.forest import add_forest_options, use_forest  # noqa: E402

from racing.env import EnvConfig, RaceEnvCore  # noqa: E402
from racing.env.core import ACTION_DIM, OFF, REASONS, SPIN, STOP  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.physics import state as st  # noqa: E402
from racing.render.camera import follow, toggle_mode, zoom  # noqa: E402
from racing.render.clock import RtMeter  # noqa: E402
from racing.render.config import DriveConfig, RenderConfig  # noqa: E402
from racing.render import language
from racing.render.window import Window, set_app_icon, enter_fullscreen  # noqa: E402
from racing.render.dashboard import Dashboard  # noqa: E402
from racing.render.devices import KEY_ACTIONS, Action  # noqa: E402
from racing.render.draw import TrackArt, draw_frame  # noqa: E402
from racing.render.tyre_marks import TyreMarks  # noqa: E402
from racing.render.slip import slip_intensity  # noqa: E402
from racing.render.hud import HudModel, TextCache, draw_hud, fmt_lap, hud_model  # noqa: E402
from racing.track import Track, wrap_angle  # noqa: E402
from racing.train.pacing import FramePacer  # noqa: E402

CAR = 0
MAX_TICKS_PER_FRAME = 20
END_PAUSE = 2.0                           # s of wall time between the end of an episode and the restart
_ALLOWED = {Action.FULLSCREEN, Action.RESTART, Action.PAUSE, Action.ZOOM_IN, Action.ZOOM_OUT, Action.CAMERA,
            Action.VIEW, Action.LIGHTS}
_EPS = 1e-9
_END_TEXT = {"off": "OFF TRACK", "spin": "SPIN", "stop": "STOPPED"}
_FPS_TAU = DriveConfig().fps_tau


class AgentViewer:
    """A policy drives car 0 of a one-car core on ``surface`` in real time."""

    def __init__(
        self,
        track: Track,
        params: CarParams,
        env_cfg: EnvConfig,
        policy: Callable[[np.ndarray], np.ndarray],
        surface,
        *,
        events: Callable[[], list] | None = None,
        wall_clock: Callable[[], float] = time.perf_counter,
        present: Callable[[], None] | None = None,
        limit: Callable[[], None] | None = None,
        speed: float = 1.0,
        end_pause: float = END_PAUSE,
        render_cfg: RenderConfig | None = None,
        ui_scale: float = 1.0,
        run_name: str = "",
        track_name: str = "TRACK",
        forest_preview: bool = False,
        night: bool = False,
        checkpoint: str = "",
        reference: float | None = None,
        fps: float = 60.0,
    ) -> None:
        if not (math.isfinite(speed) and speed > 0.0):
            raise ValueError(f"speed must be > 0, got {speed!r}")
        self.track, self.params, self.policy, self.surface = track, params, policy, surface
        self.core = RaceEnvCore(track, params, 1, env_cfg)
        self.T = self.core.cfg.T
        # Dashboard only. Advance in simulation time, independent of presentation FPS.
        self._input_gain = -np.expm1(-self.T / np.array([0.100, 0.060, 0.060]))
        self.rcfg = render_cfg if render_cfg is not None else RenderConfig()
        self.tyre_marks = TyreMarks(params)
        self.art = TrackArt(track, self.rcfg)
        self.art.load_scenery(track_name, forest_preview)
        self.text_cache = TextCache(self.rcfg.hud_cache_size)
        self._h_down = False
        self.events = events if events is not None else pygame.event.get
        self.wall_clock, self.present, self.limit = wall_clock, present, limit
        self.speed, self.end_pause, self.ui_scale = float(speed), float(end_pause), ui_scale
        self.run_name, self.checkpoint, self.reference = run_name, checkpoint, reference
        self.rt = RtMeter(DriveConfig().rt_window)
        self.fps = float(fps)
        self.gt3 = True
        self.night = self.headlights = night
        self.paused = False
        self.acc = 0.0                    # s of simulation not yet stepped
        self.ticks = 0                    # agent steps since the viewer started
        self.frames = 0
        self.reason: str | None = None    # end reason of the current episode while waiting for the restart
        self.end_left = 0.0
        self.laps: list[tuple[float, bool]] = []    # laps of the current drive since the start line
        self.hud: HudModel | None = None
        self.dashboard = Dashboard(surface, ui_scale, track_name)
        self.window = Window()
        self.audio = None
        self.core.reset(seed=0)           # as racing.env.evaluate
        self._start()
        car = self.core.session.state[CAR]
        self.camera = follow(self.dashboard.camera(car), car, self.rcfg, math.inf)
        self.draw_state = self.core.session.state.copy()
        self._last = wall_clock()

    @property
    def sim_time(self) -> float:
        """Simulated time since the viewer started (whole agent steps), s."""
        return self.ticks * self.T

    # --- episode ---
    def _start(self) -> None:
        """Standing start on the start line; the session keeps the last and the best lap."""
        mask = np.ones(1, dtype=bool)
        self.obs = self.core.reset_cars(mask, 0.0, 0.0, 0.0, 0.0)
        self.tyre_marks.clear()
        self._mark_time = self.core.session.time[CAR]
        self._prev_slip = self._slip = np.zeros(4)
        self.dashboard.reset(self.core.session, self.params, CAR)
        if self.audio is not None:
            self.audio.reset()
        self.prev = self.core.session.state.copy()
        self._inputs = np.array([self.core.u[CAR], *self.core.pedals[CAR]])
        self._prev_inputs = self._inputs
        self.acc = 0.0
        self.reason = None
        self.laps = []

    def _tick(self) -> None:
        self.prev = self.core.session.state.copy()
        self._prev_inputs = self._inputs
        # Commit the pose we are leaving, even when several ticks share a frame.
        self._mark_time = self.core.session.time[CAR]
        self._prev_slip = self._slip
        self.tyre_marks.sample(self.prev, self._mark_time, self._prev_slip)
        a = np.asarray(self.policy(self.obs[0:1]), dtype=np.float64).reshape(1, ACTION_DIM)
        self.obs, _, _, _, info = self.core.step(a, autoreset=False)
        self._slip = slip_intensity(self.core.session.state[CAR], self.params)
        self.ticks += 1
        u = self.core.u[CAR]
        applied = np.array([u, *self.core.pedals[CAR]])
        self._inputs = self._prev_inputs + self._input_gain * (applied - self._prev_inputs)
        self.dashboard.sample(self.core.session, self.params, CAR, u, u * self.params.delta_max,
                              *self.core.pedals[CAR])
        if np.isfinite(info["lap_time"][CAR]):
            self.laps.append((float(info["lap_time"][CAR]), bool(info["lap_valid"][CAR])))
        code = int(info["reason"][CAR])
        if code in (OFF, SPIN, STOP):
            self.reason = REASONS[code]
            self.end_left = self.end_pause
            self.acc = 0.0
            self.prev = self.core.session.state.copy()

    def _apply(self, action: Action) -> None:
        if action == Action.FULLSCREEN:
            self.surface = self.window.toggle(self.surface)
        elif action == Action.RESTART:
            self._start()
        elif action == Action.PAUSE:
            self.paused = not self.paused
        elif action == Action.ZOOM_IN:
            self.camera = zoom(self.camera, +1, self.rcfg)
        elif action == Action.ZOOM_OUT:
            self.camera = zoom(self.camera, -1, self.rcfg)
        elif action == Action.LIGHTS:
            self.headlights = not self.headlights
        elif action == Action.VIEW:
            self.gt3 = not self.gt3
        elif action == Action.CAMERA:
            self.camera = toggle_mode(self.camera)

    def poll(self) -> list[Action]:
        """Viewer commands of the frame's events; driving commands are ignored (each KEYDOWN acts once)."""
        out = []
        for ev in self.events():
            if ev.type == pygame.QUIT:
                out.append(Action.QUIT)
            elif ev.type == pygame.WINDOWFOCUSLOST or (ev.type == pygame.KEYUP and ev.key == pygame.K_h):
                self._h_down = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_h:
                    if self._h_down:
                        continue
                    self._h_down = True
                if ev.key == pygame.K_q and getattr(ev, "mod", 0) & pygame.KMOD_CTRL:
                    out.append(Action.QUIT)
                elif KEY_ACTIONS.get(ev.key) in _ALLOWED:
                    out.append(KEY_ACTIONS[ev.key])
        return out

    # --- drawing ---
    @property
    def _display_alpha(self) -> float:
        return 1.0 if self.reason is not None else min(max(self.acc / self.T, 0.0), 1.0)

    def _interpolated(self) -> np.ndarray:
        cur = self.core.session.state
        if self.reason is not None:
            return cur.copy()
        alpha = self._display_alpha
        out = cur.copy()
        for i in (st.X, st.Y):
            out[:, i] = self.prev[:, i] + alpha * (cur[:, i] - self.prev[:, i])
        out[:, st.PSI] = self.prev[:, st.PSI] + alpha * wrap_angle(cur[:, st.PSI] - self.prev[:, st.PSI])
        return out

    def overlay_text(self) -> str:
        """The overlay as one string, lines joined by newlines."""
        return "\n".join(self.overlay_lines())

    def overlay_lines(self) -> list[str]:
        """Lines of the overlay: run and checkpoint, reference, laps of this drive, end reason."""
        lines = [f"{self.run_name}  {self.checkpoint}".strip()]
        if self.reference is not None:
            lines.append(language.label(f"REF {fmt_lap(self.reference)}"))
        if self.laps:
            lines.append(self._lap_summary())
        if self.reason is not None:
            if language.russian:
                reason = language.label(_END_TEXT[self.reason])
                lines.append(f"{reason} — рестарт через {max(self.end_left, 0.0):.1f} с")
                return lines
            lines.append(f"{_END_TEXT.get(self.reason, self.reason.upper())} ({self.reason}) - restart in {max(self.end_left, 0.0):.1f} s")
        return lines

    def _lap_summary(self) -> str:
        first = max(1, len(self.laps) - 3)
        prefix = "К" if language.russian else "L"
        return "  ".join(f"{prefix}{i} {fmt_lap(t)}{'' if valid else '*'}"
                         for i, (t, valid) in enumerate(self.laps[-4:], first))

    def _draw_overlay(self) -> None:
        c = self.rcfg
        size = max(1, int(round(c.hud_font_px * self.ui_scale)))
        pad = max(1, int(round(c.hud_pad_px * self.ui_scale)))
        W = self.surface.get_width()
        y = pad
        lines = self.overlay_lines()
        for i, line in enumerate(lines):
            warn = self.reason is not None and i == len(lines) - 1
            img = self.text_cache.get(line, size, c.hud_warn if warn else c.hud_text)
            self.surface.blit(img, (W - pad - img.get_width(), y))
            y += img.get_height()

    # --- loop ---
    def frame(self) -> bool:
        """One frame; False when the user asked to quit."""
        now = self.wall_clock()
        wall_dt = max(now - self._last, 0.0)
        self._last = now
        actions = self.poll()
        for action in actions:
            if action == Action.QUIT:
                return False
            self._apply(action)
        self.camera = self.dashboard.resize(self.surface, self.camera, self.core.session, self.params, CAR,
                                            mode_changed=Action.FULLSCREEN in actions)

        ticks0 = self.ticks
        if not self.paused:
            if self.reason is not None:
                self.end_left -= wall_dt
                if self.end_left <= 0.0:
                    self._start()
            else:
                self.acc += wall_dt * self.speed
                n = 0
                while self.acc + _EPS * self.T >= self.T and n < MAX_TICKS_PER_FRAME and self.reason is None:
                    self.acc = max(self.acc - self.T, 0.0)
                    self._tick()
                    n += 1
                if n == MAX_TICKS_PER_FRAME:
                    self.acc = min(self.acc, self.T)     # drop the lag instead of a catch-up spiral
            self.rt.add((self.ticks - ticks0) * self.T, wall_dt)
        if wall_dt > 0.0:
            a = 1.0 - math.exp(-wall_dt / _FPS_TAU)
            self.fps += a * (1.0 / wall_dt - self.fps)

        self.draw_state = self._interpolated()
        if not self.paused:
            alpha = self._display_alpha
            time_now = self._mark_time + alpha * (self.core.session.time[CAR] - self._mark_time)
            strength = self._prev_slip + alpha * (self._slip - self._prev_slip)
            self.tyre_marks.preview(self.draw_state, time_now, strength)
        session = replace(self.core.session, state=self.draw_state)
        self.camera = follow(self.camera, self.draw_state[CAR], self.rcfg, wall_dt)
        steer = np.array([self.core.u[CAR] * self.params.delta_max])
        draw_frame(
            self.dashboard.world, self.art, session, self.camera, steer,
            params=self.params, gt3=self.gt3, brakes=self.core.pedals[:, 1], smooth=True,
            minimap=self.dashboard.layout is None, tyre_marks=self.tyre_marks,
            night=self.night, headlights=self.headlights,
        )
        hud = hud_model(
            self.track, self.core.session, CAR, float(self.core.u[CAR]), float(self.core.pedals[CAR, 0]),
            float(self.core.pedals[CAR, 1]), False, self.fps, self.rt.ratio(), self.paused,
        )
        self.hud = replace(hud, assist="AGENT")
        if self.dashboard.layout is None:
            draw_hud(self.surface, self.hud, self.ui_scale, self.rcfg, self.text_cache)
            self.dashboard.draw_headlights(self.headlights)
            self._draw_overlay()
        else:
            inputs = self._prev_inputs + self._display_alpha * (self._inputs - self._prev_inputs)
            self.dashboard.draw(
                self.art, self.draw_state, self.hud, headlights=self.headlights, run_name=self.run_name, checkpoint=self.checkpoint,
                alpha=self._display_alpha,
                telemetry_offset=self.acc,
                inputs=inputs, tyre_delta=inputs[0] * self.params.delta_max,
                reference=f"REF {fmt_lap(self.reference)}" if self.reference is not None else "",
                laps=self._lap_summary() if self.laps else "",
                message=self.overlay_lines()[-1] if self.reason is not None else "",
            )
        if self.audio is not None:
            self.audio.update(self.surface, self.paused or self.reason is not None,
                              self.core.session.state[CAR], *self.core.pedals[CAR],
                              (self.ticks - ticks0) * self.T, art=self.art,
                              hint=self.core.session.hint[CAR], steer=steer[CAR])
        if self.present is not None:
            self.present()
        if self.limit is not None:
            self.limit()
        self.frames += 1
        return True

    def run(self, max_frames: int | None = None) -> int:
        """Run frames until quit or ``max_frames``; returns the number of frames drawn."""
        while max_frames is None or self.frames < max_frames:
            if not self.frame():
                break
        return self.frames


# --- command line ---

class _WindowClosed(Exception):
    """Quit during a long wait at a low frame rate."""


def _wait(seconds: float) -> None:
    # FramePacer rechecks its deadline after each sleep. Keep the SDL event
    # queue responsive at low caps without consuming queued viewer commands.
    time.sleep(min(seconds, 0.05))
    if seconds > 0.05 and pygame.event.peek(pygame.QUIT):
        raise _WindowClosed


def _presentation(fps: int) -> tuple[Callable[[], None], Callable[[], None] | None]:
    """The CLI waits only before flip. The second hook is for baseline comparisons."""
    flip = pygame.display.flip
    if fps <= 0:
        return flip, None
    return FramePacer(fps, flip, sleep=_wait), None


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
    ap = argparse.ArgumentParser(prog="python -m racing.train.watch", description="Watch a trained policy drive.")
    ap.add_argument("run", type=Path, help="run folder, e.g. runs\\tech-s0")
    ap.add_argument("--checkpoint", default="best", help="best | furthest | final | interrupted | a .zip file")
    ap.add_argument("--speed", type=float, default=1.0, help="simulation speed factor")
    ap.add_argument("--size", type=_size, default=d.window_size, help="window size in physical pixels, WxH")
    ap.add_argument("--time-of-day", choices=preferences.TIMES, default=preferences.read().get("time_of_day", "day"),
                    help="override saved lighting for this session")
    add_forest_options(ap)
    ap.add_argument("--fps", type=int, default=d.fps, help="target display rate (0 for uncapped)")
    ap.add_argument("--max-frames", type=int, default=None, help="quit with code 0 after N frames")
    ap.add_argument("--end-pause", type=float, default=END_PAUSE, help="s before the restart after a crash")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    return ap.parse_args(argv)


def watch(screen, args, run, scale, fullscreen=False, with_exit=False):
    from racing.render.audio import engine_output
    from .policy import as_policy
    from .reference import reference_lap_time

    t_ref = run.reference_lap if run.reference_lap is not None else reference_lap_time(run.track, run.params, run.env_cfg)
    with engine_output(run.params) as output:
        pygame.display.set_caption(f"ApexRL - {language.label('Agent demo')} - {run.name} - {run.checkpoint.name}")
        present, limit = _presentation(args.fps)
        viewer = AgentViewer(
            run.track, run.params, run.env_cfg, as_policy(run.model), screen,
            night=args.time_of_day == "night",
            forest_preview=use_forest(run.train_cfg.track, args.forest_preview),
            present=present, limit=limit,
            speed=args.speed, end_pause=args.end_pause, ui_scale=scale,
            run_name=run.name, track_name=run.train_cfg.track, checkpoint=run.checkpoint.name,
            reference=t_ref, fps=args.fps,
        )
        if with_exit:
            from racing.render.dashboard_layout import exit_rect

            viewer.dashboard.with_exit = True
            original = viewer.present
            text = language.font(22).render(language.label("Exit"), True, "white")

            def button():
                return exit_rect(viewer.surface.get_size())

            def present_exit():
                rect = button()
                pygame.draw.rect(viewer.surface, "#ba2532", rect, border_radius=4)
                viewer.surface.blit(text, text.get_rect(center=rect.center))
                original()

            def events():
                for event in pygame.event.get():
                    if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and button().collidepoint(event.pos):
                        yield pygame.event.Event(pygame.QUIT)
                    else:
                        yield event

            viewer.events = events
            viewer.present = present_exit
        if fullscreen:
            enter_fullscreen(viewer)
        viewer.audio = output
        try:
            viewer.run(args.max_frames)
        except _WindowClosed:
            return 0


def main(argv=None) -> int:
    language.activate()
    args = parse_args(argv)
    if not (math.isfinite(args.speed) and args.speed > 0.0):
        print(f"error: --speed must be > 0, got {args.speed}", file=sys.stderr)
        return 2
    from racing.render import dpi

    from .policy import load_run

    try:
        run = load_run(args.run, args.checkpoint, device=args.device)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dpi.enable_dpi_awareness()                          # before the display is initialised
    scale = dpi.ui_scale()
    pygame.display.init()
    pygame.font.init()
    try:
        set_app_icon()
        screen = pygame.display.set_mode(args.size, pygame.RESIZABLE)
        watch(screen, args, run, scale)
    finally:
        pygame.quit()
    return 0


if __name__ == "__main__":
    sys.exit(main())

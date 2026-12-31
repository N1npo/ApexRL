"""Manual driving loop (design D10 of add-render).

Frame order: events -> command and actions -> session actions (recover, restart) ->
steering assist (speed at the start of the frame) -> advance(k) if k > 0 -> camera
following -> draw_frame and draw_hud -> present -> frame cap.

Wall clock, input source, surface, ``present`` and the frame cap are injected, so tests run
hundreds of frames without a window, hardware or real waiting.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from racing.physics import CarParams, make_controls
from racing.physics import state as st
from racing.physics.abs import AbsState
from racing.sim.session import advance_with_abs
from racing.sim import Session, advance, make_session, recover, restart
from racing.track import Track

from .camera import follow, toggle_mode, zoom
from .clock import FrameClock, RtMeter
from .config import DriveConfig, RenderConfig
from .controls import rate_limit, steer_angle
from .assist import Assistance, correct
from .devices import Action, Command
from .dashboard import Dashboard
from .window import Window
from .draw import TrackArt, draw_frame
from .tyre_marks import TyreMarks
from .hud import HudModel, TextCache, draw_hud, hud_model

CAR = 0                                    # the car driven by the human


class InputSource(Protocol):
    def poll(self) -> list[Action]: ...
    def command(self, dt: float) -> Command: ...


class ManualDriving:
    """Real-time manual driving of car 0 of a session on ``surface``."""

    def __init__(
        self,
        track: Track,
        params: CarParams,
        surface,
        inputs: InputSource,
        *,
        session: Session | None = None,
        wall_clock: Callable[[], float] = time.perf_counter,
        present: Callable[[], None] | None = None,
        limit: Callable[[], None] | None = None,
        render_cfg: RenderConfig | None = None,
        drive_cfg: DriveConfig | None = None,
        ui_scale: float = 1.0,
        assist: bool = True,
        track_name: str = "TRACK",
        forest_preview: bool = False,
        night: bool = False,
    ) -> None:
        self.track, self.params, self.surface, self.inputs = track, params, surface, inputs
        self.rcfg = render_cfg if render_cfg is not None else RenderConfig()
        self.dcfg = drive_cfg if drive_cfg is not None else DriveConfig()
        self.session = session if session is not None else make_session(track, params, 0.0, 0.0, 0.0, 0.0)
        self.tyre_marks = TyreMarks(params)
        self.art = TrackArt(track, self.rcfg)
        self.art.load_scenery(track_name, forest_preview)
        self.text_cache = TextCache(self.rcfg.hud_cache_size)
        self.dashboard = Dashboard(surface, ui_scale, track_name)
        self.window = Window()
        self.dashboard.reset(self.session, params, CAR)
        car = self.session.state[CAR]
        self.camera = follow(self.dashboard.camera(car), car, self.rcfg, math.inf)
        self.clock = FrameClock(self.session.dt, self.dcfg.k_max)
        self.rt = RtMeter(self.dcfg.rt_window)
        self.wall_clock = wall_clock
        self.audio = None
        self.present = present
        self.limit = limit
        self.ui_scale = ui_scale
        self.abs_state = AbsState()
        self.assist = assist
        self.assistance = Assistance()
        self.gt3 = True
        self.night = self.headlights = night
        self.brakes = np.zeros(self.session.n)
        self.paused = False
        self.gear_pending = False
        self.u = 0.0                       # steering position after the rate limit
        self.delta = 0.0                   # front wheel angle of the last frame, rad
        self.fps = float(self.dcfg.fps)
        self.last_k = 0
        self.frames = 0
        self.hud: HudModel | None = None
        self._last = wall_clock()

    # --- actions ---
    def _apply(self, action: Action) -> None:
        mask = np.zeros(self.session.n, dtype=bool)
        mask[CAR] = True
        if action == Action.FULLSCREEN:
            self.surface = self.window.toggle(self.surface)
        elif action == Action.GEAR:
            self.gear_pending = True
        elif action in (Action.RECOVER, Action.RESTART):
            reset = recover if action == Action.RECOVER else restart
            self.session = reset(self.track, self.params, self.session, mask)
            if action == Action.RECOVER:
                self.tyre_marks.disconnect()
            else:
                self.tyre_marks.clear()
            self.brakes[CAR] = 0.0
            self.assistance = Assistance()
            self.abs_state = AbsState()
            self.delta = 0.0
            self.u = 0.0
            self.dashboard.reset(self.session, self.params, CAR)
            if self.audio is not None:
                self.audio.reset()
        elif action == Action.PAUSE:
            self.paused = not self.paused
        elif action == Action.PAUSE_ON:
            self.paused = True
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
        elif action == Action.ASSIST:
            self.assist = not self.assist
            self.assistance = Assistance()
            self.abs_state = AbsState()

    # --- loop ---
    def frame(self) -> bool:
        """One frame; False when the user asked to quit."""
        now = self.wall_clock()
        wall_dt = max(now - self._last, 0.0)
        self._last = now

        actions = self.inputs.poll()
        for action in actions:
            if action == Action.QUIT:
                return False
            self._apply(action)
        self.camera = self.dashboard.resize(self.surface, self.camera, self.session, self.params, CAR,
                                            mode_changed=Action.FULLSCREEN in actions)

        k = self.clock.tick(wall_dt, self.paused)
        dt_sim = k * self.session.dt
        cmd = self.inputs.command(dt_sim)
        car = self.session.state[CAR]
        v = math.hypot(car[st.VX], car[st.VY])
        self.u = rate_limit(self.u, cmd.x_target, dt_sim, self.dcfg.steer_rate)
        if k > 0:
            self.delta = steer_angle(self.u, v, self.params, self.assist, self.dcfg)
            if self.assist and not self.gear_pending:
                self.assistance = correct(car, self.params, self.dcfg, self.delta, cmd.throttle,
                                          dt_sim, self.assistance)
            else:
                self.assistance = Assistance(cmd.throttle, cmd.throttle, self.delta, self.delta)
            throttle = self.assistance.throttle
            self.delta = self.assistance.delta
            controls = make_controls(self.session.n)
            controls[CAR] = (
                throttle, cmd.brake, self.delta, -car[st.GEAR] if self.gear_pending else 0.0,
            )
            if self.assist and cmd.brake > 0:
                self.session, _, self.abs_state = advance_with_abs(
                    self.track, self.params, self.session, controls, k, CAR, self.abs_state)
            else:
                self.abs_state = AbsState()
                self.session, _ = advance(self.track, self.params, self.session, controls, k)
            self.tyre_marks.sample(self.session.state, self.session.time[CAR])
            # GT3 lamps and night spill follow the pedal, including ABS pressure dumps.
            self.brakes[CAR] = cmd.brake
            brake = self.abs_state.brake(cmd.brake, self.params)
            self.dashboard.sample(self.session, self.params, CAR, self.u, self.delta, throttle, brake)
            self.gear_pending = False
        if not self.paused:
            self.rt.add(dt_sim, wall_dt)
        if wall_dt > 0.0:
            a = 1.0 - math.exp(-wall_dt / self.dcfg.fps_tau)
            self.fps += a * (1.0 / wall_dt - self.fps)
        self.last_k = k

        self.camera = follow(self.camera, self.session.state[CAR], self.rcfg, wall_dt)
        steer = np.zeros(self.session.n)
        applied = self.dashboard.readings
        steer[CAR] = applied.delta
        draw_frame(
            self.dashboard.world, self.art, self.session, self.camera, steer,
            params=self.params, gt3=self.gt3, brakes=self.brakes, smooth=True,
            minimap=self.dashboard.layout is None, tyre_marks=self.tyre_marks,
            night=self.night, headlights=self.headlights,
        )
        self.hud = hud_model(
            self.track, self.session, CAR, applied.u, applied.throttle, applied.brake,
            self.assist, self.fps, self.rt.ratio(), self.paused,
            requested_brake=self.brakes[CAR],
            abs_icon=("hidden" if not self.assist else
                      "amber" if not self.paused and self.abs_state.amber else "grey"),
            requested_throttle=self.assistance.request,
            esp=("hidden" if not self.assist else
                 "amber" if not self.paused and self.assistance.amber else "grey"),
        )
        if self.dashboard.layout is None:
            draw_hud(self.surface, self.hud, self.ui_scale, self.rcfg, self.text_cache)
            self.dashboard.draw_headlights(self.headlights, self.hud.esp, self.hud.abs_icon)
        else:
            self.dashboard.draw(self.art, self.session.state, self.hud, headlights=self.headlights)
        if self.audio is not None:
            self.audio.update(self.surface, self.paused, self.session.state[CAR],
                              applied.throttle, applied.brake, dt_sim, art=self.art,
                              hint=self.session.hint[CAR], steer=applied.delta)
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

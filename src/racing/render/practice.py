"""Interactive practice client. Slot indices never depend on leaderboard order."""

from dataclasses import replace
import math
import time

import numpy as np
import pygame

from racing.physics import state as st
from racing.practice import Practice

from . import language
from .audio import engine_output
from .camera import follow, toggle_mode, zoom
from .clock import RtMeter
from .config import RenderConfig
from .dashboard import Dashboard
from .dashboard_layout import exit_rect
from .devices import Action, InputDevices
from .draw import draw_frame, PRACTICE_COLORS, TrackArt
from .forest import use_forest
from .hud import draw_hud, fmt_lap, hud_model, TextCache
from .pacing import FramePacer
from .tyre_marks import GridMarks
from .window import Window, enter_fullscreen

REASON = {"off": "OFF TRACK", "spin": "SPIN", "stop": "STOPPED"}


class Software:
    """The normal path needs no GL modules or display for offscreen tests."""
    def draw(self, viewer):
        viewer.draw_world(draw_frame)
        viewer.draw_overlay()

    def finish_overlay(self, surface):
        pass

    def present(self):
        pygame.display.flip()

    def close(self):
        pass


class PracticeViewer:
    def __init__(self, race, names, surface, inputs, track_name, scale=1., night=False):
        self.race, self.names, self.surface, self.inputs = race, names, surface, inputs
        self.focus = race.driver or 0
        self.scale = scale
        self.audio = None
        self.window = Window()
        self.cfg = RenderConfig()
        self.art = TrackArt(race.track, self.cfg)
        self.art.load_scenery(track_name, use_forest(track_name, None))
        self.marks = GridMarks(race)
        self.cache = TextCache()
        self.dashboard = Dashboard(surface, scale, track_name)
        self.dashboard.with_exit = True
        self.camera = self.dashboard.camera(race.state[self.focus])
        self.paused = False
        self.night = self.headlights = night
        self.gt3 = True
        self.fps = 60.
        self.rt = RtMeter()
        self.output = Software()
        self.notice = ""
        self.recovery_time = 0.
        self.reset_view()

    def bind(self, surface):
        self.surface = surface
        self.camera = self.dashboard.resize(surface, self.camera, self.race.sessions[self.focus],
                                            self.race.params, 0, mode_changed=True)

    def enable_gl(self, fullscreen=False, *, mode=pygame.display.set_mode):
        from .practice_output import open_output
        self.output = open_output(self, fullscreen, mode)

    def fallback(self, reason):
        from .practice_output import recover
        start = time.perf_counter()
        size = pygame.display.get_window_size() if pygame.display.get_surface() else None
        self.output.close()
        self.output = Software()
        recover(self, reason, size)
        self.recovery_time += time.perf_counter() - start

    def present(self):
        try:
            self.output.present()
        except (pygame.error, OSError, RuntimeError) as error:
            if isinstance(self.output, Software):
                raise
            self.fallback(error)
            self.output.draw(self)
            self.output.present()

    def reset_view(self):
        race, i = self.race, self.focus
        self.dashboard.reset(race.sessions[i], race.params, 0)
        self.camera = follow(self.camera, race.state[i], self.cfg, math.inf)
        if self.audio is not None:
            # New generation fades out the previous engine and tyre voices together.
            self.audio.reset()

    def events(self, events):
        race = self.race
        for event in events:
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.exit.collidepoint(event.pos):
                return False
            if event.type == pygame.KEYDOWN and race.driver is None:
                index = event.key - pygame.K_1
                if 0 <= index < len(self.names) and index != self.focus:
                    self.focus = index
                    self.reset_view()
        actions = self.inputs.handle(events)
        if Action.QUIT in actions:
            return False
        if not isinstance(self.output, Software) and (
            Action.FULLSCREEN in actions or Action.VIEW in actions
            or pygame.display.get_window_size() != self.surface.get_size()
            or any(e.type in (pygame.WINDOWDISPLAYCHANGED, pygame.VIDEORESIZE) for e in events)
        ):
            self.fallback("mode")
        for action in actions:
            if action == Action.FULLSCREEN:
                self.surface = self.window.toggle(self.surface)
            elif action == Action.PAUSE:
                self.paused = not self.paused
            elif action == Action.PAUSE_ON:
                self.paused = True
            elif action == Action.CAMERA:
                self.camera = toggle_mode(self.camera)
            elif action == Action.VIEW:
                self.gt3 = not self.gt3
            elif action == Action.LIGHTS:
                self.headlights = not self.headlights
            elif action in (Action.ZOOM_IN, Action.ZOOM_OUT):
                self.camera = zoom(self.camera, 1 if action == Action.ZOOM_IN else -1, self.cfg)
            elif race.driver is not None:
                if action == Action.GEAR:
                    race.gear_pending = True
                elif action == Action.ASSIST:
                    race.toggle_assist()
                elif action == Action.RECOVER and Action.RESTART not in actions:
                    race.restore(race.driver)
        self.camera = self.dashboard.resize(self.surface, self.camera, race.sessions[self.focus],
                                            race.params, 0, mode_changed=Action.FULLSCREEN in actions)
        if Action.RESTART in actions:
            race.restart()
            self.inputs.kb_throttle = self.inputs.kb_brake = self.inputs.kb_x = 0.
            self.marks.clear()
            self.rt = RtMeter()
            self.reset_view()
        return actions

    @property
    def exit(self):
        return exit_rect(self.surface.get_size())

    def frame(self, elapsed, events):
        race = self.race
        paused = self.paused
        actions = self.events(events)
        if actions is False:
            return False
        if paused or self.paused or Action.RESTART in actions:
            elapsed = 0.
        duration = int(race.remainder + elapsed / race.dt + 1e-9) * race.dt
        cmd = self.inputs.command(duration) if race.driver is not None else None
        dt = race.frame(elapsed, cmd, self.paused) * race.dt
        i = self.focus
        if i in race.restored:
            self.reset_view()
        if dt or race.restored:
            self.marks.sample(race)
        race.restored.clear()
        if elapsed:
            self.rt.add(dt, elapsed)
            self.fps += (1 / elapsed - self.fps) * (1 - math.exp(-elapsed / race.drive.fps_tau))
        car = race.state[i]
        self.camera = follow(self.camera, car, self.cfg, elapsed)
        # Draw live poses together. Boundary data only changes at completed intervals.
        current = replace(race.sessions[i], state=car[None, :], steps=np.array([race.steps]))
        throttle, brake, steer, _ = race.controls[i]
        assist = i == race.driver and race.assist
        actual = race.abs_state.brake(brake, race.params) if assist else brake
        dash = self.dashboard
        dash.sample(current, race.params, 0, race.u[i], steer, throttle, actual)

        self.prepare_hud(current, throttle, brake, actual, assist)
        try:
            self.output.draw(self)
        except (pygame.error, OSError, RuntimeError) as error:
            if isinstance(self.output, Software):
                raise
            self.fallback(error)
            self.output.draw(self)
        if self.audio is not None:
            self.audio.update(self.surface, self.paused or bool(race.reasons[i]), car, throttle, actual, dt,
                              art=self.art, hint=current.hint[0], steer=steer)
            # Audio may add its device warning to the HUD. Do not replay audio on fallback.
            try:
                self.output.finish_overlay(self.surface)
            except (pygame.error, OSError, RuntimeError) as error:
                self.fallback(error)
                self.output.draw(self)
        return True

    def prepare_hud(self, current, throttle, brake, actual, assist):
        race, i = self.race, self.focus

        def icon(active):
            if i != race.driver:
                return None
            if not assist:
                return "hidden"
            return "amber" if active and not self.paused else "grey"

        hud = hud_model(race.track, current, 0, race.u[i], throttle, actual, assist, self.fps,
                        self.rt.ratio(), self.paused, requested_brake=brake,
                        requested_throttle=race.assistance.request if assist else throttle,
                        esp=icon(race.assistance.amber), abs_icon=icon(race.abs_state.amber))
        if i != race.driver:
            hud = replace(hud, assist="AGENT")
        self.hud = hud

    def draw_world(self, render):
        race, dash, i = self.race, self.dashboard, self.focus
        render(dash.world, self.art, race, self.camera, race.controls[:, st.STEER],
               params=race.params, gt3=self.gt3, brakes=race.controls[:, st.BRAKE], smooth=True,
               minimap=dash.layout is None, tyre_marks=self.marks, night=self.night,
               headlights=self.headlights, focus=i)

    def draw_overlay(self):
        dash, hud, race, i = self.dashboard, self.hud, self.race, self.focus
        if dash.layout is None:
            draw_hud(self.surface, hud, self.scale, self.cfg, self.cache)
            dash.draw_headlights(self.headlights, hud.esp, hud.abs_icon)
        else:
            dash.draw(self.art, race.state, hud, headlights=self.headlights, focus=i)
        self.table()
        pygame.draw.rect(self.surface, "#ba2532", self.exit, border_radius=4)
        label = self.cache.get(language.label("Exit"), 20, (255, 255, 255))
        self.surface.blit(label, label.get_rect(center=self.exit.center))
        if self.notice:
            label = self.cache.get(self.notice, 16, (255, 255, 255))
            if dash.layout is not None:
                world = dash.layout.world
                anchor = (world.right - 10, world.top + 9)
            else:
                minimap = pygame.Rect(self.art.minimap(*self.surface.get_size()).rect)
                anchor = (minimap.right - 2, minimap.bottom + 8)
            rect = label.get_rect(topright=anchor)
            self.surface.fill("#111821", rect.inflate(8, 4))
            self.surface.blit(label, rect)

    def table(self):
        race = self.race
        world = self.dashboard.world
        line = min(26, max(18, self.camera.H // 25))
        width = min(510, max(320, self.camera.W // 2 - 42), self.camera.W - 18)
        left = self.camera.W - width - 10
        height = line * (len(self.names) + 2)
        top = self.camera.H - height - (max(42, 2 * line) if self.dashboard.layout else 42)
        pygame.draw.rect(world, "#111821", (left, top, width, height), border_radius=6)

        def cell(row, x, text, span, color="#e1e9ed"):
            img = self.cache.get(text, line - 2, pygame.Color(color))
            if span <= 0:
                return
            if img.get_width() > span:
                img = pygame.transform.smoothscale(img, (span, img.get_height()))
            world.blit(img, (left + 8 + x, top + row * line + (line - img.get_height()) // 2))

        ru = language.russian
        cell(0, 0, "Участник" if ru else "Driver", 130)
        cell(0, width - 226, "Лучший" if ru else "Best", 80)
        cell(0, width - 134, "Разрыв" if ru else "Gap", 67)
        cell(0, width - 59, "Круги" if ru else "Laps", 44)
        for row, (i, best, gap, laps) in enumerate(race.standings(), 1):
            if i == self.focus:
                pygame.draw.rect(world, "#2c3949", (left, top + line * row, width, line))
            reason = race.reasons[i]
            name = self.names[i]
            if reason:
                name = f"{language.label(REASON[reason])}  {(race.until[i]-race.steps)*race.dt:.1f}  ·  {name}"
            cell(row, 0, f"{i+1}   {name}", width - 234, PRACTICE_COLORS[i])
            cell(row, width - 226, fmt_lap(best), 84)
            cell(row, width - 134, f"+{gap:.3f}" if np.isfinite(gap) else "—", 65)
            cell(row, width - 59, str(laps), 42)
        current, best = race.sectors(self.focus)

        def fmt(t):
            return f"{t:.3f}" if np.isfinite(t) else "—"
        splits = "     ".join(f"S{j+1}  {fmt(a)} / {fmt(b)}" for j, (a, b) in enumerate(zip(current, best)))
        cell(len(self.names) + 1, 0, splits, width - 16, PRACTICE_COLORS[self.focus])


def drive_grid(screen, args, scale, fullscreen, grid, slots, setups):
    track, params, policies = grid
    race = Practice(track, params, policies, [s.cfg if s else None for s in setups])
    human = "Водитель" if language.russian else "Driver"
    names = [f"{s.run} · {s.path.name}" if s else human for s in slots]
    inputs = InputDevices(race.drive, use_pad=not args.no_pad)
    viewer = None
    try:
        if inputs.module is not None and hasattr(inputs.module, "get_count"):
            for i in range(inputs.module.get_count()):
                inputs._open(i)
        viewer = PracticeViewer(race, names, screen, inputs, args.track, scale, args.time_of_day == "night")
        if getattr(args, "practice_gl", False):
            viewer.enable_gl(fullscreen)
        if fullscreen:
            enter_fullscreen(viewer)
        with engine_output(params) as viewer.audio:
            present = FramePacer(args.fps, viewer.present)
            last = time.perf_counter()
            while True:
                now = time.perf_counter()
                if not viewer.frame(now - last, pygame.event.get()):
                    break
                last = now
                present()
                if viewer.recovery_time:
                    last += viewer.recovery_time
                    viewer.recovery_time = 0.
                    present = FramePacer(args.fps, viewer.present)
    finally:
        if viewer is not None:
            viewer.output.close()
        for iid in list(inputs.pads):
            inputs._close(iid)

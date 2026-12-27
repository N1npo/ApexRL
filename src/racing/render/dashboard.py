"""Shared race instruments. Only interactive clients own dashboard state."""

from dataclasses import dataclass, replace
from math import hypot

import pygame

from racing.physics import state as st
from racing.render.camera import Camera
from racing.render.draw import slip_ratio
from racing.render.hud import HudModel


@dataclass(frozen=True, slots=True)
class Readings:
    """Applied controls and tyre slip at one completed simulation step."""

    u: float
    delta: float
    throttle: float
    brake: float
    slip: tuple[float, ...]


class Dashboard:
    """Keep the world viewport separate from native-resolution instruments."""

    def __init__(self, surface: pygame.Surface, ui_scale: float, track_name: str):
        self.track_name = track_name.upper()
        self.with_exit = False
        self.ui_scale = ui_scale
        self.telemetry = self.force = self.instruments = None
        self.readings = Readings(0, 0, 0, 0, (0,) * 4)
        self._layout(surface)

    def _layout(self, surface):
        from .dashboard_layout import DashboardChrome, layout

        self.surface = self.world = surface
        self.size = surface.get_size()
        self.layout = layout(self.size, self.ui_scale)
        self.chrome = self.plot = None
        if self.layout is not None:
            from .gforce import GForce
            from .instruments import Instruments
            from .telemetry_plot import TelemetryPlot

            # pygame 2.6 aalines can sample unrelated pixels on narrow subsurfaces.
            # Keep full row pitch and paint the sidebar over the unused strip.
            world = self.layout.world
            self.world = surface.subsurface((0, world.top, surface.get_width(), world.h))
            self.world.set_clip((0, 0, *world.size))
            self.chrome = DashboardChrome(self.layout, self.ui_scale)
            if self.instruments is None:
                self.instruments = Instruments()
                self.force = GForce()
            self.plot = TelemetryPlot(self.layout.telemetry, self.ui_scale)

    def resize(self, surface, camera, session, params, car, *, mode_changed=False):
        """Rebuild pixel-sized views without resetting simulation-time histories."""
        # A mode switch may replace the pixel buffer without changing the size.
        if not mode_changed and surface is self.surface and surface.get_size() == self.size:
            return camera
        self._layout(surface)
        if self.layout is not None and self.telemetry is None:
            # First expansion from compact mode can happen while paused.
            r = self.readings
            self.sample(session, params, car, r.u, r.delta, r.throttle, r.brake)
        w, h, inset = self._viewport()
        return replace(camera, W=w, H=h, vertical_inset=inset, scale=camera.scale * h / camera.H)

    def _viewport(self):
        w, h = self.layout.world.size if self.layout else self.world.get_size()
        # Reserve at least 90 px for overlays plus a pixel for camera rounding.
        inset = max(91, round(.16 * h)) if self.layout else 0
        return w, h, inset

    def camera(self, car):
        w, h, inset = self._viewport()
        return Camera(float(car[st.X]), float(car[st.Y]), 0.0, 1.0, w, h, vertical_inset=inset)

    def sample(self, session, params, car, u, delta, throttle, brake):
        """Sample once per advance, including multiple agent steps in one frame."""
        state = session.state[car]
        slip = tuple(slip_ratio(state[None, :], params)[0])
        self.readings = Readings(float(u), float(delta), float(throttle), float(brake), slip)
        if self.force is not None:
            t = float(session.steps[car] * session.dt)
            self.force.sample(t, float(state[st.AX_F] / params.g), float(state[st.AY_F] / params.g))
            if self.telemetry is None:
                from .telemetry import Telemetry

                self.telemetry = Telemetry(session.dt)
            speed = 3.6 * hypot(state[st.VX], state[st.VY])
            self.telemetry.sample(t, speed, throttle, brake, u)

    def reset(self, session, params, car):
        if self.force is not None:
            self.force.reset()
            if self.telemetry is not None:
                self.telemetry.reset()
        self.sample(session, params, car, 0, 0, 0, 0)

    def draw(self, art, state, hud: HudModel, *, inputs=None, tyre_delta=None, alpha=1.0,
             telemetry_offset=0.0, **viewer):
        from .draw import draw_dashboard_map

        panel = self.layout
        self.chrome.draw(self.surface, hud, self.track_name, with_exit=self.with_exit, **viewer)
        draw_dashboard_map(self.surface, panel.track, art, state)
        r = self.readings
        self.instruments.draw_tyres(self.surface, panel.tyres, r.slip, r.delta if tyre_delta is None else tyre_delta)
        if inputs is None:
            inputs = (r.u, r.throttle, r.brake)
        self.instruments.draw_inputs(self.surface, panel.inputs, *inputs)
        self.force.draw(self.surface, panel.force, alpha)
        if self.telemetry is not None:
            self.plot.draw(self.surface, self.telemetry, telemetry_offset)

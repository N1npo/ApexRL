"""Shared race instruments. Only interactive clients own dashboard state."""

from dataclasses import dataclass, replace
from functools import lru_cache
from math import hypot

import pygame

from racing.physics import state as st
from racing.render.camera import Camera
from racing.render.draw import slip_ratio
from racing.render.hud import HudModel


@lru_cache(maxsize=32)
def _headlight_icon(r: int, enabled: bool) -> pygame.Surface:
    """Premultiplied low-beam symbol, rasterized only when size or state changes."""
    scale = 8
    w, h = 4*r, 3*r
    image = pygame.Surface((w*scale, h*scale), pygame.SRCALPHA)
    color = (96, 245, 164) if enabled else (127, 136, 146)
    unit = r*scale
    stroke = max(10, round(.25*unit))

    # A straight lens and a semicircular reflector share the same tangents.
    box = pygame.Rect(2*unit, round(.27*unit), 2*unit, round(2.2*unit))
    for rect, ink in ((box, color), (box.inflate(-2*stroke, -2*stroke), (0, 0, 0, 0))):
        radius = rect.h//2
        pygame.draw.rect(image, ink, rect, border_top_right_radius=radius,
                         border_bottom_right_radius=radius)

    # Round caps keep all three slanted rays equally long at small sizes.
    for i in range(3):
        y = box.top + stroke//2 + i*(box.h-stroke)//2
        start = (stroke//2, y + round(.46*unit))
        end = (round(1.55*unit), y)
        pygame.draw.line(image, color, start, end, stroke)
        for point in (start, end):
            pygame.draw.circle(image, color, point, stroke//2)
    return pygame.transform.smoothscale(image, (w, h))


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

    def draw_headlights(self, enabled):
        if self.layout:
            slot = self.chrome.indicator_strip(self.surface, count=1)
            r = max(4, min(round(slot.h * .24), slot.w // 4))
            x, y = slot.center
        else:
            r = max(4, min(round(8*self.ui_scale), self.size[0]//40))
            x, y = self.size[0]-3*r, self.size[1]-2*r
            pygame.draw.rect(self.surface, (14, 15, 17), (x-3*r, y-2*r, 6*r, 4*r), border_radius=r)
        icon = _headlight_icon(r, enabled)
        self.surface.blit(icon, icon.get_rect(center=(x, y)), special_flags=pygame.BLEND_PREMULTIPLIED)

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

    def draw(self, art, state, hud: HudModel, *, headlights=False, inputs=None, tyre_delta=None, alpha=1.0,
             telemetry_offset=0.0, **viewer):
        from .draw import draw_dashboard_map

        panel = self.layout
        self.chrome.draw(self.surface, hud, self.track_name, with_exit=self.with_exit, **viewer)
        self.draw_headlights(headlights)
        draw_dashboard_map(self.surface, panel.track, art, state)
        r = self.readings
        self.instruments.draw_tyres(self.surface, panel.tyres, r.slip, r.delta if tyre_delta is None else tyre_delta)
        if inputs is None:
            inputs = (r.u, r.throttle, r.brake)
        self.instruments.draw_inputs(self.surface, panel.inputs, *inputs)
        self.force.draw(self.surface, panel.force, alpha)
        if self.telemetry is not None:
            self.plot.draw(self.surface, self.telemetry, telemetry_offset)

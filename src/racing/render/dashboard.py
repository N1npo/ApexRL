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


@lru_cache(maxsize=32)
def _esp_icon(r: int, amber: bool) -> pygame.Surface:
    """Rear view, cut-out glass and two offset tyre trails, supersampled like the lights."""
    image = pygame.Surface((320, 320), pygame.SRCALPHA)
    ink = (255, 181, 31) if amber else (127, 136, 146)
    clear = (0, 0, 0, 0)
    pygame.draw.polygon(image, ink, [(54, 100), (86, 20), (234, 20), (266, 100)])
    pygame.draw.polygon(image, clear, [(86, 84), (104, 42), (216, 42), (234, 84)])
    pygame.draw.rect(image, ink, (38, 89, 244, 78), border_radius=21)
    for x in (80, 240):
        pygame.draw.rect(image, clear, (x-21, 109, 42, 19), border_radius=7)
        pygame.draw.rect(image, ink, (x-19, 151, 38, 40), border_radius=9)
        path = [(x+dx, y) for dx, y in ((0, 212), (-18, 220), (-21, 231), (-12, 240),
                                          (20, 253), (28, 264), (23, 277), (-12, 301))]
        pygame.draw.lines(image, ink, False, path, 21)
        for point in path:
            pygame.draw.circle(image, ink, point, 10)
    return pygame.transform.smoothscale(image, (4*r, 4*r))


@lru_cache(maxsize=32)
def _abs_icon(r: int, amber: bool) -> pygame.Surface:
    """Brake brackets around a compact ABS wordmark."""
    ink = (255, 181, 31) if amber else (127, 136, 146)
    image = pygame.Surface((400, 320), pygame.SRCALPHA)
    for start in (.0, 3.14159):
        pygame.draw.arc(image, ink, (8, 8, 384, 304), start - .88, start + .88, 23)
    word = pygame.font.Font(None, 156).render("ABS", True, ink)
    image.blit(word, word.get_rect(center=(200, 160)))
    return pygame.transform.smoothscale(image.premul_alpha(), (5*r, 4*r))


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

    def draw_headlights(self, enabled, esp=None, abs_icon=None):
        count = 3 if abs_icon is not None else (1 if esp is None else 2)
        if self.layout:
            slots = self.chrome.indicator_strip(self.surface, count)
            slot = slots[0]
            r = max(4, min(round(slot.h * .24), slot.w // 4))
            x, y = slot.center
        else:
            r = max(4, min(round(8*self.ui_scale), self.size[0]//40))
            x, y = self.size[0]-3*r, self.size[1]-2*r
            slots = [pygame.Rect(x-3*r-6*r*i, y-2*r, 6*r, 4*r) for i in range(count)]
            pygame.draw.rect(self.surface, (14, 15, 17), slots[-1].union(slots[0]), border_radius=r)
        icon = _headlight_icon(r, enabled)
        self.surface.blit(icon, icon.get_rect(center=(x, y)), special_flags=pygame.BLEND_PREMULTIPLIED)
        if esp in ("grey", "amber"):
            icon = _esp_icon(r, esp == "amber")
            self.surface.blit(icon, icon.get_rect(center=slots[1].center), special_flags=pygame.BLEND_PREMULTIPLIED)

        if abs_icon in ("grey", "amber"):
            icon = _abs_icon(r, abs_icon == "amber")
            self.surface.blit(icon, icon.get_rect(center=slots[2].center), special_flags=pygame.BLEND_PREMULTIPLIED)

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
             telemetry_offset=0.0, focus=None, **viewer):
        from .draw import draw_dashboard_map

        panel = self.layout
        self.chrome.draw(self.surface, hud, self.track_name, with_exit=self.with_exit, **viewer)
        self.draw_headlights(headlights, hud.esp, hud.abs_icon)
        if focus is None:
            draw_dashboard_map(self.surface, panel.track, art, state)
        else:
            draw_dashboard_map(self.surface, panel.track, art, state, focus=focus)
        r = self.readings
        self.instruments.draw_tyres(self.surface, panel.tyres, r.slip, r.delta if tyre_delta is None else tyre_delta)
        if inputs is None:
            inputs = (r.u, r.throttle, r.brake, hud.requested_throttle, hud.requested_brake)
        self.instruments.draw_inputs(self.surface, panel.inputs, *inputs)
        self.force.draw(self.surface, panel.force, alpha)
        if self.telemetry is not None:
            self.plot.draw(self.surface, self.telemetry, telemetry_offset)

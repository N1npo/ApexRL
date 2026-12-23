"""Shared race instruments. Only interactive clients own dashboard state."""

from dataclasses import dataclass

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
        from .dashboard_layout import DashboardChrome, layout

        self.surface = surface
        self.track_name = track_name.upper()
        self.layout = layout(surface.get_size(), ui_scale)
        self.world = surface
        self.readings = Readings(0, 0, 0, 0, (0,) * 4)
        if self.layout is not None:
            from .gforce import GForce
            from .instruments import Instruments

            # pygame 2.6 aalines can sample unrelated pixels on narrow subsurfaces.
            # Keep full row pitch and paint the sidebar over the unused strip.
            world = self.layout.world
            self.world = surface.subsurface((0, world.top, surface.get_width(), world.h))
            self.world.set_clip((0, 0, *world.size))
            self.chrome = DashboardChrome(self.layout, ui_scale)
            self.instruments = Instruments()
            self.force = GForce()

    def camera(self, car):
        w, h = self.layout.world.size if self.layout else self.world.get_size()
        return Camera(float(car[st.X]), float(car[st.Y]), 0.0, 1.0, w, h,
                      vertical_inset=round(.16 * h) if self.layout else 0)

    def sample(self, session, params, car, u, delta, throttle, brake):
        """Sample once per advance, including multiple agent steps in one frame."""
        state = session.state[car]
        slip = tuple(slip_ratio(state[None, :], params)[0])
        self.readings = Readings(float(u), float(delta), float(throttle), float(brake), slip)
        if self.layout is not None:
            self.force.sample(float(session.steps[car] * session.dt),
                              float(state[st.AX_F] / params.g), float(state[st.AY_F] / params.g))

    def reset(self, session, params, car):
        if self.layout is not None:
            self.force.reset()
        self.sample(session, params, car, 0, 0, 0, 0)

    def draw(self, art, state, hud: HudModel, *, inputs=None, tyre_delta=None, alpha=1.0, **viewer):
        from .draw import draw_dashboard_map

        panel = self.layout
        self.chrome.draw(self.surface, hud, self.track_name, **viewer)
        draw_dashboard_map(self.surface, panel.track, art, state)
        r = self.readings
        self.instruments.draw_tyres(self.surface, panel.tyres, r.slip, r.delta if tyre_delta is None else tyre_delta)
        if inputs is None:
            inputs = (r.u, r.throttle, r.brake)
        self.instruments.draw_inputs(self.surface, panel.inputs, *inputs)
        self.force.draw(self.surface, panel.force, alpha)

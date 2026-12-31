"""HUD: a pure model (numbers and ready strings) and its drawing (design D6 of add-render).

:func:`hud_model` does not depend on pygame; pygame is imported only inside the drawing
part (:class:`TextCache`, :func:`draw_hud`).
"""

from __future__ import annotations
from . import language


import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from racing.physics import state as st
from racing.sim import Session
from racing.track import Track, laps

from .config import RenderConfig

NO_TIME = "-:--.---"


def fmt_lap(t: float) -> str:
    """Lap time as m:ss.mmm (rounded to the millisecond); NaN gives -:--.---."""
    if not math.isfinite(t):
        return NO_TIME
    ms = int(round(t * 1000.0))
    return f"{ms // 60000}:{(ms // 1000) % 60:02d}.{ms % 1000:03d}"


@dataclass(frozen=True)
class HudModel:
    speed: str              # "180 km/h"
    gear: str               # "D" / "R"
    throttle: float
    brake: float
    steer: float            # steering position u in [-1, 1], > 0 = left
    lap: str                # "LAP 3"
    current: str            # current lap time or "OUT LAP"
    last: str
    last_invalid: bool
    best: str
    delta: str | None       # "+0.250" / "-0.120"; None without a best lap or a passed boundary
    delta_value: float | None
    flags: tuple[str, ...]  # "OFF TRACK", "INVALID", "PAUSED"
    assist: str             # "ASSIST ON" / "ASSIST OFF"
    fps: str                # "FPS 60"
    rt: str                 # "RT x1.00"
    requested_throttle: float | None = None
    esp: str | None = None  # None for the viewer, hidden / grey / amber for manual driving
    requested_brake: float | None = None
    abs_icon: str | None = None


def _delta(session: Session, car: int) -> float | None:
    """Delta at the last passed boundary j > 0 of the open lap against the best lap."""
    lap_T, best_T = session.lap_T[car], session.best_T[car]
    if not session.timed[car] or not np.isfinite(session.best_lap[car]):
        return None
    ok = np.isfinite(lap_T) & np.isfinite(best_T)
    ok[0] = False
    if not ok.any():
        return None
    j = int(np.nonzero(ok)[0][-1])
    return float((lap_T[j] - lap_T[0]) - (best_T[j] - best_T[0]))


def hud_model(
    track: Track,
    session: Session,
    car: int,
    steer_u: float,
    throttle: float,
    brake: float,
    assist: bool,
    fps: float,
    rt: float,
    paused: bool,
    *,
    requested_throttle: float | None = None,
    esp: str | None = None,
    requested_brake: float | None = None,
    abs_icon: str | None = None,
) -> HudModel:
    """HUD content of one car (pure function)."""
    s = session.state[car]
    t = float(session.steps[car]) * session.dt
    current = fmt_lap(t - float(session.lap_T[car, 0])) if session.timed[car] else "OUT LAP"
    d = _delta(session, car)
    flags = []
    if session.off[car]:
        flags.append("OFF TRACK")
    if session.timed[car] and not session.valid[car]:
        flags.append("INVALID")
    if paused:
        flags.append("PAUSED")
    return HudModel(
        speed=f"{3.6 * math.hypot(s[st.VX], s[st.VY]):.0f} km/h",
        gear="D" if s[st.GEAR] > 0 else "R",
        throttle=float(throttle),
        brake=float(brake),
        steer=float(steer_u),
        lap=f"LAP {int(laps(track, session.progress[car])) + 1}",
        current=current,
        last=fmt_lap(float(session.last_lap[car])),
        last_invalid=bool(np.isfinite(session.last_lap[car]) and not session.last_valid[car]),
        best=fmt_lap(float(session.best_lap[car])),
        delta=None if d is None else f"{d:+.3f}",
        delta_value=d,
        flags=tuple(flags),
        assist="ASSIST ON" if assist else "ASSIST OFF",
        fps=f"FPS {fps:.0f}",
        rt=f"RT x{rt:.2f}",
        requested_throttle=requested_throttle,
        esp=esp,
        requested_brake=requested_brake,
        abs_icon=abs_icon,
    )


# --------------------------------------------------------------------------- drawing
class TextCache:
    """LRU cache of rendered text surfaces keyed by (text, size, colour); counts renders."""

    def __init__(self, max_size: int | None = None) -> None:
        self.max_size = max_size if max_size is not None else RenderConfig().hud_cache_size
        self._items: OrderedDict = OrderedDict()
        self._fonts: dict = {}
        self.renders = 0

    def get(self, text: str, size: int, color):
        import pygame

        key = (text, size, tuple(color))
        surf = self._items.get(key)
        if surf is not None:
            self._items.move_to_end(key)
            return surf
        font = self._fonts.get(size)
        if font is None:
            if not pygame.font.get_init():
                pygame.font.init()
            font = self._fonts[size] = language.font(size)
        surf = font.render(text, True, color)
        self.renders += 1
        self._items[key] = surf
        if len(self._items) > self.max_size:
            self._items.popitem(last=False)
        return surf


_DEFAULT_CACHE: TextCache | None = None


def draw_hud(surface, model: HudModel, ui_scale: float, cfg: RenderConfig | None = None, cache: TextCache | None = None) -> None:
    """Draw the HUD: speed and gear, pedal and steering bars, lap times and delta (top left),
    flags (top centre), assist, FPS and real-time factor (bottom left). Sizes scale with ``ui_scale``."""
    import pygame

    global _DEFAULT_CACHE
    c = cfg if cfg is not None else RenderConfig()
    if cache is None:
        if _DEFAULT_CACHE is None:
            _DEFAULT_CACHE = TextCache(c.hud_cache_size)
        cache = _DEFAULT_CACHE

    def px(v: float) -> int:
        return max(1, int(round(v * ui_scale)))

    small, big, pad = px(c.hud_font_px), px(c.hud_big_font_px), px(c.hud_pad_px)
    bar_w, bar_h = px(c.hud_bar_w_px), px(c.hud_bar_h_px)
    W, H = surface.get_size()

    def text(s: str, x: int, y: int, size: int = small, color=c.hud_text) -> int:
        img = cache.get(language.label(s), size, color)
        surface.blit(img, (x, y))
        return y + img.get_height()

    # speed, gear
    x, y = pad, pad
    y = text(f"{model.speed}   {model.gear}", x, y, big) + pad // 2
    # pedals and steering
    for value, color, request in ((model.throttle, c.hud_good, model.requested_throttle),
                                  (model.brake, c.hud_warn, model.requested_brake)):
        pygame.draw.rect(surface, c.hud_panel, (x, y, bar_w, bar_h))
        pygame.draw.rect(surface, color, (x, y, int(round(bar_w * min(max(value, 0.0), 1.0))), bar_h))
        if request is not None and request > value:
            marker = x + min(bar_w - 1, round(bar_w * request))
            pygame.draw.line(surface, c.hud_text, (marker, y-1), (marker, y+bar_h), 2)
        y += bar_h + pad // 3
    pygame.draw.rect(surface, c.hud_panel, (x, y, bar_w, bar_h))
    mid = x + bar_w // 2
    w = int(round(bar_w / 2 * min(max(abs(model.steer), 0.0), 1.0)))
    pygame.draw.rect(surface, c.hud_text, (mid - w if model.steer > 0 else mid, y, w, bar_h))   # left = to the left
    y += bar_h + pad // 2
    # lap times
    y = text(f"{model.lap}   {model.current}", x, y)
    y = text(f"LAST {model.last}" + (" INVALID" if model.last_invalid else ""), x, y,
             color=c.hud_warn if model.last_invalid else c.hud_text)
    y = text(f"BEST {model.best}", x, y)
    if model.delta is not None:
        text(f"DELTA {model.delta}", x, y, color=c.hud_good if model.delta_value <= 0 else c.hud_warn)
    # flags
    if model.flags:
        img = cache.get(language.label("  ".join(model.flags)), big, c.hud_warn)
        surface.blit(img, ((W - img.get_width()) // 2, pad))
    # status line
    status = cache.get(f"{language.label(model.assist)}   {model.fps}   {model.rt}", small, c.hud_text)
    surface.blit(status, (pad, H - pad - status.get_height()))

"""Native-pixel dashboard geometry and shared racing HUD."""
from __future__ import annotations
from . import language


from dataclasses import dataclass
from functools import lru_cache

import pygame

from .hud import HudModel, TextCache

INK = (14, 15, 17)
LINE = (93, 95, 98)
WHITE = (248, 248, 248)
RED = (255, 54, 60)
GREEN = (108, 239, 29)


@dataclass(frozen=True)
class DashboardLayout:
    world: pygame.Rect
    telemetry: pygame.Rect
    track: pygame.Rect
    tyres: pygame.Rect
    inputs: pygame.Rect
    force: pygame.Rect
    heading: int


def _scale(width, height, ui_scale):
    return min(width / 1000, height / 600, max(min(width / 1600, height / 900), ui_scale))


def layout(size: tuple[int, int], ui_scale: float) -> DashboardLayout | None:
    """Panel bounds are absolute and omit headings and the vertical divider."""
    w, h = size
    if w < 1000 or h < 600:
        return None
    column = round(w * .235)
    top = round(h * .043)
    left = w - column
    heading = min(round(30 * _scale(w, h, ui_scale)), round(h * .037))
    panels = []
    y = top
    for fraction in (.19, .25, .29, None):
        end = y + round((h - top) * fraction) if fraction else h
        panels.append(pygame.Rect(left + 1, y + heading, column - 1, end - y - heading))
        y = end
    split = panels[-1].top - heading
    world = pygame.Rect(0, top, left, split - top)
    telemetry = pygame.Rect(0, split, left, h - split)
    return DashboardLayout(world, telemetry, *panels, heading)


@lru_cache(maxsize=48)
def _slash_image(height, width, color):
    # Preserve the inclusive pixel bounds of the original polygon. Blend the
    # two edge pixels by coverage, keeping the stroke equally wide on every row.
    lean = round(height * .34)
    image = pygame.Surface((lean + width + 1, height + 1), pygame.SRCALPHA)
    for row in range(height + 1):
        left, fraction = divmod((height - row) * lean, height)
        alpha = round(255 * fraction / height)
        image.fill(color, (left + 1, row, width, 1))
        image.set_at((left, row), (*color, 255 - alpha))
        if alpha:
            image.set_at((left + width + 1, row), (*color, alpha))
    return image


def _slash(surface, x, y, height, width, color):
    surface.blit(_slash_image(height, width, color), (x, y))


def exit_rect(size):
    w, h = size
    row = round(h * .043) if w >= 1000 and h >= 600 else 30
    return pygame.Rect(w - min(148, max(68, w // 10)) - 6, 3, min(148, max(68, w // 10)), row - 6)


class DashboardChrome:
    """Create once per window. Draw after the world and before the instruments."""

    def __init__(self, layout: DashboardLayout, ui_scale: float):
        self.layout = layout
        self.cache = TextCache()
        world = layout.world
        self.width = layout.track.right
        height = layout.force.bottom
        self.scale = _scale(self.width, height, ui_scale)
        if not pygame.font.get_init():
            pygame.font.init()
        heavy = pygame.font.match_font("arialblack")
        face = heavy or pygame.font.match_font("liberationsans,dejavusans,arial", bold=True, italic=True)

        @lru_cache(maxsize=32)
        def font(size):
            f = pygame.font.Font(face, size)
            if heavy or not face:
                f.set_italic(True)
            return f

        @lru_cache(maxsize=160)
        def label(text, size, color):
            return font(size).render(text, True, color)

        self._body = language.font(round(20 * self.scale))
        # Reserve each field once so changing digit widths never move its neighbours.
        self._status_widths = [self._body.size(s)[0] for s in
                               ("LAST 00:00.000 INVALID", "ASSIST OFF", "FPS 0000", "RT x00.00")]
        self.badge_height = round(92 * min(self.scale, world.w / 1224))
        self._label = label
        self._font = font
        logo = label("APEX RL", world.top * 2, WHITE)
        self.logo = pygame.transform.smoothscale(
            logo.subsurface(logo.get_bounding_rect()), (round(self.width * .106), round(world.top * .5))
        )
        self.column = pygame.Surface((self.width - world.right, height - world.top))
        self.column.fill(INK)
        self.column.fill(LINE, (0, 0, 1, self.column.get_height()))
        for title, rect in zip(("TRACK", "TYRE SLIP", "INPUTS", "G-FORCE"),
                               (layout.track, layout.tyres, layout.inputs, layout.force)):
            height = layout.heading
            y = rect.top - world.top - height
            self.column.fill(LINE, (0, y, self.column.get_width(), 1))
            _slash(self.column, height // 2, y + height // 4, height // 2, max(2, height // 9), RED)
            self._put(self.column, title, height * .59, height, y + height // 2,
                      rect.w - height, left=True)

    def _put(self, surface, text, size, x, y, width, color=WHITE, *, left=False):
        size = round(size)
        font = self._font(size)
        text = language.label(text)
        measured = font.size(text)[0]
        if measured > width * 1.4:
            n = max(1, int(len(text) * width / measured / 2) - 1)
            text = text[:n] + "..." + text[-n:]
            measured = font.size(text)[0]
        if measured > width:
            size = max(1, int(size * width / measured))
        image = self._label(text, size, color)
        surface.blit(image, image.get_rect(midleft=(x, y) if left else (x - image.get_width() // 2, y)))

    def _header(self, surface, hud, track_name, with_exit=False):
        w, h = self.width, self.layout.world.top
        surface.fill(INK, (0, 0, w, h))
        surface.fill(LINE, (0, h - 1, w, 1))
        _slash(surface, w // 75, h // 5, h // 2, max(2, h // 10), RED)
        if with_exit:
            w = exit_rect(surface.get_size()).left - 4
        delta = hud.delta_value or 0
        color = GREEN if delta < 0 else RED if delta > 0 else WHITE
        size = min(h * .55, 22 * self.scale)
        surface.blit(self.logo, self.logo.get_rect(center=(round(.081 * w), h // 2)))
        self._put(surface, (track_name or "TRACK").upper(), size * .85, .174 * w,
                  h // 2, .215 * w, left=True)
        for pos in (.156, .406, .486, .6, .755):
            _slash(surface, round(w * pos), h // 4, h // 2, 1, WHITE)
        self._put(surface, hud.lap, size, .446 * w, h // 2, .07 * w)
        self._put(surface, hud.current, size, .543 * w, h // 2, .103 * w)
        self._put(surface, "BEST  " + hud.best, size, .678 * w, h // 2, .143 * w)
        self._put(surface, "DELTA", size * .88, .795 * w, h // 2, .065 * w)
        self._put(surface, hud.delta or "--.---", size, .837 * w, h // 2, .15 * w, color, left=True)

    def _speed(self, surface, hud):
        h = self.badge_height
        y = self.layout.world.bottom - h - h // 10
        # Hide the hard edge of the speed badge under the opaque stroke.
        pygame.draw.polygon(surface, INK, [(10, y + h), (10 + round(.34*h), y),
                                            (round(2.65 * h), y), (round(2.32 * h), y + h)])
        _slash(surface, 8, y, h, max(2, h // 22), RED)
        _slash(surface, round(1.55 * h), y + h // 7, round(.7 * h), 1, LINE)
        self._put(surface, hud.speed.split()[0], h * .53, h, y + .38 * h, h * 1.15)
        self._put(surface, "km/h", h * .2, h * .89, y + .76 * h, h)
        self._put(surface, hud.gear, h * .39, h * 2.06, y + h // 2, h * .5)

    def indicator_strip(self, surface, count):
        """Return fixed-pitch cells beside the gear, in display order."""
        h = self.badge_height
        height = round(.413 * h)
        bottom = self.layout.world.bottom - h // 10 + 1
        left = round(2.37 * h)
        lean = round(.34 * height)
        pitch = round(.5 * h)
        right = left + lean + 4 + count * pitch
        top = bottom - height
        pygame.draw.polygon(surface, INK, [(left, bottom), (left + lean, top),
                                           (right + lean, top), (right, bottom)])
        for x in (left, right):
            _slash(surface, x, top, height, max(1, round(h / 46)), LINE)
        return [pygame.Rect(left + lean + 2 + i*pitch, top, pitch, height) for i in range(count)]

    def _status(self, surface, hud):
        size = round(20 * self.scale)
        pad = size // 2
        sep = self.cache.get(" / ", size, WHITE)
        gap = sep.get_width() + pad
        width = sum(self._status_widths) + 3 * gap + 2 * pad
        box = pygame.Rect(0, 0, width, self._body.get_height() + pad)
        box.bottomright = self.layout.world.bottomright
        surface.fill(INK, box)
        last = "LAST " + hud.last + (" INVALID" if hud.last_invalid else "")
        x = box.left + pad
        for i, (text, slot) in enumerate(zip((last, hud.assist, hud.fps, hud.rt), self._status_widths)):
            if i:
                surface.blit(sep, sep.get_rect(center=(x - gap // 2, box.centery)))
            label = self.cache.get(language.label(text), size, WHITE)
            if label.get_width() > slot:
                label = pygame.transform.smoothscale(label, (slot, label.get_height()))
            surface.blit(label, label.get_rect(midleft=(x, box.centery)))
            x += slot + gap

    def _rows(self, surface, text, y, width, color=WHITE):
        """Wrap once and preserve both ends of overlong identifiers."""
        size = round(20 * self.scale)
        pad = size // 2
        available = width - 2 * pad
        font = self._body
        lines = [text]
        if font.size(text)[0] > available:
            lo, hi = 0, len(text)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if font.size(text[:mid])[0] <= available:
                    lo = mid
                else:
                    hi = mid
            tail = text[lo:]
            if font.size(tail)[0] > available:
                n = min(len(tail) // 2, lo // 2)
                while n and font.size(tail[:n] + "..." + tail[-n:])[0] > available:
                    n -= 1
                tail = tail[:n] + "..." + tail[-n:]
            lines = [text[:lo], tail]
        for line in lines:
            image = self.cache.get(line, size, color)
            box = image.get_rect().inflate(2 * pad, pad)
            box.topleft = (0, y)
            surface.fill(INK, box)
            surface.blit(image, image.get_rect(center=box.center))
            y = box.bottom
        return y

    def draw(self, surface: pygame.Surface, hud: HudModel, track_name: str, *,
             run_name="", checkpoint="", reference="", laps="", message="", with_exit=False) -> None:
        world = self.layout.world
        surface.blit(self.column, world.topright)
        self._header(surface, hud, track_name, with_exit)
        self._speed(surface, hud)
        self._status(surface, hud)
        y = world.top
        labels = [text for text in (run_name, checkpoint, language.label(reference)) if text]
        summary = "    /    ".join(labels)
        if self._body.size(summary)[0] <= world.w - round(20 * self.scale):
            labels = [summary]
        for line in labels:
            if line:
                y = self._rows(surface, line, y, world.w)
        if laps:
            y = self._rows(surface, laps, y, world.w)
        if hud.flags:
            y = self._rows(surface, language.label("   /   ".join(hud.flags)), y, world.w, RED)
        if message:
            self._rows(surface, message, y, world.w)

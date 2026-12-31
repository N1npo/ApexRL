"""Dashboard content widgets. Positive steering turns counterclockwise."""

from . import language

import math
from pathlib import Path

import pygame

_ASSETS = Path(__file__).with_name("assets")
_GREEN = (86, 248, 4)
_RED = (245, 50, 62)
_WHITE = (243, 244, 246)


def _colour(ratio):
    if ratio < 0.5:
        return _GREEN
    if ratio > 1:
        return _RED
    return (255, round(230 - 224 * (ratio - 0.5)), 0)


def _fallback(name):
    if name == "tyre":
        image = pygame.Surface((54, 120), pygame.SRCALPHA)
        pygame.draw.rect(image, "white", image.get_rect(), border_radius=10)
        for x in (8, 19, 34, 45):
            pygame.draw.line(image, "gray65", (x, 2), (x, 117), 3)
        return image

    image = pygame.Surface((320, 320), pygame.SRCALPHA)
    if name == "chassis":
        pygame.draw.rect(image, "#37383c", (137, 8, 46, 304), border_radius=14)
        pygame.draw.rect(image, "#65666a", (152, 15, 16, 290), border_radius=6)
        for y in (60, 260):
            pygame.draw.line(image, "#999999", (32, y), (288, y), 6)
            for x in (32, 288):
                for offset in (-42, 42):
                    pygame.draw.line(image, "#717278", (x, y), (160, y + offset), 5)
        return image

    pygame.draw.circle(image, "#49494b", (160, 160), 159, 34)
    pygame.draw.circle(image, "#242427", (160, 160), 155, 28)
    pygame.draw.rect(image, "#ffdf15", (154, 1, 12, 34))
    pygame.draw.polygon(image, "#36363b", [(16, 120), (304, 120), (304, 180),
                                           (194, 204), (180, 300), (140, 300),
                                           (126, 204), (16, 180)])
    pygame.draw.circle(image, "#171719", (160, 160), 40)
    for x, colour in ((56, _RED), (88, _GREEN), (232, "#00aadd"), (264, _RED)):
        pygame.draw.circle(image, colour, (x, 149), 10)
    return image


def _brand_wheel(wheel):
    """Print the wordmark once, before scaling and rotating the wheel."""
    if not pygame.font.get_init():
        pygame.font.init()
    face = pygame.font.match_font("arialblack,liberationsans,dejavusans", bold=True)
    font = pygame.font.Font(face, 64)
    font.set_italic(True)
    logo = font.render("APEX RL", True, _WHITE)
    d = wheel.get_width()
    logo = pygame.transform.smoothscale(logo.subsurface(logo.get_bounding_rect()),
                                       (round(.29 * d), round(.051 * d)))
    # The GT3 Open carbon insert sits just below the steering axis.
    wheel.blit(logo, logo.get_rect(center=(d // 2, round(.524 * d))))


class Instruments:
    def __init__(self):
        self._originals = {}
        self._scaled = {}
        self._labels = {}
        self._wheel_key = None

    def _sprite(self, name, size):
        if name not in self._originals:
            try:
                image = pygame.image.load(_ASSETS / f"{name}.png")
            except (OSError, pygame.error):
                image = _fallback(name)
            # Premultiply before filtering to avoid dark edges. Match the native
            # surface masks so SDL can use the fast alpha blitter.
            native = pygame.Surface(image.get_size(), pygame.SRCALPHA)
            native.blit(image, (0, 0))
            if name == "wheel":
                _brand_wheel(native)
            self._originals[name] = native.premul_alpha()
        if name not in self._scaled or self._scaled[name].get_size() != size:
            self._scaled[name] = pygame.transform.smoothscale(self._originals[name], size)
        return self._scaled[name]

    def _label(self, panel, text, x, y, size):
        if text not in self._labels or self._labels[text][0] != size:
            if not pygame.font.get_init():
                pygame.font.init()
            font = language.font(size)
            self._labels[text] = size, font.render(language.label(text), True, _WHITE)
        label = self._labels[text][1]
        panel.blit(label, label.get_rect(center=(x, y)))

    def draw_tyres(self, surface, rect, slip, delta):
        """Draw FL, FR, RL, RR slip ratios and applied road angle in radians."""
        panel = surface.subsurface(rect)
        d = min(round(rect.h * .91), rect.w // 2)
        if d < 10:
            return
        cx, cy = rect.w // 2, rect.h // 2
        chassis = self._sprite("chassis", (d, d))
        panel.blit(chassis, chassis.get_rect(center=(cx, cy)), special_flags=pygame.BLEND_PREMULTIPLIED)
        tyre = self._sprite("tyre", (round(.165 * d), round(.37 * d)))
        for i, label in enumerate(("FL", "FR", "RL", "RR")):
            side = 1 if i % 2 else -1
            y = cy + round(d * .31) * (-1 if i < 2 else 1)
            x = cx + side * round(d * .40)
            self._label(panel, label, cx + side * round(.84 * d), y, round(.15 * d))
            pygame.draw.line(panel, "#bdbdbd", (cx + side * round(.54 * d), y),
                             (cx + side * round(.72 * d), y))
            tread = tyre.copy()
            tread.fill(_colour(slip[i]), special_flags=pygame.BLEND_RGB_MULT)
            if i < 2 and delta:
                tread = pygame.transform.rotozoom(tread, math.degrees(delta), 1)
            panel.blit(tread, tread.get_rect(center=(x, y)), special_flags=pygame.BLEND_PREMULTIPLIED)

    def draw_inputs(self, surface, rect, u, throttle, brake, request=None, brake_request=None):
        """Draw rate-limited steering and applied pedal fractions."""
        panel = surface.subsurface(rect)
        w, h = rect.size
        # Leave room for the lower corners of the yoke as it rotates.
        d = min(round(.9 * h), round(.64 * w))
        if d < 10:
            return
        if self._wheel_key != (d, u):
            wheel = self._sprite("wheel", (d, d))
            self._wheel = pygame.transform.rotozoom(wheel, 135 * u, 1) if u else wheel
            self._wheel_key = (d, u)
        panel.blit(self._wheel, self._wheel.get_rect(center=(round(.36 * w), h // 2)),
                   special_flags=pygame.BLEND_PREMULTIPLIED)
        for label, fraction, value, colour in (
            ("THR", .78, throttle, _GREEN), ("BRK", .91, brake, _RED)
        ):
            x = round(w * fraction)
            self._label(panel, label, x, round(.09 * h), round(.1 * d))
            bar = pygame.Rect(0, round(.16 * h), max(4, round(.07 * w)), round(.76 * h))
            bar.centerx = x
            pygame.draw.rect(panel, _WHITE, bar, 1, border_radius=3)
            inner = bar.inflate(-2, -2)
            fill = round(inner.h * min(1, max(0, value)))
            if fill:
                pygame.draw.rect(panel, colour, (inner.x, inner.bottom - fill, inner.w, fill),
                                 border_bottom_left_radius=2, border_bottom_right_radius=2)
            marker = request if label == "THR" else brake_request
            if marker is not None and marker > value:
                y = inner.bottom - round(inner.h * marker)
                pygame.draw.line(panel, _WHITE, (bar.left-2, y), (bar.right+1, y), 2)

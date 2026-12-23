"""Body-frame accelerometer for the interactive dashboard."""

from collections import deque
from math import expm1, hypot

import pygame

_TRAIL_S = 1.5
_MARKER_TAU = 0.080


def _art(radius: int, overflow: bool) -> tuple[pygame.Surface, pygame.Surface]:
    """Supersample once per size. Downsampling transparent black premultiplies RGB."""
    scale = 4
    r = radius * scale
    size = ((2 * radius + 1) * scale,) * 2
    dial = pygame.Surface(size, pygame.SRCALPHA)
    c = dial.get_rect().center
    for i in range(1, 4):
        pygame.draw.circle(dial, "#747478", c, round(r * i / 4), 3)
    for end in [(r, 0), (0, r)]:
        dx, dy = end
        pygame.draw.line(dial, "#ceced1", (c[0] - dx, c[1] - dy), (c[0] + dx, c[1] + dy), 4)
    pygame.draw.circle(dial, "#ff473c" if overflow else "#eeeeef", c, r, 8 if overflow else 4)
    if radius >= 60:
        if not pygame.font.get_init():
            pygame.font.init()
        font = pygame.font.Font(None, round(r * 0.12))
        for i in range(1, 5):
            label = font.render(f"{i / 2:.1f}g", False, "#eeeeef")
            pos = label.get_rect(midtop=(c[0] + round(i * r / 4 - r * 0.1), c[1] + 12))
            pos.right = min(pos.right, size[0])
            dial.blit(label, pos)

    core = max(2, round(radius * 0.055))
    dot = pygame.Surface(((6 * core + 1) * scale,) * 2, pygame.SRCALPHA)
    for j in range(3 * core * scale, core * scale - 1, -1):
        alpha = round(100 * ((3 - j / (core * scale)) / 2) ** 2)
        if j == core * scale:
            alpha = 255
        pygame.draw.circle(dot, (alpha,) * 4, dot.get_rect().center, j)
    return (pygame.transform.smoothscale_by(dial, 1 / scale),
            pygame.transform.smoothscale_by(dot, 1 / scale))


class GForce:
    def __init__(self) -> None:
        self._points: deque[tuple[float, float, float]] = deque(maxlen=1500)
        self._cache: dict[bool, tuple[pygame.Surface, pygame.Surface]] = {}
        self._radius = 0
        self.reset()

    def reset(self) -> None:
        self._points.clear()
        self._overflow = False

    def sample(self, time_s: float, ax_g: float, ay_g: float) -> None:
        """Supply simulation seconds and accelerations in g, positive forward and left."""
        points = self._points
        if points and time_s < points[-1][0]:
            self.reset()
        if points and time_s == points[-1][0]:
            points.pop()
        while points and points[0][0] <= time_s - _TRAIL_S:
            points.popleft()
        magnitude = hypot(ax_g, ay_g)
        self._overflow = magnitude > 2
        divisor = max(2, magnitude)
        # Show inertial load opposite acceleration (screen right and down).
        u, v = ay_g / divisor, ax_g / divisor
        if points:
            last, x, y = points[-1]
            gain = -expm1(-(time_s - last) / _MARKER_TAU)
            u, v = x + gain * (u - x), y + gain * (v - y)
        points.append((time_s, u, v))

    def draw(self, surface: pygame.Surface, rect: pygame.Rect, alpha: float = 1.0) -> None:
        radius = int(min(rect.size) * 0.46)
        if radius < 2:
            return
        if radius != self._radius:
            self._cache.clear()
            self._radius = radius
        if self._overflow not in self._cache:
            self._cache[self._overflow] = _art(radius, self._overflow)
        dial, dot = self._cache[self._overflow]
        cx, cy = rect.center
        surface.blit(dial, dial.get_rect(center=rect.center), special_flags=pygame.BLEND_PREMULTIPLIED)

        x, y = cx, cy
        if self._points:
            now = self._points[-1][0]
            previous = None
            for i, (t, u, v) in enumerate(self._points):
                if i and i == len(self._points) - 1 and alpha < 1:
                    _, pu, pv = self._points[-2]
                    u, v = pu + alpha * (u - pu), pv + alpha * (v - pv)
                x, y = cx + round(radius * u), cy + round(radius * v)
                if previous is not None:
                    strength = 1 - (now - previous[0]) / _TRAIL_S
                    color = (14 + round(241 * strength), 14 + round(35 * strength), 16 + round(42 * strength))
                    pygame.draw.line(surface, color, previous[1], (x, y), max(1, round(radius / 45)))
                previous = t, (x, y)

        bounds = dot.get_rect(center=(x, y))
        visible = bounds.clip(rect)
        surface.blit(dot, visible, visible.move(-bounds.x, -bounds.y),
                     special_flags=pygame.BLEND_PREMULTIPLIED)

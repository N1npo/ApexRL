"""Logical coordinates keep hit targets aligned with the scaled SDL display."""

import os
from functools import lru_cache
from pathlib import Path

import pygame

BG, PANEL, EDGE = "#0e0f11", "#17181b", "#36383d"
TEXT, DIM, RED, BLUE = "#f8f8f8", "#abb0bb", "#e32a39", "#67d3ea"
WIDTH, HEIGHT = 1280, 800


@lru_cache(maxsize=32)
def face(size, bold):
    path = Path(os.environ.get("WINDIR", "")) / "Fonts" / ("tahomabd.ttf" if bold else "tahoma.ttf")
    if size < 22:
        size -= 1
    if path.is_file():
        return pygame.font.Font(str(path), size)
    return pygame.font.SysFont("tahoma,arial,dejavusans", size, bold=bold)


def artwork(path):
    try:
        return pygame.image.load(path).convert_alpha()
    except (OSError, pygame.error):
        return None


def cover(path):
    image = artwork(path)
    if not image:
        return None
    w, h = 860, 146
    image = pygame.transform.smoothscale(image, (w, round(w * image.get_height() / image.get_width())))
    result = image.subsurface((0, round((image.get_height() - h) * 0.58), w, h)).copy()
    fade = pygame.Surface(result.get_size(), pygame.SRCALPHA)
    for x in range(330):
        pygame.draw.line(fade, (16, 19, 24, round(255 * (1 - x / 330))), (x, 0), (x, h))
    result.blit(fade, (0, 0))
    return result


class View:
    def __init__(self):
        self.canvas = pygame.Surface((WIDTH, HEIGHT))
        self.buttons = []
        self.mouse = (0, 0)

    def box(self, rect, color=PANEL, border=EDGE, radius=8):
        pygame.draw.rect(self.canvas, color, rect, border_radius=radius)
        if border:
            pygame.draw.rect(self.canvas, border, rect, 1, border_radius=radius)

    def text(self, value, x, y, size=17, color=TEXT, bold=False, width=1200, center=False):
        font = face(size, bold)
        s = str(value)
        if font.size(s)[0] > width:
            n = len(s) // 2
            while n > 0 and font.size(s[:n] + "…" + s[-n:])[0] > width:
                n -= 1
            s = s[:n] + "…" + (s[-n:] if n else "")
        img = font.render(s, True, color)
        self.canvas.blit(img, (x - (img.get_width() // 2 if center else 0), y - img.get_height() // 2))

    def button(self, rect, title, action, selected=False, primary=False):
        rect = pygame.Rect(rect)
        over = rect.collidepoint(self.mouse)
        bg = RED if primary and action else "#303238" if over or selected else PANEL
        self.box(rect, bg, RED if selected else EDGE, 6)
        self.text(title, *rect.center, 16, TEXT if action else DIM, True, rect.w - 14, True)
        if action:
            self.buttons.append((rect, action))

    def title(self, x, y, text):
        pygame.draw.line(self.canvas, RED, (x, y + 8), (x + 6, y - 8), 4)
        self.text(text, x + 18, y, 19, bold=True)

    def chart(self, points, rect, axes=False):
        x, y, w, h = rect
        if not points:
            return
        a, b = points[0][0], points[-1][0]
        lo, hi = min(v for _, v in points), max(v for _, v in points)
        if lo == hi:
            lo, hi = lo - 1, hi + 1
        if axes:
            for i in range(5):
                yy = y + h * i / 4
                pygame.draw.line(self.canvas, EDGE, (x, yy), (x + w, yy))
                self.text(f"{hi - (hi - lo) * i / 4:.2f}", x - 68, yy, 14, DIM, width=64)
                self.text(
                    f"{a + (b - a) * i / 4:,.0f}".replace(",", " "),
                    x + w * i / 4,
                    y + h + 20,
                    14,
                    DIM,
                    center=True,
                )
        coords = [(x + w * (step - a) / max(1, b - a), y + h * (hi - v) / (hi - lo)) for step, v in points]
        if len(coords) > 1:
            pygame.draw.aalines(self.canvas, BLUE, False, coords)
        pygame.draw.circle(self.canvas, BLUE, coords[-1], 3)
        if axes and pygame.Rect(rect).collidepoint(self.mouse):
            i = min(range(len(coords)), key=lambda j: abs(coords[j][0] - self.mouse[0]))
            px, py = coords[i]
            pygame.draw.line(self.canvas, DIM, (px, y), (px, y + h))
            pygame.draw.circle(self.canvas, TEXT, (px, py), 4)
            self.text(f"{points[i][0]}   /   {points[i][1]:.3f}", x + w // 2, y - 20, 15, BLUE, center=True)

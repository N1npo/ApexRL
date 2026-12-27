"""Scrolling simulation-time traces for the full dashboard."""
from __future__ import annotations
from . import language


import math
from functools import lru_cache

import numpy as np
import pygame

from .dashboard_layout import GREEN, RED, WHITE

from .telemetry import Telemetry, WINDOW_SECONDS as WINDOW

SECTION = "#181b21"
CYAN = (28, 232, 247)
TICK = 2.5


def _timestamp(index):
    minutes, seconds = divmod(index * TICK, 60)
    return f"{int(minutes):02d}:{seconds:06.3f}"


def _vertices(x, y, starts):
    """Keep entry, exit and both extremes of dense columns in sample order."""
    if starts is not None:
        low = np.minimum.reduceat(y, starts)
        high = np.maximum.reduceat(y, starts)
        groups = np.cumsum(np.bincount(starts, minlength=len(x))) - 1
        keep = np.zeros(len(x), dtype=bool)
        keep[starts] = keep[starts - 1] = True
        for extrema in (low, high):
            hits = np.flatnonzero(y == extrema[groups])
            keep[hits[np.r_[True, np.diff(x[hits]) != 0]]] = True
        x, y = x[keep], y[keep]
    # A horizontal run needs only its endpoints. This is especially common
    # on the inactive pedal and on speed plateaus at dashboard resolution.
    changes = y[1:] != y[:-1]
    keep = np.ones(len(y), dtype=bool)
    keep[1:-1] = changes[1:] | changes[:-1]
    return list(zip(x[keep].tolist(), y[keep].tolist()))


class TelemetryPlot:
    def __init__(self, rect: pygame.Rect, ui_scale: float):
        if not pygame.font.get_init():
            pygame.font.init()
        self.rect = rect.copy()
        w, h = rect.size
        scale = min(w / 1120, h / 210, max(ui_scale, min(w / 1224, h / 232)))
        self.width = max(1, round(2 * scale))
        left = round(.103 * w)
        pitch = round(.293 * h)
        pad = round(.039 * h)
        gap = max(2, round(.013 * h))
        stripe = max(2, round(.0033 * w))
        self.rows = [
            pygame.Rect(left, pad + i * pitch, w - left - round(.042 * w), pitch - 2 * pad)
            for i in range(3)
        ]
        self._scale_column = pygame.Rect(w - round(.037 * w), gap, round(.037 * w), pitch - 2 * gap)
        self._font = language.font(round(19 * scale))
        self._tick = lru_cache(maxsize=24)(
            lambda i: self._font.render(_timestamp(i), True, WHITE)
        )
        self._base = pygame.Surface(rect.size)
        self._base.fill("#090a0d")
        title = language.font(round(22 * scale))
        title.set_italic(True)
        labels = ((("SPEED", WHITE),), (("THR", GREEN), (" / ", WHITE), ("BRK", RED)),
                  (("STEER", WHITE),))
        for index, (row, parts, accent) in enumerate(zip(self.rows, labels, (WHITE, GREEN, CYAN))):
            band = pygame.Rect(0, index * pitch + gap, w, pitch - 2 * gap)
            self._base.fill(SECTION, band)
            self._base.fill("#101217", (left - pad + gap, band.y,
                                       self._scale_column.left - left + pad - gap, band.h))
            self._base.fill(accent, (0, band.y, stripe, band.h))
            if index == 1:
                self._base.fill(RED, (0, band.centery, stripe, band.bottom - band.centery))
            x = round(17 * scale)
            for text, color in parts:
                image = title.render(language.label(text), True, color)
                x = self._base.blit(image, image.get_rect(midleft=(x, row.centery))).right
            for i in range(7):
                y = row.top + round(i * (row.h - 1) / 6)
                color = (54, 56, 59) if i % 3 == 0 else (34, 36, 39)
                self._base.fill(color, (left, y, row.w, 1))
        # Cache the faint subdivisions with the horizontal grid. Major ticks
        # move independently with the simulation clock.
        for i in range(1, 64):
            x = left + round(i * (row.w - 1) / 64)
            for band in self.rows:
                self._base.fill((29, 31, 33), (x, band.y + 1, 1, band.h - 2))
        self._scale_labels(self.rows[1], ("1.0", "0.5", "0.0"))
        self._scale_labels(self.rows[2], ("+1", "0", "-1"))
        self._speed_max = None

    def _scale_labels(self, row, labels):
        right = self._scale_column.right - self._scale_column.w // 4
        for i, label in enumerate(labels):
            image = self._font.render(label, True, WHITE)
            y = row.y + round((row.h - 1) * i / (len(labels) - 1))
            label = image.get_rect(midright=(right, y))
            label.top = max(row.top - 2, min(label.top, row.bottom + 2 - label.h))
            self._base.blit(image, label)

    def _axis(self, panel, now):
        row = self.rows[-1]
        step = (row.w - 1) / WINDOW
        for i in range(max(0, math.ceil((now - WINDOW) / TICK)), math.floor(now / TICK) + 1):
            x = row.right - 1 + round(i * TICK * step) - round(now * step)
            for band in self.rows:
                panel.fill((65, 67, 70), (x, band.y, 1, band.h))
            panel.fill(WHITE, (x, row.bottom, 1, max(3, row.h // 10)))
            label = self._tick(i)
            pos = label.get_rect(center=(x, (row.bottom + panel.get_height()) // 2))
            pos.right = min(pos.right, row.right)
            panel.blit(label, pos)

    def draw(self, surface: pygame.Surface, history: Telemetry | None, offset: float = 0.0):
        data = history.data if history is not None else None
        maximum = history.speed_max if history is not None else 260.0
        if maximum != self._speed_max:
            row = self.rows[0]
            self._base.fill(SECTION, self._scale_column)
            self._scale_labels(row, (f"{maximum:g}", f"{maximum / 2:g}", "0"))
            self._speed_max = maximum

        panel = surface.subsurface(self.rect)
        panel.blit(self._base, (0, 0))
        if data is None or not len(data):
            return
        # Scroll between policy ticks. Hold the latest value without creating samples.
        now = float(data[-1, 0]) + offset
        self._axis(panel, now)
        speed, pedals, steer = self.rows
        step = (speed.w - 1) / WINDOW
        # Round positions on a fixed timeline so the trace moves as a single shape.
        x = (np.rint(data[:, 0] * step) - round(now * step)).astype(np.int32)
        x += speed.right - 1
        # At 60 Hz most columns have one or two points. Draw these directly.
        starts = None
        if len(x) > 4 and np.any(x[4:] == x[:-4]):
            starts = np.r_[0, np.flatnonzero(np.diff(x)) + 1]
        for col, row, color, bottom, span in (
            (1, speed, WHITE, 0, maximum),
            (2, pedals, GREEN, 0, 1),
            (3, pedals, RED, 0, 1),
            (4, steer, CYAN, -1, 2),
        ):
            y = np.rint((data[:, col] - bottom) * ((row.h - 1) / span)).astype(np.int32)
            y = row.bottom - 1 - y
            panel.set_clip(row)
            if x[-1] < row.right - 1:
                pygame.draw.line(panel, color, (int(x[-1]), int(y[-1])),
                                 (row.right - 1, int(y[-1])), self.width)
            if len(x) == 1:
                panel.fill(color, (int(x[0]), int(y[0]), 1, self.width))
            else:
                pygame.draw.lines(panel, color, False, _vertices(x, y, starts), self.width)

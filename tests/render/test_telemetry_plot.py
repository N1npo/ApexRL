from types import SimpleNamespace

import numpy as np
import pygame
import pytest

from racing.render.telemetry_plot import (
    CYAN, GREEN, RED, WHITE, TelemetryPlot, _timestamp, _vertices,
)


def history(*samples, maximum=260):
    return SimpleNamespace(data=np.asarray(samples, dtype=float).reshape(-1, 5), speed_max=maximum)


@pytest.mark.parametrize("size", [(1224, 232), (979, 186)])
@pytest.mark.parametrize("scale", [1, 1.25, 1.5])
def test_sample_coordinates_and_empty_past(size, scale):
    surface = pygame.Surface((1300, 300))
    plot = TelemetryPlot(pygame.Rect((11, 17), size), scale)
    plot.draw(surface, history((1, 180, 0, .15, .5)))
    panel = surface.subsurface(plot.rect)
    speed, pedals, steer = plot.rows
    for row, accent in zip(plot.rows, (WHITE, GREEN, CYAN)):
        assert panel.get_at((0, row.top))[:3] == accent
        scale_area = panel.subsurface((row.right, row.top, size[0] - row.right, row.h))
        assert pygame.mask.from_threshold(scale_area, WHITE, (25, 25, 25, 255)).count() > 0
    assert panel.get_at((0, pedals.bottom - 1))[:3] == RED
    for upper, lower in zip(plot.rows, plot.rows[1:]):
        assert panel.get_at((0, (upper.bottom + lower.top) // 2)) == pygame.Color("#090a0d")
    for row, fraction, color in [(speed, 180 / 260, WHITE), (pedals, 0, GREEN),
                                 (pedals, .15, RED), (steer, .75, CYAN)]:
        y = row.bottom - 1 - round(fraction * (row.h - 1))
        assert panel.get_at((row.right - 1, y))[:3] == color
        assert panel.get_at((row.right - 2, y))[:3] != color
    assert surface.get_at((10, 17))[:3] == (0, 0, 0)


def test_scales_clipping_and_reset():
    surface = pygame.Surface((1224, 232))
    plot = TelemetryPlot(surface.get_rect(), 1)
    plot.draw(surface, None)
    empty = pygame.image.tobytes(surface, "RGB")
    plot.draw(surface, history((2, 0, 1, 0, -1), (4, 300, 1, 0, 1),
                               (23, 300, 0, 1, -1), maximum=300))
    speed, pedals, steer = plot.rows
    assert surface.get_at((speed.left, speed.centery))[:3] == WHITE
    assert surface.get_at((speed.right - 1, speed.top))[:3] == WHITE
    assert surface.get_at((pedals.left, pedals.top))[:3] == GREEN
    assert surface.get_at((pedals.right - 1, pedals.top))[:3] == RED
    assert surface.get_at((steer.right - 1, steer.bottom - 1))[:3] == CYAN
    plot.draw(surface, history())
    assert pygame.image.tobytes(surface, "RGB") == empty


def test_dense_columns_preserve_order_and_connections():
    x = np.repeat([3, 4], 6)
    y = np.array([4, 9, 6, 1, 2, 3, 5, 0, 3, 8, 8, 4])
    assert _vertices(x, y, np.array([0, 6])) == [
        (3, 4), (3, 9), (3, 1), (3, 3), (4, 5), (4, 0), (4, 8), (4, 4),
    ]


def test_full_window_is_stationary_and_ticks_follow_simulation():
    surface = pygame.Surface((1224, 232))
    plot = TelemetryPlot(surface.get_rect(), 1)
    data = np.zeros((1202, 5))
    data[:, 0] = 23 - np.arange(1201, -1, -1) / 60
    data[:, 4] = np.sin(data[:, 0])
    data.flags.writeable = False
    samples = SimpleNamespace(data=data, speed_max=260.)
    plot.draw(surface, samples)
    frame = pygame.image.tobytes(surface, "RGB")
    plot.draw(surface, samples)
    assert pygame.image.tobytes(surface, "RGB") == frame
    row = plot.rows[-1]
    for t in np.arange(5, 23, 2.5):
        x = row.left + round((t - 3) * (row.w - 1) / 20)
        assert any(surface.get_at((x + dx, row.bottom))[:3] == WHITE for dx in (-1, 0, 1))
    assert _timestamp(25) == "01:02.500"


def test_peak_scrolls_between_ticks_without_changing_samples():
    surface = pygame.Surface((1224, 232))
    plot = TelemetryPlot(surface.get_rect(), 1)
    samples = history((10, 0, 0, 0, 0), (11, 0, 0, 0, 1), (12, 0, 0, 0, 0))
    samples.data.flags.writeable = False
    row = plot.rows[-1]
    positions = []
    for offset in (0, 1 / 60, 2 / 60, .05):
        plot.draw(surface, samples, offset)
        positions.append(next(x for x in range(row.left, row.right)
                              if surface.get_at((x, row.top))[:3] == CYAN))
        assert surface.get_at((row.right - 1, row.centery))[:3] == CYAN
    # At ~52 px/s some 60 Hz frames share a pixel, but no frame skips one.
    assert set(np.diff(positions)) <= {-1, 0}
    assert positions[0] - positions[-1] >= 2

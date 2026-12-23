import pygame
import pytest

from racing.render.gforce import GForce

RECT = pygame.Rect(30, 20, 300, 200)


def render(gauge):
    frame = pygame.Surface((360, 240))
    frame.fill("#0e0e10")
    gauge.draw(frame, RECT)
    return frame


@pytest.mark.parametrize("ax, ay, dx, dy", [
    (0, 0, 0, 0), (1, 0, 0, 46), (-1, 0, 0, -46),
    (0, 1, 46, 0), (0, -1, -46, 0), (-1, .5, 23, -46),
    (1.5, 2, 74, 55),
])
def test_marker(ax, ay, dx, dy):
    gauge = GForce()
    gauge.sample(0, ax, ay)
    frame = render(gauge)
    assert frame.get_at((180 + dx, 120 + dy)) == pygame.Color("white")
    rim = frame.get_at((180, 211))
    assert (rim.r > rim.g + 80) == (ax == 1.5)


def test_fade_expiry_and_restart():
    gauge = GForce()
    gauge.sample(0, 1, 1)
    red = []
    for t in (.25, .75, 1.5):
        gauge.sample(t, 0, 0)
        pixel = render(gauge).get_at((220, 160))
        red.append(pixel.r)
        if t < 1.5:
            assert pixel.r > max(pixel.g, pixel.b)
    assert red[0] > red[1] > red[2] == 14
    gauge.sample(1.6, 3, 0)
    gauge.reset()
    assert pygame.image.tostring(render(gauge), "RGB") == pygame.image.tostring(render(GForce()), "RGB")


def test_draw_cadence_pause_and_history_bound():
    def replay(stride):
        gauge = GForce()
        for i in range(1800):
            gauge.sample(i / 1000, i / 600, 1 - i / 500)
            if i % stride == 0:
                render(gauge)
        assert len(gauge._points) == 1500
        paused = pygame.image.tostring(render(gauge), "RGB")
        assert pygame.image.tostring(render(gauge), "RGB") == paused
        return paused

    assert replay(16) == replay(32) == replay(1000)


def test_marker_interpolates_but_overflow_is_immediate():
    gauge = GForce()
    gauge.sample(0, 0, 0)
    gauge.sample(.05, 0, 3)
    assert gauge._overflow
    assert gauge._points[-1][1] == pytest.approx(.46474, abs=.00001)
    frame = render(gauge)
    gauge.draw(frame, RECT, .5)
    assert frame.get_at((201, 120)) == pygame.Color("white")
    gauge.reset()
    gauge.sample(0, 0, 0)
    assert gauge._points[-1] == (0, 0, 0)


def test_resize_and_clip():
    gauge = GForce()
    gauge.sample(0, 3, 0)
    for size in (200, 80, 20):
        surface = pygame.Surface((300, 300), pygame.SRCALPHA)
        rect = pygame.Rect(10, 10, size, size)
        gauge.draw(surface, rect)
        assert rect.contains(surface.get_bounding_rect())
        assert surface.get_at(rect.topleft).a == 0

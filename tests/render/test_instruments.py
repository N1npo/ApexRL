import math

import pygame
import pytest

from racing.render import instruments

RECT = pygame.Rect(30, 20, 400, 200)


@pytest.fixture
def fallback(monkeypatch):
    monkeypatch.setattr(instruments, "_ASSETS", instruments._ASSETS / "missing")
    return instruments.Instruments()


def canvas():
    return pygame.Surface((460, 240), pygame.SRCALPHA)


def test_tyre_order_and_steering(fallback):
    flat, turned = canvas(), canvas()
    for screen, delta in ((flat, 0), (turned, .2)):
        fallback.draw_tyres(screen, RECT, [.2, .5, 1, 1.1], delta)
        assert RECT.contains(screen.get_bounding_rect())
    for y, colours in ((64, [(86, 248, 4), (255, 230, 0)]),
                       (176, [(255, 118, 0), (245, 50, 62)])):
        for x, colour in zip((157, 303), colours):
            assert flat.get_at((x, y))[:3] == pytest.approx(colour, abs=5)
            if y == 64:
                edge = turned.get_at((x - 17, y - 20))
                assert edge.a > 230
                assert edge[:3] == pytest.approx([v * edge.a / 255 for v in colour], abs=5)
                assert turned.get_at((x + 14, y - 20))[:3] != colour
    rear = pygame.Rect(30, 120, 400, 100)
    assert pygame.image.tostring(flat.subsurface(rear), "RGBA") == pygame.image.tostring(
        turned.subsurface(rear), "RGBA"
    )


@pytest.mark.parametrize("u", [-1, -.5, 0, .5, 1])
@pytest.mark.parametrize("gas", [0, 1])
def test_marker_and_pedals(fallback, u, gas):
    screen = canvas()
    fallback.draw_inputs(screen, RECT, u, gas, .15)
    assert RECT.contains(screen.get_bounding_rect())
    angle = math.radians(135 * u)
    marker = (174 - round(80 * math.sin(angle)), 120 - round(80 * math.cos(angle)))
    assert screen.get_at(marker)[:3] == pytest.approx((255, 223, 21), abs=5)
    for x, colour, fraction in ((342, (86, 248, 4), gas), (394, (245, 50, 62), .15)):
        rows = [y for y in range(53, 203) if screen.get_at((x, y))[:3] == pytest.approx(colour, abs=5)]
        assert rows == list(range(203 - round(150 * fraction), 203))


def test_lazy_cached_sprites(monkeypatch):
    loaded = []

    def load(path):
        loaded.append(path.name)
        sprite = pygame.Surface((80, 80), pygame.SRCALPHA)
        sprite.fill("white")
        return sprite

    monkeypatch.setattr(pygame.image, "load", load)
    widgets = instruments.Instruments()
    assert not loaded
    screen = canvas()
    widgets.draw_inputs(screen, RECT, 0, 0, 0)
    assert loaded == ["wheel.png"]
    for ratio in (1.1, .2):
        widgets.draw_tyres(screen, RECT, [ratio] * 4, 0)
    assert screen.get_at((157, 64))[:3] == pytest.approx((86, 248, 4), abs=5)
    assert loaded == ["wheel.png", "chassis.png", "tyre.png"]


def test_real_wheel_keeps_clearance_while_rotating():
    widgets = instruments.Instruments()
    for i in range(-12, 13):
        screen = canvas()
        widgets.draw_inputs(screen, RECT, i / 12, 0, 0)
        wheel = screen.subsurface((RECT.left, RECT.top, 275, RECT.h))
        bounds = wheel.get_bounding_rect()
        assert bounds.top > 0 and bounds.bottom < RECT.height

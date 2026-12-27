"""Dashboard artwork and lazy loading on a display-free interpreter."""

import subprocess
import sys
from importlib.resources import files

import pygame


def test_sprite_artwork():
    assets = files("racing.render").joinpath("assets")
    sprites = {}
    for name in ("wheel", "tyre", "chassis"):
        with assets.joinpath(name + ".png").open("rb") as stream:
            image = pygame.image.load(stream, name + ".png")
        assert image.get_flags() & pygame.SRCALPHA
        assert image.get_at((0, 0)).a == 0
        if name != "wheel":
            assert image.get_bounding_rect().height > image.get_height() * .85
        sprites[name] = image

    wheel = sprites["wheel"]
    d = wheel.get_width()
    assert d == wheel.get_height()
    bounds = wheel.get_bounding_rect(min_alpha=128)
    assert bounds.width > .95 * d
    assert .65 * d < bounds.height < .75 * d
    assert wheel.get_at((d // 2, d // 4)).a == 0  # open top
    r, g, b, a = wheel.get_at((d // 2, round(.43 * d)))
    assert r > 180 and g > 140 and b < 90 and a > 200

    tyre = sprites["tyre"]
    assert tyre.get_width() < tyre.get_height() / 2
    rgb = pygame.surfarray.array3d(tyre)
    assert (rgb.max(axis=2) == rgb.min(axis=2)).all()


def test_lazy_headless_instruments():
    subprocess.run([sys.executable, "-c", """

from unittest.mock import patch
import pygame
with patch.object(pygame.image, "load") as load:
    from racing.render import instruments
    instruments.Instruments()
    load.assert_not_called()

for missing in (False, True):
    if missing:
        instruments._ASSETS = instruments._ASSETS / "missing"
    panel = instruments.Instruments()
    surface = pygame.Surface((420, 400), pygame.SRCALPHA)
    panel.draw_inputs(surface, pygame.Rect(10, 0, 400, 200), .2, .5, .1)
    panel.draw_tyres(surface, pygame.Rect(10, 200, 400, 200), (0., .1, .2, .3), .2)
    assert surface.get_at((154, 100)).a
    assert surface.get_at((137, 356)).a
    assert not pygame.display.get_init()
"""], check=True)

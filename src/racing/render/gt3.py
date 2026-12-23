"""Lazy GT3 artwork, private to a TrackArt instance."""

import math
import warnings
from collections import OrderedDict
from pathlib import Path

import pygame

from racing.physics import state as st
from .camera import world_to_screen

LIMIT = 16 * 1024**2


class GT3:
    def __init__(self):
        self.images = None
        self.failed = False
        self.cache = OrderedDict()
        self.size = 0

    def load(self):
        if self.images is not None or self.failed:
            return not self.failed
        try:
            assets = Path(__file__).with_name("assets")
            body = pygame.image.load(assets / "gt3.png")
            lamps = pygame.image.load(assets / "brakes.png")
            if body.get_size() != lamps.get_size() or not body.get_masks()[3]:
                raise ValueError("invalid GT3 layers")
            lit = body.copy()
            lit.blit(lamps, (0, 0))
            # Feather a silhouette once, before scaling it down to each camera size.
            shadow = body.copy()
            shadow.fill((0, 0, 0, 100), special_flags=pygame.BLEND_RGBA_MULT)
            small = pygame.transform.smoothscale(shadow, (14, 30))
            shadow = pygame.transform.smoothscale(small, body.get_size())
            self.images = []
            for layer in (body, lit):
                combined = shadow.copy()
                combined.blit(layer, (0, 0))
                self.images.append(combined.premul_alpha())
        except (OSError, pygame.error, ValueError) as exc:
            self.failed = True
            warnings.warn(f"GT3 unavailable, using diagnostic view: {exc}", RuntimeWarning)
            return False
        return True

    def scaled(self, length, braking):
        key = length, braking
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        source = self.images[int(braking)]
        width = max(1, round(length * source.get_width() / source.get_height()))
        image = pygame.transform.smoothscale(source, (width, length))
        cost = image.get_pitch() * length
        if cost <= LIMIT:
            while self.size + cost > LIMIT:
                _, old = self.cache.popitem(last=False)
                self.size -= old.get_pitch() * old.get_height()
            self.cache[key] = image
            self.size += cost
        return image

    def draw(self, surface, cam, state, params, length, brakes):
        if not self.load():
            return False
        if brakes is not None and len(brakes) != len(state):
            raise ValueError("expected one brake value per car")
        offset = (params.a - params.b) / 2
        for i, car in enumerate(state):
            psi = car[st.PSI]
            x, y = world_to_screen(cam, car[st.X] + offset * math.cos(psi),
                                   car[st.Y] + offset * math.sin(psi))
            image = self.scaled(round(length), brakes is not None and brakes[i] > 0)
            rotated = pygame.transform.rotate(image, math.degrees(psi - cam.phi) - 90)
            rect = rotated.get_rect(center=(round(x), round(y)))
            surface.blit(rotated, rect, special_flags=pygame.BLEND_PREMULTIPLIED)
        return True

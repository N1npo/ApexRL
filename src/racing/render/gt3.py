"""Lazy GT3 artwork, private to a TrackArt instance."""

import math
import warnings
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pygame

from racing.physics import state as st
from .camera import world_to_screen

LIMIT = 16 * 1024**2


def _wing_trim(body):
    """Contrast the rear wing against both the carbon deck and dark asphalt."""
    w, h = body.get_size()
    # Paint in local coordinates before filtering so the trim stays attached
    # to the wing through rotation and at subpixel camera positions.
    def panel(color, points):
        left = [(round(x*w/350), round(y*h/750)) for x, y in points]
        pygame.draw.polygon(body, color, left)
        pygame.draw.polygon(body, color, [(w - 1 - x, y) for x, y in left])

    panel((228, 230, 233), [(6, 701), (176, 701), (176, 712), (6, 712)])
    panel((248, 249, 250), [(6, 660), (52, 660), (32, 707), (6, 707)])
    panel((226, 18, 38), [(4, 659), (40, 659), (20, 712), (4, 712)])


class GT3:
    def __init__(self):
        self.images = None
        self.cv = None
        self.failed = False
        self.cache = OrderedDict()
        self.size = 0

    def load(self):
        if self.images is not None or self.failed:
            return not self.failed
        try:
            try:
                import cv2
            except (ImportError, OSError):
                pass
            else:
                self.cv = cv2
            assets = Path(__file__).with_name("assets")
            body = pygame.image.load(assets / "gt3.png")
            lamps = pygame.image.load(assets / "brakes.png")
            if body.get_size() != lamps.get_size() or not body.get_masks()[3]:
                raise ValueError("invalid GT3 layers")
            _wing_trim(body)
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

    def _smooth(self, surface, x, y, angle, length, braking):
        # Prepare levels at the exact 7:15 artwork ratio. Keep the 79–81 px
        # zoom sequence on one level and share the legacy LRU byte budget.
        samples = 4
        target = samples * length
        source = self.images[int(braking)]
        for level in (120, 240, 480):
            if target <= level < source.get_height():
                source = self.scaled(level, braking)
                break

        if self.cv is not None:
            # Rotate premultiplied pixels straight onto the aligned 4x sample grid.
            # No intermediate rotated surface or full-size alpha blit.
            cv = self.cv
            w, h = source.get_size()
            ratio = length / h
            matrix = cv.getRotationMatrix2D(((w-1)/2, (h-1)/2), angle, samples*ratio)
            dx, dy = np.abs(matrix[:, :2]) @ (w/2, h/2) / samples
            left, top = math.floor(x-dx)-1, math.floor(y-dy)-1
            size = math.ceil(x+dx)-left+1, math.ceil(y+dy)-top+1
            matrix[:, 2] += ((x-left)*samples-w/2, (y-top)*samples-h/2)
            pixels = np.frombuffer(source.get_buffer(), np.uint8).reshape(h, w, 4)
            tile = cv.warpAffine(pixels, matrix, (samples*size[0], samples*size[1]))
            small = cv.resize(tile, size, interpolation=cv.INTER_AREA)
            image = pygame.image.frombuffer(small, size, "RGBA" if source.get_masks()[0] == 255 else "BGRA")
            surface.blit(image, (left, top), special_flags=pygame.BLEND_PREMULTIPLIED)
            return

        # Avoid rotozoom's separate axis-aligned scaler, which rounds both
        # dimensions independently at zero degrees.
        rotated = pygame.transform.rotozoom(source, angle or 0.001, target / source.get_height())
        w, h = rotated.get_size()
        left = round(x * samples - w / 2)
        top = round(y * samples - h / 2)
        # Align the padded tile to the screen grid before box filtering.
        dx, dy = left % samples + samples, top % samples + samples
        size = ((w + dx - 1) // samples + 2, (h + dy - 1) // samples + 2)
        tile = pygame.Surface((size[0] * samples, size[1] * samples), pygame.SRCALPHA)
        tile.blit(rotated, (dx, dy), special_flags=pygame.BLEND_PREMULTIPLIED)
        pos = ((left - dx) // samples, (top - dy) // samples)
        surface.blit(pygame.transform.smoothscale(tile, size), pos,
                     special_flags=pygame.BLEND_PREMULTIPLIED)

    def draw(self, surface, cam, state, params, length, brakes, *, smooth=False):
        if not self.load():
            return False
        if brakes is not None and len(brakes) != len(state):
            raise ValueError("expected one brake value per car")
        offset = (params.a - params.b) / 2
        for i, car in enumerate(state):
            psi = car[st.PSI]
            x, y = world_to_screen(cam, car[st.X] + offset * math.cos(psi),
                                   car[st.Y] + offset * math.sin(psi))
            braking = brakes is not None and brakes[i] > 0
            angle = math.degrees(psi - cam.phi) - 90
            if smooth:
                self._smooth(surface, x, y, angle, length, braking)
                continue
            image = self.scaled(round(length), braking)
            rotated = pygame.transform.rotate(image, angle)
            rect = rotated.get_rect(center=(round(x), round(y)))
            surface.blit(rotated, rect, special_flags=pygame.BLEND_PREMULTIPLIED)
        return True

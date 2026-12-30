"""Static test pad for the interactive Circle clients. Coordinates in metres."""
import math
import warnings

import numpy as np
import pygame

from .projection import BakedScene
from .ground import Ground, ROAD, GRAVEL

PPM = 24
VERGE = (120, 139, 107)
PAVEMENT = (169, 172, 173)
INK = (124, 132, 136)
PAINT = (226, 226, 217)


class TestPad:
    def __init__(self, track):
        self.track = track
        self.radius = track.L / math.tau
        ccw = track.kappa[0] > 0
        self.outer = self.radius + (track.w_right if ccw else track.w_left).max()
        self.inner = self.radius - (track.w_left if ccw else track.w_right).max()
        self.direction = 1 if ccw else -1
        extent = 4 * math.ceil((self.outer + 30) / 4)
        self.left, self.top = -extent, extent
        self.width = self.height = 2 * extent
        if (self.width * PPM)**2 * 4 > 84 * 1024**2:
            raise ValueError("Circle exceeds the scenery budget")

        self.ground = Ground(self, PPM)

    def point(self, x, y):
        return round((x-self.left)*PPM), round((self.top-y)*PPM)

    def radial(self, degrees, radius):
        angle = self.direction * math.radians(degrees)
        return self.point(radius*math.cos(angle), radius*math.sin(angle))

    def markings(self, image):
        center = self.point(0, 0)
        pygame.draw.circle(image, INK, center, 2*PPM, 3)
        for angle in (0, 90):
            pygame.draw.line(image, INK, self.radial(angle, -4), self.radial(angle, 4), 5)
        # Keep the timing rays clear even when the minisector layout changes.
        marks = self.track.minisector_s * (360 / self.track.L)
        for angle in range(0, 360, 3):
            if np.any(abs((marks-angle+180) % 360-180) < 2):
                continue
            major = angle % 15 == 0
            length = 4 if major else 1.4
            for r, sign in ((self.outer, 1), (self.inner, -1)):
                pygame.draw.line(image, (201, 204, 202), self.radial(angle, r+sign*2),
                                 self.radial(angle, r+sign*(2+length)), 4 if major else 3)
            if major:
                # Repeat the quarter number in strokes, readable without text rotation.
                for j in range(1 + angle//90):
                    a = angle + .65*j
                    pygame.draw.line(image, INK, self.radial(a, self.outer+7),
                                     self.radial(a, self.outer+9.5), 7)

    def cones(self, image):
        # Bake a single rubber foot, striped cone and diffuse shadow at true scale.
        stamp = pygame.Surface((48, 48), pygame.SRCALPHA)
        x, y = np.mgrid[:48, :48] - 24
        alpha = pygame.surfarray.pixels_alpha(stamp)
        alpha[:] = 108*np.exp(-((x-6)**2+(y-6)**2)/72)
        del alpha
        pygame.draw.rect(stamp, (67, 63, 58), (16, 16, 16, 16), border_radius=3)
        for r, color in ((8, (198, 71, 23)), (7, (255, 111, 28)),
                         (5, (255, 251, 235)), (3, (247, 86, 16)), (1, (146, 54, 17))):
            pygame.draw.circle(stamp, color, (24, 24), r)
        for angle in range(0, 360, 10):
            for radius in (self.inner-1, self.outer+1):
                centre = self.radial(angle, radius)
                image.blit(stamp, stamp.get_rect(center=centre))
                self.ground.box(pygame.Rect(centre[0]-9, centre[1]-9, 18, 18))

    def service_area(self, image):
        if self.inner < 35:
            return

        def box(color, x, y, w, h, radius=0, *, solid=False):
            rect = pygame.Rect(self.point(x, y+h), (round(w*PPM), round(h*PPM)))
            pygame.draw.rect(image, color, rect, border_radius=round(radius*PPM))
            if solid:
                self.ground.box(rect)

        # A ribbed metal roof with a ridge, skylights and an ochre door canopy.
        x = 9-self.inner
        box((150, 155, 155), x, -11, 21, 22)
        box((99, 107, 111), x+1, -9, 10, 17)
        box((65, 78, 86), x, -8, 10, 17, solid=True)
        for i in range(33):
            y = -7.8+i*.5
            box((205, 213, 214), x+.2, y, 4.8, .46)
            box((153, 170, 179), x+5, y, 4.8, .46)
        box(PAINT, x+4.85, -8, .3, 17)
        for y in (-6, -1, 4):
            box((89, 114, 125), x+1.4, y, 2.5, 2)
            box((238, 162, 46), x+9.7, y-.5, .65, 3, solid=True)
        for y in (-7, -3.5, 0, 3.5, 7):
            box(PAINT, x+14, y, 6, .1)
        for y, color in ((-6.2, (232, 233, 227)), (-2.7, (62, 101, 135)), (4.3, (185, 71, 47))):
            u = x+14.7
            box((92, 100, 103), u+.18, y-.2, 4.6, 2, .4)
            box(color, u, y, 4.6, 2, .4, solid=True)
            box((43, 58, 68), u+.7, y+.15, 2.8, 1.7, .35)
            box(color, u+1.3, y+.25, 1.4, 1.5, .18)
            for dy in (.25, 1.4):
                box(PAINT, u+4.36, y+dy, .16, .35)

    def bake(self):
        image = pygame.Surface((self.width*PPM, self.height*PPM), pygame.SRCALPHA)
        image.fill(VERGE)
        center = self.point(0, 0)
        rim = round((self.outer+27)*PPM)
        pygame.draw.circle(image, (145, 147, 140), center, rim)
        self.ground.disc(center, rim, GRAVEL)
        radius = round((self.outer+26)*PPM)
        pygame.draw.circle(image, PAVEMENT, center, radius)
        self.ground.disc(center, radius, ROAD)
        for offset in (-2.6, -.85, .85, 2.6):
            r = round((self.radius+offset)*PPM)
            pygame.draw.circle(image, (164, 167, 168), center, r+7, 14)
            pygame.draw.circle(image, (159, 162, 163), center, r+3, 6)
        self.markings(image)
        self.service_area(image)
        rng = np.random.default_rng(42)
        pixels = pygame.surfarray.pixels2d(image).T
        for i in range(0, len(pixels), 128):
            block = pixels[i:i+128]
            grain = rng.integers(-6, 7, block.shape, dtype=np.int32)
            np.add(block, grain*0x010101, out=block, casting="unsafe")
        del block, pixels
        self.cones(image)
        return image


class Circle(BakedScene):
    scales = (1.5, 3, 6, 12, PPM)


def load_circle(track):
    try:
        return Circle(track, TestPad, VERGE)
    except (OSError, pygame.error, ValueError) as exc:
        warnings.warn(f"Circle scenery unavailable: {exc}", RuntimeWarning)
        return None

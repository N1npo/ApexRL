"""Daytime Stadium artwork. All distances are metres in the track's XY frame."""
from collections import OrderedDict
import math
from time import perf_counter
import warnings

import numpy as np
import pygame

from racing.track import pose_at
from .projection import WorldProjection

PPM = 12
GRASS = (97, 137, 71)
RED = (199, 48, 47)
WHITE = (235, 234, 224)
INK = (38, 48, 59)
STEEL = (166, 178, 181)
SHADOW = (48, 61, 58)


class Circuit:
    """Bake a continuous base layer once, including the wrap at s=0."""

    def __init__(self, track):
        self.track = track
        self.rng = np.random.default_rng(411)
        self.left = math.floor(track.x.min()) - 74
        self.top = math.ceil(track.y.max()) + 74
        self.width, self.height = (8 * math.ceil((np.ptp(a)+148)/8) for a in (track.x, track.y))
        if self.width*self.height*PPM**2*4 > 84*1024**2:
            raise ValueError("Stadium exceeds the scenery budget")
        if not pygame.font.get_init():
            pygame.font.init()
        self.s = np.linspace(0, track.L, math.ceil(track.L/.4)+1)
        self.wl = np.interp(self.s, track.s, track.w_left)
        self.wr = np.interp(self.s, track.s, track.w_right)
        bends = np.flatnonzero(track.kappa > 0)
        groups = np.split(bends, np.flatnonzero(np.diff(bends) > 1)+1)
        self.turns = [(track.s[b[0]], track.s[b[-1]]) for b in groups if len(b)]
        if (len(self.turns) != 2 or self.turns[0][0] < 105 or track.y.max() < 70
                or max(self.wl.max(), self.wr.max()) > 8):
            raise ValueError("Unsupported Stadium layout")
        self.image = pygame.Surface((self.width*PPM, self.height*PPM), pygame.SRCALPHA)

    def point(self, x, y):
        return round((x-self.left)*PPM), round((self.top-y)*PPM)

    def box(self, color, x, y, w, h, radius=0):
        rect = pygame.Rect(self.point(x, y+h), (round(w*PPM), round(h*PPM)))
        pygame.draw.rect(self.image, color, rect, border_radius=round(radius*PPM))

    def ribbon(self, s, a, b, color):
        x, y, angle = pose_at(self.track, s, 0, 0)
        origin = np.column_stack((x-self.left, self.top-y))
        normal = np.column_stack((-np.sin(angle), -np.cos(angle)))
        sides = [origin + normal*np.asarray(d).reshape(-1, 1) for d in (a, b)]
        points = np.vstack((sides[0], sides[1][::-1]))
        pygame.draw.polygon(self.image, color, np.rint(points*PPM).tolist())

    def terrain(self):
        self.image.fill(GRASS)
        for x in range(self.left-160, self.left+self.width, 18):
            pygame.draw.polygon(self.image, (103, 144, 75),
                                [self.point(x+i, self.top-j) for i, j in
                                 [(0, 0), (9, 0), (159, 300), (150, 300)]])
        s = self.s
        outer = np.zeros_like(s)
        for i, (start, end) in enumerate(self.turns):
            # Taper the shoulder down the adjoining straights.
            ramp = np.clip(np.minimum(s-start+33, end+33-s)/56, 0, 1)
            width = (24 if i == 0 else 21)*ramp**2*(3-2*ramp)
            outer += width
            section = width > 0
            d = -self.wr[section]-2
            w = width[section]
            part = s[section]
            self.ribbon(part, d-w, d, (111, 115, 118) if i == 0 else (215, 198, 165))
            if i == 0:
                for offset, color in ((.57, INK), (.69, RED), (.81, INK)):
                    self.ribbon(part, d-w*offset, d-w*(offset+.095), color)
            else:
                for offset in np.arange(.08, 1., .055):
                    self.ribbon(part, d-w*offset, d-w*(offset+.006), (200, 181, 149))
                # Individual stones follow the same tapered footprint as the raked gravel.
                idx = self.rng.choice(len(part), 61000, p=w/w.sum())
                across = self.rng.random(len(idx))
                x, y, _ = pose_at(self.track, part[idx], d[idx]-w[idx]*across, 0)
                pixels = pygame.surfarray.pixels3d(self.image)
                pixels[((x-self.left)*PPM).astype(int), ((self.top-y)*PPM).astype(int)] = (
                    np.array([215, 198, 165]) + self.rng.integers(-40, 35, (len(idx), 1)))
                del pixels
        # Armco, its dark foot and an outer service path.
        barrier = -self.wr-6-outer
        for offset, width, color in ((-5, 3.6, (135, 137, 132)), (-1, 1.1, SHADOW),
                                     (-.35, .6, INK), (0, .23, WHITE), (.35, .12, STEEL)):
            self.ribbon(s, barrier+offset, barrier+offset+width, color)
        px, py, _ = pose_at(self.track, s[::8], barrier[::8]-.51, 0)
        for x, y in zip(px, py):
            pygame.draw.circle(self.image, STEEL, self.point(x, y), 2)
        self.ribbon(s, -self.wr-2, self.wl+2, (66, 104, 78))
        self.ribbon(s, -self.wr-.42, self.wl+.42, (122, 125, 123))
        self.ribbon(s, -self.wr, self.wl, (75, 77, 81))
        for start, end in self.turns:
            cuts = np.linspace(start-9, end+9, 81)
            for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
                part = np.linspace(a, b, 8)
                for side, widths in ((1, self.wl), (-1, self.wr)):
                    edge = np.interp(part, s, widths)
                    self.ribbon(part, side*(edge+.05), side*(edge+1.35), RED if i%2 else WHITE)
                    self.ribbon(part, side*(edge+1.35), side*(edge+1.52), INK)
        for x in range(-84, 84, 24):
            self.box(INK, x, -12.8, 18, .8)
            self.box(RED, x, -12.8, 4, .8)

    def label(self, text, x, y, width, height, color=WHITE):
        font = pygame.font.Font(None, 80)
        font.set_italic(True)
        ink = font.render(text, True, color)
        ink = pygame.transform.smoothscale(ink, (round(width*PPM), round(height*PPM)))
        self.image.blit(ink, ink.get_rect(center=self.point(x, y)))

    def vehicle(self, x, y, color, length=4.5):
        self.box(SHADOW, x+.28, y-.3, length, 2, .4)
        self.box(INK, x, y, length, 2, .35)
        self.box(color, x+.08, y+.08, length-.16, 1.84, .32)
        self.box((32, 46, 57), x+.7, y+.14, length-1.9, 1.72, .35)
        self.box(color, x+1.25, y+.24, length-3.1, 1.52, .23)
        self.box((188, 206, 211), x+length-1.55, y+.37, .13, 1.22)
        for dy in (.28, 1.36):
            self.box(WHITE, x+length-.22, y+dy, .13, .36)
            self.box(RED, x+.08, y+dy, .13, .36)
        if length > 5:
            self.box((241, 161, 42), x+length-2.25, y+.28, .32, 1.44)
            self.box(STEEL, x+.1, y+.06, length-2.7, 1.88)
            for dy in (.3, 1.65):
                self.box(WHITE, x+.25, y+dy, length-3, .1)

    def pit(self):
        # The wall stays continuous. No entrance, exit or change to track edges.
        near = self.wl[0]+2
        self.box((140, 144, 144), -94, near, 188, 39, 3)
        self.box((89, 94, 100), -93, near, 186, 8, 1)
        self.box(INK, -94, near, 188, .85)
        self.box(WHITE, -94, near, 188, .32)
        for d in (1.45, 6):
            self.box(WHITE, -91, near+d, 182, .13)
        self.box(RED, -91, near+6.25, 182, 1)
        for x in range(-90, 90, 10):
            self.box(WHITE, x, near+3.75, 4.2, .12)
        for x in range(-84, 84, 7):
            self.box(WHITE, x, near+8, .14, 4.6)
            self.box((228, 185, 87), x+.1, near+8, 4, .13)
            self.box(WHITE, x, near+32, .12, 6)
        for x in (-85, -27, 31):
            y = near+13
            self.box((76, 80, 85), x+2, y-2, 54, 14)
            self.box(INK, x, y, 54, 14)
            self.box((208, 215, 215), x+.25, y+.25, 53.5, 13.5)
            self.box(RED, x, y, 54, .7)
            for j in range(9):
                u = x+j*6
                self.box(INK, u+.4, y-.7, 5.2, .65)
                self.box(STEEL, u, y+.7, .14, 13)
                self.box((91, 109, 124), u+.5, y+10, 5, 2)
                self.box((166, 190, 201), u+.5, y+11.5, 5, .3)
                for k in range(4):
                    self.box((228, 232, 228), u+.4+1.4*k, y+1, .1, 8)
            if x == -27:
                self.box(INK, x+10, y+2, 34, 7)
                self.box(RED, x+10, y+2, 1.2, 7)
                self.label("ApexRL", x+27, y+5.4, 23, 6.8)
            else:
                for j in range(6):
                    u = x+2+9*j
                    self.box((116, 128, 132), u+.4, y+3.4, 4, 3)
                    self.box(WHITE, u, y+4, 4, 3)
                    for dx in (1, 3):
                        pygame.draw.circle(self.image, INK, self.point(u+dx, y+5.5), 9)
                        pygame.draw.circle(self.image, STEEL, self.point(u+dx, y+5.5), 5)
        for x in (-57, -9, 27):
            self.box(SHADOW, x+1, near+32, 11, 5)
            self.box(WHITE, x, near+33, 11, 5)
            self.box((192, 201, 202), x, near+33, 11, 2.4)
            self.box(RED, x, near+33, .6, 5)
        for x, color in ((-76, RED), (-69, WHITE), (-34, (51, 93, 154)), (8, INK), (15, WHITE)):
            self.vehicle(x, near+34, color)
        self.vehicle(49, near+34, WHITE, 6.4)
        self.vehicle(64, near+34, (239, 157, 41), 7.3)
        for i in range(18):
            x = -6-i*5
            y = (-1 if i%2 else 1)*self.wl[0]*.45
            if np.min(abs(self.track.minisector_s-self.track.L-x)) < 4:
                continue
            for dy in (-1.25, 1.25):
                self.box((196, 198, 194), x-2.1, y+dy, 2.2, .12)
            self.box((196, 198, 194), x, y-1.25, .12, 2.6)
            self.box((224, 172, 65), x-.9, y-1.4, .12, .48)

    def stand(self):
        self.box(SHADOW, -68, -42, 144, 22)
        self.box(INK, -72, -39, 144, 21)
        crowd = [WHITE, RED, INK, (58, 112, 158), (235, 169, 71), (176, 179, 175)]
        for j in range(12):
            x = -72+j*12
            self.box(STEEL, x, -38, 1.2, 19)
            for row in range(14):
                y = -19.3-row*.92
                self.box((84, 93, 102), x, y, 12, .4)
                for seat in range(16):
                    u = x+1.6+seat*.64
                    self.box((151, 43, 45) if j%3 else (55, 75, 95), u, y, .49, .5)
                    if self.rng.random() < (.24 if j%4 else .48):
                        self.box(crowd[self.rng.integers(len(crowd))], u, y, .55, .46, .14)
                        self.box((44, 38, 36), u+.14, y+.15, .26, .27, .12)
            self.box((201, 210, 213), x, -39, 11.8, 7)
            self.box(WHITE, x, -32.4, 11.8, .45)
            self.box(RED, x, -39, 11.8, .8)
            for u in (x+.35, x+6):
                self.box((118, 135, 145), u, -38, .3, 6)
        for x in (-48, 48):
            self.box(INK, x-12, -38.5, 24, 6.5)
            self.label("ApexRL", x, -35.2, 18, 6)

    def bake(self):
        self.terrain()
        self.pit()
        self.stand()
        for x in range(-84, 85, 42):
            for y in (-15, self.track.y.max()+15):
                a, b = self.point(x, y), self.point(x+3, y-2)
                pygame.draw.line(self.image, SHADOW, a, b, 5)
                for u, v, color in ((x+3, y-2, SHADOW), (x, y, INK)):
                    self.box(color, u-2, v-.65, 4, 1.3)
                for j in range(8):
                    self.box(WHITE, x-1.85+j*.48, y-.44, .36, .86)
        # Shared fine grain for all levels, in strips to bound temporary memory.
        pixels = pygame.surfarray.pixels2d(self.image).T
        for i in range(0, len(pixels), 256):
            block = pixels[i:i+256]
            grain = self.rng.integers(-6, 7, block.shape, dtype=np.int32)
            np.add(block, grain * 0x010101, out=block, casting="unsafe")
        del block, pixels
        # Fade mowing stripes at the outer margin, before the flat grass extension.
        rgb = pygame.surfarray.pixels3d(self.image)
        fade = np.linspace(0, 1, 16*PPM, dtype=np.float32)[:, None, None]
        for axis in (rgb, rgb.transpose(1, 0, 2)):
            for edge in (axis[:len(fade)], axis[::-1][:len(fade)]):
                edge[:] = edge*fade + np.float32(GRASS)*(1-fade)
        return self.image


def _bytes(surface):
    return surface.get_pitch() * surface.get_height() if surface else 0


class Stadium(WorldProjection):
    """Keep the original and a bounded LRU of aligned, prefiltered levels."""

    limit = 128 * 1024**2
    border = (*GRASS[::-1], 255)  # BGRA in the packed projection surface

    def __init__(self, track):
        start = perf_counter()
        try:
            import cv2
        except (ImportError, OSError):
            pass
        else:
            self._cv = cv2
        plan = Circuit(track)
        self.left, self.top = plan.left, plan.top
        self.width, self.height = plan.width, plan.height
        self.base = plan.bake()
        self.levels = OrderedDict()
        for k in (6, 3, 1.5):
            self._level(k)
        self.setup_ms = (perf_counter()-start)*1000

    @property
    def cache_bytes(self):
        return _bytes(self.base) + _bytes(self.buffer) + sum(map(_bytes, self.levels.values()))

    def _trim(self, extra=0):
        while self.levels and self.cache_bytes+extra > self.limit:
            self.levels.popitem(last=False)

    def _level(self, k):
        # Keep the raster origin and resampling extent identical after eviction.
        # Cropping before filtering changes low bits at the subregion edges.
        if k == PPM:
            return self.base
        if k in self.levels:
            self.levels.move_to_end(k)
            return self.levels[k]
        size = round(self.width*k), round(self.height*k)
        self._trim(4*size[0]*size[1])
        layer = pygame.transform.smoothscale(self.base, size)
        if self.cache_bytes+_bytes(layer) <= self.limit:
            self.levels[k] = layer
        return layer

    def draw(self, surface, cam):
        co, si = abs(math.cos(cam.phi)), abs(math.sin(cam.phi))
        dx = (co*cam.W + si*cam.H)/(2*cam.scale)
        dy = (si*cam.W + co*cam.H)/(2*cam.scale)
        x, y = cam.cx-self.left, self.top-cam.cy
        interior = min(x-dx, y-dy, self.width-x-dx, self.height-y-dy) > 2
        if x+dx < 0 or y+dy < 0 or x-dx > self.width or y-dy > self.height:
            surface.fill(GRASS, (0, 0, cam.W, cam.H))
            return
        if not interior and self._cv is None:
            surface.fill(GRASS, (0, 0, cam.W, cam.H))
        k = min((1.5, 3, 6, PPM), key=lambda n: abs(math.log2(cam.scale/n)))
        self._project(surface, cam, dx, dy, self.left, self.top, self._level(k), k, True)
        if self.buffer is not None:
            self._trim()
            if self.cache_bytes > self.limit:
                self.buffer = None


def load_stadium(track):
    try:
        return Stadium(track)
    except (OSError, pygame.error, ValueError) as exc:
        warnings.warn(f"Stadium scenery unavailable: {exc}", RuntimeWarning)
        return None

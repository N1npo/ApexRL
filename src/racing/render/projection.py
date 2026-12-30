"""Project prefiltered world layers into the clipped gameplay viewport."""
from collections import OrderedDict
import math
from time import perf_counter

import numpy as np
import pygame

from .camera import world_to_screen


class WorldProjection:
    _cv = None
    buffer = None
    border = (0, 0, 0, 0)

    @staticmethod
    def _pixels(image):
        # Both surfaces are packed 32-bit SRCALPHA. Use the same byte order
        # for input and output and release the pygame locks before blitting.
        return np.frombuffer(image.get_buffer(), np.uint8).reshape(
            image.get_height(), image.get_width(), 4)

    def _affine(self, surface, cam, x, y, image, k, direct):
        cv = self._cv
        # Map destination pixel centres back into the prefiltered world layer.
        c = math.cos(cam.phi)*k/cam.scale
        s = math.sin(cam.phi)*k/cam.scale
        u, v = (cam.W-1)/2, (cam.H-1)/2
        matrix = np.array([[c, s, x*k-.5-c*u-s*v],
                           [-s, c, y*k-.5+s*u-c*v]])
        flags = cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
        if (direct and surface.get_bytesize() == 4
                and surface.get_masks()[:3] == image.get_masks()[:3]
                and surface.get_clip().contains((0, 0, cam.W, cam.H))):
            # The dashboard shares the display's pitch. Only expose the world
            # rectangle, and release the pygame lock before drawing the car.
            pixels = pygame.surfarray.pixels2d(surface)[:cam.W, :cam.H].T
            dst = pixels.view(np.uint8).reshape(cam.H, cam.W, 4)
            cv.warpAffine(self._pixels(image), matrix, (cam.W, cam.H), dst=dst, flags=flags,
                          borderValue=self.border)
            return
        if self.buffer is None or self.buffer.get_size() != (cam.W, cam.H):
            self.buffer = pygame.Surface((cam.W, cam.H), pygame.SRCALPHA)
        cv.warpAffine(self._pixels(image), matrix, (cam.W, cam.H), dst=self._pixels(self.buffer),
                      flags=flags, borderValue=self.border)
        surface.blit(self.buffer, (0, 0), special_flags=pygame.BLEND_ALPHA_SDL2)

    def _project(self, surface, cam, dx, dy, origin_x, origin_y, image, k, direct):
        x, y = cam.cx-origin_x, origin_y-cam.cy
        if self._cv is not None:
            return self._affine(surface, cam, x, y, image, k, direct)
        x0, y0 = math.floor((x-dx)*k)-2, math.floor((y-dy)*k)-2
        crop = pygame.Rect(x0, y0, math.ceil(2*dx*k)+6, math.ceil(2*dy*k)+6).clip(image.get_rect())
        if not crop:
            return
        cx, cy = world_to_screen(cam, origin_x+(crop.x+crop.w/2)/k, origin_y-(crop.y+crop.h/2)/k)
        src = image.subsurface(crop)
        if abs(cam.phi) > 1e-8:
            src = pygame.transform.rotate(src, -math.degrees(cam.phi))
        ratio = cam.scale / k
        left, top = cx - src.get_width()*ratio/2, cy - src.get_height()*ratio/2
        visible = pygame.Rect(math.floor(-left/ratio)-2, math.floor(-top/ratio)-2,
                              math.ceil(cam.W/ratio)+5, math.ceil(cam.H/ratio)+5).clip(src.get_rect())
        if not visible:
            return
        # Align the first and last texel centres, not the edges. SDL expands
        # N pixels by interpolating across N-1 intervals.
        oy = ratio/2 if src.get_height() % 2 == 0 and abs(cam.phi) > 1e-8 else 0
        # Area downsampling includes both endpoint pixels. Upscaling instead
        # interpolates between their centres. Preserve Technical's raster origin.
        if ratio < 1 and self.border[3]:
            left += .5
            top += .5
        pos = round(left+(visible.left+.5)*ratio-.5), round(top+(visible.top+.5)*ratio-.5-oy)
        size = max(1, round((visible.w-1)*ratio)), max(1, round((visible.h-1)*ratio))
        if self.buffer is None or self.buffer.get_width() < size[0] or self.buffer.get_height() < size[1]:
            self.buffer = pygame.Surface((max(cam.W+32, size[0]), max(cam.H+32, size[1])), pygame.SRCALPHA)
        result = self.buffer.subsurface((0, 0, *size))
        pygame.transform.smoothscale(src.subsurface(visible), size, result)
        surface.blit(result, pos, special_flags=pygame.BLEND_ALPHA_SDL2)


def _bytes(surface):
    return surface.get_pitch() * surface.get_height() if surface else 0


class BakedScene(WorldProjection):
    """Keep the original and a bounded LRU of aligned, prefiltered levels."""

    limit = 128 * 1024**2
    scales = (1.5, 3, 6, 12)

    def __init__(self, track, plan_type, background):
        start = perf_counter()
        try:
            import cv2
        except (ImportError, OSError):
            pass
        else:
            self._cv = cv2
        plan = plan_type(track)
        self.background = background
        self.border = (*background[::-1], 255)  # packed BGRA
        self.left, self.top = plan.left, plan.top
        self.width, self.height = plan.width, plan.height
        self.base = plan.bake()
        self.ground = plan.ground.pack()
        self.levels = OrderedDict()
        for k in reversed(self.scales[:-1]):
            self._level(k)
        self.setup_ms = (perf_counter()-start)*1000

    @property
    def cache_bytes(self):
        return (_bytes(self.base) + _bytes(self.buffer) + self.ground.data.nbytes
                + sum(map(_bytes, self.levels.values())))

    def _trim(self, extra=0):
        while self.levels and self.cache_bytes+extra > self.limit:
            self.levels.popitem(last=False)

    def _level(self, k):
        # Keep the raster origin and resampling extent identical after eviction.
        # Cropping before filtering changes low bits at the subregion edges.
        if k == self.scales[-1]:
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
            surface.fill(self.background, (0, 0, cam.W, cam.H))
            return
        if not interior and self._cv is None:
            surface.fill(self.background, (0, 0, cam.W, cam.H))
        k = min(self.scales, key=lambda n: abs(math.log2(cam.scale/n)))
        self._project(surface, cam, dx, dy, self.left, self.top, self._level(k), k, True)
        if self.buffer is not None:
            self._trim()
            if self.cache_bytes > self.limit:
                self.buffer = None

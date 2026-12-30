"""Visual ground types, baked from scenery primitives. Never used for track limits."""
import numpy as np
import pygame

from .camera import screen_to_world

OBJECT, ROAD, TURF, GRAVEL = range(4)
# Packed SRCALPHA pixels on the temporary mark layer, in 0xAARRGGBB order.
COLOUR = np.array([0, 0, 0x49391c, 0x806444], dtype=np.uint32)
OPACITY = np.array([0, 0, 3, 4], dtype=np.uint32)


def tint(layer, cam, rect, hits, ground):
    """Only visit covered pixels. Reveal static objects through the mark layer."""
    x, y = hits
    u, v = x + rect.x, y + rect.y
    if isinstance(ground, Ground):
        kinds = ground.sample(*screen_to_world(cam, u+.5, v+.5))
    else:
        # Undecorated track: the only non-road colour is the flat grass fill.
        surface, grass = ground
        kinds = np.where(pygame.surfarray.pixels2d(surface)[u, v] == surface.map_rgb(grass), TURF, ROAD)
    keep = kinds != ROAD
    if keep.any():
        pixels = pygame.surfarray.pixels2d(layer)
        u, v, kinds = u[keep], v[keep], kinds[keep]
        alpha = (pixels[u, v] >> 24) * OPACITY[kinds] // 5
        pixels[u, v] = (alpha << 24) | COLOUR[kinds]


class Ground:
    """One sample per 2x2 artwork pixels, packed to two bits after baking."""
    def __init__(self, plan, ppm, default=TURF):
        self.left, self.top, self.scale = plan.left, plan.top, ppm // 2
        self.default = default
        self.image = pygame.Surface((plan.width*self.scale, plan.height*self.scale), depth=8)
        self.image.fill(default)

    def polygon(self, points, kind):
        pygame.draw.polygon(self.image, kind, np.rint(points / 2).tolist())

    def box(self, rect, kind=OBJECT):
        left, top = rect.x//2, rect.y//2
        pygame.draw.rect(self.image, kind, (left, top, (rect.right+1)//2-left, (rect.bottom+1)//2-top))

    def disc(self, point, radius, kind=OBJECT):
        pygame.draw.circle(self.image, kind, (int(point[0]/2), int(point[1]/2)), round(radius/2))

    def pack(self):
        pixels = pygame.surfarray.pixels2d(self.image).T
        self.height, self.width = pixels.shape
        self.data = pixels[:, ::4].copy()
        for i in range(1, 4):
            part = pixels[:, i::4]
            self.data[:, :part.shape[1]] |= part << (2*i)
        del self.image
        return self

    def sample(self, x, y):
        u = np.floor((x-self.left)*self.scale).astype(np.int32)
        v = np.floor((self.top-y)*self.scale).astype(np.int32)
        outside = (u < 0) | (v < 0) | (u >= self.width) | (v >= self.height)
        u[outside] = v[outside] = 0
        kinds = (self.data[v, u//4] >> ((u % 4)*2)) & 3
        kinds[outside] = self.default
        return kinds

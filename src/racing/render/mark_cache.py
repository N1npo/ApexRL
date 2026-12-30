"""Sliding, world-aligned raster cache for dense interactive skid histories."""
import math

import numpy as np
import pygame

from .ground import ROAD
from .tyre_marks import LIFETIME, opacity

TILE = 256
SIDE = 10
SIZE = TILE * SIDE
PREFETCH_ROWS = 48
LOCAL_SCALE = 22.
# B,G,R and opacity multiplier, as in the direct rendering path.
PALETTE = np.array([(0, 0, 0, 0), (19, 18, 19, 255), (28, 57, 73, 153),
                    (68, 100, 128, 204)], dtype=np.uint8)


class MarkCache:
    """Modulo addressing lets the camera scroll without copying any old pixels."""

    def __init__(self, cv, ground):
        self.cv, self.ground = cv, ground
        self.image = np.zeros((SIZE, SIZE, 4), np.uint8)
        self.alpha = np.zeros((SIZE, SIZE), np.uint8)
        self.born = np.zeros_like(self.alpha)
        self.tiles = {}
        self.layer = None
        self.scale = 0.
        self.last = -math.inf
        self.compact = True
        self.mips = []

    def _material(self, tx, ty, image):
        g = self.ground
        # The source material map is axis-aligned. Sample each axis once per tile.
        axis = np.arange(TILE) + .5
        u = np.floor(((tx*TILE + axis)/self.scale - g.left)*g.scale).astype(int)
        v = np.floor(((ty*TILE + axis)/self.scale + g.top)*g.scale).astype(int)
        valid_x = (u >= 0) & (u < g.width)
        valid_y = (v >= 0) & (v < g.height)
        u[~valid_x] = v[~valid_y] = 0
        kinds = (g.data[v[:, None], u//4] >> (2*(u%4)).astype(np.uint8)) & 3
        kinds[:, ~valid_x] = kinds[~valid_y, :] = g.default
        if kinds.max() == kinds.min() == ROAD:
            image.view(np.uint32).fill(0x00131213)
            return None
        image.view(np.uint32)[:, :, 0] = PALETTE.view(np.uint32).ravel()[kinds]
        return image[:, :, 3].copy()

    def _paint(self, tile, born, lines, levels, dates):
        if len(lines) > 4:
            # Bounds in the ring include all four wheels. Cull individual
            # segments before handing paths to the rasterizer.
            pad = self.thickness+2
            keep = (levels > 0) & ~(lines < -pad).all(axis=1).any(axis=1)
            keep &= ~(lines > TILE+pad).all(axis=1).any(axis=1)
            if not keep.any():
                return
            lines, levels, dates = lines[keep], levels[keep], dates[keep]
        # Integer-width caps bias half-pixel centres. Use the same
        # subpixel AA strands as the direct path, including across tiles.
        normal = lines[:, 1, ::-1] - lines[:, 0, ::-1]
        normal[:, 0] *= -1
        normal /= np.maximum(np.hypot(*normal.T), 1e-10)[:, None]
        strands = lines[:, None] + normal[:, None, None] * self.offsets
        strands = np.rint(strands * 256).astype(np.int32)
        paths = np.rint(lines * 256).astype(np.int32)
        levels = np.rint(levels * self.strength).astype(int)
        # Short AA strokes lose coverage at both end caps. Repeat them to
        # maintain density at low speed without lengthening the contact.
        short = np.max(np.abs(lines[:, 1]-lines[:, 0]), axis=1) < 2
        for level in np.unique(levels):
            if level:
                hit = levels == level
                if self.core:
                    self.cv.polylines(tile, list(paths[hit]), False, int(level),
                                      self.core, self.cv.LINE_8, 8)
                strokes = strands[hit].reshape(-1, 2, 2)
                if self.thickness > 1 and short[hit].any():
                    caps = strands[hit & short].reshape(-1, 2, 2)
                    strokes = np.concatenate((strokes, caps, caps))
                self.cv.polylines(tile, list(strokes), False, int(level), 1, self.cv.LINE_AA, 8)
        # One byte per pixel covers 128 seconds in half-second bins. Stamp
        # the fringe too, so no AA pixel outlives its adjacent tread.
        bins = np.floor(dates*2).astype(int)
        cuts = np.flatnonzero(bins[1:] != bins[:-1])+1
        first = 0
        for end in (*cuts, len(paths)):
            active = levels[first:end] > 0
            if active.any():
                self.cv.polylines(born, list(paths[first:end][active]), False, int(bins[first]%256),
                                  self.thickness+2, self.cv.LINE_8, 8)
            first = end

    def _configure(self, cam, width, marks, fresh):
        # Keep a guard tile on both sides, including during camera rotation.
        limit = min(1.6, (SIZE-2*TILE-4)/math.hypot(cam.W, cam.H))
        # Local drifts fit in a single fixed world rectangle. Keep its
        # resolution across zoom changes, filtering each dirty tile once.
        # Once the car travels beyond it, switch to the sliding window.
        if self.compact:
            if fresh.size:
                x, y, r, b = marks.bounds[:, fresh]
                if not self.scale:
                    # Centre on the marks, independent of the camera's lead.
                    self.origin = (SIDE//2 - round((x.min()+r.max())*.5*LOCAL_SCALE/TILE),
                                   SIDE//2 - round((y.min()+b.max())*.5*LOCAL_SCALE/TILE))
                ox, oy = self.origin
                self.compact = (x.min()*LOCAL_SCALE+ox*TILE > 12 and y.min()*LOCAL_SCALE+oy*TILE > 12
                                and r.max()*LOCAL_SCALE+ox*TILE < SIZE-12 and b.max()*LOCAL_SCALE+oy*TILE < SIZE-12)
                if not self.compact:
                    self.scale = 0.
                    self.mips.clear()
        if not self.scale or (not self.compact and not .6*limit <= self.scale/cam.scale <= limit):
            self.scale = LOCAL_SCALE if self.compact else cam.scale * limit * .82
            if self.compact:
                self.mips = [np.zeros((SIZE//q, SIZE//q, 4), np.uint8) for q in (2,4,8,16)]
            self.thickness = max(1, math.ceil(width*self.scale))
            radius = max(0., (width*self.scale-1.4)/2)
            self.offsets = np.linspace(-radius, radius, max(2, math.ceil(2*radius/.5)+1))[:, None, None]
            # A solid interior needs no repeated antialiasing. Keep both
            # edges subpixel and overlap the core by at least one pixel.
            self.core = max(0, 2*math.floor(radius-1.5))
            if self.core:
                self.offsets = self.offsets[np.abs(self.offsets[:, 0, 0]) >= self.core/2-1]
            self.strength = min(1., width*self.scale / 1.4)
            self.tiles.clear()
            self.partial = {}
            if not self.compact:
                self.origin = (SIDE//2 - round(cam.cx*self.scale/TILE),
                               SIDE//2 + round(cam.cy*self.scale/TILE))

    def _slots(self, x0, y0, dx, dy, left, right, top, bottom):
        ox, oy = self.origin
        if self.compact:
            return [(i-ox, j-oy, (i, j), False) for j in range(SIDE) for i in range(SIDE)]
        # Prime at most one neighbour, prioritising the closest upcoming edge.
        reach = (SIDE-1)*TILE/2-1
        visible = []
        pending = []
        for ty in range(math.floor((y0-reach)/TILE), math.floor((y0+reach)/TILE)+1):
            for tx in range(math.floor((x0-reach)/TILE), math.floor((x0+reach)/TILE)+1):
                slot = (tx+ox) % SIDE, (ty+oy) % SIDE
                if left <= tx <= right and top <= ty <= bottom:
                    visible.append((tx, ty, slot, False))
                elif self.tiles.get(slot, ())[:2] != (tx, ty):
                    gap = max(abs((tx+.5)*TILE-x0)-dx, abs((ty+.5)*TILE-y0)-dy)
                    pending.append((gap, tx, ty, slot))
        # Skip empty neighbours in the same frame. Only one non-empty
        # neighbour gets a batch of historical samples per frame.
        for _, tx, ty, slot in sorted(pending):
            visible.append((tx, ty, slot, True))
        return visible

    def _filter(self, image, i, j):
        cv = self.cv
        source = image
        for n, mip in enumerate(self.mips, 1):
            side = TILE >> n
            u, v = i >> n, j >> n
            target = mip[v:v+side, u:u+side]
            cv.resize(source, (side, side), dst=target, interpolation=cv.INTER_AREA)
            source = target

    def draw(self, surface, cam, marks, width):
        cv = self.cv
        c, s = math.cos(cam.phi), math.sin(cam.phi)
        w, h = cam.W, cam.H
        dx = (abs(c)*w + abs(s)*h) / (2*cam.scale)
        dy = (abs(s)*w + abs(c)*h) / (2*cam.scale)
        times = marks.times
        fresh = np.flatnonzero(times > self.last)
        self._configure(cam, width, marks, fresh)
        k = self.scale
        x0, y0 = cam.cx*k, -cam.cy*k
        left, right = math.floor((x0-dx*k-2)/TILE), math.floor((x0+dx*k+2)/TILE)
        top, bottom = math.floor((y0-dy*k-2)/TILE), math.floor((y0+dy*k+2)/TILE)
        if self.compact:
            left, right = -self.origin[0], SIDE-1-self.origin[0]
            top, bottom = -self.origin[1], SIDE-1-self.origin[1]
        margin = self.thickness + 2
        if fresh.size:
            self.last = times[fresh].max()
            a, b, d, e = marks.bounds[:, fresh]
            lo = np.floor((np.array([a.min(), b.min()])*k-margin)/TILE).astype(int)
            hi = np.floor((np.array([d.max(), e.max()])*k+margin)/TILE).astype(int)
            if not self.compact:
                for slot, entry in list(self.tiles.items()):
                    tx, ty = entry[:2]
                    if lo[0] <= tx <= hi[0] and lo[1] <= ty <= hi[1]:
                        if not (left <= tx <= right and top <= ty <= bottom):
                            del self.tiles[slot]

        age = (marks.now - np.arange(256)*.5) % 128
        fade = np.rint(255*opacity(age)).astype(np.uint8)
        active = []
        slots = self._slots(x0, y0, dx*k, dy*k, left, right, top, bottom)
        for tx, ty, slot, preview in slots:
            entry = self.tiles.get(slot)
            same = entry is not None and entry[:2] == (tx, ty)
            rebuild = not same or (entry[2] != math.inf and marks.now > entry[2]+5)
            changed = fresh.size and lo[0] <= tx <= hi[0] and lo[1] <= ty <= hi[1]
            if not rebuild and not changed and marks.now < entry[2]:
                if entry[2] != math.inf:
                    active.append((tx, ty))
                continue
            x, y = tx*TILE, ty*TILE
            i, j = slot[0]*TILE, slot[1]*TILE
            image = self.image[j:j+TILE, i:i+TILE]
            tile = self.alpha[j:j+TILE, i:i+TILE]
            born = self.born[j:j+TILE, i:i+TILE]
            indices = fresh
            if rebuild:
                a, b, d, e = marks.bounds
                hit = (a <= (x+TILE+margin)/k) & (b <= (y+TILE+margin)/k)
                hit &= (d >= (x-margin)/k) & (e >= (y-margin)/k)
                indices = np.flatnonzero(hit & (times > marks.now-LIFETIME))
                # Resume a partial tile by timestamp, never by ring index.
                partial = self.partial.pop(slot, None)
                if partial and partial[:2] == (tx, ty) and marks.now-partial[3] < 5:
                    indices = indices[times[indices] > partial[2]]
                    started = partial[3]
                else:
                    started = marks.now
                    tile.fill(0)
                if not indices.size and not tile.any():
                    if same and entry[2] != math.inf:
                        image.fill(0)
                        self._filter(image, i, j)
                    elif not self.compact:
                        image.fill(0)
                    self.tiles[slot] = tx, ty, math.inf, None
                    continue
                if indices.size and indices[0] < marks.head <= indices[-1]:
                    indices = np.roll(indices, -np.searchsorted(indices, marks.head))
            more = preview and len(indices) > PREFETCH_ROWS
            if more:
                indices = indices[:PREFETCH_ROWS]
            if (rebuild or changed) and indices.size:
                data = marks.segments[:, indices].transpose(1, 0, 2)
                lines = data[:, :, :4].reshape(-1, 2, 2) * [k, -k]
                levels = np.rint(data[:, :, 4].ravel()*40)*5
                self._paint(tile, born, lines-[x+.5, y+.5], levels, times[indices].repeat(4))
            if more:
                self.tiles.pop(slot, None)
                self.partial[slot] = tx, ty, times[indices[-1]], started
                break
            mask = entry[3] if same and entry[2] != math.inf else self._material(tx, ty, image)
            weights = cv.LUT(born, fade)
            cv.copyTo(weights, cv.compare(weights, 0, cv.CMP_EQ), tile)
            faded = cv.multiply(tile, weights, scale=1/255)
            image[:, :, 3] = faded if mask is None else cv.multiply(faded, mask, scale=1/255)
            self._filter(image, i, j)
            # Spread fade refreshes across frames even after a cold start.
            delay = .24 + ((tx*7+ty*13) % 17)*.01
            self.tiles[slot] = tx, ty, marks.now+delay, mask
            if preview:
                break
            active.append((tx, ty))
        if active:
            self._project(surface, w, h, x0, y0, c, s, cam, active)

    def _project(self, surface, w, h, x0, y0, c, s, cam, active):
        cv, k = self.cv, self.scale
        source = self.image
        q = 1
        for mip in self.mips:
            if k/(q*cam.scale) < 1.65:
                break
            q *= 2
            source = mip
        a, b = c*k/(q*cam.scale), s*k/(q*cam.scale)
        u, v = (w-1)/2, (h-1)/2
        # Restrict the transform and the alpha blend to the visible tracks.
        x, y = (np.asarray(active).T + .5)*TILE
        x, y = x-x0, y-y0
        sx, sy = u+(c*x-s*y)*cam.scale/k, v+(s*x+c*y)*cam.scale/k
        pad = (abs(c)+abs(s))*(TILE/2+q)*cam.scale/k+1
        left, top = max(0, int(sx.min()-pad)), max(0, int(sy.min()-pad))
        right, bottom = min(w, math.ceil(sx.max()+pad)), min(h, math.ceil(sy.max()+pad))
        if left >= right or top >= bottom:
            return
        u, v = u-left, v-top
        ox, oy = self.origin
        x0, y0 = x0+ox*TILE, y0+oy*TILE
        if not self.compact:
            x0, y0 = x0%SIZE, y0%SIZE
        matrix = np.array([[a, b, x0/q-.5-a*u-b*v],
                           [-b, a, y0/q-.5+b*u-a*v]])
        if self.layer is None or self.layer.get_size() != (w, h):
            self.layer = pygame.Surface((w, h), pygame.SRCALPHA)
        dst = np.frombuffer(self.layer.get_buffer(), np.uint8).reshape(h, w, 4)
        size = right-left, bottom-top
        border = cv.BORDER_CONSTANT if self.compact else cv.BORDER_WRAP
        cv.warpAffine(source, matrix, size, dst=dst[top:bottom, left:right],
                      flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderMode=border)
        del dst
        self._blend(surface, pygame.Rect((left, top), size))

    def _blend(self, surface, rect):
        surface.blit(self.layer, rect, rect, special_flags=pygame.BLEND_ALPHA_SDL2)

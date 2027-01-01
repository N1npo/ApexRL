"""Bounded world-space skid segments for the selected interactive car."""
import numpy as np
import pygame

from racing.track import wheel_positions
from .camera import world_to_screen
from .ground import Ground, tint
from .slip import slip_intensity, smoothstep

LIFETIME = 120
RATE = 100
CAPACITY = RATE * LIFETIME
GROUP = 8
FRACTIONS = np.arange(1, GROUP)[:, None] / GROUP
MAX_ERROR = .015  # metres, independent of camera scale


def opacity(age):
    return 1 - smoothstep((age - 90) / (LIFETIME - 90))


def _runs(wheel, x, y, alpha):
    """Share normals across segment joins, never across a break in contact."""
    # Pixel centres match the road's AA transform.
    pts = np.stack((x, y), axis=-1) - .5
    joined = (wheel[1:, :2] == wheel[:-1, 2:4]).all(axis=1)
    normal = pts[:, 1, ::-1] - pts[:, 0, ::-1]
    normal[:, 0] *= -1
    normal /= np.maximum(np.hypot(*normal.T), 1e-10)[:, None]
    ends = np.repeat(normal[:, None], 2, axis=1)
    mean = (normal[1:] + normal[:-1]) * .5
    ends[:-1, 1][joined] = ends[1:, 0][joined] = mean[joined]
    split = (alpha[1:] != alpha[:-1]) | ~joined
    # Keep the first point of each run and all its endpoints.
    take = np.ones(2 * len(pts), dtype=bool)
    take[2::2] = split
    bounds = np.r_[0, np.flatnonzero(split) + 1, len(alpha)]
    levels = alpha[bounds[:-1]]
    keep = np.repeat(levels > 0, np.diff(bounds) + 1)
    points = pts.reshape(-1, 2)[take][keep]
    normals = ends.reshape(-1, 2)[take][keep]
    lengths = np.diff(bounds)[levels > 0] + 1
    starts = np.r_[0, np.cumsum(lengths)]
    return points, normals, starts, levels[levels > 0]


class TyreMarks:
    def __init__(self, params):
        self.params = params
        try:
            import cv2
        except (ImportError, OSError):
            cv2 = None
        self.cv = cv2
        self.layer = None
        # A row holds all four independent segments (x0,y0,x1,y1,intensity).
        self.segments = np.empty((4, CAPACITY, 5), dtype=np.float32)
        self.times = np.empty(CAPACITY)
        self.bounds = np.empty((4, CAPACITY), dtype=np.float32)
        self.span = np.ones(CAPACITY, dtype=np.uint8)
        self.clear()

    def clear(self):
        self.cache = None
        self.count = self.head = 0
        self.span.fill(1)
        self.times.fill(-np.inf)
        self.bounds.fill(0)
        self.now = 0.
        self.disconnect()

    def disconnect(self):
        self.anchor = self.tip = None
        self.last = -np.inf

    def sample(self, state, time, strength=None):
        """Commit a completed interval. A zero value breaks just that wheel's line."""
        if time <= self.last:
            return
        self.now = time
        while self.count and time - self.times[self.head - self.count] >= LIFETIME:
            self.count -= 1
        if strength is None:
            strength = slip_intensity(state[0], self.params)
        if not strength.any():
            self.disconnect()
            return
        points = wheel_positions(state[:1], self.params)[0]
        if self.anchor is not None:
            start, previous = self.anchor
            active = (previous > 0) & (strength > 0)
            if time - self.last < 1 / RATE - 1e-9:
                self.anchor = start, np.where(active, previous, 0)
                self.preview(state, time, strength)
                return
            if active.any():
                row = self.segments[:, self.head]
                row[:, :2], row[:, 2:4] = start, points
                row[:, 4] = np.where(active, (previous + strength) / 2, 0)
                self.times[self.head] = time
                x, y = row[:, :4:2], row[:, 1:4:2]
                self.bounds[:, self.head] = x.min(), -y.max(), x.max(), -y.min()
                if self.head % GROUP == 0:
                    self.span[self.head:self.head + GROUP] = 1
                elif self.head % GROUP == GROUP - 1:
                    self._simplify(self.head + 1)
                self.head = (self.head + 1) % CAPACITY
                self.count = min(CAPACITY, self.count + 1)
        self.last = time
        self.anchor = points, strength
        self.tip = None

    def preview(self, state, time, strength):
        """Replace the uncommitted end at the displayed pose without growing history."""
        self.now = time
        self.tip = None
        if self.anchor is None or time <= self.last:
            return
        start, previous = self.anchor
        active = (previous > 0) & (strength > 0)
        if active.any():
            end = wheel_positions(state[:1], self.params)[0]
            self.tip = np.column_stack((start, end, np.where(active, (previous + strength) / 2, 0)))

    def _simplify(self, end):
        """Cache a shorter draw path only for continuous, uniform, nearly straight runs."""
        start = end - GROUP
        group = self.segments[:, start:end]
        if (self.times[end-1] - self.times[start] > .2
                or np.any(group[:, 1:, :2] != group[:, :-1, 2:4])
                or np.any(group[:, :, 4] != group[:, :1, 4])):
            return
        a, b = group[:, :1, :2], group[:, -1:, 2:4]
        error = group[:, :-1, 2:4] - (a + FRACTIONS * (b - a))
        if (error ** 2).sum(axis=2).max() <= MAX_ERROR ** 2:
            self.span[start:end] = 0
            self.span[start] = GROUP

    def _block(self, first, end, simplify):
        rows, times = self.segments[:, first:end], self.times[first:end]
        if not simplify or end - first < GROUP or not (self.span[first:end] > 1).any():
            return rows, times
        # The oldest surviving segment can lie inside a partially expired group.
        spans = self.span[first:end].copy()
        spans[:(-first) % GROUP] = 1
        indices = np.flatnonzero(spans)
        last = indices + spans[indices] - 1
        compact = rows[:, indices]
        compact[:, :, 2:4] = rows[:, last, 2:4]
        return compact, times[indices]

    def blocks(self, simplify=False):
        """Chronological views, including the wrap around the end of the ring."""
        first = self.head - self.count
        if first < 0:
            yield self._block(CAPACITY + first, CAPACITY, simplify)
            first = 0
        if first < self.head:
            yield self._block(first, self.head, simplify)
        if self.tip is not None:
            yield self.tip[:, None, :], np.array([self.now])

    def draw(self, surface, cam, wheel_width, ground=None):
        """Project one fixed world path. Subpixel strands cover the actual tyre width."""
        if not self.count and self.tip is None:
            return
        if self.cv and isinstance(ground, Ground) and self.count >= 256:
            if self.cache is None or self.cache.ground is not ground:
                from .mark_cache import MarkCache
                self.cache = MarkCache(self.cv, ground)
            self.cache.draw(surface, cam, self, wheel_width)
            if self.tip is None:
                return
            blocks = [(self.tip[:, None, :], np.array([self.now]))]
        else:
            self.cache = None
            blocks = self.blocks(simplify=True)
        width = wheel_width * cam.scale
        dirty = None
        # Match the coverage of one AA stroke in each rasterizer.
        fringe = 1.4 if self.cv else 1.
        radius = max(0., (width - fringe) / 2)
        spacing = .72 if self.cv else .42
        offsets = np.linspace(-radius, radius, max(2, int(np.ceil(2*radius/spacing)) + 1))
        for rows, times in blocks:
            fade = opacity(self.now - times)
            for wheel in rows:
                alpha = np.rint(wheel[:, 4] * fade * 40 * min(1., width / fringe)).astype(np.int16) * 5
                if not alpha.any():
                    continue
                x, y = world_to_screen(cam, wheel[:, :4:2], wheel[:, 1:4:2])
                pad = width + 1
                hidden = (x < -pad).all(axis=1) | (x > cam.W + pad).all(axis=1)
                hidden |= (y < -pad).all(axis=1) | (y > cam.H + pad).all(axis=1)
                alpha[hidden] = 0
                if not alpha.any():
                    continue
                if self.layer is None or self.layer.get_size() != surface.get_size():
                    self.layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
                    if self.cv:
                        self.coverage = np.zeros(surface.get_size()[::-1], np.uint8)
                points, normals, starts, levels = _runs(wheel, x, y, alpha)
                paths = points + offsets[:, None, None] * normals
                if self.cv:
                    paths = np.rint(paths * 256).astype(np.int32)
                    lo = np.floor(points.min(axis=0)-pad-2).astype(int)
                    hi = np.ceil(points.max(axis=0)+pad+2).astype(int)
                    rect = pygame.Rect(tuple(lo), tuple(hi-lo)).clip(self.layer.get_rect())
                    dirty = rect if dirty is None else dirty.union(rect)
                for a, b, level in zip(starts, starts[1:], levels):
                    colour = (19, 18, 19, int(level))
                    if self.cv:
                        self.cv.polylines(self.coverage, list(paths[:, a:b]), False, int(level), 1, self.cv.LINE_AA, 8)
                    else:
                        for path in paths[:, a:b]:
                            rect = pygame.draw.aalines(self.layer, colour, False, path.tolist())
                            dirty = rect if dirty is None else dirty.union(rect)
        if dirty:
            self._composite(surface, cam, dirty, ground)

    def _composite(self, surface, cam, dirty, ground):
        if self.cv:
            area = self.coverage[dirty.top:dirty.bottom, dirty.left:dirty.right]
            self.layer.fill((19, 18, 19, 0), dirty)
            pygame.surfarray.pixels_alpha(self.layer)[dirty.left:dirty.right, dirty.top:dirty.bottom] = area.T
            if ground is not None:
                hits = self.cv.findNonZero(area)
                if hits is not None:
                    tint(self.layer, cam, dirty, hits.reshape(-1, 2).T, ground)
            area.fill(0)
        elif ground is not None:
            pixels = pygame.surfarray.pixels_alpha(self.layer)
            y, x = np.nonzero(pixels[dirty.left:dirty.right, dirty.top:dirty.bottom].T)
            del pixels
            tint(self.layer, cam, dirty, (x, y), ground)
        surface.blit(self.layer, dirty, dirty, special_flags=pygame.BLEND_ALPHA_SDL2)
        if not self.cv:
            self.layer.fill(0, dirty)


class GridMarks:
    """One bounded history per slot, all on the same simulation timeline."""

    def __init__(self, race):
        self.rows = [TyreMarks(race.params) for _ in race.sessions]
        self.groups = [0] * len(self.rows)

    def sample(self, race):
        # Histories can split, never merge. Keep recording every slot so a
        # divergence or local recovery can reveal its own full history.
        seen = {}
        for i, marks in enumerate(self.rows):
            key = self.groups[i], race.state[i].tobytes(), bool(race.reasons[i]), i in race.restored
            self.groups[i] = seen.setdefault(key, i)
            if i in race.restored:
                marks.disconnect()
            strength = np.zeros(4) if race.reasons[i] else None
            marks.sample(race.state[i:i+1], race.steps * race.dt, strength)

    def clear(self):
        self.groups = [0] * len(self.rows)
        for marks in self.rows:
            marks.clear()

    def draw(self, surface, cam, wheel_width, ground):
        radius = .5 * np.hypot(cam.W, cam.H) / cam.scale + wheel_width + 1
        for i, group in enumerate(self.groups):
            marks = self.rows[i]
            if i != group or not marks.count and marks.tip is None:
                continue
            if marks.tip is None and marks.head >= marks.count:
                # A distant participant may have no segments in this viewport.
                left, top, right, bottom = marks.bounds[:, marks.head-marks.count:marks.head]
                if not ((left <= cam.cx + radius) & (right >= cam.cx - radius)
                        & (top <= -cam.cy + radius) & (bottom >= -cam.cy - radius)).any():
                    continue
            marks.draw(surface, cam, wheel_width, ground)

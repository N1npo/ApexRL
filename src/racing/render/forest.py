"""Optional, world-anchored Technical scenery. No changes to the driveable surface."""
from dataclasses import dataclass
import math
from pathlib import Path
import warnings

import numpy as np
import pygame

from racing.track import pose_at
from .camera import world_to_screen

ASSETS = Path(__file__).with_name("assets")
PPM = 8
APPROACH = 100
FADE = 30
ROAD_MAP_MARGIN_M = 128
ROAD_MAP_EXTRA_M = 2
BACKDROP_TILE_SIZE_M = 192  # Backdrop resolution is 1 pixel per metre.
BACKDROP_TILES_PER_AXIS = 16
BACKDROP_SIZE_M = BACKDROP_TILE_SIZE_M * BACKDROP_TILES_PER_AXIS
BACKDROP_HALF_SIZE_M = BACKDROP_SIZE_M // 2
BACKDROP_FILTER_MARGIN_M = 1
CACHE_VIEW_RADIUS_PX = 700  # Reference world viewport at 1600x900.
CACHE_ROAD_MARGIN_M = ROAD_MAP_MARGIN_M - 32


@dataclass(frozen=True)
class Hairpin:
    start: float
    end: float
    right: float
    top: float

    @classmethod
    def locate(cls, track):
        # The 15 m left turn includes both clothoids, up to the adjoining straights.
        peak = int(track.kappa.argmax())
        if not math.isclose(track.kappa[peak], 1 / 15, abs_tol=1e-6):
            raise ValueError("Technical hairpin not found")
        straight = np.flatnonzero(abs(track.kappa) < 1e-8)
        start = track.s[straight[straight < peak][-1]]
        end = track.s[straight[straight > peak][0]]
        x, y, _ = pose_at(track, np.array([start, end]), 0, 0)
        return cls(float(start), float(end), float(x.max() + APPROACH + FADE), float(y.mean() + 112))

    def contains(self, progress):
        return self.start - APPROACH <= progress <= self.end + APPROACH


def add_forest_options(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--no-forest", action="store_false", dest="forest_preview",
                         help="use plain scenery on Technical")
    options.add_argument("--forest-preview", action="store_true",
                         help="enable forest scenery (default on Technical)")
    parser.set_defaults(forest_preview=None)


def use_forest(track_name: str, requested: bool | None) -> bool:
    return track_name.lower() == "technical" if requested is None else requested


def load_forest(track, track_name):
    if track_name.lower() != "technical":
        warnings.warn("Forest preview is available only on Technical", RuntimeWarning)
        return None
    try:
        return Forest(track)
    except (OSError, pygame.error, ValueError) as exc:
        warnings.warn(f"Forest preview unavailable: {exc}", RuntimeWarning)
        return None


class Landscape:
    """One continuous world map, including the start/finish seam."""

    def __init__(self, track):
        self.track = track
        self.left = math.floor(track.x.min()) - ROAD_MAP_MARGIN_M
        self.top = math.ceil(track.y.max()) + ROAD_MAP_MARGIN_M
        self.rng = np.random.default_rng(911)
        self.size = tuple((math.ceil(np.ptp(axis))+2*ROAD_MAP_MARGIN_M+ROAD_MAP_EXTRA_M)*PPM for axis in (track.x, track.y))
        self.scene = pygame.Surface(self.size, pygame.SRCALPHA)
        self.s = np.linspace(0, track.L, math.ceil(track.L/.4)+1)
        self.wl = np.interp(self.s, track.s, track.w_left)
        self.wr = np.interp(self.s, track.s, track.w_right)
        # Separate consecutive left and right arcs, including the chicane.
        sign = np.sign(track.kappa)
        edges = np.r_[0, np.flatnonzero(np.diff(sign))+1, len(sign)]
        self.turns = [(float(track.s[i]), float(track.s[j-1]), int(sign[i]))
                      for i, j in zip(edges, edges[1:]) if sign[i] and j-i > 3]

    def xy(self, s, offset):
        x, y, _ = pose_at(self.track, s, offset, 0)
        return np.column_stack(((x - self.left) * PPM, (self.top - y) * PPM))

    def strip(self, a, b, color, s=None, target=None):
        s = self.s if s is None else s
        polygon = np.concatenate((self.xy(s, a), self.xy(s, b)[::-1]))
        pygame.draw.polygon(self.scene if target is None else target, color, np.rint(polygon).tolist())

    def terrain(self, tile):
        # Overlap adjacent patches with a soft border so no join is visible.
        tile = pygame.transform.smoothscale(tile, (136 * PPM, 136 * PPM))
        # Mirror patch contents but keep the feathered edges on the leading sides.
        variants = [pygame.transform.flip(tile, i & 1, i >> 1) for i in range(4)]
        fade = np.linspace(0, 255, 18*PPM, dtype=np.uint8)
        patches = []
        for variant in variants:
            patch = pygame.Surface(tile.get_size(), pygame.SRCALPHA)
            patch.blit(variant, (0, 0))
            alpha = pygame.surfarray.pixels_alpha(patch)
            alpha[:len(fade), :] = fade[:, None]
            np.minimum(alpha[:, :len(fade)], fade, out=alpha[:, :len(fade)])
            del alpha
            patches.append(patch)
        for i in range(math.ceil(self.size[0]/(111*PPM))):
            for j in range(math.ceil(self.size[1]/(110*PPM))):
                self.scene.blit(patches[self.rng.integers(4)], ((i*111-18)*PPM, (j*110-18)*PPM))
        # Short overlapping ribbons avoid self-intersections at the hairpin.
        for i in range(0, len(self.s)-1, 50):
            part = self.s[i:i+51]
            self.strip(-18, 18, (79, 97, 44), part)
        for side in (-1, 1):
            for d in (0, 4):
                self.strip(side*(6+d), side*(8+d), (96, 115, 49))
        self.strip(-self.wr - 1, self.wl + 1, (131, 117, 75))
        self.strip(-self.wr - .6, self.wl + .6, (119, 110, 75))
        self.strip(-self.wr, self.wl, (76, 75, 76))

        # Apply grain in blocks so temporary arrays stay small.
        for x in range(0, self.size[0], 512):
            for y in range(0, self.size[1], 512):
                rect = pygame.Rect(x, y, 512, 512).clip(self.scene.get_rect())
                pixels = pygame.surfarray.pixels3d(self.scene.subsurface(rect))
                grain = self.rng.integers(-8, 9, rect.size, dtype=np.int16)
                for c in range(3):
                    pixels[:, :, c] = np.clip(pixels[:, :, c] + grain, 0, 255)
                del pixels

    def rubber(self):
        # Faint tyre pairs on a family of lines cutting towards the inside apex.
        for lo, hi, side in self.turns:
            self._traces((lo+hi)/2, (hi-lo)/2, side)

    def _traces(self, mid, half, side):
        for _ in range(44):
            s = np.arange(mid-half-self.rng.uniform(3, 42), mid+half+self.rng.uniform(3, 42), .45)
            path = side*(-2 + 5.3*np.exp(-((s-mid+self.rng.normal(0, 3))/(half*.74))**2))
            path += self.rng.normal(0, .8) + .36*np.sin(s/8 + self.rng.uniform(0, 6))
            for wheel in (-.85, .85):
                points = self.xy(s, np.clip(path + wheel, -5.6, 5.6))
                rect = pygame.Rect(int(points[:, 0].min())-4, int(points[:, 1].min())-4,
                                   int(np.ptp(points[:, 0]))+10, int(np.ptp(points[:, 1]))+10)
                layer = pygame.Surface(rect.size, pygame.SRCALPHA)
                pygame.draw.lines(layer, (18, 18, 21, 20), False, (points-rect.topleft).tolist(), 2)
                self.scene.blit(layer, rect)

    def furniture(self):
        for lo, hi, inside in self.turns:
            self._kerb(lo+(hi-lo)*.22, hi-(hi-lo)*.22, inside)
            self._kerb(lo, hi, -inside)
            for t in (lo+3, hi-9):
                self._tyres(t, -inside)
        for side in (-1, 1):
            self._rail(side)

    def _kerb(self, start, end, side):
        for i, t in enumerate(np.arange(start, end, 2.0)):
            s = np.linspace(t, t+2, 7)
            edge = np.interp(s, self.s, self.wl if side == 1 else self.wr)
            self.strip(side*edge, side*(edge+1.05), (206, 47, 36) if i%2 else (226, 220, 199), s)
            self.strip(side*(edge+1.05), side*(edge+1.18), (77, 67, 55), s)
            self.strip(side*(edge+.94), side*(edge+1.04), (157, 36, 30) if i%2 else (179, 174, 159), s)

    def _rail(self, side):
        rail = self.wl+5.8 if side == 1 else -self.wr-5.8
        self.strip(rail-.3, rail+.6, (40, 45, 28))
        for x, y in self.xy(self.s[::6], rail[::6]-.25):
            pygame.draw.circle(self.scene, (153, 150, 138), (x, y), 3)
        for d, color in ((-.18, '#42464b'), (-.09, '#c7c7bc'), (.02, '#64676b'), (.12, '#aeb0ac')):
            self.strip(rail+d, rail+d+.105, color)

    def _tyres(self, t, side):
        for x, y in self.xy(np.arange(t, t+6, .59), side*10.8):
            for radius, color in ((4, '#161811'), (3, '#47474b'), (2, '#080809')):
                pygame.draw.circle(self.scene, color, (round(x), round(y)), radius)

    def trees(self, crowns):
        half = crowns.get_width() // 2
        # Scatter crowns on both sides. Test clearance against both legs.
        center = self.xy(self.s, 0)
        sprites = []
        for i in range(4):
            part = crowns.subsurface((i % 2 * half, i // 2 * half, half, half))
            sprites.append(part.copy().premul_alpha())
        placements = []
        for i, t in enumerate(np.arange(0, self.track.L, 1.8)):
            radius = float(self.rng.uniform(3.2, 8.5))
            side = (-1 if i % 2 else 1)
            pos = self.xy(t, side*(self.rng.uniform(11, 23)+radius))[0]
            if np.min(np.linalg.norm(center-pos, axis=1)) < (radius + 12)*PPM:
                continue
            d = round(radius * 2 * PPM)
            crown = pygame.transform.smoothscale(sprites[self.rng.integers(4)], (d, d))
            tint = int(self.rng.integers(162, 256))
            crown.fill((tint, tint, tint, 255), special_flags=pygame.BLEND_RGBA_MULT)
            rect = crown.get_rect(center=tuple(np.rint(pos).astype(int)))
            placements.append((crown, rect))
        # Keep soft contact shadows under the trees, well clear of the track.
        for crown, rect in placements:
            mask = pygame.transform.smoothscale(crown, (10, 10))
            mask.fill((0, 0, 0, 65), special_flags=pygame.BLEND_RGBA_MULT)
            footprint = rect.inflate(2*PPM, 2*PPM).move(PPM//2, PPM)
            self.scene.blit(pygame.transform.smoothscale(mask, footprint.size), footprint)
        for crown, rect in placements:
            self.scene.blit(crown, rect, special_flags=pygame.BLEND_PREMULTIPLIED)

    def bake(self):
        tile, crowns = (pygame.image.load(ASSETS / name) for name in ("woodland.png", "crowns.png"))
        self.terrain(tile)
        self.rubber()
        self.furniture()
        self.trees(crowns)
        alpha = pygame.surfarray.pixels_alpha(self.scene)
        for axis in (alpha, alpha.T):
            ramp = np.linspace(0, 1, FADE * PPM, dtype=np.float32)
            opacity = np.rint(255*ramp*ramp*(3 - 2*ramp)).astype(np.uint8)
            for view in (axis, axis[::-1]):
                np.minimum(view[:len(ramp)], opacity[:, None], out=view[:len(ramp)])
        return self.scene


class Forest:
    _cv = None
    backdrop = None

    def __init__(self, track):
        self.bend = Hairpin.locate(track)
        try:
            import cv2
        except (ImportError, OSError):
            pass
        else:
            self._cv = cv2
        scene = Landscape(track)
        self.left, self.top = scene.left, scene.top
        self.width, self.height = (a/PPM for a in scene.size)
        self.buffer = None
        self.levels = {PPM: scene.bake()}
        # Low-resolution forest beyond the road map for wide/zoomed-out cameras.
        self.backdrop = pygame.Surface((BACKDROP_SIZE_M, BACKDROP_SIZE_M), pygame.SRCALPHA)
        tile = pygame.transform.smoothscale(pygame.image.load(ASSETS / "woodland.png"), (BACKDROP_TILE_SIZE_M, BACKDROP_TILE_SIZE_M))
        variants = [pygame.transform.flip(tile, i & 1, i >> 1) for i in range(4)]
        for i in range(BACKDROP_TILES_PER_AXIS):
            for j in range(BACKDROP_TILES_PER_AXIS):
                self.backdrop.blit(variants[i%2+2*(j%2)], (BACKDROP_TILE_SIZE_M*i, BACKDROP_TILE_SIZE_M*j))
        k = PPM
        while k > 1:
            image = self.levels[k]
            k //= 2
            self.levels[k] = pygame.transform.smoothscale_by(image, .5)
        self.padding = {}
        if self._cv is not None:
            self._extend_levels()

    def _extend_levels(self):
        """Composite the distant forest once instead of warping two full frames.

        Use the reference viewport radius to size the cached padding. At the smallest
        scale for each level it spans CACHE_VIEW_RADIUS_PX*sqrt(2)/k metres. The road map
        already includes ROAD_MAP_MARGIN_M on each side; wider views use the fallback.
        """
        for k, image in self.levels.items():
            pad = min(BACKDROP_HALF_SIZE_M-self.top, math.ceil(CACHE_VIEW_RADIUS_PX*math.sqrt(2)/k) - CACHE_ROAD_MARGIN_M)
            region = pygame.Rect(BACKDROP_HALF_SIZE_M+self.left-pad, BACKDROP_HALF_SIZE_M-self.top-pad,
                                 self.width+2*pad, self.height+2*pad)
            # Match warpAffine's pixel-centre convention at the fade boundary.
            layer = pygame.Surface((region.w*k, region.h*k), pygame.SRCALPHA)
            self._cv.resize(self._pixels(self.backdrop)[region.top:region.bottom, region.left:region.right],
                            layer.get_size(), dst=self._pixels(layer), interpolation=self._cv.INTER_LINEAR)
            layer.blit(image, (pad*k, pad*k), special_flags=pygame.BLEND_ALPHA_SDL2)
            self.levels[k] = layer
            self.padding[k] = pad

    @property
    def cache_bytes(self):
        levels = sum(s.get_pitch() * s.get_height() for s in self.levels.values())
        levels += self.backdrop.get_pitch()*self.backdrop.get_height()
        return levels + (self.buffer.get_pitch()*self.buffer.get_height() if self.buffer else 0)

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
            cv.warpAffine(self._pixels(image), matrix, (cam.W, cam.H), dst=dst, flags=flags)
            return
        if self.buffer is None or self.buffer.get_size() != (cam.W, cam.H):
            self.buffer = pygame.Surface((cam.W, cam.H), pygame.SRCALPHA)
        cv.warpAffine(self._pixels(image), matrix, (cam.W, cam.H), dst=self._pixels(self.buffer), flags=flags)
        surface.blit(self.buffer, (0, 0), special_flags=pygame.BLEND_ALPHA_SDL2)

    def covers(self, cam):
        """A fully opaque view can replace the solid background and road."""
        if self._cv is None or self.backdrop is None:
            return False
        radius = math.hypot(cam.W, cam.H)/(2*cam.scale)
        x, y = cam.cx-self.left, self.top-cam.cy
        return (0 <= x <= self.width and 0 <= y <= self.height
                and max(abs(cam.cx), abs(cam.cy))+radius < BACKDROP_HALF_SIZE_M-BACKDROP_FILTER_MARGIN_M)

    def draw(self, surface, cam):
        co, si = abs(math.cos(cam.phi)), abs(math.sin(cam.phi))
        dx = (co*cam.W + si*cam.H) / (2*cam.scale)
        dy = (si*cam.W + co*cam.H) / (2*cam.scale)
        x, y = cam.cx-self.left, self.top-cam.cy
        if x+dx < 0 or y+dy < 0 or x-dx > self.width or y-dy > self.height:
            return
        target = cam.scale if self._cv is not None else .56*cam.scale
        k = min(self.levels, key=lambda n: abs(math.log2(target/n)))
        pad = self.padding.get(k, 0) if self.backdrop is not None else 0
        margin = min(x-dx, y-dy, self.width-x-dx, self.height-y-dy)
        interior = margin+pad >= (2 if pad else FADE+2)
        if self.backdrop is not None and not interior:
            self._project(surface, cam, dx, dy, -BACKDROP_HALF_SIZE_M, BACKDROP_HALF_SIZE_M, self.backdrop, 1,
                          abs(cam.cx)+dx < BACKDROP_HALF_SIZE_M-BACKDROP_FILTER_MARGIN_M
                          and abs(cam.cy)+dy < BACKDROP_HALF_SIZE_M-BACKDROP_FILTER_MARGIN_M)
        self._project(surface, cam, dx, dy, self.left-pad, self.top+pad, self.levels[k], k,
                      interior and self.backdrop is not None)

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
        pos = round(left+(visible.left+.5)*ratio-.5), round(top+(visible.top+.5)*ratio-.5-oy)
        size = max(1, round((visible.w-1)*ratio)), max(1, round((visible.h-1)*ratio))
        if self.buffer is None or self.buffer.get_width() < size[0] or self.buffer.get_height() < size[1]:
            self.buffer = pygame.Surface((max(cam.W+32, size[0]), max(cam.H+32, size[1])), pygame.SRCALPHA)
        result = self.buffer.subsurface((0, 0, *size))
        pygame.transform.smoothscale(src.subsurface(visible), size, result)
        surface.blit(result, pos, special_flags=pygame.BLEND_ALPHA_SDL2)

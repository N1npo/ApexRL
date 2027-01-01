"""Drawing of a race session on any pygame Surface (design D3-D5, D7 of add-render).

Drawing owns neither a loop nor time: :func:`draw_frame` paints one frame from a session
and a camera. The same code serves the manual-driving window and, later, the
environment's ``rgb_array``.
"""

from __future__ import annotations

import math
from functools import lru_cache
from dataclasses import dataclass, replace

import numpy as np
import pygame

from racing.physics import CarParams
from racing.physics import state as st
from racing.sim import Session
from racing.track import Track, edges, pose_at

from .camera import Camera, screen_to_world, world_to_screen
from .config import Color, RenderConfig
from .gt3 import GT3


# --------------------------------------------------------------------------- track art
@dataclass(frozen=True)
class Minimap:
    """Cached minimap of one screen size: surface, screen rect (left, top, w, h) and transform."""

    surface: pygame.Surface
    rect: tuple[int, int, int, int]
    x0: float      # world x mapped to the local pixel ox
    y0: float      # world y mapped to the local pixel oy
    k: float       # px per m
    ox: float
    oy: float

    def to_screen(self, x, y):
        """Screen pixels of world points on the minimap."""
        lx = self.ox + (np.asarray(x) - self.x0) * self.k
        ly = self.oy - (np.asarray(y) - self.y0) * self.k
        return self.rect[0] + lx, self.rect[1] + ly


class TrackArt:
    """Pre-computed drawing data of one track (design D3).

    The edges are cut into chunks of ``chunk_segments`` segments overlapping by one
    segment; each chunk keeps its asphalt polygon ``left ++ reverse(right)`` and its
    bounding box. The start line and minisector boundaries are cross segments from
    ``pose_at(s, -w_right)`` to ``pose_at(s, +w_left)``.
    """

    def __init__(self, track: Track, cfg: RenderConfig | None = None) -> None:
        self.track = track
        self.cfg = cfg if cfg is not None else RenderConfig()
        self.gt3 = GT3()
        self.lighting = None
        self.forest = None
        self.stadium = None
        self.circle = None
        left, right = edges(track)
        m, n = track.M, self.cfg.chunk_segments
        self.left: list[np.ndarray] = []
        self.right: list[np.ndarray] = []
        self.poly: list[np.ndarray] = []
        # Shared vertex normals keep both sides of each stroke continuous at chunk joins.
        normals = np.column_stack((track.nx, track.ny))
        self.normals = []
        boxes = []
        for i0 in range(0, m, n):
            idx = np.arange(i0, min(i0 + n, m) + 1) % m        # +1: overlap of one segment (closes the ring)
            self.normals.append(normals[idx])
            lc, rc = left[idx], right[idx]
            self.left.append(lc)
            self.right.append(rc)
            self.poly.append(np.concatenate([lc, rc[::-1]]))
            both = np.concatenate([lc, rc])
            boxes.append([both[:, 0].min(), both[:, 1].min(), both[:, 0].max(), both[:, 1].max()])
        self.boxes = np.array(boxes)
        self.box_centres = (self.boxes[:, :2] + self.boxes[:, 2:]) * .5
        self.box_radii = (self.boxes[:, 2:] - self.boxes[:, :2]) * .5

        s = np.asarray(track.minisector_s, dtype=np.float64)
        seg = np.minimum((s / track.ds).astype(np.int64), m - 1)
        x0, y0, _ = pose_at(track, s, -track.w_right[seg], 0.0)
        x1, y1, _ = pose_at(track, s, track.w_left[seg], 0.0)
        self.marks = np.stack([np.stack([x0, y0], 1), np.stack([x1, y1], 1)], 1)   # (K, 2, 2); [0] = start line
        self.mark_mid = self.marks.mean(axis=1)
        self.mark_half = 0.5 * np.hypot(x1 - x0, y1 - y0)
        self._minimaps: dict[tuple[int, int], Minimap] = {}
        self._dashboard_map: Minimap | None = None

    def load_scenery(self, track_name: str, forest_preview: bool) -> None:
        """Only interactive clients opt in. Never infer scenery from geometry."""
        self.lighting = None
        self.forest = self.stadium = self.circle = None
        if forest_preview:
            from .forest import load_forest
            self.forest = load_forest(self.track, track_name)
        if track_name.lower() == "stadium":
            from .stadium import load_stadium
            self.stadium = load_stadium(self.track)
        elif track_name.lower() == "circle":
            from .circle import load_circle
            self.circle = load_circle(self.track)

    def covers(self, cam: Camera) -> bool:
        return (self.circle is not None or self.stadium is not None
                or (self.forest is not None and self.forest.covers(cam)))

    # --- visibility ---
    def view_radius(self, cam: Camera) -> float:
        """Radius (m) of the circle around the camera centre that covers the screen (any rotation)."""
        return (0.5 * math.hypot(cam.W, cam.H) + self.cfg.clip_margin_px) / cam.scale

    def visible_chunks(self, cam: Camera) -> np.ndarray:
        r = self.view_radius(cam)
        b = self.boxes
        dx = np.maximum(np.maximum(b[:, 0] - cam.cx, cam.cx - b[:, 2]), 0.0)
        dy = np.maximum(np.maximum(b[:, 1] - cam.cy, cam.cy - b[:, 3]), 0.0)
        return np.nonzero(dx * dx + dy * dy <= r * r)[0]

    def visible_marks(self, cam: Camera) -> np.ndarray:
        r = self.view_radius(cam)
        d = np.hypot(self.mark_mid[:, 0] - cam.cx, self.mark_mid[:, 1] - cam.cy)
        return np.nonzero(d <= r + self.mark_half)[0]

    # --- minimap (design D5) ---
    def minimap(self, W: int, H: int) -> Minimap:
        """Minimap for a W x H screen: the centerline fitted into a square in the top-right corner."""
        key = (int(W), int(H))
        mm = self._minimaps.get(key)
        if mm is None:
            mm = self._make_minimap(*key)
            self._minimaps[key] = mm
        return mm

    def _make_minimap(self, W: int, H: int) -> Minimap:
        c = self.cfg
        side = max(int(c.minimap_frac * min(W, H)), 4 * c.minimap_pad_px)
        rect = (W - c.minimap_pad_px - side, c.minimap_pad_px, side, side)
        mm = self._fit_map(rect, c.minimap_pad_px)
        mm.surface.fill(c.minimap_bg)
        tr = self.track
        lx = mm.ox + (tr.x - mm.x0) * mm.k
        ly = mm.oy - (tr.y - mm.y0) * mm.k
        pygame.draw.lines(mm.surface, c.minimap_line, True, np.stack([lx, ly], 1).tolist(), c.minimap_line_px)
        return mm

    def _fit_map(self, rect: tuple[int, int, int, int], pad: int) -> Minimap:
        w, h = rect[2:]
        iw, ih = w - 2 * pad, h - 2 * pad
        tr = self.track
        xmin, xmax, ymin, ymax = tr.x.min(), tr.x.max(), tr.y.min(), tr.y.max()
        k = min(iw / (xmax - xmin), ih / (ymax - ymin))
        ox = pad + 0.5 * (iw - (xmax - xmin) * k)
        oy = pad + ih - 0.5 * (ih - (ymax - ymin) * k)
        return Minimap(pygame.Surface((w, h)), rect, xmin, ymin, k, ox, oy)

    def dashboard_map(self, w: int, h: int) -> Minimap:
        """Cache the supersampled contour in panel-local coordinates."""
        mm = self._dashboard_map
        if mm is not None and mm.surface.get_size() == (w, h):
            return mm
        side = min(w, h)
        pad = min(side // 2, max(3, round(side * 0.065)))
        mm = self._fit_map((0, 0, w, h), pad)
        large = pygame.Surface((4 * w, 4 * h))
        large.fill("#0e0e10")
        points = np.column_stack(mm.to_screen(self.track.x, self.track.y)) * 4
        pygame.draw.lines(large, "white", True, points.tolist(), max(5, round(side / 14)))
        pygame.transform.smoothscale(large, (w, h), mm.surface)
        self._dashboard_map = mm
        return mm


# --------------------------------------------------------------------------- track
def _screen(cam: Camera, pts: np.ndarray) -> list:
    sx, sy = world_to_screen(cam, pts[..., 0], pts[..., 1])
    return np.stack([sx, sy], -1).tolist()


def _stroke(surface, color, points, width, normal):
    # aalines contributes one pixel across the two fringes combined.
    if width == 1:
        pygame.draw.aalines(surface, color, False, points.tolist())
        return
    offset = normal * ((width - 1) / 2)
    ribbon = np.concatenate((points + offset, (points - offset)[::-1]))
    # Keep the opaque fill inside the AA fringe even at half-pixel ties.
    inner = normal * ((width - 2) / 2)
    if width == 2:
        pygame.draw.lines(surface, color, False, np.rint(points).tolist())
    else:
        core = np.concatenate((points + inner, (points - inner)[::-1]))
        pygame.draw.polygon(surface, color, np.rint(core).tolist())
    pygame.draw.aalines(surface, color, True, ribbon.tolist())


def _smooth_track(surface, art, cam, chunks, marks, tyre_marks):
    c = art.cfg
    co, si = math.cos(cam.phi), math.sin(cam.phi)
    rotation = np.array([[co, si], [si, -co]])
    transform = rotation * cam.scale
    origin = np.array([cam.cx, cam.cy])
    # pygame AA coordinates address pixel centres.
    center = np.array([cam.W / 2 - .5, cam.H / 2 - .5])
    covered = art.covers(cam)
    if covered:
        (art.circle or art.stadium or art.forest).draw(surface, cam)
        # A circle around a wide viewport also selects long stretches of
        # invisible road. Reject their strokes before building AA ribbons.
        ids = np.asarray(chunks)
        centres = (art.box_centres[ids] - origin) @ transform
        radii = art.box_radii[ids] @ np.abs(transform)
        outside = np.abs(centres) - radii > center + c.edge_width_px + 3
        chunks = ids[~outside.any(axis=1)]
    outlines = []
    for i in chunks:
        poly = (art.poly[i] - origin) @ transform + center
        if not covered:
            pygame.draw.polygon(surface, c.asphalt, np.rint(poly).tolist())
        normal = art.normals[i] @ rotation
        outlines.append((poly, normal))
    if art.forest is not None and not covered:
        art.forest.draw(surface, cam)

    # Inset in screen pixels so the join stays fixed at every zoom. Paint
    # the edges over the AA tips, but keep the full start line on top.
    start = None
    color = c.minisector if art.forest is None else (40, 40, 42)
    for j in marks:
        points = (art.marks[j] - origin) @ transform + center
        dx, dy = points[1] - points[0]
        length = math.hypot(dx, dy)
        normal = np.array([-dy, dx]) / max(length, 1e-12)
        if j == 0:
            start = points, normal
        elif length > c.edge_width_px:
            inset = np.array([dx, dy]) * (c.edge_width_px / (2 * length))
            points[0] += inset
            points[1] -= inset
            _stroke(surface, color, points, c.minisector_width_px, normal)

    for poly, normal in outlines:
        n = len(normal)
        for side in (poly[:n], poly[n:][::-1]):
            _stroke(surface, c.edge, side, c.edge_width_px, normal)
    if start is not None:
        points, normal = start
        _stroke(surface, c.start_line, points, c.start_line_width_px, normal)
    if tyre_marks is not None:
        scene = art.circle or art.stadium or art.forest
        tyre_marks.draw(surface, cam, c.wheel_width, scene.ground if scene else (surface, c.background))


def draw_track(surface: pygame.Surface, art: TrackArt, cam: Camera, clip: bool = True,
               *, smooth: bool = False, tyre_marks=None) -> None:
    """Draw asphalt, edge lines, start line and minisector marks.

    With ``clip`` only chunks and marks touching the view circle are drawn; the others
    give no pixels, so the picture is the same (``clip=False`` is a debugging switch).
    """
    c = art.cfg
    chunks = art.visible_chunks(cam) if clip else range(len(art.poly))
    marks = art.visible_marks(cam) if clip else range(art.marks.shape[0])
    if smooth:
        _smooth_track(surface, art, cam, chunks, marks, tyre_marks)
        return
    for i in chunks:
        pygame.draw.polygon(surface, c.asphalt, _screen(cam, art.poly[i]))
    for i in chunks:
        pygame.draw.lines(surface, c.edge, False, _screen(cam, art.left[i]), c.edge_width_px)
        pygame.draw.lines(surface, c.edge, False, _screen(cam, art.right[i]), c.edge_width_px)
    for j in marks:
        a, b = _screen(cam, art.marks[j])
        if j == 0:
            pygame.draw.line(surface, c.start_line, a, b, c.start_line_width_px)
        else:
            pygame.draw.line(surface, c.minisector, a, b, c.minisector_width_px)



# --------------------------------------------------------------------------- cars
def _rect(cx, cy, half_l, half_w):
    """Corners (..., 4, 2) of rectangles centred at (cx, cy) in a local frame."""
    cx, cy = np.broadcast_arrays(np.asarray(cx, dtype=np.float64), np.asarray(cy, dtype=np.float64))
    sx = np.array([1.0, 1.0, -1.0, -1.0]) * half_l
    sy = np.array([-1.0, 1.0, 1.0, -1.0]) * half_w
    return np.stack([cx[..., None] + sx, cy[..., None] + sy], -1)


def _rotate(pts: np.ndarray, ang: np.ndarray) -> np.ndarray:
    """Rotate points (..., P, 2) by angles broadcast against (...)."""
    c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
    x, y = pts[..., 0], pts[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], -1)


def car_polygons(state: np.ndarray, params: CarParams, cfg: RenderConfig, steer=None):
    """World polygons of N cars: body (N, 4, 2) and wheels (N, 4, 4, 2) (design D4).

    Corner order of every rectangle: front-right, front-left, rear-left, rear-right in its
    own frame. The body is centred between the axles; the front wheels are turned by
    ``steer`` (N,), rad (default 0).
    """
    n = state.shape[0]
    steer = np.zeros(n) if steer is None else np.broadcast_to(np.asarray(steer, dtype=np.float64), (n,))
    psi = state[:, st.PSI]
    pos = state[:, None, [st.X, st.Y]]

    body = _rect(0.5 * (params.a - params.b), 0.0, 0.5 * cfg.body_length, 0.5 * cfg.body_width)
    body = _rotate(np.broadcast_to(body, (n, 4, 2)), psi) + pos

    wheel = _rect(0.0, 0.0, 0.5 * cfg.wheel_length, 0.5 * cfg.wheel_width)           # (4, 2)
    turn = np.zeros((n, 4))
    turn[:, :2] = steer[:, None]
    local = _rotate(np.broadcast_to(wheel, (n, 4, 4, 2)), turn)
    local = local + np.stack([params.wheel_x, params.wheel_y], -1)[None, :, None, :]
    wheels = _rotate(local, psi[:, None]) + pos[:, None]
    return body, wheels


def slip_ratio(state: np.ndarray, params: CarParams) -> np.ndarray:
    """r = max(|kappa|/kappa_peak, |alpha|/alpha_peak) per wheel, (N, 4)."""
    return np.maximum(
        np.abs(state[:, st.KAPPA]) / params.kappa_peak, np.abs(state[:, st.ALPHA]) / params.alpha_peak
    )


def wheel_color(r: float, cfg: RenderConfig) -> Color:
    """Neutral below slip_warn; from slip_warn to 1 a blend from yellow (clearly visible at once)
    to orange; the stall colour above 1 (design D4)."""
    if r < cfg.slip_warn:
        return cfg.wheel_neutral
    if r > 1.0:
        return cfg.wheel_stall
    t = (r - cfg.slip_warn) / (1.0 - cfg.slip_warn)
    return tuple(int(round(a + t * (b - a))) for a, b in zip(cfg.wheel_warn, cfg.wheel_limit))


def draw_cars(surface, cam: Camera, state: np.ndarray, params: CarParams, cfg: RenderConfig, steer=None) -> None:
    body, wheels = car_polygons(state, params, cfg, steer)
    ratio = slip_ratio(state, params)
    small = cfg.body_length * cam.scale < cfg.min_car_px
    for i in range(state.shape[0]):
        color = cfg.car_colors[i % len(cfg.car_colors)]
        if small:
            sx, sy = world_to_screen(cam, state[i, st.X], state[i, st.Y])
            h = cfg.min_car_px
            pygame.draw.rect(surface, color, (int(round(sx - h / 2)), int(round(sy - h / 2)), h, h))
            continue
        pygame.draw.polygon(surface, color, _screen(cam, body[i]))
        for w in range(4):
            pygame.draw.polygon(surface, wheel_color(float(ratio[i, w]), cfg), _screen(cam, wheels[i, w]))


PRACTICE_COLORS = ("#ff7765", "#58d8ff", "#ffda58", "#99f2ae")


@lru_cache(maxsize=32)
def _marker(i, radius):
    size = 2 * radius + 4
    image = pygame.Surface((size, size), pygame.SRCALPHA)
    center = image.get_rect().center
    pygame.draw.circle(image, "#141922", center, radius + 1)
    pygame.draw.circle(image, PRACTICE_COLORS[i], center, radius)
    text = pygame.font.Font(None, radius * 2).render(str(i + 1), True, "#11141a")
    image.blit(text, text.get_rect(center=center))
    return image


def _number(surface, pos, i, radius):
    image = _marker(i, radius)
    surface.blit(image, image.get_rect(center=pos))


def _order(state, focus):
    return [i for i in range(len(state)) if i != focus] + [focus]


def _grid(surface, cam, art, state, p, steer, brakes, gt3, focus, headlights, night):
    length = art.cfg.body_length * cam.scale
    nose = (p.a - p.b + art.cfg.body_length) / 2
    for i in _order(state, focus):
        # Fully covered ghosts need no sprite or outline.
        if i != focus and np.array_equal(state[i, :3], state[focus, :3]):
            continue
        car = state[i:i+1]
        x, y = world_to_screen(cam, *car[0, :2])
        radius = max(10, int(length * .8) + 3)
        area = pygame.Rect(0, 0, 2 * radius, 2 * radius)
        area.center = round(x), round(y)
        area = area.clip(surface.get_clip())
        if not area:
            continue
        # Render only the small rotated sprite. GT3 uses premultiplied alpha,
        # diagnostic polygons are opaque, so both can share the same composite.
        size = (radius * 2, radius * 2)
        center = (round(x), round(y))
        origin = center[0] - radius, center[1] - radius
        cx, cy = screen_to_world(cam, *center)
        local = replace(cam, cx=cx, cy=cy, W=size[0], H=size[1])
        tile = pygame.Surface(size, pygame.SRCALPHA)
        lights = headlights and i == focus
        if not (gt3 and length >= art.cfg.min_car_px and art.gt3.draw(
                tile, local, car, p, length, brakes[i:i+1], smooth=True, headlights=lights)):
            draw_cars(tile, local, car, p, art.cfg, steer[i:i+1])
            if lights or night or brakes[i]:
                from .lighting import diagnostic_lamps
                diagnostic_lamps(tile, local, car[0], nose, art.cfg, lights, brakes[i] > 0)

        color = pygame.Color(PRACTICE_COLORS[i])
        width = max(2, min(4, round(length / 32)))
        # Grow the silhouette in screen pixels. Leave a dark keyline for daylight.
        mask = pygame.mask.from_surface(tile, 110)
        layer = pygame.Surface(size, pygame.SRCALPHA)
        for thickness, ink in ((width + 1, "#161c27"), (width, color)):
            shape = mask.to_surface(setcolor=ink, unsetcolor=None)
            diagonal = round(thickness * .707)
            for dx, dy in ((thickness, 0), (0, thickness), (diagonal, diagonal), (diagonal, -diagonal)):
                layer.blit(shape, (dx, dy))
                layer.blit(shape, (-dx, -dy))
        layer.blit(tile, (0, 0), special_flags=pygame.BLEND_PREMULTIPLIED)
        if i != focus:
            layer.set_alpha(128)
        surface.blit(layer, origin)


def draw_minimap(surface, art: TrackArt, state: np.ndarray, focus=None) -> None:
    c = art.cfg
    mm = art.minimap(*surface.get_size())
    surface.blit(mm.surface, mm.rect[:2])
    sx, sy = mm.to_screen(state[:, st.X], state[:, st.Y])
    if focus is not None:
        for i in _order(state, focus):
            _number(surface, (round(sx[i]), round(sy[i])), i, 7)
        return
    for i in range(state.shape[0]):
        pygame.draw.circle(surface, c.car_colors[i % len(c.car_colors)], (float(sx[i]), float(sy[i])), c.minimap_marker_px)


def draw_dashboard_map(surface: pygame.Surface, rect: pygame.Rect, art: TrackArt, state: np.ndarray, focus=None) -> None:
    """Draw the track inside the content bounds, with car zero on top."""
    if rect.width <= 0 or rect.height <= 0:
        return
    panel = surface.subsurface(rect)
    mm = art.dashboard_map(*rect.size)
    panel.blit(mm.surface, (0, 0))
    sx, sy = mm.to_screen(state[:, st.X], state[:, st.Y])
    radius = max(2, round(min(rect.size) / 23))
    if focus is not None:
        for i in _order(state, focus):
            _number(panel, (round(sx[i]), round(sy[i])), i, max(6, radius))
        return
    for i in reversed(range(len(state))):
        center = (round(sx[i]), round(sy[i]))
        if i == 0:
            pygame.draw.circle(panel, "#ff1008", center, radius)
        else:
            pygame.draw.circle(panel, "#38caff", center, max(1, radius - 2))


# --------------------------------------------------------------------------- frame
def draw_frame(
    surface: pygame.Surface,
    art: TrackArt,
    session: Session,
    camera: Camera,
    steer=None,
    *,
    gt3: bool = False,
    brakes=None,
    smooth: bool = False,
    params: CarParams | None = None,
    clip: bool = True,
    minimap: bool = True,
    tyre_marks=None,
    night=False,
    headlights=False,
    focus=None,
) -> None:
    """Paint one frame: background, track, cars (``steer`` (N,) rad turns the front wheels), minimap.

    ``params`` gives the wheel positions and slip peaks (default ``CarParams()``).
    Interactive clients enable ``smooth`` for the track and GT3 only. Keep the
    default rasterization for existing consumers such as Gymnasium rgb_array.
    """
    p = params if params is not None else CarParams()
    if not (smooth and art.covers(camera)):
        surface.fill(art.cfg.background)
    draw_track(surface, art, camera, clip=clip, smooth=smooth, tyre_marks=tyre_marks)
    selected = focus or 0
    if night or headlights:
        if art.lighting is None or art.lighting.night != night:
            from .lighting import Lighting
            art.lighting = Lighting(art, night)
        nose = (p.a - p.b + art.cfg.body_length) / 2
        art.lighting.draw(surface, camera, session.state[selected], nose, headlights)
        braking = brakes is not None and brakes[selected] > 0
        if night and braking:
            art.lighting.draw_brake_spill(surface, camera, session.state[selected], nose - art.cfg.body_length)
    if focus is not None:
        _grid(surface, camera, art, session.state, p, steer, brakes, gt3, focus, headlights, night)
        if minimap:
            draw_minimap(surface, art, session.state, focus)
        return
    length = art.cfg.body_length * camera.scale
    if not (gt3 and length >= art.cfg.min_car_px
            and art.gt3.draw(surface, camera, session.state, p, length, brakes, smooth=smooth, headlights=headlights)):
        draw_cars(surface, camera, session.state, p, art.cfg, steer)
        if headlights or night:
            from .lighting import diagnostic_lamps
            diagnostic_lamps(surface, camera, session.state[selected], nose, art.cfg, headlights, braking)
    if minimap:
        draw_minimap(surface, art, session.state)


def frame_array(surface: pygame.Surface) -> np.ndarray:
    """The surface as a contiguous (H, W, 3) uint8 array, rows from top to bottom (design D7)."""
    return np.ascontiguousarray(pygame.surfarray.array3d(surface).transpose(1, 0, 2))

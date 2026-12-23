"""Camera: world <-> screen transform and following (design D2 of add-render). Pure, no pygame.

World: metres, Y up, heading counter-clockwise. Screen: pixels, Y down. The Y flip is done
exactly once, in :func:`world_to_screen` / :func:`screen_to_world`, so a counter-clockwise
turn in the world is a counter-clockwise turn on the screen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from racing.physics import state as st
from racing.track import wrap_angle

from .config import RenderConfig

NORTH_UP = "north"
HEADING_UP = "heading"


@dataclass(frozen=True)
class Camera:
    """Immutable camera: centre (m), rotation phi (rad), scale (px/m), screen size (px).

    ``mode`` selects the target rotation of :func:`follow` (north up: 0, heading up:
    psi - pi/2); ``zoom`` is the manual factor applied on top of the auto-zoom.
    """

    cx: float
    cy: float
    phi: float
    scale: float
    W: int
    H: int
    mode: str = NORTH_UP
    zoom: float = 1.0
    # Zoom events can arrive while following is paused.
    car_position: tuple[float, float] | None = None
    # Protect the car from the interactive HUD at high manual zoom.
    vertical_inset: int = 0


def world_to_screen(cam: Camera, x, y):
    """Screen pixels of world points: d = R(-phi)(p - c); sx = W/2 + s*d_x, sy = H/2 - s*d_y."""
    c, s = math.cos(cam.phi), math.sin(cam.phi)
    px = np.asarray(x, dtype=np.float64) - cam.cx
    py = np.asarray(y, dtype=np.float64) - cam.cy
    dx = c * px + s * py
    dy = -s * px + c * py
    return cam.W / 2 + cam.scale * dx, cam.H / 2 - cam.scale * dy


def screen_to_world(cam: Camera, sx, sy):
    """Inverse of :func:`world_to_screen`: d = ((sx - W/2)/s, (H/2 - sy)/s), p = c + R(phi) d."""
    c, s = math.cos(cam.phi), math.sin(cam.phi)
    dx = (np.asarray(sx, dtype=np.float64) - cam.W / 2) / cam.scale
    dy = (cam.H / 2 - np.asarray(sy, dtype=np.float64)) / cam.scale
    return cam.cx + c * dx - s * dy, cam.cy + s * dx + c * dy


def target_phi(mode: str, psi: float) -> float:
    """Target rotation: 0 for north up, psi - pi/2 for heading up (the car looks up the screen)."""
    if mode == NORTH_UP:
        return 0.0
    if mode == HEADING_UP:
        return float(wrap_angle(psi - math.pi / 2))
    raise ValueError(f"unknown camera mode {mode!r}")


def _blend(dt: float, tau: float) -> float:
    return 1.0 - math.exp(-max(dt, 0.0) / tau)


def _limit_offset(cam: Camera, cfg: RenderConfig) -> Camera:
    """Shorten the smoothed lead along its ray until the body fits both screen axes."""
    if cam.zoom <= 1.0 or cam.car_position is None:
        return cam
    x, y = cam.car_position
    dx, dy = cam.cx - x, cam.cy - y
    c, s = math.cos(cam.phi), math.sin(cam.phi)
    radius = math.hypot(cfg.body_length, cfg.body_width) / 2
    factor = 1.0
    for offset, size in ((c * dx + s * dy, cam.W), (-s * dx + c * dy, cam.H - 2 * cam.vertical_inset)):
        limit = max(0.0, size / (2 * cam.scale) - radius)
        if abs(offset) > limit:
            factor = min(factor, limit / abs(offset))
    if factor == 1.0:
        return cam
    return replace(cam, cx=x + factor * dx, cy=y + factor * dy)


def follow(cam: Camera, car: np.ndarray, cfg: RenderConfig, dt_wall: float) -> Camera:
    """Camera after ``dt_wall`` seconds of following one car (state row of length 21).

    Centre target: position + look_ahead_time * world velocity (offset limited to
    look_ahead_max) + tau_center * world velocity (lag compensation). Scale target: (H/2) / (H0 + T_view * |v|) * zoom. Each of centre,
    scale and rotation approaches its target as x += (1 - exp(-dt/tau)) (x* - x); the
    rotation difference is wrapped to (-pi, pi].
    """
    psi, vx, vy = float(car[st.PSI]), float(car[st.VX]), float(car[st.VY])
    c, s = math.cos(psi), math.sin(psi)
    vwx, vwy = c * vx - s * vy, s * vx + c * vy
    ox, oy = cfg.look_ahead_time * vwx, cfg.look_ahead_time * vwy
    norm = math.hypot(ox, oy)
    if norm > cfg.look_ahead_max:
        ox, oy = ox * cfg.look_ahead_max / norm, oy * cfg.look_ahead_max / norm
    # Exponential smoothing of a target moving at v lags it by tau_center * v in steady
    # state; leading the target by that much keeps the steady offset at the look-ahead
    # (design D2: 30 m ahead at 60 m/s, so the frame shows >= 2 s of path).
    tx = float(car[st.X]) + ox + cfg.tau_center * vwx
    ty = float(car[st.Y]) + oy + cfg.tau_center * vwy

    half_h = cfg.view_half_height + cfg.view_time * math.hypot(vx, vy)
    t_scale = (cam.H / 2) / half_h * cam.zoom
    t_phi = target_phi(cam.mode, psi)

    a_c = _blend(dt_wall, cfg.tau_center)
    a_s = _blend(dt_wall, cfg.tau_scale)
    a_p = _blend(dt_wall, cfg.tau_angle)
    phi = float(wrap_angle(cam.phi + a_p * float(wrap_angle(t_phi - cam.phi))))
    updated = replace(
        cam,
        car_position=(float(car[st.X]), float(car[st.Y])),
        cx=cam.cx + a_c * (tx - cam.cx),
        cy=cam.cy + a_c * (ty - cam.cy),
        scale=cam.scale + a_s * (t_scale - cam.scale),
        phi=phi,
    )
    return _limit_offset(updated, cfg)


def toggle_mode(cam: Camera) -> Camera:
    """Switch north up <-> heading up; only the target rotation changes, the centre stays."""
    return replace(cam, mode=HEADING_UP if cam.mode == NORTH_UP else NORTH_UP)


def zoom(cam: Camera, direction: int, cfg: RenderConfig) -> Camera:
    """Manual zoom in (+1) or out (-1): the factor and the current scale change by zoom_step,
    the factor stays within [zoom_min, zoom_max]."""
    z = cam.zoom * (cfg.zoom_step if direction > 0 else 1.0 / cfg.zoom_step)
    z = min(max(z, cfg.zoom_min), cfg.zoom_max)
    return _limit_offset(replace(cam, zoom=z, scale=cam.scale * z / cam.zoom), cfg)


def resize(cam: Camera, W: int, H: int) -> Camera:
    """Camera for a new screen size (the scale follows the height on the next follow step)."""
    return replace(cam, W=int(W), H=int(H))

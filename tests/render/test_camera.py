"""Camera: world <-> screen and following (spec race-rendering, design D2)."""

import math

import numpy as np
import pytest

from racing.physics import CarParams, make_state
from racing.physics import state as st
from racing.render.camera import (
    HEADING_UP,
    NORTH_UP,
    Camera,
    follow,
    screen_to_world,
    toggle_mode,
    world_to_screen,
    zoom,
)
from racing.render.config import RenderConfig
from racing.render.draw import car_polygons

CFG = RenderConfig()


def test_north_up_points():
    cam = Camera(cx=100.0, cy=50.0, phi=0.0, scale=10.0, W=800, H=600)
    sx, sy = world_to_screen(cam, np.array([100.0, 110.0, 100.0]), np.array([50.0, 50.0, 60.0]))
    np.testing.assert_allclose(sx, [400.0, 500.0, 400.0], atol=1e-9)
    np.testing.assert_allclose(sy, [300.0, 300.0, 200.0], atol=1e-9)


def test_heading_up_point_ahead_is_above_centre():
    car = make_state(1, x=20.0, y=-5.0, psi=0.0)[0]
    cam = Camera(cx=20.0, cy=-5.0, phi=0.0, scale=7.0, W=800, H=600, mode=HEADING_UP)
    cam = follow(cam, car, CFG, dt_wall=100.0)          # converged: phi = psi - pi/2, centre on the car
    sx, sy = world_to_screen(cam, cam.cx + 10.0, cam.cy)
    assert sx == pytest.approx(400.0, abs=1e-9)
    assert sy == pytest.approx(300.0 - 10.0 * cam.scale, abs=1e-9)


def test_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        cam = Camera(
            cx=rng.uniform(-500, 500), cy=rng.uniform(-500, 500), phi=rng.uniform(-math.pi, math.pi),
            scale=rng.uniform(0.5, 50.0), W=int(rng.integers(100, 2000)), H=int(rng.integers(100, 2000)),
        )
        x, y = rng.uniform(-1000, 1000, 2)
        sx, sy = world_to_screen(cam, x, y)
        xb, yb = screen_to_world(cam, sx, sy)
        assert xb == pytest.approx(x, abs=1e-9) and yb == pytest.approx(y, abs=1e-9)


def _straight(cam, v, psi, t_end, fps=60):
    """Follow a car driving straight at v from the origin; returns the camera and the last car state."""
    dt = 1.0 / fps
    car = make_state(1, psi=psi, vx=v)[0]
    for i in range(1, int(round(t_end * fps)) + 1):
        car = car.copy()
        car[st.X] = v * math.cos(psi) * i * dt
        car[st.Y] = v * math.sin(psi) * i * dt
        cam = follow(cam, car, CFG, dt)
    return cam, car


def test_steady_following_at_40():
    psi = 0.7
    cam0 = Camera(cx=0.0, cy=0.0, phi=0.0, scale=10.0, W=1600, H=900)
    cam, car = _straight(cam0, 40.0, psi, 5.0)
    ahead = (cam.cx - car[st.X]) * math.cos(psi) + (cam.cy - car[st.Y]) * math.sin(psi)
    assert ahead > 0.0
    sx, sy = world_to_screen(cam, car[st.X], car[st.Y])
    assert 0.0 <= sx < cam.W and 0.0 <= sy < cam.H


@pytest.mark.parametrize("mode", [NORTH_UP, HEADING_UP])
def test_auto_zoom(mode):
    psi = math.pi / 2                                   # driving north: "ahead" is up the screen in both modes
    scales = {}
    for v in (10.0, 60.0):
        cam0 = Camera(cx=0.0, cy=0.0, phi=0.0, scale=10.0, W=1600, H=900, mode=mode)
        cam, car = _straight(cam0, v, psi, 8.0)
        scales[v] = cam.scale
        ahead = (cam.cy - car[st.Y]) + (cam.H / 2) / cam.scale     # look-ahead + visible half-height
        assert ahead >= 2.0 * v
    assert scales[60.0] < scales[10.0]


@pytest.mark.parametrize("mode", [NORTH_UP, HEADING_UP])
@pytest.mark.parametrize("paused", [False, True])
def test_full_body_at_max_zoom(mode, paused):
    psi = 1.2
    cam = Camera(0.0, 0.0, 0.0, 10.0, 1600, 900, mode=mode)
    if paused:
        cam, car = _straight(cam, 60.0, psi, 8.0)
    for _ in range(7):
        cam = zoom(cam, +1, CFG)
    if not paused:
        cam, car = _straight(cam, 60.0, psi, 8.0)

    assert cam.zoom == 4.0
    assert cam.scale == pytest.approx(4 * 450 / (CFG.view_half_height + 60 * CFG.view_time))
    body, _ = car_polygons(car[None, :], CarParams(), CFG)
    sx, sy = world_to_screen(cam, *body[0].T)
    assert np.all((0 <= sx) & (sx < cam.W))
    assert np.all((0 <= sy) & (sy < cam.H))
    dx, dy = cam.cx - car[st.X], cam.cy - car[st.Y]
    assert math.atan2(dy, dx) == pytest.approx(psi)


def test_mode_switch_keeps_centre():
    cam0 = Camera(cx=0.0, cy=0.0, phi=0.0, scale=10.0, W=800, H=600)
    cam, car = _straight(cam0, 30.0, 0.3, 2.0)
    sw = toggle_mode(cam)
    assert sw.mode == HEADING_UP
    assert (sw.cx, sw.cy, sw.phi, sw.scale) == (cam.cx, cam.cy, cam.phi, cam.scale)
    nxt = follow(sw, car, CFG, 1.0 / 60)
    ref = follow(cam, car, CFG, 1.0 / 60)
    assert (nxt.cx, nxt.cy) == pytest.approx((ref.cx, ref.cy), abs=1e-12)  # centre does not depend on mode
    assert abs(nxt.phi - cam.phi) < abs(car[st.PSI] - math.pi / 2)         # angle is smoothed, no jump
    assert toggle_mode(sw).mode == NORTH_UP


def test_manual_zoom():
    cam = Camera(cx=0.0, cy=0.0, phi=0.0, scale=10.0, W=800, H=600)
    z = zoom(cam, +1, CFG)
    assert z.scale == pytest.approx(12.5) and z.zoom == pytest.approx(1.25)
    car = make_state(1)[0]
    a = follow(Camera(0.0, 0.0, 0.0, 10.0, 800, 600), car, CFG, 100.0)
    b = follow(zoom(Camera(0.0, 0.0, 0.0, 10.0, 800, 600), +1, CFG), car, CFG, 100.0)
    assert b.scale == pytest.approx(1.25 * a.scale)
    for _ in range(20):
        cam = zoom(cam, +1, CFG)
    assert cam.zoom == pytest.approx(4.0)
    for _ in range(40):
        cam = zoom(cam, -1, CFG)
    assert cam.zoom == pytest.approx(0.25)

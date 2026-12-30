"""Night passes exercise both pygame and optional accelerated projections."""
import math

import numpy as np
import pygame
import pytest

from racing.physics import CarParams, make_state, state as st
from racing.render.camera import Camera, world_to_screen
from racing.render.draw import TrackArt, draw_frame, frame_array
from racing.render.lighting import Lighting
from racing.render.tyre_marks import TyreMarks
from racing.sim import make_session
from racing.track import circle, stadium, technical

P = CarParams()


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("phi", [0., .78, -math.pi/2])
def test_beams_follow_body(fallback, phi):
    art = TrackArt(circle())
    lights = Lighting(art, True)
    if fallback:
        lights._cv = None
    car = make_state(1)[0]
    car[st.PSI] = .37
    car[st.VX], car[st.VY] = -9., 15.
    cam = Camera(0, 0, phi, 12, 513, 447)
    surface = pygame.Surface((cam.W, cam.H))
    surface.fill("white")
    lights.draw(surface, cam, car, 2., True)

    def gain(x, y):
        c, s = math.cos(car[st.PSI]), math.sin(car[st.PSI])
        p = world_to_screen(cam, x*c-y*s, x*s+y*c)
        return surface.get_at(tuple(map(round, p))).g

    assert gain(10, 0) > 200
    assert gain(3, -.8) > gain(3, 0) < gain(3, .8)
    assert gain(-10, 0) < 70
    assert gain(10, 4) > gain(10, 13) + 60


@pytest.mark.parametrize("name,make", [("technical", technical), ("stadium", stadium), ("circle", circle)])
def test_only_selected_scene(name, make):
    art = TrackArt(make())
    art.load_scenery(name, name == "technical")
    lights = Lighting(art, True)
    assert sum(x is not None for x in (art.forest, art.stadium, art.circle)) == 1
    assert (lights.static is None) == (name == "technical")
    assert (lights.reflectors is None) == (name == "stadium")
    assert (lights.lamps is None) == (name == "technical")
    before = lights.static
    screen = pygame.Surface((640, 360))
    for angle in (0., .7):
        lights.draw(screen, Camera(0, 0, angle, 2, 640, 360), make_state(1)[0], 2., True)
        assert lights.static is before


@pytest.mark.parametrize("gt3", [False, True])
def test_rear_lamps_and_marks(gt3):
    track = stadium()
    art = TrackArt(track)
    session = make_session(track, P, 0., 0., 0., 0.)
    screen = pygame.Surface((800, 360))
    cam = Camera(5., 0., 0., 30, 800, 360)
    marks = TyreMarks(P)
    for i in range(50):
        state = session.state.copy()
        state[0, st.X] = 4 + .1*i
        marks.sample(state, i*.02, np.ones(4))

    def render(on, brake, rubber=None):
        draw_frame(screen, art, session, cam, smooth=True, night=True, headlights=on,
                   gt3=gt3, brakes=[brake], tyre_marks=rubber, minimap=False)
        return frame_array(screen).astype(int)

    off = render(False, 0.)
    tail = render(True, 0.)
    stop = render(True, .15)
    # The body ends near x=180. The tail lamps alone leave the road unchanged.
    behind = np.s_[:, :155]
    np.testing.assert_array_equal(off[behind], tail[behind])
    np.testing.assert_array_equal(render(False, .15)[behind], stop[behind])
    spill = stop[behind] - tail[behind]
    red = spill[:, :, 0].max(axis=0)
    assert red[149] > red[129] > red[110] > 0
    assert red[:49].max() == 0 and spill[:, :, 1:].max() < 8
    rear = np.s_[:, 155:225, 0]
    assert tail[rear].sum() > off[rear].sum()
    assert stop[rear].sum() > tail[rear].sum()
    np.testing.assert_array_equal(render(False, .15)[rear], stop[rear])
    np.testing.assert_array_equal(tail, render(True, 0.))
    road = np.s_[:, 430:460]
    assert (tail[road] - render(True, 0., marks)[road]).max() > 15


@pytest.mark.parametrize("size", [(800, 480), (1280, 720)])
def test_interface_and_day_restored(size):
    from racing.render.app import ManualDriving
    from types import SimpleNamespace
    from racing.render.devices import Command

    screen = pygame.Surface(size)
    inputs = SimpleNamespace(poll=lambda: [], command=lambda dt: Command(0., 0., 0.))
    app = ManualDriving(stadium(), P, screen, inputs,
                        wall_clock=lambda: 0.)
    app.frame()
    day = frame_array(screen)
    assert app.art.lighting is None
    app.night = app.headlights = True
    app.frame()
    night = frame_array(screen)
    panel = app.dashboard.layout
    if panel:
        np.testing.assert_array_equal(day[:, panel.world.right:], night[:, panel.world.right:])
        np.testing.assert_array_equal(day[panel.world.bottom:], night[panel.world.bottom:])
        np.testing.assert_array_equal(day[:panel.world.top], night[:panel.world.top])
    else:
        x, y, w, h = app.art.minimap(*size).rect
        np.testing.assert_array_equal(day[y:y+h, x:x+w], night[y:y+h, x:x+w])
        # Bright, opaque compact HUD glyphs remain at their daytime luminance.
        bright = (day[:60, :120] == app.rcfg.hud_text).all(axis=2)
        assert bright.any()
        np.testing.assert_array_equal(day[:60, :120][bright], night[:60, :120][bright])
    assert (night == [96, 245, 164]).all(axis=2).any()
    app.headlights = app.night = False
    app.frame()
    np.testing.assert_array_equal(day, frame_array(screen))


@pytest.mark.parametrize("r", [4, 6, 9, 14])
def test_headlight_antialiasing(r):
    from racing.render.dashboard import _headlight_icon

    on = _headlight_icon(r, True)
    assert on is _headlight_icon(r, True)
    alpha = pygame.surfarray.array_alpha(on)
    np.testing.assert_array_equal(alpha, pygame.surfarray.array_alpha(_headlight_icon(r, False)))
    assert len(np.unique(alpha)) > 8
    assert np.count_nonzero(np.diff((alpha[r] >= 100).astype(int)) == 1) == 3


@pytest.mark.parametrize("psi,phi", [(0., 0.), (1.4, .3), (2., 2.-math.pi/2)])
def test_brake_spill_orientation(psi, phi):
    lights = Lighting(TrackArt(circle()), True)
    surface = pygame.Surface((300, 300))
    cam = Camera(0, 0, phi, 20, 300, 300)
    car = make_state(1)[0]
    car[st.PSI] = psi
    car[st.VX] = -12
    lights.draw_brake_spill(surface, cam, car, -2.)

    def red(distance):
        x, y = world_to_screen(cam, distance*math.cos(psi), distance*math.sin(psi))
        return surface.get_at((round(x), round(y))).r

    assert red(-2.6) > red(-4.) > red(-5.5)
    assert red(-1.) == red(3.) == 0

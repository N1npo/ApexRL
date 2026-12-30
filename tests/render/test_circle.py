"""Interactive Circle scenery and simulation isolation."""
from dataclasses import fields

import numpy as np
import pygame
import pytest

from racing.env import EnvConfig, RaceEnv, RaceVectorEnv
from racing.env.core import RaceEnvCore
from racing.physics import CarParams, state as st
from racing.render import circle as scenery
from racing.render.camera import Camera, world_to_screen
from racing.render.draw import TrackArt, draw_frame, draw_track, frame_array
from racing.track import circle, pose_at
from tests.env.helpers import start


@pytest.fixture(scope="module")
def art():
    result = TrackArt(circle())
    result.load_scenery("circle", False)
    assert result.circle is not None
    return result


def test_headless(monkeypatch):
    def forbidden(*args):
        pytest.fail("Unexpected Circle artwork")

    monkeypatch.setattr(scenery, "load_circle", forbidden)
    env = RaceVectorEnv(circle(), CarParams(), 2)
    env.reset(seed=0)
    env.step(np.zeros((2, 2)))
    env.close()
    with RaceEnv(circle(), render_mode="rgb_array") as env:
        env.reset(seed=0)
        rgb = env.render()
        assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8


@pytest.mark.parametrize("fallback", [False, True])
def test_eviction(art, monkeypatch, fallback):
    scene = art.circle
    if fallback:
        monkeypatch.setattr(scene, "_cv", None)
    screen = pygame.Surface((480, 300))
    cam = Camera(50, 0, .35, 6, 480, 300)
    scene.draw(screen, cam)
    expected = frame_array(screen)
    monkeypatch.setattr(scene, "limit", scene.cache_bytes-1)
    scene._trim()
    assert scene.cache_bytes <= scene.limit
    scene.levels.clear()
    screen.fill("purple")
    scene.draw(screen, cam)
    assert scene.cache_bytes <= scene.limit
    np.testing.assert_array_equal(expected, frame_array(screen))


@pytest.mark.parametrize("heading", [False, True])
@pytest.mark.parametrize("scale", [6, 24])
def test_boundaries_and_timing(art, heading, scale):
    screen = pygame.Surface((641, 481))
    for s in [*art.track.minisector_s, -1., 1., .25*art.track.L, .75*art.track.L]:
        x, y, phi = pose_at(art.track, s % art.track.L, 0, 0)
        cam = Camera(x, y, phi-np.pi/2 if heading else 0, scale, 641, 481)
        draw_track(screen, art, cam, smooth=True)
        rgb = pygame.surfarray.array3d(screen)
        for side in (-6, 6):
            px, py, _ = pose_at(art.track, (s+2) % art.track.L, side, 0)
            u, v = np.rint(world_to_screen(cam, px, py)).astype(int)
            assert (rgb[u-2:u+2, v-2:v+2] == art.cfg.edge).all(2).any()
        if s in art.track.minisector_s:
            color = art.cfg.start_line if s == 0 else art.cfg.minisector
            # A diagonal one-pixel mark blends with the pavement under AA.
            delta = abs(rgb[318:323, 238:243] - np.array(color))
            assert delta.max(axis=2).min() <= (0 if heading else 32)


def test_cone_exit(art):
    # Aim the front of the car through the inner cone at the start line.
    cores = [RaceEnvCore(art.track, CarParams(), 1, EnvConfig()) for _ in range(2)]
    for core in cores:
        start(core, s=art.track.L-2, e_lat=5.8, dpsi=.55, vx=18.)
    screen = pygame.Surface((320, 240))
    for _ in range(8):
        draw_frame(screen, art, cores[1].session, Camera(43, 0, 0, 20, 320, 240), smooth=True)
        results = [c.step(np.zeros((1, 2)), autoreset=False) for c in cores]
        np.testing.assert_equal(*results)
        for field in fields(cores[0].session):
            np.testing.assert_equal(*(getattr(c.session, field.name) for c in cores))
        if cores[0].session.off[0]:
            car = cores[0].session.state[0]
            assert np.hypot(car[st.X]-43, car[st.Y]) < 2
            return
    pytest.fail("Expected off-track event")


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("zoom", [1, 4])
def test_marks_follow_pad_not_track_limits(art, fallback, zoom):
    from racing.render.ground import ROAD, TURF, OBJECT
    from racing.render.tyre_marks import TyreMarks

    ground = art.circle.ground
    np.testing.assert_array_equal(
        ground.sample(np.array([57, 60, 84, -30, -19]), np.array([0, 0, 0, 0, -2.7])),
        [OBJECT, ROAD, TURF, OBJECT, OBJECT])
    marks = TyreMarks(CarParams())
    if fallback:
        marks.cv = None
    marks.head = marks.count = 1
    marks.times[0] = 0
    marks.segments[:, 0] = 0
    marks.segments[0, 0] = [42, 0, 90, 0, 1]
    screen = pygame.Surface((360, 180))
    for x in (57, 82):
        for i in range(7):
            cam = Camera(x+i*.02, .05*i, .05*i, 9*zoom, 360, 180)
            def pixel(u):
                return np.array(screen.get_at(tuple(map(int, world_to_screen(cam, u, 0))))[:3], dtype=int)
            draw_track(screen, art, cam, smooth=True)
            before = [pixel(u) for u in (x-2, x, x+2)]
            draw_track(screen, art, cam, smooth=True, tyre_marks=marks)
            assert pixel(x-2).mean() < before[0].mean() - 40
            if x == 57:
                np.testing.assert_array_equal(pixel(x), before[1])
                assert pixel(x+2).mean() < before[2].mean() - 40
            else:
                assert 8 < before[2].mean() - pixel(x+2).mean() < 65
                assert pixel(x+2)[1] > pixel(x+2)[2]

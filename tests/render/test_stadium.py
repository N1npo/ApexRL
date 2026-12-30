"""Stadium must only affect the interactive world rectangle."""
from dataclasses import fields

import numpy as np
import pygame
import pytest

from racing.env import RaceEnv, RaceVectorEnv, EnvConfig
from racing.env.core import RaceEnvCore
from racing.physics import CarParams
from racing.render.app import ManualDriving
from racing.render.camera import Camera, world_to_screen
from racing.render.draw import TrackArt, draw_track, frame_array
from racing.render import circle, forest
from racing.render import stadium as scenery
from racing.track import pose_at, stadium
from tests.env.helpers import start, lane_actions
from tests.helpers import LaneKeeper
from tests.render.test_app import FakeClock, Script


@pytest.fixture(scope="module")
def track():
    return stadium()


@pytest.fixture(scope="module")
def scene(track):
    pygame.font.init()
    return scenery.Stadium(track)


def test_headless(track, monkeypatch):
    def forbidden(*args):
        pytest.fail("Environment loaded Stadium scenery")

    monkeypatch.setattr(scenery, "load_stadium", forbidden)
    env = RaceVectorEnv(track, CarParams(), 2)
    env.reset(seed=0)
    env.step(np.zeros((2, 2)))
    env.close()
    with RaceEnv(track, render_mode="rgb_array") as env:
        env.reset(seed=0)
        rgb = env.render()
        assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
        np.testing.assert_array_equal(rgb, env.render())


def test_reference(track, scene, monkeypatch):
    monkeypatch.setattr(scenery, "load_stadium", lambda t: scene)
    screen = pygame.Surface((1600, 900))
    client = ManualDriving(track, CarParams(), screen, Script(), wall_clock=FakeClock(),
                           track_name="stadium")
    art = client.art
    assert art.stadium is scene
    client.frame()
    world = client.dashboard.layout.world
    dashboard = frame_array(screen)
    for i in range(3):
        _, _, phi = pose_at(track, track.minisector_s[i], 0, 0)
        camera = Camera(*art.mark_mid[i], phi, 10, 801, 601)
        samples = []
        for obj in (art, TrackArt(track)):
            surface = pygame.Surface((801, 601))
            draw_track(surface, obj, camera, smooth=True)
            samples.append(frame_array(surface))
        for color in (art.cfg.edge, art.cfg.start_line if i == 0 else art.cfg.minisector):
            mask = (samples[1] == color).all(2)
            assert mask.any()
            np.testing.assert_array_equal(samples[0][mask], samples[1][mask])
    plain = ManualDriving(track, CarParams(), screen, Script(), wall_clock=FakeClock(),
                          track_name="stadium")
    plain.art.stadium = None
    plain.frame()
    mask = np.ones(dashboard.shape[:2], dtype=bool)
    mask[world.top:world.bottom, world.left:world.right] = False
    np.testing.assert_array_equal(dashboard[mask], frame_array(screen)[mask])


@pytest.mark.parametrize("requested", [None, False, True])
def test_selection(track, requested, monkeypatch):
    calls = []
    monkeypatch.setattr(forest, "Forest", lambda t: calls.append("technical"))
    monkeypatch.setattr(scenery, "Stadium", lambda t: calls.append("stadium"))
    monkeypatch.setattr(circle, "load_circle", lambda t: calls.append("circle"))
    for name in ("technical", "stadium", "circle"):
        calls.clear()
        art = TrackArt(track)
        if requested and name != "technical":
            with pytest.warns(RuntimeWarning, match="only on Technical"):
                art.load_scenery(name, True)
        else:
            art.load_scenery(name, forest.use_forest(name, requested))
        enabled = name != "technical" or requested is not False
        assert calls == ([name] if enabled else [])


@pytest.mark.parametrize("error", [FileNotFoundError(), pygame.error("Invalid font")])
def test_unavailable(track, monkeypatch, error):
    def broken(*args):
        raise error

    monkeypatch.setattr(pygame.font, "Font", broken)
    art = TrackArt(track)
    with pytest.warns(RuntimeWarning, match="Stadium scenery unavailable") as messages:
        art.load_scenery("stadium", False)
    assert len(messages) == 1 and art.stadium is None
    draw_track(pygame.Surface((400, 300)), art, Camera(0, 0, 0, 10, 400, 300), smooth=True)


def test_layout(track, scene):
    s = np.arange(0, track.L, .25)
    for d in (-5.7, 0, 5.7):
        x, y, _ = pose_at(track, s, d, 0)
        samples = pygame.surfarray.pixels3d(scene.base)[
            ((x-scene.left)*scenery.PPM).astype(int), ((scene.top-y)*scenery.PPM).astype(int)]
        np.testing.assert_allclose(samples, np.broadcast_to([75, 77, 81], samples.shape), atol=6)
    for fraction, color in ((.25, (111, 115, 118)), (.75, (215, 198, 165))):
        x, y, _ = pose_at(track, fraction*track.L, -14, 0)
        u, v = round((x-scene.left)*scenery.PPM), round((scene.top-y)*scenery.PPM)
        area = pygame.surfarray.pixels3d(scene.base)[u-5:u+5, v-5:v+5]
        np.testing.assert_allclose(np.median(area, axis=(0, 1)), color, atol=6)


@pytest.mark.parametrize("heading", [False, True])
def test_zoom_and_start_seam(track, scene, heading):
    art = TrackArt(track)
    art.stadium = scene
    screen = pygame.Surface((480, 300))
    for s, scale in zip(np.linspace(-4, 4, 33), np.linspace(5, 20, 33)):
        x, y, angle = pose_at(track, s % track.L, 0, 0)
        cam = Camera(x, y, angle-np.pi/2 if heading else 0, scale, 480, 300)
        screen.fill("purple")
        draw_track(screen, art, cam, smooth=True)
        pixels = pygame.surfarray.array3d(screen)
        assert not np.any((pixels == pygame.Color("purple")[:3]).all(2))
        # Both continuous edges and the start must survive all level changes.
        for offset, color in ((-6, art.cfg.edge), (6, art.cfg.edge), (0, art.cfg.start_line)):
            u, v = np.rint(world_to_screen(cam, 0 if not offset else 6, offset)).astype(int)
            assert (pixels[u-2:u+2, v-2:v+2] == color).all(2).any()


def test_cache_eviction_and_clip(track, scene, monkeypatch):
    def forbidden(*args):
        pytest.fail("Repeated asset load")

    screen = pygame.Surface((760, 420))
    screen.set_clip((0, 0, 640, 420))
    cam = Camera(0, 0, .35, 6, 640, 420)
    scene.draw(screen, cam)
    expected = frame_array(screen)
    assert not expected[:, 640:].any()
    monkeypatch.setattr(pygame.image, "load", forbidden)
    monkeypatch.setattr(pygame.font, "Font", forbidden)
    monkeypatch.setattr(scene, "limit", scene.cache_bytes-1)
    scene._trim()
    assert len(scene.levels) == 2
    scene.levels.clear()
    for s in np.linspace(0, track.L, 24):
        x, y, angle = pose_at(track, s, 0, 0)
        for scale in (1.5, 3, 6, 24):
            scene.draw(screen, Camera(x, y, angle, scale, 640, 420))
            assert scene.cache_bytes <= scene.limit
    screen.fill("purple")
    scene.draw(screen, cam)
    np.testing.assert_array_equal(expected, frame_array(screen))


@pytest.mark.parametrize("accelerated", [False, True])
def test_projection(scene, accelerated, monkeypatch):
    if accelerated and not scene._cv:
        pytest.skip("OpenCV unavailable")
    if not accelerated:
        monkeypatch.setattr(scene, "_cv", None)
    # A symmetric marker on the infield avoids confusing it with the track lines.
    surface = pygame.Surface((360, 240))
    for scale in (5, 10, 20, 40):
        k = 6 if scale == 5 else scenery.PPM
        image = scene.base if k == scenery.PPM else scene._level(k)
        marker = pygame.Rect(-scene.left*k-6, (scene.top-65)*k-6, 12, 12)
        old = image.subsurface(marker).copy()
        image.fill("magenta", marker)
        try:
            for angle in (0, .6, -1.57, 2.2):
                cam = Camera(1.3, 65.7, angle, scale, 360, 240)
                scene.draw(surface, cam)
                r, g, b = pygame.surfarray.array3d(surface).T
                y, x = np.nonzero((r > 170) & (b > 170) & (g < 80))
                np.testing.assert_allclose([x.mean()+.5, y.mean()+.5],
                                           world_to_screen(cam, 0, 65), atol=1)
        finally:
            image.blit(old, marker)


@pytest.mark.parametrize("fraction,side", [(0, 1), (.25, -1), (.75, -1), (0, 0)])
def test_identical_replays(track, scene, fraction, side):
    params = CarParams()
    cores = [RaceEnvCore(track, params, 1, EnvConfig()) for _ in range(2)]
    for core in cores:
        start(core, s=fraction*track.L, e_lat=5.8*side, dpsi=.55*side, vx=18.)
    keeper = LaneKeeper(track, params, target=18.)
    art = TrackArt(track)
    art.stadium = scene
    surface = pygame.Surface((320, 200))
    for i in range(8 if side else int(60/cores[0].cfg.T)):
        if i % 20 == 0:
            x, y, phi = pose_at(track, cores[1].session.s[0], 0, 0)
            draw_track(surface, art, Camera(x, y, phi, 5, 320, 200), smooth=True)
        action = np.zeros((1, 2)) if side else lane_actions(keeper, cores[0])
        results = [c.step(action, autoreset=False) for c in cores]
        np.testing.assert_equal(*results)
        for field in fields(cores[0].session):
            np.testing.assert_equal(*(getattr(c.session, field.name) for c in cores))
        if side and cores[0].session.off[0]:
            return
        if not side and results[0][-1]["lap_valid"][0]:
            return
    pytest.fail("Expected off-track event or timed lap")


def test_materials_at_runoffs_and_pit(scene, track):
    from racing.render.ground import GRAVEL, ROAD, OBJECT, TURF

    bends = np.flatnonzero(track.kappa > 0)
    turns = np.split(bends, np.flatnonzero(np.diff(bends) > 1)+1)
    centers = [track.s[turn[len(turn)//2]] for turn in turns]
    x, y, _ = pose_at(track, np.array(centers), -13, 0)
    np.testing.assert_array_equal(scene.ground.sample(x, y), [ROAD, GRAVEL])
    np.testing.assert_array_equal(scene.ground.sample(np.array([20, 20, 20, 20]),
                                                     np.array([8.4, 11., 25., -9.])),
                                  [OBJECT, ROAD, OBJECT, TURF])

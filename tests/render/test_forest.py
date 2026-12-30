"""Technical preview uses the existing camera and never feeds back into the sim."""
from dataclasses import fields, replace
import json
from pathlib import Path

import numpy as np
import pygame
import pytest

from racing.env import EnvConfig, RaceEnv, RaceVectorEnv
from racing.env.core import RaceEnvCore
from racing.physics import CarParams, state as st
from racing.render import forest
from racing.render.camera import Camera, world_to_screen
from racing.render.draw import TrackArt, draw_frame, frame_array
from racing.track import technical, pose_at
from tests.env.helpers import start


@pytest.fixture(scope="module")
def track():
    return technical()


@pytest.mark.parametrize("client", ["manual", "viewer"])
def test_forest_options(client):
    if client == "manual":
        from racing.render.__main__ import parse_args
        args = []
    else:
        from racing.train.watch import parse_args
        args = ["run"]
    default = parse_args(args).forest_preview
    assert forest.use_forest("technical", default)
    assert not forest.use_forest("stadium", default)
    assert not forest.use_forest("circle", default)
    assert not forest.use_forest("technical", parse_args(args + ["--no-forest"]).forest_preview)
    assert parse_args(args + ["--no-forest"]).forest_preview is False
    assert parse_args(args + ["--forest-preview"]).forest_preview is True
    with pytest.raises(SystemExit):
        parse_args(args + ["--no-forest", "--forest-preview"])


@pytest.fixture(scope="module")
def scene(track):
    return forest.Forest(track)


def test_location_and_corridor(track):
    bend = forest.Hairpin.locate(track)
    frames = json.loads((Path(__file__).parents[2] / "docs" / "design" / "hairpin.json").read_text())["frames"]
    assert len(frames) == 273
    assert frames[0]["progress"] < bend.start < bend.end < frames[-1]["progress"]
    assert bend.end - bend.start == pytest.approx(15 + np.pi*15, abs=1.)
    assert bend.contains(bend.start - 100) and bend.contains(bend.end + 100)
    assert not bend.contains(bend.end + 101)
    for s in (bend.start-100, bend.end+100):
        x, y, _ = pose_at(track, s, 0, 0)
        assert bend.right - x == pytest.approx(30, abs=.1)
        assert abs(bend.top - 112 - y) > 12


@pytest.mark.parametrize("name", ["stadium", "circle"])
def test_other_tracks_warn(track, name):
    with pytest.warns(RuntimeWarning, match="only on Technical"):
        assert forest.load_forest(track, name) is None


@pytest.mark.parametrize("corrupted", [False, True])
def test_bad_texture_fallback(tmp_path, monkeypatch, track, corrupted):
    monkeypatch.setattr(forest, "ASSETS", tmp_path)
    if corrupted:
        (tmp_path / "woodland.png").write_bytes(b"bad")
    with pytest.warns(RuntimeWarning, match="unavailable") as warnings:
        assert forest.load_forest(track, "technical") is None
    assert len(warnings) == 1


def test_no_forest_io_in_environment(track, monkeypatch):
    def forbidden(*args):
        pytest.fail("No forest in training or rgb_array")
    monkeypatch.setattr(forest.Forest, "__init__", forbidden)
    env = RaceVectorEnv(track, CarParams(), 2)
    env.reset(seed=0)
    env.step(np.zeros((2, 2)))
    env.close()
    with RaceEnv(track, render_mode="rgb_array") as env:
        env.reset(seed=0)
        assert env.render().shape == (240, 320, 3)


def test_full_lap_clearance_and_finish_seam(scene, track):
    s = np.arange(0, track.L, .5)
    for offset in (-5.5, 0, 5.5):
        x, y, _ = pose_at(track, s, offset, 0)
        pad = scene.padding.get(forest.PPM, 0)
        i = np.rint((x-scene.left+pad)*forest.PPM).astype(int)
        j = np.rint((scene.top-y+pad)*forest.PPM).astype(int)
        rgb = pygame.surfarray.pixels3d(scene.levels[forest.PPM])[i, j].astype(int)
        assert np.ptp(rgb, axis=1).max() < 10
        assert np.all(pygame.surfarray.pixels_alpha(scene.levels[forest.PPM])[i, j] == 255)


def test_full_lap_cameras(scene, track, monkeypatch):
    surface = pygame.Surface((640, 360))
    for backend in (scene._cv, None):
        monkeypatch.setattr(scene, "_cv", backend)
        for s in np.linspace(0, track.L, 24):
            x, y, heading = pose_at(track, s, 0, 0)
            for angle, scale in ((0, 6), (heading, .7)):
                surface.fill("purple")
                scene.draw(surface, Camera(x, y, angle, scale, *surface.get_size()))
                assert surface.get_at((320, 180)).g < 100
                assert surface.get_at((5, 5)) != pygame.Color("purple")


def test_direct_projection_respects_dashboard_clip(scene):
    if scene._cv is None:
        pytest.skip("OpenCV not installed")
    surface = pygame.Surface((920, 480))
    world = surface.subsurface((0, 15, 920, 450))
    world.set_clip((0, 0, 800, 450))
    for scale in (7., 2.):
        cam = Camera(-251, 547, .6, scale, 800, 450)
        surface.fill("purple")
        scene.draw(world, cam)
        assert not world.get_locked()
        pixels = pygame.surfarray.array3d(surface)
        assert np.all(pixels[800:] == pygame.Color("purple")[:3])
        assert np.all(pixels[:, :15] == pygame.Color("purple")[:3])
        surface.fill("black")
        scene.draw(world, cam)
        np.testing.assert_array_equal(pixels[:800, 15:465], pygame.surfarray.array3d(surface)[:800, 15:465])


def test_cache_repeatability_and_limits(scene, track):
    surface = pygame.Surface((800, 450))
    def frame(art, phi=0., scale=7.):
        surface.fill("purple")
        art.draw(surface, Camera(-251, 547, phi, scale, *surface.get_size()))
        return frame_array(surface)
    reference = frame(scene, .6)
    for phi in (0., .6, -1.5):
        for scale in (1.5, 6, 12, 24):
            pixels = frame(scene, phi, scale)
            assert not np.array_equal(pixels[225, 400], pygame.Color("purple")[:3])
    allocated = scene.cache_bytes
    np.testing.assert_array_equal(reference, frame(scene, .6))
    assert scene.cache_bytes == allocated
    np.testing.assert_array_equal(reference, frame(forest.Forest(track), .6))
    surface.fill("purple")
    scene.draw(surface, Camera(1200, 1200, 0, 8, 800, 450))
    assert surface.get_at((400, 225)) == pygame.Color("purple")


@pytest.mark.parametrize("accelerated", [False, True])
@pytest.mark.parametrize("scale", [2, 6, 16, 30])
def test_anchor_projection(scale, accelerated):
    # A symmetric marker at the world origin exercises the actual raster path.
    scene = forest.Forest.__new__(forest.Forest)
    if accelerated:
        scene._cv = pytest.importorskip("cv2")
    scene.bend = forest.Hairpin(0, 0, 100, 100)
    scene.buffer = None
    scene.left, scene.top = -100, 100
    scene.width = scene.height = 200
    k = min([1, 2, 4, 8, 16], key=lambda n: abs(np.log2(.56*scale/n)))
    image = pygame.Surface((200*k, 200*k), pygame.SRCALPHA)
    pygame.draw.rect(image, "white", (100*k-3, 100*k-3, 6, 6))
    scene.levels = {k: image}
    surface = pygame.Surface((1224, 629))
    for angle in (0, .3, .67, 1., 1.3, 2., 2.9, -1., -2.):
        surface.fill("black")
        cam = Camera(1., -.7, angle, scale, *surface.get_size())
        scene.draw(surface, cam)
        x, y = np.nonzero(pygame.surfarray.array_red(surface) > 120)
        np.testing.assert_allclose((x.mean()+.5, y.mean()+.5), world_to_screen(cam, 0, 0), atol=1)


@pytest.mark.parametrize("finish", [False, True])
def test_off_and_finish_identical(scene, track, finish):
    params = CarParams()
    cores = [RaceEnvCore(track, params, 1, EnvConfig()) for _ in range(2)]
    art = TrackArt(track)
    surface = pygame.Surface((480, 320))
    for core in cores:
        start(core, s=track.L-1 if finish else scene.bend.start-22,
              e_lat=0 if finish else 5.8, dpsi=0 if finish else .55, vx=18.)
        if finish:
            # A reset away from the line normally starts an untimed out lap.
            times = core.session.lap_T.copy()
            times[0, 0] = 0.
            core.session = replace(core.session, timed=np.array([True]), lap_T=times,
                                   steps=np.array([50000]))
    for _ in range(6):
        sess = cores[1].session
        car = sess.state[0]
        cam = Camera(car[st.X], car[st.Y], 0, 5, *surface.get_size())
        for enabled in (False, True):
            art.forest = scene if enabled else None
            draw_frame(surface, art, sess, cam, params=params, smooth=True)
            if not enabled:
                plain = frame_array(surface)
        if not finish:
            assert not np.array_equal(plain, frame_array(surface))
        results = [c.step(np.zeros((1, 2)), autoreset=False) for c in cores]
        np.testing.assert_equal(*results)
        for field in fields(sess):
            np.testing.assert_equal(*(getattr(c.session, field.name) for c in cores))
        if finish and np.isfinite(results[0][-1]["lap_time"][0]):
            return
        if not finish and results[0][2][0]:
            return
    pytest.fail("expected crossing")


def test_ground_at_edge_and_rail(scene):
    from racing.render.ground import GRAVEL, ROAD, OBJECT, TURF

    np.testing.assert_array_equal(scene.ground.sample(np.full(4, 30.), np.array([0., 6.6, 9., 11.8])),
                                  [ROAD, GRAVEL, TURF, OBJECT])

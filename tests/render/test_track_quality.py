"""Recompute with .venv/Scripts/python.exe -m pytest -qs tests/render/test_track_quality.py."""

import math

import numpy as np
import pygame
import pytest

from racing.render.camera import HEADING_UP, NORTH_UP, Camera, target_phi, world_to_screen
from racing.render.draw import TrackArt, draw_track
from racing.track import technical


@pytest.fixture
def art():
    return TrackArt(technical())


def render(art, cam, smooth=True, clip=True):
    surface = pygame.Surface((cam.W, cam.H))
    surface.fill(art.cfg.background)
    draw_track(surface, art, cam, clip=clip, smooth=smooth)
    return pygame.surfarray.array3d(surface)


def reference(art, cam):
    # Technical's first straight runs east. Sample signed distances at 8x
    # subpixel centres in a fixed ROI entirely inside that straight.
    x = (np.arange(cam.W * 8) + .5) / 8 - cam.W / 2
    y = (np.arange(cam.H * 8) + .5) / 8 - cam.H / 2
    dist = ((cam.cy - art.left[0][0, 1]) * cam.scale
            + math.sin(cam.phi) * x[:, None] - math.cos(cam.phi) * y)
    c = art.cfg
    rgb = np.where(dist[..., None] > 0, c.background, c.asphalt)
    rgb[abs(dist) <= c.edge_width_px / 2] = c.edge
    return rgb.reshape(cam.W, 8, cam.H, 8, 3).mean(axis=(1, 3))


def error(frames, ref):
    return np.abs(np.diff(np.asarray(frames, float), axis=0) - np.diff(ref, axis=0)).mean()


def test_motion(art):
    cams = [Camera(40, 6 + (i - 15.5) * .05, .5, 10, 64, 64) for i in range(32)]
    ref = np.array([reference(art, cam) for cam in cams])
    assert error(ref, ref) == 0
    legacy = np.array([render(art, cam, False) for cam in cams])
    frames = np.array([render(art, cam) for cam in cams])
    baseline = error(legacy, ref)
    print("Technical E (legacy, smooth)", baseline, error(frames, ref))
    assert baseline == pytest.approx(4.09472, abs=.01)  # 4953d93
    assert error(frames, ref) < baseline
    assert np.abs(frames - ref).mean() < np.abs(legacy - ref).mean()
    assert np.any((frames[..., 0] > art.cfg.asphalt[0]) & (frames[..., 0] < art.cfg.edge[0]))


@pytest.mark.parametrize("index", [0, 1])
def test_mark_width(art, index):
    c = art.cfg
    cam = Camera(*art.mark_mid[index], 0, 10, 64, 64)
    line = render(art, cam)[:, 32, 0].astype(float)
    color = c.minisector if index else c.start_line
    width = c.minisector_width_px if index else c.start_line_width_px
    coverage = (line - c.asphalt[0]) / (color[0] - c.asphalt[0])
    assert coverage.sum() == pytest.approx(width, abs=.1)


@pytest.mark.parametrize("index", [1, 4], ids=["straight", "bend"])
@pytest.mark.parametrize("mode", [NORTH_UP, HEADING_UP])
@pytest.mark.parametrize("zoom", [1, 4])
def test_minisector_meets_edges(art, monkeypatch, index, mode, zoom):
    marks = art.marks.copy()
    right, left = marks[index]
    dx, dy = left - right
    phi = target_phi(mode, math.atan2(-dx, dy))
    scale = 5 * zoom
    center = art.mark_mid[index] + np.array([.25, .375]) / scale
    cam = Camera(*center, phi, scale, 300, 300, mode, zoom)
    pixels = render(art, cam)
    np.testing.assert_array_equal(art.marks, marks)
    monkeypatch.setattr(art, "visible_marks", lambda cam: [])
    bare = render(art, cam)

    # Opaque white pixels and the exterior must survive at both ends.
    changed = np.any(pixels != bare, axis=2)
    protected = np.all(bare == art.cfg.edge, axis=2) | np.all(bare == art.cfg.background, axis=2)
    assert not np.any(changed & protected)

    # Follow the stroke through pixel centres, including the last asphalt
    # pixel next to each AA fringe. A gap would expose untouched asphalt.
    a, b = np.column_stack(world_to_screen(cam, *marks[index].T)) - .5
    length = np.linalg.norm(b - a)
    direction = (b - a) / length
    samples = a + np.arange(0, length, .25)[:, None] * direction
    x, y = np.rint(samples).astype(int).T
    assert np.all(changed[x, y] | np.any(bare[x, y] != art.cfg.asphalt, axis=1))

    # Compare colour and width away from the endpoints with the original stroke.
    expected = pygame.surfarray.make_surface(bare)
    pygame.draw.aaline(expected, art.cfg.minisector, a, b)
    np.testing.assert_allclose(pixels[140:160, 140:160],
                               pygame.surfarray.array3d(expected)[140:160, 140:160], atol=1)


def test_edge_join(art):
    c = art.cfg
    cam = Camera(*art.left[1][0], 0, 10, 64, 64)
    pixels = render(art, cam)
    assert np.all(pixels[:, 31:33] == c.edge)


def test_clip_and_resize(art):
    # Local AA needs no size-dependent scratch surface.
    for phi in (0, .73):
        first = None
        for w, h in ((1600, 900), (1280, 720), (1600, 900)):
            cam = Camera(*art.mark_mid[1], phi, 6, w, h)
            pixels = render(art, cam)
            assert np.array_equal(pixels, render(art, cam, clip=False))
            if first is None:
                first = pixels
            elif w == 1600:
                assert np.array_equal(pixels, first)

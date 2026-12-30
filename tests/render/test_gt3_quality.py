r"""Recompute D1 with .venv\Scripts\python.exe -m pytest -qs tests/render/test_gt3_quality.py"""
import math
from pathlib import Path

import numpy as np
import pygame
import pytest

from racing.physics import CarParams, state as st
from racing.render import gt3
from racing.render.camera import Camera
from racing.render.config import RenderConfig

P = CarParams()
BODY = pygame.image.load(Path(gt3.__file__).with_name("assets") / "gt3.png")
LENGTH = RenderConfig().body_length


def draw(sprite, n, length, heading, smooth=True, shift=(0, 0), brake=False, headlights=False):
    cam = Camera(0, 0, 0.3, length / LENGTH, n, n)
    state = np.zeros((1, 21))
    state[0, st.PSI] = cam.phi + math.radians(heading)
    c, s = math.cos(cam.phi), math.sin(cam.phi)
    dx, dy = shift
    state[0, st.X] = (c * dx + s * dy) / cam.scale
    state[0, st.Y] = (s * dx - c * dy) / cam.scale
    surface = pygame.Surface((n, n), pygame.SRCALPHA)
    assert sprite.draw(surface, cam, state, P, length, [brake], smooth=smooth, headlights=headlights)
    return surface


@pytest.mark.parametrize("smooth", [False, True])
@pytest.mark.parametrize("heading", [0, 90, 137])
def test_headlights_on_body(smooth, heading):
    sprite = gt3.GT3()
    def frame(on, brake):
        return rgb(draw(sprite, 240, 180, heading, smooth, brake=brake, headlights=on))

    off, on = frame(False, False), frame(True, False)
    braking = frame(True, True)
    angle = math.radians(heading)
    x, y = np.ogrid[-120:120, -120:120]
    forward = x * math.cos(angle) - y * math.sin(angle)
    lateral = x * math.sin(angle) + y * math.cos(angle)
    for side in (-1, 1):
        lens = (forward > 45) & (lateral * side > 15)
        assert (on[lens, 2] - off[lens, 2]).max() > 100
    np.testing.assert_array_equal(on[forward > 0], braking[forward > 0])
    np.testing.assert_array_equal(braking[forward < 0], frame(False, True)[forward < 0])


def reference(source, n, length, heading):
    # Inverse-map fixed 8x sample centres directly into the original PNG.
    w, h = source.shape
    axis = ((np.arange(n * 8, dtype=np.float32) + .5) / 8 - n / 2) * (h / length)
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    x, y = axis[:, None], axis[None, :]
    u = np.floor(w / 2 + s * x + c * y).astype(np.int32)
    v = np.floor(h / 2 + h * (P.a - P.b) / (2 * LENGTH) - c * x + s * y).astype(np.int32)
    outside = (u < 0) | (u >= w) | (v < 0) | (v >= h)
    pixels = source[u.clip(0, w - 1), v.clip(0, h - 1)]
    pixels[outside] = 0
    tile = pygame.Surface((8 * n, 8 * n), pygame.SRCALPHA)
    pygame.surfarray.blit_array(tile, pixels)
    return pygame.transform.smoothscale(tile, (n, n))


def centroid(surface):
    mask = pygame.surfarray.array_alpha(surface).astype(float)
    return np.array([np.arange(len(mask)) @ mask.sum(axis=i) for i in (1, 0)]) / mask.sum()


def body_only():
    sprite = gt3.GT3()
    assert sprite.load()
    sprite.images = [BODY.premul_alpha()]
    return sprite


def rgb(surface):
    return pygame.surfarray.array3d(surface).astype(np.float32)


def errors(frames):
    # Differencing the residual gives exactly delta F - delta R.
    residual = frames - frames[:, :1]
    axes = (0, 2, 3, 4)
    return np.abs(np.diff(residual, axis=0)).mean(axis=axes), np.abs(residual).mean(axis=axes)


# Legacy E at 4953d93, in RGB units over the fixed square for each series.
# Legacy rasterizer measured against the black-tail ApexRL livery.
BASELINE = {20: 2.010489, 80: 4.943405, 160: 5.163775, None: 1.690155}


def test_d1():
    sprite = body_only()
    source = pygame.surfarray.array2d(BODY.premul_alpha())
    turns = []
    for size in (20, 80, 160, None):
        series = ([(size, a) for a in range(91)] if size else
                  [(79 + i / 4, 35) for i in range(9)])
        n = (size or 82) * 5 // 4 + 8
        frames = []
        pivot = []
        for length, angle in series:
            ref = reference(source, n, length, angle)
            old = draw(sprite, n, length, angle, False)
            new = draw(sprite, n, length, angle)
            pivot.append(np.linalg.norm(centroid(new) - centroid(ref)))
            frames.append([rgb(ref), rgb(old), rgb(new)])
        temporal, static = errors(np.array(frames))
        print(size or "zoom", "E", temporal, "static", static, "pivot", max(pivot))
        assert temporal[0] == 0
        assert temporal[1] == pytest.approx(BASELINE[size], rel=.05)
        assert temporal[2] < temporal[1]
        assert max(pivot) <= 1
        assert static[2] < static[1]
        if size:
            turns.append(temporal)

    mean = np.mean(turns, axis=0)
    print("turn mean", mean)
    assert mean[2] < mean[1]

@pytest.mark.parametrize("axis", [0, 1])
def test_half_steps(axis):
    sprite = body_only()
    frames = [draw(sprite, 120, 80, 35, shift=d * np.eye(2)[axis]) for d in (0, .5, 1)]
    positions = [centroid(frame)[axis] for frame in frames]
    np.testing.assert_allclose(np.diff(positions), .5, atol=.25)
    for a, b in zip(frames, frames[1:]):
        assert np.any(rgb(a) != rgb(b))


@pytest.mark.parametrize("level", [30, 60, 120])
def test_level_transition(level):
    sprite = body_only()
    n = 2 * level
    before, after = [draw(sprite, n, level + delta, 35) for delta in (-.001, .001)]
    assert np.linalg.norm(centroid(before) - centroid(after)) < .25
    assert np.abs(rgb(before) - rgb(after)).mean() < 2


def test_pause_brakes_edges_and_cache():
    sprite = gt3.GT3()
    off, paused, on, restored = [
        draw(sprite, 220, 160, 90, brake=b) for b in (False, False, True, False)
    ]
    for repeat in (paused, restored):
        np.testing.assert_array_equal(pygame.surfarray.array2d(off), pygame.surfarray.array2d(repeat))
    change = rgb(on) - rgb(off)
    for half in np.split(change[:, 150:], 2):
        assert half.sum() > 0
    np.testing.assert_array_equal(rgb(on)[:, :110], rgb(off)[:, :110])
    for frame in (off, on, draw(sprite, 220, 160, 35)):
        alpha = pygame.surfarray.array_alpha(frame)
        assert not alpha[[0, -1]].any() and not alpha[:, [0, -1]].any()
        assert not rgb(frame)[alpha == 0].any()
        assert ((alpha > 0) & (alpha < 255)).any()
    for length in range(600, 625):
        sprite.scaled(length, False)
    for length in (20, 50, 80):
        for brake in (False, True):
            draw(sprite, 120, length, 35, brake=brake)
            assert sprite.size == sum(im.get_pitch() * im.get_height() for im in sprite.cache.values())
            assert sprite.size <= 16 * 1024**2

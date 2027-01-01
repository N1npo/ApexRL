"""Backend selection and failure paths without a GL context or PPO weights."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pygame
import pytest

from racing.render import practice_output as output
from racing.render.gl_context import Context
from racing.render.practice import Software
from racing.render.tyre_marks import CAPACITY, GridMarks


def candidate():
    layout = SimpleNamespace(world=pygame.Rect(0, 39, 1224, 629))
    return SimpleNamespace(
        surface=pygame.Surface(output.SIZE),
        dashboard=SimpleNamespace(track_name="TECHNICAL", layout=layout),
        art=SimpleNamespace(forest=True),
        names=["A", "B"],
        gt3=True,
        bind=Mock(),
    )


@pytest.mark.parametrize("reason", ["fullscreen", "track", "layout", "view", "size", "forest", "solo"])
def test_unsupported_selection_stays_on_cpu(reason):
    v = candidate()
    if reason == "track":
        v.dashboard.track_name = "STADIUM"
    if reason == "layout":
        v.dashboard.layout = None
    if reason == "view":
        v.gt3 = False
    if reason == "size":
        v.surface = pygame.Surface((1280, 720))
    if reason == "forest":
        v.art.forest = None
    if reason == "solo":
        v.names.pop()
    mode = Mock()
    assert isinstance(output.open_output(v, reason == "fullscreen", mode), Software)
    mode.assert_not_called()
    v.bind.assert_not_called()
    assert "CPU" in v.notice


def test_missing_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "racing.render.practice_gl", None)
    mode = Mock()
    v = candidate()
    assert isinstance(output.open_output(v, False, mode), Software)
    mode.assert_not_called()


@pytest.mark.parametrize("failure", ["context", "driver", "shader", "texture", "swap"])
def test_partial_prepare_failure(monkeypatch, failure):
    v = candidate()
    factory = Mock()
    hardware = factory.return_value
    monkeypatch.setitem(sys.modules, "racing.render.practice_gl", SimpleNamespace(Hardware=factory))
    mode = Mock()
    if failure == "context":
        mode.side_effect = pygame.error("no context")
    else:
        hardware.prepare.side_effect = RuntimeError(failure)
    monkeypatch.setattr(pygame.display, "get_surface", lambda: None)
    cpu = Mock()
    monkeypatch.setattr(pygame.display, "set_mode", cpu)
    assert isinstance(output.open_output(v, False, mode), Software)
    hardware.close.assert_called_once()
    cpu.assert_called_once_with(output.SIZE, pygame.RESIZABLE)
    assert v.bind.call_args.args == (cpu.return_value,)


def test_no_display_does_not_retry(monkeypatch):
    v = candidate()
    monkeypatch.setattr(pygame.display, "get_surface", lambda: None)
    mode = Mock(side_effect=pygame.error("no display"))
    monkeypatch.setattr(pygame.display, "set_mode", mode)
    with pytest.raises(pygame.error):
        output.recover(v, "lost")
    mode.assert_called_once()
    v.bind.assert_not_called()


@pytest.mark.parametrize("lost", [True, False])
def test_context_ownership(lost):
    ctx = Context.__new__(Context)
    ctx.handle = 1
    ctx.lib = Mock()
    ctx.lib.wglGetCurrentContext.return_value = None if lost else 1
    ctx.programs = [2]
    ctx.textures = {"a": output_id()}
    ctx.UseProgram = Mock()
    ctx.DeleteProgram = Mock()
    ctx.DeleteTextures = Mock()
    ctx.close()
    ctx.close()
    assert ctx.DeleteTextures.call_count == ctx.DeleteProgram.call_count == int(not lost)
    assert not ctx.programs and not ctx.textures


def output_id():
    from ctypes import c_uint

    return c_uint(7)


def test_strip_fade_group_wrap_and_width():
    pytest.importorskip("cv2")
    from racing.physics import CarParams
    from racing.render.camera import Camera
    from racing.render.practice_gl import strips

    marks = GridMarks(SimpleNamespace(sessions=[None, None], params=CarParams()))
    for row in marks.rows:
        row.count, row.head = 2, 1
        row.segments[:, [CAPACITY - 1, 0]] = 0
        row.segments[0, -1] = [0, 0, 1, 0, 1]
        row.segments[0, 0] = [1, 0, 2, 0, 1]
        row.times[[-1, 0]] = 0
    for scale in (4, 16, 64):
        cam = Camera(0, 0, 0, scale, 1224, 629)
        for age, weight in ((0, 1), (90, 1), (105, 0.5), (120, 0), (121, 0)):
            marks.rows[0].now = age
            data = np.vstack(list(strips(marks, cam, 0.3)))
            assert len(data) == 8
            np.testing.assert_allclose(data[:, 5], weight)
            assert np.ptp(data[:, 1]) * scale == pytest.approx(0.3 * scale + 1)
        marks.groups[1] = 1
        assert len(np.vstack(list(strips(marks, cam, 0.3)))) == 16
        marks.groups[1] = 0
    marks.clear()
    assert not list(strips(marks, cam, 0.3))


def test_changed_regions_include_erase():
    pytest.importorskip("cv2")
    from racing.render.practice_gl import REGIONS, Hardware

    surface = pygame.Surface(output.SIZE, pygame.SRCALPHA)
    hardware = Hardware()
    hardware.gl = Mock()
    hardware.gl.textures = {("hud", i): i for i in range(len(REGIONS))}
    hardware.shadow = [np.zeros((h, w), np.int32) for _, _, w, h in REGIONS]
    for colour, expected in [(0, 0), ("red", 40), ("red", 0), (0, 40)]:
        surface.fill(colour, (701, 460, 5, 2))
        hardware.overlay(surface)
        assert hardware.stats["bytes"] == expected
    assert hardware.gl.TexSubImage2D.call_count == 2

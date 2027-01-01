import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pygame
import pytest

from racing.env import EnvConfig
from racing.physics import CarParams, state as st
from racing.practice import Practice
from racing.render.audio import EngineAudio
from racing.render.devices import InputDevices
from racing.render.practice import PracticeViewer
from racing.render.tyre_marks import CAPACITY, LIFETIME
from racing.track import circle


def key(code):
    return pygame.event.Event(pygame.KEYDOWN, key=code)


def viewer(driver=False):
    pygame.font.init()
    policies = [lambda obs: np.array([[0, .5]])] * 4
    if driver:
        policies[2] = None
    race = Practice(circle(), CarParams(), policies, [EnvConfig()] * 4)
    return PracticeViewer(race, ["run · best.zip"] * 4, pygame.Surface((1280, 720)),
                          InputDevices(use_pad=False), "circle")


@pytest.mark.parametrize("driver", [False, True])
def test_focus(driver):
    v = viewer(driver)
    r = v.race
    v.audio = EngineAudio(r.params, .3, .7)
    v.audio.output = Mock()
    assert v.audio.volume == .3 and v.audio.tyre_volume == .7
    r.sessions[3] = replace(r.sessions[3], best_lap=np.array([65.]))
    assert r.standings()[0][0] == 3
    v.dashboard.reset = Mock(wraps=v.dashboard.reset)
    v.audio.update = Mock(wraps=v.audio.update)
    for i in [3, 0, 2, 1]:
        v.frame(.05, [key(pygame.K_1 + i)])
        assert v.focus == (2 if driver else i)
        np.testing.assert_equal(v.audio.update.call_args.args[2], r.state[v.focus])
    assert v.dashboard.reset.call_count == (0 if driver else 4)
    v.frame(.05, [key(pygame.K_p)])
    assert v.audio.output.publish.call_args.args[2]
    gen = v.audio.generation
    v.frame(.05, [key(pygame.K_RETURN)])
    assert r.steps == 0 and v.audio.generation == gen + 1


def test_marks():
    v = viewer(True)
    race = v.race
    for marks in v.marks.rows:
        for i in range(2):
            marks.sample(race.state, i, np.ones(4))
        assert marks.count == 1 and len(marks.times) == CAPACITY
    race.steps = 2000
    race.restore(2)
    race.state[:, st.VX] = 25.
    race.state[:, st.KAPPA] = 2.
    v.marks.sample(race)
    assert [m.count for m in v.marks.rows] == [2, 2, 1, 2]
    race.reasons[0] = "stop"
    race.steps += LIFETIME * 1000
    v.marks.sample(race)
    assert v.marks.rows[0].count == 0
    v.frame(.01, [key(pygame.K_RETURN)])
    assert all(not m.count for m in v.marks.rows)


def test_outline_without_floating_labels(monkeypatch):
    from racing.render import draw

    v = viewer()
    draw_number = Mock(wraps=draw._number)
    monkeypatch.setattr(draw, "_number", draw_number)
    for gt3 in (True, False):
        for night in (False, True):
            v.gt3 = gt3
            v.night = v.headlights = night
            for offsets in ([0, 0, 0, 0], [0, 7, -7, 14]):
                v.race.state[:, st.X] = 50 + np.array(offsets)
                draw_number.reset_mock()
                v.frame(0, [])
                assert draw_number.call_count == 4
                assert all(call.args[0] is not v.dashboard.world for call in draw_number.call_args_list)
                x, y = draw.world_to_screen(v.camera, 50., 0.)
                area = pygame.Rect(0, 0, 64, 80)
                area.center = round(x), round(y)
                pixels = pygame.surfarray.array3d(v.dashboard.world.subsurface(area))
                color = pygame.Color(draw.PRACTICE_COLORS[0])[:3]
                assert (pixels == color).all(axis=2).sum() > 25


@pytest.mark.parametrize("driver", [False, True])
def test_practice_update_order(monkeypatch, driver):
    v = viewer(driver)
    v.audio = Mock()
    calls = []

    def trace(obj, name):
        original = getattr(obj, name)

        def invoke(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(obj, name, invoke)

    for owner, name in [(v.inputs, "handle"), (v.race, "frame"), (v.marks, "sample"),
                        (v.dashboard, "sample"), (v, "table"), (v.audio, "update")]:
        trace(owner, name)
    v.frame(.05, [])
    assert calls == ["handle", "frame", "sample", "sample", "table", "update"]
    assert v.race.steps == 50


@pytest.mark.parametrize("stage", ["draw", "present", "mode"])
def test_failed_output_keeps_race_once(monkeypatch, stage):
    v = viewer(True)
    v.audio = Mock()
    v.race.sessions[1] = replace(v.race.sessions[1], best_lap=np.array([65.]))
    original = v.race
    fake = v.output = Mock()
    monkeypatch.setattr(pygame.display, "get_window_size", lambda: (1280, 720))
    monkeypatch.setattr(pygame.display, "set_mode", lambda size, flags: pygame.Surface(size))
    monkeypatch.setattr(pygame.display, "flip", Mock())
    if stage != "mode":
        getattr(fake, stage).side_effect = RuntimeError("lost")
    v.frame(.05, [key(pygame.K_p)] if stage == "mode" else [])
    v.present()
    if stage == "mode":
        v.fallback("mode")
    fake.close.assert_called_once()
    state = v.race.state.copy()
    history = [m.head for m in v.marks.rows]
    v.output.draw(v)
    np.testing.assert_array_equal(state, v.race.state)
    assert history == [m.head for m in v.marks.rows]
    assert v.race is original and v.race.steps == (0 if stage == "mode" else 50)
    assert v.race.sessions[1].best_lap[0] == 65 and v.focus == 2
    v.audio.update.assert_called_once()


def test_incompatible_track_does_not_open_gl():
    v = viewer()
    mode = Mock()
    v.enable_gl(mode=mode)
    mode.assert_not_called()
    assert v.notice.startswith("CPU")


@pytest.mark.parametrize("event", [pygame.VIDEORESIZE, pygame.WINDOWDISPLAYCHANGED, pygame.KEYDOWN])
def test_gl_mode_change_keeps_telemetry(monkeypatch, event):
    v = viewer()
    v.frame(.05, [])
    telemetry = v.dashboard.telemetry
    fake = v.output = Mock()
    size = (1280, 720)
    restored = pygame.Surface(size)
    mode = Mock(return_value=restored)
    monkeypatch.setattr(pygame.display, "get_window_size", lambda: size)
    monkeypatch.setattr(pygame.display, "set_mode", mode)
    action = key(pygame.K_v) if event == pygame.KEYDOWN else pygame.event.Event(event)
    v.frame(.05, [action])
    v.frame(.05, [])
    fake.close.assert_called_once()
    mode.assert_called_once()
    assert v.dashboard.surface is restored and v.dashboard.telemetry is telemetry
    assert v.gt3 == (event != pygame.KEYDOWN)
    assert v.race.steps == 150


@pytest.mark.parametrize("size", [(1600, 900), (800, 500)])
@pytest.mark.parametrize("notice", ["OpenGL", "CPU · режим окна или вида", "CPU · нет зависимости", "CPU · ошибка OpenGL"])
def test_backend_notice_right(size, notice):
    v = viewer()
    v.bind(pygame.Surface(size))
    v.frame(0, [])
    v.hud = replace(v.hud, flags=("OFF TRACK", "INVALID", "PAUSED"))
    v.output.draw(v)
    before = pygame.surfarray.array3d(v.surface)
    v.notice = notice
    v.output.draw(v)
    after = pygame.surfarray.array3d(v.surface)
    xs, ys = np.where(np.any(before != after, axis=2))
    assert len(xs) > 0
    if v.dashboard.layout is not None:
        world = v.dashboard.layout.world
        assert xs.min() > world.centerx
        assert xs.max() < world.right
        assert ys.min() >= world.top
        assert ys.max() < world.top + 40
    else:
        minimap = pygame.Rect(v.art.minimap(*size).rect)
        assert xs.min() > size[0] // 2
        assert xs.max() < size[0]
        assert ys.min() >= minimap.bottom
        assert ys.max() < minimap.bottom + 40

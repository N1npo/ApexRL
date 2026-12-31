from unittest.mock import patch

import numpy as np
import pygame
import pytest

from racing.physics import make_controls
from racing.physics.abs import AbsState
from racing.render.dashboard import Dashboard
from racing.render.devices import Action, Command
from racing.sim import advance, make_session
from racing.track import circle
from tests.render.test_app import P, Script, _app


@pytest.mark.parametrize("russian", [False, True])
@pytest.mark.parametrize("size", [(640, 360), (1600, 900)])
def test_two_assists_and_zero_steps(monkeypatch, russian, size):
    from racing.render import language
    from racing.render.assist import Assistance

    monkeypatch.setattr(language, "russian", russian)
    pygame.font.init()
    track = circle()
    driver = _app(track, Script(throttle=.8, brake=1.), make_session(track, P, 0., 0., 0., 30.))
    driver.surface = pygame.Surface(size)
    driver.night = russian
    with patch("racing.render.app.correct", return_value=Assistance(.8, .2, elapsed=.15)):
        for _ in range(3):
            driver.frame()
            if driver.abs_state.active:
                break
    assert (driver.hud.abs_icon, driver.hud.esp) == ("amber", "grey")
    sample = driver.abs_state
    driver.wall_clock = lambda: driver._last
    driver.frame()
    assert driver.last_k == 0 and driver.abs_state == sample
    assert driver.hud.requested_brake == 1.
    if driver.dashboard.telemetry is not None:
        assert driver.dashboard.telemetry.data[-1, 3] == driver.hud.brake


def test_manual_abs_lifecycle_and_lights():
    pygame.font.init()
    inputs, track = Script(brake=1.), circle()
    driver = _app(track, inputs, make_session(track, P, 0., 0., 0., 30.))
    for _ in range(6):
        driver.frame()
        if driver.abs_state.active:
            break
    assert driver.hud.abs_icon == "amber" and driver.hud.brake < driver.hud.requested_brake == 1.
    history = driver.abs_state
    inputs.press(Action.PAUSE, Action.LIGHTS)
    driver.frame()
    assert driver.hud.abs_icon == "grey" and driver.abs_state == history
    inputs.press(Action.PAUSE)
    q = (4340., 4340., 2660., 2660.)
    driver.night = True
    for applied, expected in [((2170., *q[1:]), .845), ((0.,)*4, 0.)]:
        sample = AbsState(q, applied, duration=1)
        with patch("racing.render.app.advance_with_abs", return_value=(driver.session, None, sample)), \
                patch("racing.render.app.draw_frame") as draw:
            driver.frame()
            assert driver.hud.brake == pytest.approx(expected)
            assert draw.call_args.kwargs["brakes"][0] == 1.
            assert draw.call_args.kwargs["night"]
    before = driver.session
    inputs.press(Action.ASSIST)
    driver.frame()
    assert driver.hud.abs_icon == "hidden" and driver.hud.brake == 1.
    direct, _ = advance(track, P, before, make_controls(1, brake=1.), driver.last_k)
    assert driver.session.state.tobytes() == direct.state.tobytes()
    inputs.press(Action.ASSIST, Action.GEAR)
    driver.frame()
    assert not driver.abs_state.active
    inputs.cmd = Command(0., 0., 0.)
    driver.frame()
    assert driver.brakes[0] == driver.hud.brake == driver.hud.requested_brake == 0.
    assert driver.hud.abs_icon == "grey"
    for action in (Action.RECOVER, Action.RESTART):
        driver.abs_state = history
        inputs.press(action, Action.PAUSE_ON)
        driver.frame()
        assert driver.abs_state == AbsState()


def test_brake_request_marker():
    pygame.font.init()
    surface = pygame.Surface((1600, 900))
    panel = Dashboard(surface, 1., "circle")
    rect = panel.layout.inputs
    panel.instruments.draw_inputs(surface, rect, 0., 0., .845)
    before = pygame.surfarray.array3d(surface.subsurface(rect))
    surface.fill('black')
    panel.instruments.draw_inputs(surface, rect, 0., 0., .845, brake_request=1.)
    after = pygame.surfarray.array3d(surface.subsurface(rect))
    x = round(.91 * rect.w)
    assert (before[x, round(.16 * rect.h)+1] != after[x, round(.16 * rect.h)+1]).any()
    assert np.array_equal(before[:int(.83 * rect.w)], after[:int(.83 * rect.w)])


@pytest.mark.parametrize("size", [(640, 360), (1000, 600), (1600, 900)])
def test_independent_icons(size):
    pygame.font.init()
    s = pygame.Surface(size)
    dash = Dashboard(s, 1., "circle")

    def pixels(lights, esp, brakes):
        s.fill("black")
        dash.draw_headlights(lights, esp, brakes)
        return pygame.surfarray.array3d(s)

    base = pixels(True, "grey", "grey")
    a = (base != pixels(True, "grey", "amber")).any(axis=2)
    e = (base != pixels(True, "amber", "grey")).any(axis=2)
    h = (base != pixels(False, "grey", "grey")).any(axis=2)
    assert a.sum() > 40 and not (a & (e | h)).any()
    assert np.array_equal(base[h], pixels(True, "hidden", "hidden")[h])
    assert np.array_equal(base[h], pixels(True, None, None)[h])
    assert [AbsState(duration=i).amber for i in (0, 1, 125, 126, 250, 251)] == [
        False, True, True, False, False, True]

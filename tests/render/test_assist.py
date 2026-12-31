import math

import numpy as np
import pygame
import pytest

from racing.physics import CarParams, state as st
from racing.render.config import DriveConfig
from racing.render.controls import delta_cap
from scripts.bench_assist import metrics

P = CarParams()
CFG = DriveConfig()


def test_stability_metrics():
    rows = [(0., 20., 2., .7, .7, .2, False),
            (.2, 20., 0., .1, 0., 0., False), (.71, 20., 0., 0., 0., 0., False)]
    result = metrics(rows, .1)
    assert result["recovery"] == pytest.approx(.1)
    assert result["yaw"] == .7 and result["beta"] == math.atan2(2, 20)
    assert metrics(rows[:2], .1)["recovery"] == 5
    for vx, reason in [(0, "stop"), (-8, "spin")]:
        result = metrics(rows + [(1., vx, 0., 0., 0., 0., True)], .1)
        assert result[reason] == result["off"] == 1 and result["recovery"] == 5


def state(sign=1):
    car = np.zeros(st.STATE_DIM)
    car[st.GEAR] = st.GEAR_D
    car[st.VX] = 24
    car[st.VY] = -sign*2
    car[st.R] = sign*1.1
    car[st.ALPHA] = np.array([.08, .08, .13, .14])*sign
    car[st.KAPPA] = [0, 0, .16, .15]
    return car


def tick(car, previous=None, base=0., gas=.8):
    from racing.render.assist import Assistance, correct
    return correct(car, P, CFG, base, gas, .02, previous or Assistance())


@pytest.mark.parametrize("sign", [-1, 1])
def test_oversteer_and_driver_priority(sign):
    car = state(sign)
    original = car.copy()
    a = tick(car)
    for _ in range(10):
        a = tick(car, a)
        assert 0 <= a.throttle <= .8 and abs(a.delta) <= delta_cap(25, P, CFG)
    assert a.reason == "oversteer" and a.throttle < .8 and a.delta*sign < 0
    assert tick(car, a, gas=0).throttle == 0
    cap = delta_cap(24.1, P, CFG)
    assert tick(car, base=-sign*cap, gas=0).delta == -sign*cap
    np.testing.assert_array_equal(car, original)
    opposite = tick(state(-sign), a)
    assert abs(opposite.delta) < abs(a.delta)
    for _ in range(30):
        opposite = tick(state(-sign), opposite)
    assert opposite.delta*sign > 0
    for _ in range(100):
        last = opposite
        opposite = tick(state(0), last)
        assert abs(opposite.delta) <= abs(last.delta) and opposite.throttle >= last.throttle
    assert not opposite.active and opposite.throttle == .8 and opposite.delta == 0


def test_front_push_and_wheelspin():
    car = state(0)
    car[st.ALPHA] = [.18, .16, .02, .02]
    a = None
    for _ in range(12):
        a = tick(car, a, .12)
    assert a.reason == "understeer" and a.delta == .12 and a.throttle < .8
    car[st.ALPHA] = [0., 0., .08, .08]
    car[st.KAPPA] = [0, 0, -.4, -.4]
    assert not tick(car).active
    car[st.KAPPA] = [0, 0, .4, .4]
    assert tick(car).reason == "traction"
    car[st.ALPHA] = [0., 0., .25, 0.]
    car[st.KAPPA] = [0, 0, .8, 0.]
    assert not tick(car).active


@pytest.mark.parametrize("vx,gear", [(0, 1), (3, 1), (-10, 1), (20, -1)])
def test_low_speed_and_reverse_clear_memory(vx, gear):
    car = state()
    old = tick(car)
    car[st.VX], car[st.GEAR] = vx, gear
    assert not tick(car, old).active


def test_flash_phase_and_saturation():
    from racing.render.assist import Assistance

    sample = tick(state())
    assert sample.amber
    flags = []
    for i in range(30):
        sample = Assistance(.8, .5, elapsed=i/60)
        flags.append(sample.amber)
    assert flags == ([True]*8 + [False]*7)*2
    assert not Assistance(1., 1., .2, .2, reason="oversteer").amber
    assert Assistance(0., 0., .2, .1).amber


@pytest.mark.parametrize("size", [(640, 360), (1000, 600), (1600, 900)])
def test_indicator_cells(size):
    from racing.render.dashboard import Dashboard

    screen = pygame.Surface(size)
    dash = Dashboard(screen, 1., "circle")

    def pixels(lights, esp):
        screen.fill((0, 0, 0))
        dash.draw_headlights(lights, esp)
        return pygame.surfarray.array3d(screen)

    grey = pixels(True, "grey")
    amber = pixels(True, "amber")
    blank = pixels(True, "hidden")
    lights = (amber != pixels(False, "amber")).any(axis=2)
    icon = (grey != blank).any(axis=2) | (amber != blank).any(axis=2)
    assert icon.sum() > 60 and lights.sum() > 40 and not (icon & lights).any()
    assert (amber[icon, 0] > 220).sum() > 25
    assert np.array_equal(amber[lights], grey[lights])
    assert np.array_equal(blank[lights], pixels(True, None)[lights])


def test_applied_controls_and_request():
    from racing.render.dashboard import Dashboard
    from racing.sim import make_session
    from racing.track import circle

    pygame.font.init()
    surface = pygame.Surface((1600, 900))
    panel = Dashboard(surface, 1., "circle")
    panel.sample(make_session(circle(), P, 0., 0., 0., 20.), P, 0, .3, -.02, .5, 0.)
    assert tuple(panel.telemetry.data[-1, 2:]) == (.5, 0., .3)
    assert panel.readings.delta == -.02
    rect = panel.layout.inputs
    panel.instruments.draw_inputs(surface, rect, .3, .5, 0.)
    before = pygame.surfarray.array3d(surface.subsurface(rect))
    panel.instruments.draw_inputs(surface, rect, .3, .5, 0., request=.8)
    after = pygame.surfarray.array3d(surface.subsurface(rect))
    x = round(.78*rect.w)
    marker = round(.16*rect.h) + round(.76*rect.h) - 1 - round(.8*(round(.76*rect.h)-2))
    assert (before[x, marker] != after[x, marker]).any()


def test_manual_active_pause_resume_toggle_and_reset():
    from racing.render.devices import Action
    from racing.sim import make_session
    from racing.track import circle
    from tests.render.test_app import Script, _app

    pygame.font.init()
    track = circle()
    inputs = Script(throttle=1., x=.7)
    driver = _app(track, inputs, make_session(track, P, 0., 0., 0., 22.))
    for _ in range(60):
        driver.frame()
        if driver.assistance.active:
            break
    assert driver.hud.esp == "amber" and driver.hud.throttle < driver.hud.requested_throttle
    sample = driver.assistance
    inputs.press(Action.PAUSE_ON)
    driver.surface = pygame.Surface((1280, 720))
    driver.frame()
    assert driver.assistance == sample and driver.hud.esp == "grey"
    assert driver.dashboard.readings.throttle == sample.throttle
    inputs.press(Action.PAUSE, Action.ASSIST)
    driver.frame()
    assert driver.hud.esp == "hidden" and driver.hud.throttle == 1.
    assert driver.delta == driver.u*P.delta_max
    inputs.press(Action.ASSIST, Action.GEAR)
    driver.frame()
    assert not driver.assistance.active
    inputs.press(Action.RESTART)
    driver.frame()
    assert not driver.assistance.enabled and driver.hud.esp == "grey"

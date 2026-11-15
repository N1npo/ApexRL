"""Stick curve, steering rate limit, steering cap and keyboard ramps (spec manual-driving, design D9)."""

import pytest

from racing.physics import CarParams
from racing.render.config import DriveConfig
from racing.render.controls import delta_cap, kb_steer, pedal_ramp, rate_limit, steer_angle, stick_curve

CFG = DriveConfig()
P = CarParams()


def test_stick_curve():
    assert stick_curve(0.05, CFG) == 0.0
    assert stick_curve(0.08, CFG) == 0.0
    assert stick_curve(0.5, CFG) == pytest.approx(0.244, abs=1e-3)
    assert stick_curve(1.0, CFG) == pytest.approx(1.0, abs=1e-9)
    assert stick_curve(-0.5, CFG) == pytest.approx(-stick_curve(0.5, CFG))
    assert stick_curve(-1.0, CFG) == pytest.approx(-1.0, abs=1e-9)


def test_steering_rate_limit():
    assert rate_limit(0.0, 1.0, 0.1, CFG.steer_rate) == pytest.approx(0.30, abs=1e-9)
    u = 0.0
    for _ in range(4):
        u = rate_limit(u, 1.0, 0.1, CFG.steer_rate)
    assert u == 1.0
    assert rate_limit(0.4, 1.0, 0.0, CFG.steer_rate) == 0.4          # paused: dt = 0


@pytest.mark.parametrize("v, expected, tol", [(0.0, 0.40, 1e-12), (10.0, 0.40, 1e-12), (30.0, 0.178, 0.002), (50.0, 0.147, 0.002)])
def test_steering_cap(v, expected, tol):
    assert delta_cap(v, P, CFG) == pytest.approx(expected, abs=tol)
    assert steer_angle(1.0, v, P, True, CFG) == pytest.approx(expected, abs=tol)


def test_no_assist():
    assert steer_angle(1.0, 50.0, P, False, CFG) == pytest.approx(P.delta_max)
    assert steer_angle(-0.5, 50.0, P, True, CFG) == pytest.approx(-0.5 * delta_cap(50.0, P, CFG))


def test_keyboard_pedals():
    assert pedal_ramp(0.0, True, 0.075, CFG) == pytest.approx(0.5, abs=1e-9)
    v = pedal_ramp(0.0, True, 0.2, CFG)
    assert v == 1.0
    assert pedal_ramp(v, False, 0.15, CFG) == pytest.approx(0.0, abs=1e-12)


def test_keyboard_steering():
    x = kb_steer(0.0, True, False, 0.4, CFG)
    assert x == 1.0
    assert kb_steer(x, False, False, 0.1, CFG) == pytest.approx(0.5, abs=1e-9)
    assert kb_steer(0.0, False, True, 0.2, CFG) == pytest.approx(-0.5, abs=1e-9)
    assert kb_steer(0.6, True, True, 0.1, CFG) == pytest.approx(0.1, abs=1e-9)      # both keys: back to centre
    assert kb_steer(-0.6, True, True, 0.1, CFG) == pytest.approx(-0.1, abs=1e-9)

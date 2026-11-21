"""Reference lap time and the success criterion (spec rl-training, design D9)."""

import math

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.env import EnvConfig, EvalResult, max_speed  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.track import circle, technical  # noqa: E402
from racing.train.reference import is_success, reference_lap_time  # noqa: E402


def test_circle_reference_matches_formula():
    R = 50.0
    params, cfg = CarParams(), EnvConfig()
    v = math.sqrt(cfg.a_ref * R)
    assert v < max_speed(params)            # the profile is not capped by v_max
    expected = 2.0 * math.pi * R / v
    t = reference_lap_time(circle(R=R), params, cfg)
    assert t == pytest.approx(expected, rel=1e-3)


def test_technical_reference_is_plausible():
    t = reference_lap_time(technical(), CarParams(), EnvConfig())
    assert math.isfinite(t)
    assert 50.0 <= t <= 80.0


def _res(lap2, valid, lap1=70.0):
    return EvalResult(lap1=lap1, lap1_valid=True, lap2=lap2, lap2_valid=valid, reason="done")


def test_is_success():
    t_ref = 60.0
    assert is_success(_res(58.0, True), t_ref)
    assert not is_success(_res(58.0, False), t_ref)
    assert not is_success(EvalResult(70.0, True, None, False, "off"), t_ref)
    assert not is_success(_res(60.0, True), t_ref)

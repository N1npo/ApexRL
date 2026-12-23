"""Gymnasium environment of one car with rgb_array rendering (spec: Gymnasium single wrapper)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from racing.env.config import EnvConfig
from racing.env.single import RaceEnv
from racing.physics import CarParams
from racing.track import stadium, technical

P = CarParams()


@pytest.fixture(scope="module")
def tech():
    return technical()


def test_check_env(tech):
    env = RaceEnv(tech, P, render_mode="rgb_array")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")              # warnings are advice; errors fail the check
        check_env(env)
    env.close()


def test_check_env_without_render(tech):
    check_env(RaceEnv(tech, P), skip_render_check=True)


def test_frame(tech, monkeypatch):
    from racing.render import draw

    original = draw.draw_frame

    def check_legacy(surface, *args, **kwargs):
        original(surface, *args, **kwargs)
        expected = surface.copy()
        original(expected, *args, **dict(kwargs, smooth=False, gt3=False))
        np.testing.assert_array_equal(draw.frame_array(surface), draw.frame_array(expected))

    monkeypatch.setattr(draw, "draw_frame", check_legacy)
    env = RaceEnv(tech, P, EnvConfig(render_size=(320, 240)), render_mode="rgb_array")
    env.reset(seed=0)
    env.step(np.array([0.2, 0.8], dtype=np.float32))
    a = env.render()
    assert a.shape == (240, 320, 3) and a.dtype == np.uint8
    b = env.render()
    np.testing.assert_array_equal(a, b)
    assert a.std() > 0.0                              # not an empty frame
    env.step(np.array([0.2, 0.8], dtype=np.float32))
    env.close()


def test_step_scalars_and_info():
    env = RaceEnv(stadium(), P, EnvConfig(time_limit=0.1))
    obs, info = env.reset(seed=4)
    assert obs.shape == (98,) and obs.dtype == np.float32
    obs, r, term, trunc, info = env.step(np.zeros(2, dtype=np.float32))
    assert isinstance(r, float) and isinstance(term, bool) and isinstance(trunc, bool)
    assert info["reason"] == "none" and info["episode_time"] == pytest.approx(0.05)
    assert "lap_time" not in info                     # only in a step that closed a lap
    _, _, term, trunc, info = env.step(np.zeros(2, dtype=np.float32))
    assert trunc and not term and info["reason"] == "time"


def test_render_none_without_mode(tech):
    env = RaceEnv(tech, P)
    env.reset(seed=0)
    assert env.render() is None

"""HUD model and drawing (spec race-rendering: HUD content, design D6)."""

from dataclasses import replace

import numpy as np
import pygame
import pytest

from racing.physics import CarParams
from racing.physics import state as st
from racing.render.hud import TextCache, draw_hud, fmt_lap, hud_model
from racing.sim import make_session
from racing.track import technical

P = CarParams()


@pytest.fixture(scope="module")
def track():
    return technical()


def _model(track, sess, **kw):
    args = dict(steer_u=0.0, throttle=0.0, brake=0.0, assist=True, fps=60.0, rt=1.0, paused=False)
    args.update(kw)
    return hud_model(track, sess, 0, **args)


def _racing(track):
    """50 m/s on D, best lap 80.000 s, current lap opened 12.345 s ago, boundary 1 passed 0.250 s late."""
    sess = make_session(track, P, 0.0, 0.0, 0.0, 50.0)
    k = track.minisector_s.size
    best_T = np.full((1, k + 1), np.nan)
    best_T[0] = np.linspace(0.0, 80.0, k + 1)
    lap_T = np.full((1, k + 1), np.nan)
    lap_T[0, 0] = 7.655
    lap_T[0, 1] = 7.655 + (best_T[0, 1] - best_T[0, 0]) + 0.250
    return replace(
        sess, steps=np.array([20000]), lap_T=lap_T, best_T=best_T, best_lap=np.array([80.0]),
        timed=np.array([True]), valid=np.array([True]),
    )


def test_fmt_lap():
    assert fmt_lap(12.345) == "0:12.345"
    assert fmt_lap(80.0) == "1:20.000"
    assert fmt_lap(59.9996) == "1:00.000"
    assert fmt_lap(float("nan")) == "-:--.---"


def test_values(track):
    m = _model(track, _racing(track))
    assert m.speed == "180 km/h"
    assert m.gear == "D"
    assert m.current == "0:12.345"
    assert m.best == "1:20.000"
    assert m.delta == "+0.250"
    assert m.flags == ()


def test_negative_delta(track):
    sess = _racing(track)
    lap_T = sess.lap_T.copy()
    lap_T[0, 1] -= 0.5
    assert _model(track, replace(sess, lap_T=lap_T)).delta == "-0.250"


def test_out_lap(track):
    sess = make_session(track, P, 100.0, 0.0, 0.0, 30.0)
    sess = replace(sess, best_lap=np.array([80.0]), best_T=_racing(track).best_T)
    m = _model(track, sess)
    assert m.current == "OUT LAP" and m.delta is None


def test_no_best_lap(track):
    sess = replace(_racing(track), best_lap=np.array([np.nan]), best_T=np.full_like(_racing(track).best_T, np.nan))
    m = _model(track, sess)
    assert m.best == "-:--.---" and m.delta is None


def test_off_track_and_invalid(track):
    sess = replace(_racing(track), off=np.array([True]), valid=np.array([False]))
    m = _model(track, sess)
    assert "OFF TRACK" in m.flags and "INVALID" in m.flags


def test_paused_reverse_and_misc(track):
    sess = _racing(track)
    state = sess.state.copy()
    state[0, st.GEAR] = -1.0
    m = _model(track, replace(sess, state=state), paused=True, assist=False, fps=59.6, rt=0.987,
               throttle=0.4, brake=0.1, steer_u=-0.3)
    assert m.gear == "R"
    assert "PAUSED" in m.flags
    assert m.assist == "ASSIST OFF"
    assert m.fps == "FPS 60" and m.rt == "RT x0.99"
    assert (m.throttle, m.brake, m.steer) == (0.4, 0.1, -0.3)
    assert m.lap == "LAP 1"


def test_last_lap_invalid(track):
    sess = replace(_racing(track), last_lap=np.array([83.2]), last_valid=np.array([False]))
    m = _model(track, sess)
    assert m.last == "1:23.200" and m.last_invalid


def test_draw_hud_uses_text_cache(track):
    pygame.font.init()
    surf = pygame.Surface((1600, 900))
    cache = TextCache()
    m = _model(track, _racing(track))
    draw_hud(surf, m, 1.25, cache=cache)
    first = cache.renders
    assert first > 0
    draw_hud(surf, m, 1.25, cache=cache)
    assert cache.renders == first

"""Rendering must preserve each transition, including timing events."""

from dataclasses import fields

import numpy as np
import pygame
import pytest

from racing.env import EnvConfig, core
from racing.physics import CarParams, state as st
from racing.render.camera import Camera
from racing.render.draw import TrackArt, draw_frame
from racing.track import stadium
from tests.env.helpers import start


@pytest.mark.parametrize("gt3", [False, True], ids=["scheme", "gt3"])
@pytest.mark.parametrize("smooth", [False, True], ids=["legacy", "interactive"])
def test_render_preserves_rollout(monkeypatch, gt3, smooth):
    track, params = stadium(), CarParams()
    cfg = EnvConfig(time_limit=0.5)
    baseline = core.RaceEnvCore(track, params, 1, cfg)
    rendered = core.RaceEnvCore(track, params, 1, cfg)
    initial = dict(s=track.L - 2.0, vx=15.0)
    np.testing.assert_equal(start(baseline, **initial), start(rendered, **initial))

    # Capture boundary crossings that the public step result omits.
    advance = core.advance
    events = []

    def record_advance(*args, **kwargs):
        session, crossings = advance(*args, **kwargs)
        events.append(crossings)
        return session, crossings

    monkeypatch.setattr(core, "advance", record_advance)
    surface = pygame.Surface((400, 300))
    art = TrackArt(track)
    crossed = False
    for tick in range(cfg.limit_ticks):
        events.clear()
        action = np.array([[0.05, -0.5 if 3 <= tick < 6 else 0.6]])
        expected = baseline.step(action.copy(), autoreset=False)
        actual = rendered.step(action.copy(), autoreset=False)
        session = rendered.session
        car = session.state[0]
        camera = Camera(car[st.X], car[st.Y], 0.0, 20.0, *surface.get_size())
        options = dict(gt3=True, brakes=rendered.pedals[:, 1]) if gt3 else {}
        draw_frame(surface, art, session, camera, steer=rendered.u * params.delta_max,
                   params=params, smooth=smooth, **options)
        if gt3 and tick == 0:
            scheme = pygame.Surface(surface.get_size())
            draw_frame(scheme, art, session, camera, steer=rendered.u * params.delta_max,
                       params=params, smooth=smooth)
            assert not np.array_equal(pygame.surfarray.array3d(surface), pygame.surfarray.array3d(scheme))

        for field in fields(session):
            np.testing.assert_equal(getattr(session, field.name), getattr(baseline.session, field.name),
                                    err_msg=f"tick {tick}: {field.name}")
        np.testing.assert_equal(rendered.pedals, baseline.pedals)
        np.testing.assert_equal(rendered.u, baseline.u)
        reference, observed = events
        crossed |= bool(reference.car.size)
        np.testing.assert_equal(observed._asdict(), reference._asdict())
        np.testing.assert_equal(actual, expected, err_msg=f"tick {tick}")
    assert crossed
    assert actual[3].all()  # time limit, including final observation

"""Rendering must preserve each transition, including timing events."""

from dataclasses import fields

import numpy as np
import pygame
import pytest

from racing.env import EnvConfig, RaceEnv, RaceVectorEnv, core
from racing.physics import CarParams, state as st
from racing.render.camera import HEADING_UP, Camera, target_phi
from racing.render.dashboard import Dashboard
from racing.render.draw import TrackArt, draw_frame, frame_array
from racing.render.hud import hud_model
from racing.render import lighting, tyre_marks
from racing.track import stadium
from tests.env.helpers import start


def test_training_and_rgb_array_without_dashboard(monkeypatch):
    def unexpected_dashboard(*args, **kwargs):
        pytest.fail("Only interactive clients should construct a dashboard")

    monkeypatch.setattr(lighting.Lighting, "__init__", unexpected_dashboard)
    monkeypatch.setattr(Dashboard, "__init__", unexpected_dashboard)
    monkeypatch.setattr(tyre_marks.TyreMarks, "__init__", unexpected_dashboard)
    monkeypatch.setattr(tyre_marks, "slip_intensity", unexpected_dashboard)
    track, params = stadium(), CarParams()
    training = RaceVectorEnv(track, params, 2)
    training.reset(seed=7)
    training.step(np.zeros((2, 2)))
    training.close()

    with RaceEnv(track, params, render_mode="rgb_array") as env:
        env.reset(seed=7)
        env.step([.2, .6])
        session, cfg = env.core.session, env.core.cfg
        car = session.state[0]
        camera = Camera(car[st.X], car[st.Y], target_phi(HEADING_UP, car[st.PSI]),
                        cfg.render_scale, *cfg.render_size, mode=HEADING_UP)
        expected = pygame.Surface(cfg.render_size)
        draw_frame(expected, TrackArt(track), session, camera, steer=env.core.u * params.delta_max,
                   params=params)
        np.testing.assert_array_equal(env.render(), frame_array(expected))


@pytest.mark.parametrize("gt3", [False, True], ids=["scheme", "gt3"])
@pytest.mark.parametrize("smooth,night", [(False, False), (True, False), (True, True)])
def test_render_preserves_rollout(monkeypatch, gt3, smooth, night):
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
    surface = pygame.Surface((1280, 720) if smooth else (400, 300))
    panel = Dashboard(surface, 1.0, "stadium")
    panel.reset(rendered.session, params, 0)
    art = TrackArt(track)
    marks = tyre_marks.TyreMarks(params) if smooth else None
    crossed = False
    for tick in range(cfg.limit_ticks):
        events.clear()
        action = np.array([[0.05, -0.5 if 3 <= tick < 6 else 0.6]])
        expected = baseline.step(action.copy(), autoreset=False)
        actual = rendered.step(action.copy(), autoreset=False)
        session = rendered.session
        car = session.state[0]
        size = panel.layout.world.size if smooth else surface.get_size()
        camera = Camera(car[st.X], car[st.Y], 0.0, 20.0, *size)
        options = dict(gt3=True, brakes=rendered.pedals[:, 1]) if gt3 else {}
        if marks is not None:
            marks.sample(session.state, session.time[0])
            options["tyre_marks"] = marks
        draw_frame(panel.world, art, session, camera, steer=rendered.u * params.delta_max,
                   params=params, smooth=smooth, minimap=not smooth, night=night,
                   headlights=night and tick % 2 == 0, **options)
        if smooth:
            panel.sample(session, params, 0, rendered.u[0], rendered.u[0] * params.delta_max,
                         *rendered.pedals[0])
            hud = hud_model(track, session, 0, rendered.u[0], *rendered.pedals[0], False, 60., 1., False)
            panel.draw(art, session.state, hud)
            np.testing.assert_allclose(panel.telemetry.data[:, 0], np.arange(tick + 2) * cfg.T)
        else:
            assert panel.layout is None and panel.telemetry is None
        if gt3 and tick == 0:
            scheme = pygame.Surface(panel.world.get_size())
            draw_frame(scheme, art, session, camera, steer=rendered.u * params.delta_max,
                       params=params, smooth=smooth, minimap=not smooth)
            assert not np.array_equal(pygame.surfarray.array3d(panel.world), pygame.surfarray.array3d(scheme))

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

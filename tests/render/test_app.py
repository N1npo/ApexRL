"""Manual-driving loop with injected clock, input and in-memory surface (spec manual-driving, design D10)."""

import json
from dataclasses import replace

import numpy as np
import pygame
import pytest

from racing.physics import CarParams
from racing.physics import state as st
from racing.render.app import ManualDriving
from racing.render.clock_report import measure_lap
from racing.render.config import DriveConfig
from racing.render.controls import delta_cap
from racing.render.devices import Action, Command
from racing.sim import make_session
from racing.track import project, technical

P = CarParams()
DCFG = DriveConfig()


@pytest.fixture(scope="module")
def track():
    return technical()


class FakeClock:
    """Exactly 1/60 s per call."""

    def __init__(self):
        self.n = 0

    def __call__(self):
        t = self.n / 60.0
        self.n += 1
        return t


class Script:
    """Input source: a constant command and actions queued for given frames."""

    def __init__(self, throttle=0.0, brake=0.0, x=0.0):
        self.cmd = Command(throttle, brake, x)
        self.queue: list[list[Action]] = []

    def press(self, *actions):
        self.queue.append(list(actions))

    def poll(self):
        return self.queue.pop(0) if self.queue else []

    def command(self, dt):
        return self.cmd


def _app(track, inputs, session=None):
    surf = pygame.Surface((320, 240))
    return ManualDriving(track, P, surf, inputs, session=session, wall_clock=FakeClock(), drive_cfg=DCFG)


def test_live_report_stops_at_finish(track, tmp_path):
    session = make_session(track, P, track.L - .5, 0., 0., 20.)
    times = session.lap_T.copy()
    times[0, 0] = 0.
    app = _app(track, Script(), replace(session, timed=np.array([True]), lap_T=times))
    path = tmp_path / "lap.json"
    measure_lap(app, path, 10)
    report = json.loads(path.read_text())
    assert report["finished"] and report["frames"] == 2
    assert report["steps"] == 33 and report["capped_frames"] == 0
    assert report["drift_ms"] == pytest.approx(1/3)


def test_live_report_distinguishes_hitch_from_unfinished_lap(track, tmp_path):
    app = _app(track, Script(), make_session(track, P, 0., 0., 0., 20.))
    app.wall_clock = lambda: .1
    path = tmp_path / "lap.json"
    measure_lap(app, path, 1)
    report = json.loads(path.read_text())
    assert not report["finished"] and report["capped_frames"] == 1
    assert report["drift_ms"] == pytest.approx(50)
    assert report["dropped_ms"] == pytest.approx(49)


def test_expand_compact_while_paused_and_rebind_same_size(track, monkeypatch):
    inputs = Script(throttle=.8)
    driver = ManualDriving(track, P, pygame.Surface((800, 600)), inputs, wall_clock=FakeClock())
    driver.frame()
    assert driver.dashboard.telemetry is None
    inputs.press(Action.PAUSE)
    driver.surface = pygame.Surface((1280, 720))
    driver.frame()
    panel = driver.dashboard
    assert driver.paused and panel.telemetry.data.shape == (1, 5)
    assert panel.telemetry.data[0, 2] == .8
    world = panel.world
    monkeypatch.setattr(driver.window, "toggle", lambda surface: surface)
    inputs.press(Action.FULLSCREEN)
    driver.frame()
    assert panel.world is not world and panel.telemetry.data.shape == (1, 5)


def test_fullscreen_and_resize_preserve_drive(track, monkeypatch):
    inputs = Script(throttle=.8)
    window = pygame.Surface((1280, 720))
    driver = ManualDriving(track, P, window, inputs, wall_clock=FakeClock())
    driver.frame()
    session = driver.session
    data = driver.dashboard.telemetry.data.copy()
    force = driver.dashboard.force
    calls = []

    def set_mode(size, flags):
        calls.append((size, flags))
        return pygame.Surface((1920, 1080) if flags == pygame.FULLSCREEN else size)

    monkeypatch.setattr(pygame.display, "get_surface", lambda: driver.surface)
    monkeypatch.setattr(pygame.display, "set_mode", set_mode)
    inputs.press(Action.PAUSE, Action.ZOOM_IN, Action.FULLSCREEN)
    driver.frame()
    assert driver.surface.get_size() == (1920, 1080)
    assert driver.camera.zoom > 1
    assert (driver.camera.W, driver.camera.H) == driver.dashboard.layout.world.size
    inputs.press(Action.FULLSCREEN)
    driver.frame()
    assert calls == [((0, 0), pygame.FULLSCREEN), ((1280, 720), pygame.RESIZABLE)]
    assert driver.surface.get_size() == window.get_size()
    driver.surface = pygame.Surface((800, 600))
    driver.frame()
    assert driver.dashboard.layout is None
    assert (driver.camera.W, driver.camera.H) == (800, 600)
    driver.surface = window
    driver.frame()
    assert driver.session is session and driver.paused
    assert driver.dashboard.force is force
    np.testing.assert_array_equal(driver.dashboard.telemetry.data, data)


@pytest.mark.parametrize("size", [(1600, 900), (1280, 720)])
def test_native_overlays_and_shared_track(track, size):
    from racing.render import draw
    from racing.render.dashboard import Dashboard
    from racing.render.camera import HEADING_UP, NORTH_UP, follow, world_to_screen

    inputs = Script()
    driver = ManualDriving(track, P, pygame.Surface(size), inputs, wall_clock=FakeClock())
    expected = pygame.Surface(size)
    panel = Dashboard(expected, 1.0, "TRACK")
    assert panel.layout is not None
    assert (driver.camera.W, driver.camera.H) == panel.layout.world.size
    inputs.press(Action.PAUSE)
    driver.frame()
    for mode in (HEADING_UP, NORTH_UP):
        if driver.camera.mode != mode:
            inputs.press(Action.CAMERA)
            driver.frame()
        car = driver.session.state[0]
        driver.camera = follow(driver.camera, car, driver.rcfg, float("inf"))
        for gt3 in (True, False):
            if driver.gt3 != gt3:
                inputs.press(Action.VIEW)
            driver.frame()
            assert driver.paused and driver.gt3 == gt3 and driver.camera.mode == mode
            # Independent, tightly packed reference catches pitch-dependent AA artefacts.
            viewport = pygame.Surface(panel.layout.world.size)
            viewport.fill(driver.rcfg.background)
            draw.draw_track(viewport, driver.art, driver.camera, smooth=True)
            expected.blit(viewport, panel.layout.world)
            panel.reset(driver.session, P, 0)
            panel.draw(driver.art, driver.session.state, driver.hud)
            # Only the car should differ from a native-resolution overlay on the track.
            x, y = world_to_screen(driver.camera, car[st.X], car[st.Y])
            rect = pygame.Rect(0, 0, 120, 120)
            rect.center = round(x) + panel.layout.world.x, round(y) + panel.layout.world.y
            expected.blit(driver.surface, rect, rect)
            np.testing.assert_array_equal(draw.frame_array(driver.surface), draw.frame_array(expected))


@pytest.mark.parametrize("action", [Action.RECOVER, Action.RESTART])
def test_dashboard_applied_controls(track, action):
    inputs = Script(throttle=0.8, x=1)
    driver = ManualDriving(track, P, pygame.Surface((1280, 720)), inputs,
                           wall_clock=FakeClock(), track_name="technical")
    driver.frame()
    panel = driver.dashboard
    applied = panel.readings
    assert applied.throttle == .8 and applied.u == driver.u > 0
    assert applied.delta == driver.delta
    history = panel.telemetry.data.copy()
    session = driver.session
    speed = 3.6 * np.hypot(session.state[0, st.VX], session.state[0, st.VY])
    np.testing.assert_allclose(history, [
        [0, 0, 0, 0, 0], [session.steps[0] * session.dt, speed, .8, 0, driver.u],
    ])
    plot = driver.surface.subsurface(panel.layout.telemetry)
    pixels = pygame.surfarray.array3d(plot)
    inputs.cmd = Command(0, .6, -1)
    inputs.press(Action.PAUSE, Action.VIEW, Action.ASSIST)
    driver.frame()
    assert driver.last_k == 0 and panel.readings is applied
    assert driver.hud.throttle == .8 and driver.hud.brake == 0
    np.testing.assert_array_equal(panel.telemetry.data, history)
    np.testing.assert_array_equal(pygame.surfarray.array3d(plot), pixels)
    inputs.press(action)
    driver.frame()
    reset = panel.readings
    assert reset.u == reset.delta == reset.throttle == reset.brake == 0
    assert reset.slip == (0,) * 4
    assert panel.track_name == "TECHNICAL"
    now = driver.session.steps[0] * driver.session.dt
    np.testing.assert_array_equal(panel.telemetry.data, [[now, 0, 0, 0, 0]])


def test_manual_single_pixel_throttle_peak(track):
    def drive(peak):
        inputs = Script()
        clock = iter(np.arange(6) * .001)
        driver = ManualDriving(track, P, pygame.Surface((1280, 720)), inputs, wall_clock=clock.__next__)
        for throttle in (0., 0., peak, 0., 0.):
            inputs.cmd = Command(throttle, 0., 0.)
            driver.frame()
        panel = driver.dashboard
        np.testing.assert_array_equal(panel.telemetry.data[:, 2], [0., 0., 0., peak, 0., 0.])
        return pygame.surfarray.array3d(driver.surface.subsurface(panel.layout.telemetry))

    # Six samples fit in one column, exercising the dense-history drawing path.
    peak, flat = drive(1.), drive(0.)
    w, h = peak.shape[:2]
    changed = np.any(peak[w // 2:] != flat[w // 2:], axis=2)
    assert changed.sum(axis=1).max() > h * .15


def test_view_and_applied_brake(track, monkeypatch):
    from racing.render import app, draw

    inputs = Script(throttle=1.0)
    driver = _app(track, inputs)
    frames, colors = [], []
    color = draw.wheel_color

    def record(*args, gt3, brakes, **kwargs):
        assert kwargs["smooth"]
        frames.append((gt3, tuple(brakes)))
        draw.draw_frame(*args, gt3=gt3, brakes=brakes, **kwargs)

    def wheel(r, cfg):
        colors.append(color(r, cfg))
        return colors[-1]

    monkeypatch.setattr(app, "draw_frame", record)
    monkeypatch.setattr(draw, "wheel_color", wheel)
    driver.frame()
    inputs.cmd = Command(0, 0.5, 0)
    driver.frame()
    before = driver.session
    inputs.cmd = Command(0, 0, 0)
    inputs.press(Action.PAUSE, Action.VIEW)
    colors.clear()
    driver.frame()
    assert len(colors) == 4
    inputs.press(Action.VIEW)
    driver.frame()
    assert driver.session is before
    inputs.press(Action.PAUSE)
    driver.frame()
    assert frames == [(True, (0,)), (True, (0.5,)), (False, (0.5,)), (True, (0.5,)), (True, (0,))]
    inputs.cmd = Command(0, 0.5, 0)
    inputs.press(Action.VIEW)
    driver.frame()
    inputs.press(Action.PAUSE, Action.RESTART)
    driver.frame()
    assert frames[-2:] == [(False, (0.5,)), (False, (0,))]
    assert colors[-4:] == [driver.rcfg.wheel_neutral] * 4


def test_full_throttle_two_seconds(track):
    app = _app(track, Script(throttle=1.0))
    for _ in range(120):
        assert app.frame()
    assert app.session.time[0] == pytest.approx(2.0, abs=1e-3)
    assert app.session.progress[0] > 5.0 and app.session.state[0, st.VX] > 5.0
    assert app.frames == 120
    assert app.dashboard.layout is None and app.dashboard.telemetry is None


def test_gear_change_only_at_standstill(track):
    inp = Script()
    app = _app(track, inp)
    app.frame()
    inp.press(Action.GEAR)
    app.frame()
    assert app.session.state[0, st.GEAR] == -1.0
    inp.press(Action.GEAR)
    app.frame()
    assert app.session.state[0, st.GEAR] == 1.0

    inp = Script()
    app = _app(track, inp, make_session(track, P, 0.0, 0.0, 0.0, 20.0))
    inp.press(Action.GEAR)
    app.frame()
    app.frame()
    assert app.session.state[0, st.GEAR] == 1.0


def test_recover_and_restart(track):
    inp = Script(throttle=1.0, x=0.3)
    sess = replace(make_session(track, P, 0.0, 0.0, 0.0, 0.0), best_lap=np.array([75.0]))
    app = _app(track, inp, sess)
    for _ in range(90):
        app.frame()
    proj = project(track, app.session.state[:, st.X], app.session.state[:, st.Y])
    assert abs(proj.e_lat[0]) > 0.5                                      # steered off the centerline
    inp.cmd = Command(0.0, 0.0, 0.0)
    inp.press(Action.RECOVER)
    app.frame()
    s = app.session
    proj = project(track, s.state[:, st.X], s.state[:, st.Y])
    assert abs(proj.e_lat[0]) < 0.01 and abs(s.state[0, st.VX]) < 0.05
    assert not s.valid[0]
    t_before = s.time[0]
    inp.press(Action.RESTART)
    app.frame()
    s = app.session
    assert t_before > 1.0
    assert s.steps[0] == app.last_k                                      # time restarted from 0 this frame
    assert s.best_lap[0] == 75.0 and s.valid[0] and s.timed[0]
    assert abs(s.state[0, st.X]) < 0.01 and abs(s.state[0, st.Y]) < 0.01


def test_pause(track):
    inp = Script(throttle=1.0)
    app = _app(track, inp)
    for _ in range(10):
        app.frame()
    inp.press(Action.PAUSE)
    app.frame()
    t0, f0 = app.session.time[0], app.frames
    for _ in range(180):
        app.frame()
    assert app.session.time[0] == t0
    assert app.frames == f0 + 180 and "PAUSED" in app.hud.flags
    inp.press(Action.PAUSE)
    app.frame()
    assert 0 < app.last_k <= 17
    assert app.session.time[0] > t0 and "PAUSED" not in app.hud.flags
    inp.press(Action.PAUSE_ON)
    app.frame()
    inp.press(Action.PAUSE_ON)
    app.frame()
    assert app.paused                                                    # PAUSE_ON never resumes


def test_assist_toggle(track):
    inp = Script(x=1.0)
    app = _app(track, inp, make_session(track, P, 0.0, 0.0, 0.0, 50.0))
    for _ in range(25):                                                  # u reaches 1 in 1/3 s
        app.frame()
    v = float(np.hypot(app.session.state[0, st.VX], app.session.state[0, st.VY]))
    assert app.u == 1.0
    assert app.assistance.base == pytest.approx(delta_cap(v, P, DCFG), abs=0.01)
    assert app.assistance.active and 0 < app.delta < app.assistance.base < 0.2
    inp.press(Action.ASSIST)
    app.frame()
    assert app.delta == pytest.approx(P.delta_max)
    assert app.hud.assist == "ASSIST OFF"


def test_zoom_and_camera_actions(track):
    inp = Script()
    app = _app(track, inp)
    app.frame()
    z = app.camera.zoom
    inp.press(Action.ZOOM_IN, Action.CAMERA)
    app.frame()
    assert app.camera.zoom == pytest.approx(z * 1.25) and app.camera.mode == "heading"


def test_quit(track):
    inp = Script()
    app = _app(track, inp)
    inp.press(Action.QUIT)
    assert app.frame() is False
    inp2 = Script()
    app2 = _app(track, inp2)
    assert app2.run(max_frames=5) == 5


@pytest.mark.parametrize("heading", [0.0, .74, np.pi / 2])
@pytest.mark.parametrize("zoom", [1., 4.])
def test_dashboard_clearance(track, heading, zoom):
    from racing.render.camera import HEADING_UP, NORTH_UP, follow, world_to_screen

    driver = ManualDriving(track, P, pygame.Surface((1280, 720)), Script(), wall_clock=FakeClock())
    car = driver.session.state[0].copy()
    car[st.PSI], car[st.VX] = heading, 60.
    for mode in (HEADING_UP, NORTH_UP):
        cam = follow(replace(driver.camera, mode=mode, zoom=zoom), car, driver.rcfg, 100.)
        x, y = world_to_screen(cam, car[st.X], car[st.Y])
        radius = np.hypot(driver.rcfg.body_length, driver.rcfg.body_width) * cam.scale / 2
        assert radius <= x <= cam.W - radius
        assert 90 <= y - radius and y + radius <= cam.H - 90


def test_audio_follows_applied_drive_only(track):
    from racing.render.audio import EngineAudio

    pairs = [(_app(track, script), script) for script in (Script(.9), Script(.9))]
    app = pairs[0][0]
    app.audio = EngineAudio(P, .5, .5)
    assert app.audio.box.tone.rpm == 1000
    for action in (None, None, Action.PAUSE_ON, Action.PAUSE, Action.RECOVER, Action.RESTART):
        old = app.audio.generation
        for client, script in pairs:
            if action:
                script.press(action)
            client.frame()
        other = pairs[1][0]
        np.testing.assert_array_equal(app.session.state, other.session.state)
        np.testing.assert_array_equal(app.session.lap_T, other.session.lap_T)
        assert app.audio.snapshot[2] == app.paused
        assert app.audio.generation == old + (action in (Action.RECOVER, Action.RESTART))
        if app.last_k:
            assert app.audio.snapshot[1].load == pytest.approx(.9)
    last = app.audio.snapshot
    app.wall_clock = lambda: app._last
    pairs[0][1].cmd = Command(0, 1, 0)
    app.frame()
    assert app.audio.snapshot == last


@pytest.mark.parametrize("reverse", [False, True])
def test_marks_recovery(track, reverse):
    inputs = Script(throttle=1.)
    app = _app(track, inputs)
    if reverse:
        inputs.press(Action.GEAR)
    app.run(8)
    marks = app.tyre_marks
    n, now = marks.count, marks.now
    assert n > 0 and not marks.segments[:2, :n, 4].any()
    assert marks.segments[2:, :n, 4].all()
    assert (app.session.state[0, st.VX] < 0) == reverse
    inputs.press(Action.PAUSE)
    app.frame()
    assert (marks.count, marks.now) == (n, now)
    inputs.press(Action.RECOVER)
    app.frame()
    assert marks.count == n and marks.anchor is None and marks.tip is None
    inputs.press(Action.PAUSE)
    for _ in range(8):
        app.frame()
    assert marks.count > n
    row = marks.segments[:, n]
    assert np.linalg.norm(row[:, :2] - row[:, 2:4], axis=1).max() < .05
    inputs.press(Action.RESTART)
    app.frame()
    assert marks.count == 0


def test_light_command(track):
    from racing.render.devices import InputDevices
    inputs = InputDevices(DCFG, use_pad=False)
    down = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_h)
    up = pygame.event.Event(pygame.KEYUP, key=pygame.K_h)
    assert inputs.handle([down, down, up, down]) == [Action.LIGHTS, Action.LIGHTS]
    app = _app(track, Script())
    assert not app.headlights
    for action in (Action.LIGHTS, Action.VIEW, Action.RESTART):
        app._apply(action)
    assert app.headlights and not app.night and not app.gt3


def test_time_override(tmp_path, monkeypatch):
    from racing import preferences
    from racing.render.__main__ import parse_args
    from racing.train import watch

    monkeypatch.setattr(preferences, "location", lambda: tmp_path / "prefs.json")
    preferences.save({"time_of_day": "night"})
    for parser, args in ((parse_args, []), (watch.parse_args, ["example"])):
        assert parser(args).time_of_day == "night"
        assert parser(args + ["--time-of-day", "day"]).time_of_day == "day"
        with pytest.raises(SystemExit):
            parser(args + ["--time-of-day", "dusk"])
    assert preferences.read()["time_of_day"] == "night"

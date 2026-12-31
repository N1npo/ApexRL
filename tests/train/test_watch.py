"""Agent viewer frame logic with an injected clock, events and an in-memory surface (spec agent-viewer)."""

import dataclasses

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

import pygame  # noqa: E402

from racing.env import EnvConfig, RaceEnvCore, evaluate  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.physics import state as st  # noqa: E402
from racing.track import circle, technical  # noqa: E402
from racing.train.watch import AgentViewer  # noqa: E402
from tests.env.helpers import lane_actions  # noqa: E402
from tests.helpers import LaneKeeper  # noqa: E402

P = CarParams()
CFG = EnvConfig()
T = CFG.T


@pytest.fixture(scope="module", autouse=True)
def _pygame():
    pygame.init()
    yield
    pygame.quit()


@pytest.fixture(scope="module")
def tech():
    return technical()


@pytest.fixture(scope="module")
def ring():
    return circle()


class FakeClock:
    def __init__(self, dt):
        self.dt, self.n = dt, 0

    def __call__(self):
        t = self.n * self.dt
        self.n += 1
        return t


class Events:
    def __init__(self):
        self.queue = []

    def key(self, key, mod=0):
        self.queue.append([pygame.event.Event(pygame.KEYDOWN, key=key, mod=mod)])

    def __call__(self):
        return self.queue.pop(0) if self.queue else []


def lane_policy(target):
    """Policy that keeps the lane on the viewer's own core (the observation is ignored)."""
    holder = {}

    def policy(obs):
        core = holder["core"]
        return lane_actions(holder.setdefault("keeper", LaneKeeper(core.track, core.params, target=target)), core)

    return policy, holder


def make_viewer(track, policy=None, holder=None, frame_dt=0.05, speed=1.0, **kw):
    if policy is None:
        policy, holder = lane_policy(20.0)
    events = Events()
    v = AgentViewer(
        track, P, CFG, policy, pygame.Surface(kw.pop("size", (320, 240))),
        events=events, wall_clock=kw.pop("wall_clock", FakeClock(frame_dt)), speed=speed,
        run_name="smoke", checkpoint="best.zip",
        reference=62.0, **kw,
    )
    if holder is not None:
        holder["core"] = v.core
    return v, events


def test_starts_standing_on_start_line(tech):
    v, _ = make_viewer(tech)
    s = v.core.session
    assert s.s[0] == pytest.approx(0.0) and s.state[0, st.VX] == 0.0 and bool(s.timed[0])


def test_dashboard_tracks_ticks_and_display_position(tech, monkeypatch):
    from racing.render import draw

    viewer, ev = make_viewer(tech, lambda obs: np.array([[.25, -.5]]), frame_dt=2.5 * T,
                             size=(1280, 720), track_name="technical")
    panel = viewer.dashboard
    samples, positions, wheels, tyres = [], [], [], []
    monkeypatch.setattr(panel.instruments, 'draw_tyres', lambda surface, rect, slip, delta: tyres.append((slip, delta)))
    monkeypatch.setattr(panel.instruments, "draw_inputs", lambda surface, rect, *args: wheels.append(args))
    sample = panel.force.sample
    draw_map = draw.draw_dashboard_map

    def record(*args):
        samples.append(args)
        sample(*args)

    def map_frame(surface, rect, art, state):
        positions.append(state.copy())
        draw_map(surface, rect, art, state)

    monkeypatch.setattr(panel.force, "sample", record)
    monkeypatch.setattr(draw, "draw_dashboard_map", map_frame)
    viewer.frame()
    assert viewer.ticks == len(samples) == 2
    assert [s[0] for s in samples] == pytest.approx([T, 2 * T])
    gain = 1 - np.exp(-T / np.array([.100, .060, .060]))
    first = gain * [CFG.steer_rate * T, 0, .15]
    second = first + gain * (np.array([.25, 0, .15]) - first)
    assert wheels[-1] == pytest.approx((first + second) / 2)
    assert tyres[-1][0] == panel.readings.slip
    assert tyres[-1][1] == pytest.approx(wheels[-1][0] * P.delta_max)
    assert panel.readings.u == viewer.core.u[0]
    assert panel.readings.delta == viewer.core.u[0] * P.delta_max
    assert panel.readings.brake == viewer.core.pedals[0, 1] == .15
    history = panel.telemetry.data.copy()
    np.testing.assert_allclose(history[:, [0, 2, 3, 4]], [
        [0, 0, 0, 0], [T, 0, .15, CFG.steer_rate * T], [2 * T, 0, .15, .25],
    ])
    plot = viewer.surface.subsurface(panel.layout.telemetry)
    pixels = pygame.surfarray.array3d(plot)
    np.testing.assert_equal(positions[-1], viewer.draw_state)
    ev.key(pygame.K_p)
    viewer.frame()
    assert len(samples) == 2
    np.testing.assert_array_equal(panel.telemetry.data, history)
    np.testing.assert_array_equal(pygame.surfarray.array3d(plot), pixels)
    assert wheels[-1] == wheels[-2]
    assert tyres[-1] == tyres[-2]
    ev.key(pygame.K_RETURN)
    viewer.frame()
    assert wheels[-1] == (0, 0, 0)
    assert tyres[-1][1] == 0
    assert samples[-1] == (0, 0, 0)
    assert panel.readings.u == panel.readings.brake == 0
    np.testing.assert_array_equal(panel.telemetry.data, np.zeros((1, 5)))


def test_telemetry_matches_across_frame_rates_and_playback_speeds(tech):
    def drive(speed, frame_dt, frames):
        commands = iter([.1, -1., 1.])
        viewer, _ = make_viewer(tech, lambda obs: np.array([[next(commands), .8]]),
                                speed=speed, frame_dt=frame_dt, size=(1280, 720))
        viewer.run(max_frames=frames)
        assert viewer.ticks == 3
        panel = viewer.dashboard
        plot = viewer.surface.subsurface(panel.layout.telemetry)
        return panel.telemetry.data.copy(), pygame.surfarray.array3d(plot)

    history, pixels = drive(1., T / 2, 6)
    np.testing.assert_allclose(history[:, 0], [0, T, 2 * T, 3 * T])
    np.testing.assert_allclose(history[:, 4], [0, .1, -.05, .1])
    assert history[-1, 1] > 0
    for speed in (1., 2.):
        actual, plot = drive(speed, 3 * T / speed, 1)
        np.testing.assert_array_equal(actual, history)
        np.testing.assert_array_equal(plot, pixels)


def test_f11_in_viewer_preserves_history_and_camera(tech, monkeypatch):
    v, events = make_viewer(tech, size=(1280, 720))
    events.key(pygame.K_c)
    v.frame()
    events.key(pygame.K_p)
    v.frame()
    ticks, mode = v.ticks, v.camera.mode
    data = v.dashboard.telemetry.data.copy()
    for size in [(1920, 1080), (1280, 720)]:
        monkeypatch.setattr(v.window, "toggle", lambda surface: pygame.Surface(size))
        events.key(pygame.K_F11)
        v.frame()
        assert v.dashboard.size == size
        assert v.camera.mode == mode and v.paused and v.ticks == ticks
        assert (v.camera.W, v.camera.H) == v.dashboard.layout.world.size
        np.testing.assert_array_equal(v.dashboard.telemetry.data, data)


def test_double_speed(tech):
    v, _ = make_viewer(tech, speed=2.0)
    v.run(max_frames=100)                     # 100 frames of 50 ms wall time
    assert v.reason is None
    assert abs(v.sim_time - 10.0) <= T + 1e-9


def test_motion_between_steps(tech):
    v, _ = make_viewer(tech, frame_dt=0.01)   # 5 frames per agent step
    v.run(max_frames=300)                     # 3 s: the car is moving
    assert v.core.session.state[0, st.VX] > 5.0
    seen = []
    for _ in range(4):
        ticks = v.ticks
        v.frame()
        seen.append((v.ticks - ticks, v.draw_state[0, st.X], v.draw_state[0, st.Y]))
    inside = [(x, y) for k, x, y in seen if k == 0]
    assert len(inside) >= 2
    assert any(a != b for a, b in zip(inside, inside[1:]))


def test_pause(tech):
    v, ev = make_viewer(tech)
    v.run(max_frames=20)
    ev.key(pygame.K_p)
    v.frame()
    assert v.paused
    t0, x0 = v.sim_time, v.draw_state[0, st.X]
    for _ in range(20):
        v.frame()
    assert v.sim_time == t0 and v.draw_state[0, st.X] == x0
    assert "PAUSED" in v.hud.flags
    ev.key(pygame.K_p)
    v.frame()
    assert not v.paused
    assert v.sim_time - t0 <= 0.05 + T          # one frame of wall time, no jump


def test_leaving_shows_reason_and_restarts(ring):
    straight = lambda obs: np.array([[0.0, 0.5]])    # noqa: E731  leaves the ring to the outside
    v, _ = make_viewer(ring, policy=straight, end_pause=1.0, size=(1280, 720))
    best = 42.0                                   # a best lap from an earlier drive
    v.core.session = dataclasses.replace(v.core.session, best_lap=np.array([best]))
    for _ in range(400):
        v.frame()
        if v.reason is not None:
            break
    assert v.reason == "off"
    assert "off" in v.overlay_text().lower()
    frozen = v.dashboard.telemetry.data.copy()
    assert frozen[-1, 0] == pytest.approx(v.sim_time)
    waited = 0
    while v.reason is not None and waited < 100:
        v.frame()
        waited += 1
        if v.reason is not None:
            np.testing.assert_array_equal(v.dashboard.telemetry.data, frozen)
    assert abs(waited * 0.05 - 1.0) <= 0.05 + 1e-9    # after end_pause of wall time
    s = v.core.session
    assert s.s[0] == pytest.approx(0.0) and s.state[0, st.VX] < 1.0 and bool(s.timed[0])
    assert s.best_lap[0] == best
    assert v.dashboard.readings.throttle == v.dashboard.readings.brake == 0
    np.testing.assert_array_equal(v.dashboard.telemetry.data, np.zeros((1, 5)))


def test_drive_keys_ignored_restart_works(tech):
    v, ev = make_viewer(tech)
    v.run(max_frames=40)
    for key in (pygame.K_UP, pygame.K_LEFT, pygame.K_s, pygame.K_r, pygame.K_BACKSPACE, pygame.K_TAB):
        ev.key(key)
    twin, _ = make_viewer(tech)
    twin.run(max_frames=40)
    for _ in range(6):
        v.frame()
        twin.frame()
    np.testing.assert_array_equal(v.core.session.state, twin.core.session.state)
    assert v.core.session.s[0] > 1.0
    ev.key(pygame.K_RETURN)
    v.frame()
    assert v.core.session.s[0] == pytest.approx(0.0, abs=0.5)
    assert v.core.session.state[0, st.VX] < 2.0


def test_quit():
    v, ev = make_viewer(circle())
    ev.key(pygame.K_q, mod=pygame.KMOD_CTRL)
    assert v.run(max_frames=10) == 0
    v2, ev2 = make_viewer(circle())
    ev2.queue.append([pygame.event.Event(pygame.QUIT)])
    assert v2.run(max_frames=10) == 0


def test_view_and_physical_brake(ring, monkeypatch):
    frames = []
    pedals = iter([-0.5, 0.0, -0.5])

    def record(*args, gt3, brakes, **kwargs):
        assert kwargs["smooth"]
        frames.append((gt3, tuple(brakes)))

    monkeypatch.setattr("racing.train.watch.draw_frame", record)
    v, ev = make_viewer(ring, lambda obs: np.array([[0, next(pedals)]]))
    v.frame()
    ev.key(pygame.K_p)
    v.frame()
    ev.key(pygame.K_v)
    v.frame()
    assert v.ticks == 1
    ev.key(pygame.K_p)
    v.frame()
    ev.key(pygame.K_v)
    v.frame()
    ev.key(pygame.K_p)
    v.frame()
    ev.key(pygame.K_RETURN)
    v.frame()
    assert frames == [
        (True, (0.15,)), (True, (0.15,)), (False, (0.15,)), (False, (0,)),
        (True, (0.15,)), (True, (0.15,)), (True, (0,)),
    ]


def test_presentation_schedules_match_by_tick(ring, monkeypatch):
    from racing.train.pacing import FramePacer

    def drive(paced):
        now = 0.0
        flips = []
        trace = []

        def advance(seconds):
            nonlocal now
            now += seconds

        def flip():
            flips.append(now)

        def draw(*args, **kwargs):
            advance((0.015, 0.004, 0.004)[len(flips) % 3])

        monkeypatch.setattr("racing.train.watch.draw_frame", draw)
        if paced:
            present = FramePacer(60, flip, clock=lambda: now, sleep=advance)
            limit = None
        else:
            present = flip

            def limit():
                advance(max(0.0, frame_start + 1 / 60 - now))

        v, _ = make_viewer(ring, speed=3.0, wall_clock=lambda: now, present=present, limit=limit)
        step = v.core.step

        def record(action, **kwargs):
            result = step(action, **kwargs)
            _, _, terminated, truncated, info = result
            trace.append((action.copy(), v.core.session.state.copy(), terminated[0], truncated[0],
                          info["reason"][0], info["lap_time"][0], info["lap_valid"][0]))
            return result

        monkeypatch.setattr(v.core, "step", record)
        for _ in range(5000):
            frame_start = now
            assert v.frame()
            assert v.reason is None
            if len(v.laps) == 2:
                break
        assert len(v.laps) == 2
        return flips, trace, v.laps

    legacy, reference, laps = drive(False)
    paced, actual, paced_laps = drive(True)
    assert legacy[1] != pytest.approx(paced[1])
    assert len(actual) == len(reference)
    for tick, (got, expected) in enumerate(zip(actual, reference), 1):
        np.testing.assert_array_equal(got[0], expected[0], err_msg=f"action at tick {tick}")
        np.testing.assert_array_equal(got[1], expected[1], err_msg=f"state at tick {tick}")
        np.testing.assert_equal(got[2:], expected[2:], err_msg=f"events at tick {tick}")

    policy, holder = lane_policy(20.0)
    holder["core"] = RaceEnvCore(ring, P, 1, CFG)
    res = evaluate(holder["core"], policy)
    assert res.reason == "done"
    assert paced_laps == laps == [(res.lap1, res.lap1_valid), (res.lap2, res.lap2_valid)]


def test_lap_times_match_evaluate(ring):
    policy, holder = lane_policy(20.0)
    core = RaceEnvCore(ring, P, 1, CFG)
    holder["core"] = core
    res = evaluate(core, policy)
    assert res.reason == "done"

    def drive(actions, size):
        policy, holder = lane_policy(20.0)

        def recorded(obs):
            actions.append(policy(obs).copy())
            return actions[-1]

        return make_viewer(ring, recorded, holder, speed=20.0, size=size)

    actions, reference = [], []
    v, events = drive(actions, (1280, 720))
    baseline, _ = drive(reference, (320, 240))
    assert v.dashboard.layout and baseline.dashboard.layout is None
    for i in range(2000):
        if i in (2, 5):
            events.key(pygame.K_v)
        baseline.frame()
        v.frame()
        assert v.reason == baseline.reason and v.ticks == baseline.ticks
        np.testing.assert_array_equal(v.core.session.state, baseline.core.session.state)
        if len(v.laps) >= 2:
            break
    assert v.laps == baseline.laps
    assert baseline.dashboard.telemetry is None
    times = v.dashboard.telemetry.data[:, 0]
    assert times[0] <= v.sim_time - 20 < times[1] + 1e-9
    np.testing.assert_allclose(np.diff(times), T)
    assert times[-1] == pytest.approx(v.sim_time)
    np.testing.assert_array_equal(actions, reference)
    assert v.laps[0] == (res.lap1, res.lap1_valid)
    assert v.laps[1] == (res.lap2, res.lap2_valid)
    text = v.overlay_text()
    from racing.render.hud import fmt_lap
    assert fmt_lap(res.lap1) in text and fmt_lap(res.lap2) in text
    assert "1:02.000" in text                     # the reference in the HUD overlay


def test_quit_during_restart_at_4x(ring):
    straight = lambda obs: np.array([[0.0, 0.5]])
    viewer, _ = make_viewer(ring, policy=straight, end_pause=1., speed=4.)
    for _ in range(400):
        viewer.frame()
        if viewer.reason:
            break
    assert viewer.reason == "off"
    viewer.events = lambda: [pygame.event.Event(pygame.QUIT)]
    assert not viewer.frame()


@pytest.mark.parametrize("speed", [.25, 1, 2, 4, 8])
def test_audio_determinism(ring, speed):
    from racing.render.audio import EngineAudio

    clients = [make_viewer(ring, speed=speed, frame_dt=.017) for _ in range(2)]
    viewer, _ = clients[0]
    viewer.audio = EngineAudio(P, .5, .5)
    other = clients[1][0]
    traces = [[], []]

    def record(step, trace):
        def wrapped(actions, **kwargs):
            result = step(actions, **kwargs)
            trace.append((actions.copy(), result[1].copy()))
            return result
        return wrapped

    for (client, _), trace in zip(clients, traces):
        client.core.step = record(client.core.step, trace)
    for i in range(30):
        for v, events in clients:
            if i in (10, 12):
                events.key(pygame.K_p)
            if i == 22:
                events.key(pygame.K_RETURN)
            v.frame()
        assert viewer.audio.snapshot[2] == viewer.paused
        np.testing.assert_array_equal(viewer.obs, other.obs)
        np.testing.assert_array_equal(viewer.core.session.state, other.core.session.state)
        np.testing.assert_array_equal(viewer.core.session.lap_T, other.core.session.lap_T)
        np.testing.assert_array_equal(viewer.core.pedals, other.core.pedals)
        assert viewer.reason == other.reason
    assert viewer.audio.generation == 2
    assert len(traces[0]) == len(traces[1]) > 0
    for (a, r), (other_a, other_r) in zip(*traces):
        np.testing.assert_array_equal(a, other_a)
        np.testing.assert_array_equal(r, other_r)


def test_applied_audio_brake_and_end(ring):
    from unittest.mock import Mock
    viewer, _ = make_viewer(ring, policy=lambda obs: [[0, -.5]], frame_dt=.1)
    viewer.audio = Mock()
    viewer.frame()
    assert viewer.audio.update.call_args.args[3:5] == pytest.approx((0, .15))
    viewer.reason, viewer.end_left = "off", .15
    viewer.frame()
    assert viewer.audio.update.call_args.args[1]
    viewer.frame()
    viewer.audio.reset.assert_called_once()
    assert not viewer.audio.update.call_args.args[1]


def test_interpolated_marks(ring, monkeypatch):
    from racing.track import wheel_positions

    now = 0.
    v, events = make_viewer(ring, wall_clock=lambda: now)
    marks = v.tyre_marks
    monkeypatch.setattr("racing.train.watch.slip_intensity", lambda car, params: np.ones(4))
    now = 1.5 * T
    v.frame()
    assert v.ticks == 1 and marks.count == 0
    now = 4.25 * T
    v.frame()
    assert v.ticks == 4 and marks.count == 2
    v.prev[0, st.PSI] = np.pi - .01
    state = v.core.session.state.copy()
    state[0, st.PSI] = -np.pi + .01
    v.core.session = dataclasses.replace(v.core.session, state=state)
    now = 4.5 * T
    v.frame()
    assert v.ticks == 4 and marks.count == 2
    assert v.draw_state[0, st.PSI] == pytest.approx(np.pi)
    np.testing.assert_allclose(marks.tip[:, 2:4], wheel_positions(v.draw_state, P)[0])
    assert marks.now == pytest.approx(3.5 * T)
    events.key(pygame.K_p)
    now += T
    v.frame()
    assert v.paused and marks.now == pytest.approx(3.5 * T)
    v.paused = False
    v.reason, v.end_left = "off", 2*T
    now += T
    v.frame()
    np.testing.assert_allclose(marks.tip[:, 2:4], wheel_positions(v.core.session.state, P)[0])
    now += 2*T
    v.frame()
    assert marks.count == 0 and marks.tip is None and marks.now == 0


def test_interpolated_lights(ring, monkeypatch):
    from racing.render.lighting import Lighting

    poses = []
    monkeypatch.setattr(Lighting, "draw", lambda self, screen, cam, car, *rest: poses.append(car.copy()))
    v, _ = make_viewer(ring, night=True, frame_dt=1.5*T)
    v.frame()
    np.testing.assert_array_equal(poses[0], v.draw_state[0])
    assert not np.array_equal(poses[0], v.core.session.state[0])


def test_viewer_headlights(ring):
    v, events = make_viewer(ring, night=True)
    assert v.headlights
    for key in (pygame.K_h, pygame.K_h, pygame.K_v, pygame.K_RETURN):
        events.key(key)
        v.frame()
    assert v.night and not v.headlights and not v.gt3
    events.queue.append([pygame.event.Event(pygame.KEYUP, key=pygame.K_h)])
    events.key(pygame.K_h)
    v.frame()
    v.frame()
    assert v.headlights

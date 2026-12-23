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
        track, P, CFG, policy, pygame.Surface((320, 240)),
        events=events, wall_clock=FakeClock(frame_dt), speed=speed, run_name="smoke", checkpoint="best.zip",
        reference=62.0, **kw,
    )
    if holder is not None:
        holder["core"] = v.core
    return v, events


def test_starts_standing_on_start_line(tech):
    v, _ = make_viewer(tech)
    s = v.core.session
    assert s.s[0] == pytest.approx(0.0) and s.state[0, st.VX] == 0.0 and bool(s.timed[0])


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
    v, _ = make_viewer(ring, policy=straight, end_pause=1.0)
    best = 42.0                                   # a best lap from an earlier drive
    v.core.session = dataclasses.replace(v.core.session, best_lap=np.array([best]))
    for _ in range(400):
        v.frame()
        if v.reason is not None:
            break
    assert v.reason == "off"
    assert "off" in v.overlay_text().lower()
    waited = 0
    while v.reason is not None and waited < 100:
        v.frame()
        waited += 1
    assert abs(waited * 0.05 - 1.0) <= 0.05 + 1e-9    # after end_pause of wall time
    s = v.core.session
    assert s.s[0] == pytest.approx(0.0) and s.state[0, st.VX] < 1.0 and bool(s.timed[0])
    assert s.best_lap[0] == best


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


def test_lap_times_match_evaluate(ring):
    policy, holder = lane_policy(20.0)
    core = RaceEnvCore(ring, P, 1, CFG)
    holder["core"] = core
    res = evaluate(core, policy)
    assert res.reason == "done"

    def drive(actions):
        policy, holder = lane_policy(20.0)

        def recorded(obs):
            actions.append(policy(obs).copy())
            return actions[-1]

        return make_viewer(ring, recorded, holder, speed=20.0)

    actions, reference = [], []
    v, events = drive(actions)
    baseline, _ = drive(reference)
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
    np.testing.assert_array_equal(actions, reference)
    assert v.laps[0] == (res.lap1, res.lap1_valid)
    assert v.laps[1] == (res.lap2, res.lap2_valid)
    text = v.overlay_text()
    from racing.render.hud import fmt_lap
    assert fmt_lap(res.lap1) in text and fmt_lap(res.lap2) in text
    assert "1:02.000" in text                     # the reference in the HUD overlay

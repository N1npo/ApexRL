from dataclasses import replace

import numpy as np
import pytest

from racing.env import EnvConfig
from racing.physics import CarParams, state as st
from racing.render.devices import Command
from racing.practice import Practice
from racing.track import stadium, circle

P = CarParams()
CFG = EnvConfig(time_limit=.1)


def gas(obs):
    return np.array([[0., .35]])


@pytest.mark.parametrize("driver", [0, 2])
def test_clock(driver):
    calls = []
    def record(obs):
        calls.append(obs.copy())
        return gas(obs)

    policies = [record, gas]
    policies.insert(driver, None)
    a, b = [i for i in range(3) if i != driver]
    race = Practice(stadium(), P, policies, [CFG] * 3)
    assert all(s.timed[0] and s.valid[0] for s in race.sessions)
    assert not race.state[:, st.VX].any()
    race.frame(5, paused=True)
    assert race.steps == 0
    for tick in range(200):
        if tick == 80:
            race.toggle_assist()
        for dt in (.017, .016, .017):
            race.frame(dt, Command(float(tick < 40), float(tick >= 40), .1))
        np.testing.assert_allclose(race.state[a], race.state[b], atol=.001)
        assert len(calls) == tick + 1
    assert race.steps == 10000
    race.frame(.2)
    assert len(calls) == 204


def test_recoveries():
    seen = []
    def record(obs):
        seen.append(obs.copy())
        return np.zeros((1, 2))
    race = Practice(stadium(), P, [gas, gas, record, None],
                    [CFG, CFG, replace(CFG, stop_time=.05), CFG])
    race.state[0, st.Y] -= 15
    race.state[1, st.PSI] += np.pi
    race.frame(.1, Command(1, 0, .6))
    assert race.reasons == ["off", "spin", "stop", None]
    frozen = race.state.copy()
    positions = [s.s[0] for s in race.sessions[:3]]
    race.frame(1)
    race.frame(5, paused=True)
    np.testing.assert_equal(frozen[:3], race.state[:3])
    assert len(seen) == 2
    race.gear_pending = True
    race.restore(3)
    assert not race.gear_pending and not race.sessions[3].valid[0]
    assert not race.assistance.throttle
    race.frame(.95)
    assert race.reasons == [None, None, "stop", None]
    for i, s in enumerate(race.sessions[:2]):
        assert abs(s.s[0] - positions[i]) < .001
        assert abs(s.state[0, st.VX]) < .001 and s.steps[0] == 2050
    race.frame(.05)
    assert not any(race.reasons)
    for s in race.sessions:
        assert not s.valid[0] and abs(s.e_lat[0]) < .001
        assert s.steps[0] == 2100
    assert abs(race.state[2, st.VX]) < .001
    race.frame(.05)
    np.testing.assert_allclose(seen[0], seen[2], atol=1e-6)
    assert not race.reasons[2]


def test_restart():
    def fresh():
        return Practice(stadium(), P, [gas, gas], [CFG, CFG])
    race = fresh()
    race.state[0, st.Y] -= 15
    race.frame(.0505)
    assert race.reasons[0]
    for i, s in enumerate(race.sessions):
        race.sessions[i] = replace(s, best_lap=np.array([65. + i]), best_T=np.full_like(s.best_T, i))
    race.restart()
    assert not any(race.reasons) and race.steps == race.remainder == 0
    race.frame(2.1)
    for i, s in enumerate(race.sessions):
        assert s.valid[0] and s.best_lap[0] == 65 + i and np.all(s.best_T == i)
    assert all(np.isnan(s.best_T).all() for s in fresh().sessions)


def test_standings():
    race = Practice(stadium(), P, [gas] * 4, [CFG] * 4)
    for i, duration, valid in [(0, 65, True), (1, 65.241, True), (0, 62, False), (3, 65, True)]:
        s = race.sessions[i]
        times = np.linspace(0, duration, s.lap_T.size)[None, :]
        race.sessions[i] = replace(s, lap_T=times, timed=np.array([True]), valid=np.array([valid]),
                                   steps=np.array([round(duration * 1000) - 25]),
                                   progress=np.array([race.track.L - .5]), h=np.array([race.track.L - .5]),
                                   s=np.array([race.track.L - .5]))
        race.state[i, st.X] = .5
        race._finish(i, 50)
    rows = race.standings()
    assert [row[0] for row in rows] == [0, 3, 1, 2]
    assert rows[0][1:] == pytest.approx((65., 0., 2))
    assert rows[2][2] == pytest.approx(.241)
    assert np.isnan(rows[-1][2])
    assert race.sectors(0)[1].sum() == pytest.approx(65)
    assert race.last_T[0][-1] - race.last_T[0][0] == pytest.approx(62)
    assert race.sessions[1].valid[0]
    race.restore(1)
    assert not race.sessions[1].valid[0]
    for valid in (False, True):
        s = race.sessions[1]
        race.sessions[1] = replace(s, progress=np.array([race.track.L - .5]),
                                   h=np.array([race.track.L - .5]), s=np.array([race.track.L - .5]),
                                   steps=s.steps + 70000)
        race.state[1, st.X] = .5
        race._finish(1, 50)
        assert race.sessions[1].last_valid[0] == valid
        assert race.sessions[1].best_lap[0] == pytest.approx(65.241)


def test_two_laps():
    pytest.importorskip("racing.train")
    from racing.env.core import RaceEnvCore
    from tests.env.helpers import lane_actions, start
    from tests.helpers import LaneKeeper
    from scripts.verify_practice import compare

    track = circle(R=35)
    core = RaceEnvCore(track, P, 1)
    start(core)
    keeper = LaneKeeper(track, P, 14.)
    actions = {}

    def generate(obs):
        action = lane_actions(keeper, core)
        actions[obs.tobytes()] = action
        core.step(action, autoreset=False)
        return action
    compare(track, P, CFG, lambda obs: actions[obs.tobytes()], generate)


def test_individual_observations_and_actions():
    sizes = []

    def policy(obs):
        sizes.append(obs.shape)
        return [[1., -1.]]

    race = Practice(stadium(), P, [policy, policy],
                    [CFG, replace(CFG, n_points=7, brake_gain=1., steer_rate=1.)])
    race.frame(.017)
    assert sizes[0][1] - sizes[1][1] == 4 * (CFG.n_points - 7)
    np.testing.assert_allclose(race.controls[:, st.BRAKE], [.3, 1.])
    np.testing.assert_allclose(race.u, [.15, .05])
    race.frame(.033)
    assert len(sizes) == 2 and all(s.steps[0] == 50 for s in race.sessions)

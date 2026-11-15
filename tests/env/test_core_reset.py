"""Starts, autoreset, lap info, seed and batch independence (spec: start distribution, autoreset in the
batch, lap info, reproducibility by seed, independence of cars in the batch)."""

from __future__ import annotations

import numpy as np
import pytest

from racing.env.config import EnvConfig
from racing.env.core import OFF, RaceEnvCore
from racing.env.observe import obs_slices
from racing.env.profile import profile_at
from racing.physics import CarParams
from racing.physics import state as st
from racing.track import stadium, technical, wrap_angle
from tests.env.helpers import lane_actions
from tests.helpers import LaneKeeper

P = CarParams()


@pytest.fixture(scope="module")
def tech():
    return technical()


@pytest.fixture(scope="module")
def stad():
    return stadium()


def test_start_distribution(tech):
    cfg = EnvConfig(p_line=0.2)
    core = RaceEnvCore(tech, P, 10_000, cfg)
    core.reset(seed=1)
    sess = core.session
    line = sess.timed
    assert abs(line.mean() - 0.2) <= 0.02
    np.testing.assert_array_equal(sess.progress[line], 0.0)
    np.testing.assert_array_equal(sess.state[line, st.VX], 0.0)
    rest = ~line
    assert np.all(np.abs(sess.e_lat[rest]) <= 1e-6)
    assert np.all(np.abs(wrap_angle(sess.state[rest, st.PSI] - sess.theta[rest])) <= 1e-9)
    vx = sess.state[rest, st.VX]
    assert np.all(vx >= 0.0)
    assert np.all(vx <= cfg.start_speed_frac * profile_at(tech, core.profile, sess.s[rest]) + 1e-6)
    # s covers the lap
    assert sess.s[rest].min() < 0.05 * tech.L and sess.s[rest].max() > 0.95 * tech.L


def test_start_on_line_opens_timed_lap(tech):
    core = RaceEnvCore(tech, P, 4, EnvConfig(p_line=1.0))
    core.reset(seed=0)
    sess = core.session
    np.testing.assert_array_equal(sess.s, 0.0)
    np.testing.assert_array_equal(sess.timed, True)
    np.testing.assert_array_equal(sess.lap_T[:, 0], 0.0)


def _run_autoreset(stad, autoreset):
    core = RaceEnvCore(stad, P, 4)
    core.reset(seed=0)
    s0 = stad.L - 120.0
    core.reset_cars(np.ones(4, dtype=bool), s0 + np.array([0.0, 5.0, 10.0, 15.0]),
                    np.array([0.0, 0.0, 4.0, 0.0]), np.array([0.0, 0.0, 0.3, 0.0]), 20.0)
    keeper = LaneKeeper(stad, P, 20.0)
    out = []
    for _ in range(100):
        a = lane_actions(keeper, core)
        a[2] = [0.0, 0.3, 0.0]
        res = core.step(a, autoreset=autoreset)
        out.append((res, core.session))
        if res[2][2]:
            break
    return core, out


def test_autoreset_one_of_four(stad):
    core, out = _run_autoreset(stad, True)
    _, ref = _run_autoreset(stad, False)
    assert len(out) == len(ref)
    (obs, rew, term, trunc, info), sess = out[-1]
    np.testing.assert_array_equal(term, [False, False, True, False])
    assert not trunc.any()
    np.testing.assert_array_equal(info["_final_obs"], [False, False, True, False])
    assert info["reason"][2] == OFF
    sl = obs_slices(core.cfg.n_points)
    (ref_obs, ref_rew, *_), ref_sess = ref[-1]
    # the last observation of the finished episode is in the info; the car is beyond the edge
    np.testing.assert_array_equal(info["final_obs"][2], ref_obs[2])
    assert abs(info["final_obs"][2, sl["e_lat"]][0]) > 1.0
    # the returned observation is the first one of the new episode
    assert sess.steps[2] == 0
    np.testing.assert_array_equal(obs[2], core.observe()[2])
    np.testing.assert_array_equal(obs[2, sl["memory"]], 0.0)
    assert core.u[2] == 0.0
    # the reward of the final step is counted as usual
    assert rew[2] == ref_rew[2]
    # the other cars are not affected
    for i in (0, 1, 3):
        np.testing.assert_array_equal(obs[i], ref_obs[i])
        np.testing.assert_array_equal(sess.state[i], ref_sess.state[i])
        assert sess.steps[i] == len(out) * core.cfg.k


def test_closed_lap_in_info(stad):
    core = RaceEnvCore(stad, P, 1)
    core.reset_cars(np.array([True]), 0.0, 0.0, 0.0, 0.0)
    keeper = LaneKeeper(stad, P, 25.0)
    for _ in range(1200):
        _, _, term, trunc, info = core.step(lane_actions(keeper, core))
        assert not (term[0] or trunc[0])
        if np.isfinite(info["lap_time"][0]):
            break
        assert not info["lap_valid"][0]
    else:
        raise AssertionError("no lap closed")
    assert info["lap_time"][0] == core.session.last_lap[0]
    assert info["lap_valid"][0]
    assert 0.9 * stad.L / 25.0 < info["lap_time"][0] < 1.3 * stad.L / 25.0


def _random_run(track, seed, n_steps, n=8):
    core = RaceEnvCore(track, P, n)
    out = [core.reset(seed=seed)]
    rng = np.random.default_rng(1)
    for _ in range(n_steps):
        obs, rew, term, trunc, info = core.step(rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32))
        out.append((obs, rew, term, trunc, info["reason"], info["final_obs"]))
    return out


def test_seed_reproducible(tech):
    a = _random_run(tech, 7, 500)
    b = _random_run(tech, 7, 500)
    np.testing.assert_array_equal(a[0], b[0])
    resets = 0
    for x, y in zip(a[1:], b[1:]):
        for u, v in zip(x, y):
            np.testing.assert_array_equal(u, v)
        resets += int((x[2] | x[3]).sum())
    assert resets > 0                        # the run did exercise the autoreset
    c = _random_run(tech, 8, 1)
    assert not np.array_equal(a[0], c[0])


def _batch_vs_single(track, n, n_steps):
    rng = np.random.default_rng(5)
    s = rng.uniform(0.0, track.L, n)
    e = rng.uniform(-2.0, 2.0, n)
    dpsi = rng.uniform(-0.1, 0.1, n)
    vx = rng.uniform(0.0, 30.0, n)
    actions = rng.uniform(-1.0, 1.0, (n_steps, n, 3))
    actions[..., 1] = np.abs(actions[..., 1])            # keep moving: more steps on the track

    batch = RaceEnvCore(track, P, n)
    batch.reset(seed=0)
    batch.reset_cars(np.ones(n, dtype=bool), s, e, dpsi, vx)
    res_b = [batch.step(actions[t], autoreset=False) for t in range(n_steps)]
    for i in range(n):
        one = RaceEnvCore(track, P, 1)
        one.reset(seed=0)
        one.reset_cars(np.array([True]), s[i], e[i], dpsi[i], vx[i])
        for t in range(n_steps):
            obs, rew, term, trunc, _ = one.step(actions[t, i : i + 1], autoreset=False)
            ob, rb, tb, trb, _ = res_b[t]
            np.testing.assert_allclose(obs[0], ob[i], rtol=1e-6, atol=1e-6, err_msg=f"car {i}, step {t}")
            np.testing.assert_allclose(rew[0], rb[i], rtol=1e-6, atol=1e-9, err_msg=f"car {i}, step {t}")
            assert term[0] == tb[i] and trunc[0] == trb[i], (i, t)


def test_batch_vs_single_short(tech):
    _batch_vs_single(tech, 4, 60)


@pytest.mark.slow
def test_batch_vs_single(tech):
    _batch_vs_single(tech, 16, 300)

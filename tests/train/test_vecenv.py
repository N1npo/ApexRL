"""CoreVecEnv in mode inproc: shapes, end of episode in SB3 format, laps, seeds (spec rl-training)."""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.env import EnvConfig, RaceEnvCore  # noqa: E402
from racing.physics import CarParams  # noqa: E402
from racing.track import circle  # noqa: E402
from racing.train.vecenv import CoreVecEnv  # noqa: E402
from tests.env.helpers import lane_actions  # noqa: E402
from tests.helpers import LaneKeeper  # noqa: E402

D = 98


def _all(core, s=0.0, e_lat=0.0, dpsi=0.0, vx=0.0):
    return core.reset_cars(np.ones(core.n, dtype=bool), s, e_lat, dpsi, vx)


def test_shapes():
    env = CoreVecEnv("circle", 2, 8, seed=0)
    assert env.num_envs == 16
    obs = env.reset()
    assert obs.shape == (16, D) and obs.dtype == np.float32
    env.step_async(np.zeros((16, 2), dtype=np.float32))
    obs, rew, done, infos = env.step_wait()
    assert obs.shape == (16, D) and obs.dtype == np.float32
    assert rew.shape == (16,) and done.shape == (16,) and done.dtype == bool
    assert isinstance(infos, list) and len(infos) == 16
    assert env.env_is_wrapped(object) == [False] * 16
    with pytest.raises(NotImplementedError):
        env.get_attr("foo")
    env.close()


def test_off_track():
    """Leaving the track: done, not truncated, terminal observation = last one, new episode returned."""
    env = CoreVecEnv("circle", 1, 1, seed=0)
    env.reset()
    core = env.batches[0].core
    twin = RaceEnvCore(circle(), CarParams(), 1, EnvConfig())
    _all(core, vx=25.0)
    _all(twin, vx=25.0)
    a = np.array([[-1.0, 0.5]], dtype=np.float32)
    for _ in range(200):
        twin_obs, *_ = twin.step(a, autoreset=False)
        env.step_async(a)
        obs, _, done, infos = env.step_wait()
        if done[0]:
            break
    else:
        raise AssertionError("the car did not leave the track")
    info = infos[0]
    assert info["reason"] == "off"
    assert info["TimeLimit.truncated"] is False
    term = info["terminal_observation"]
    assert term.shape == (D,)
    np.testing.assert_array_equal(term, twin_obs[0])
    assert not np.array_equal(obs[0], term)                 # the first observation of the new episode
    np.testing.assert_array_equal(obs[0], core.observe()[0])


def test_time_limit():
    cfg = EnvConfig(time_limit=0.5)
    assert cfg.limit_ticks == 10
    env = CoreVecEnv("circle", 2, 4, seed=1, env_cfg=cfg)
    env.reset()
    for core in (b.core for b in env.batches):
        _all(core, s=np.linspace(0.0, 200.0, 4), vx=10.0)
    zeros = np.zeros((8, 2), dtype=np.float32)
    for tick in range(1, 11):
        env.step_async(zeros)
        _, _, done, infos = env.step_wait()
        if tick < 10:
            assert not done.any(), tick
    assert done.all()
    for info in infos:
        assert info["TimeLimit.truncated"] is True
        assert info["reason"] == "time"
        assert info["terminal_observation"].shape == (D,)


def test_lap_in_info():
    env = CoreVecEnv("circle", 1, 1, seed=0)
    env.reset()
    core = env.batches[0].core
    _all(core)
    keeper = LaneKeeper(core.track, core.params, target=20.0)
    for _ in range(600):
        env.step_async(lane_actions(keeper, core).astype(np.float32))
        _, _, done, infos = env.step_wait()
        assert not done[0]
        if "lap_time" in infos[0]:
            break
    else:
        raise AssertionError("no lap closed")
    assert infos[0]["lap_valid"] is True
    assert infos[0]["lap_time"] == pytest.approx(core.session.last_lap[0])


def _starts(env):
    return [b.core.session.s.copy() for b in env.batches]


def test_seeds():
    env = CoreVecEnv("circle", 2, 8, seed=0)
    env.seed(7)
    env.reset()
    a = _starts(env)
    assert not np.array_equal(a[0], a[1])
    env.reset()                                  # no seed: the generators go on
    assert not np.array_equal(_starts(env)[0], a[0])
    env.seed(7)
    env.reset()
    b = _starts(env)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    # the constructor seed is used on the first reset
    other = CoreVecEnv("circle", 2, 8, seed=7)
    other.reset()
    for x, y in zip(a, _starts(other)):
        np.testing.assert_array_equal(x, y)


def test_ppo_learns_a_few_steps():
    from stable_baselines3 import PPO

    env = CoreVecEnv("circle", 2, 8, seed=0)
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=64, n_epochs=1, device="cpu", seed=0)
    model.learn(256)
    assert model.num_timesteps >= 256
    env.close()

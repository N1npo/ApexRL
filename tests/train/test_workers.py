"""CoreVecEnv in mode workers: equality with inproc, lifecycle of the processes (spec rl-training)."""

import time

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.train.vecenv import CoreVecEnv  # noqa: E402

M, N, SEED, TICKS = 2, 4, 3, 200


def _wait_dead(procs, timeout=5.0):
    t0 = time.monotonic()
    while any(p.is_alive() for p in procs) and time.monotonic() - t0 < timeout:
        time.sleep(0.05)
    return [p for p in procs if p.is_alive()]


def _run(env, actions):
    out = [env.reset().copy()]
    for a in actions:
        env.step_async(a)
        obs, rew, done, infos = env.step_wait()
        trunc = [i.get("TimeLimit.truncated") for i in infos]
        term = [i.get("terminal_observation") for i in infos]
        out.append((obs.copy(), rew.copy(), done.copy(), trunc, term))
    return out


def test_workers_equal_inproc():
    rng = np.random.default_rng(0)
    actions = rng.uniform(-1.0, 1.0, size=(TICKS, M * N, 2)).astype(np.float32)
    with CoreVecEnv("circle", M, N, seed=SEED, mode="inproc") as a:
        ra = _run(a, actions)
    with CoreVecEnv("circle", M, N, seed=SEED, mode="workers") as b:
        rb = _run(b, actions)
    np.testing.assert_array_equal(ra[0], rb[0])
    ends = 0
    for t, (x, y) in enumerate(zip(ra[1:], rb[1:]), 1):
        for k in range(3):
            np.testing.assert_array_equal(x[k], y[k], err_msg=f"tick {t}, field {k}")
        assert x[3] == y[3], t
        for ta, tb in zip(x[4], y[4]):
            if ta is None:
                assert tb is None
            else:
                ends += 1
                np.testing.assert_array_equal(ta, tb)
    assert ends > 0          # random actions end some episodes, so the comparison covers them


def test_close_stops_workers():
    env = CoreVecEnv("circle", M, N, seed=0, mode="workers")
    env.reset()
    procs = list(env.workers.procs)
    assert all(p.is_alive() for p in procs)
    env.close()
    assert _wait_dead(procs) == []


def test_context_manager_stops_workers():
    with CoreVecEnv("circle", M, N, seed=0, mode="workers") as env:
        env.reset()
        procs = list(env.workers.procs)
    assert _wait_dead(procs) == []


def test_worker_error_reaches_main_process():
    env = CoreVecEnv("circle", M, N, seed=0, mode="workers")
    env.reset()
    procs = list(env.workers.procs)
    bad = [np.zeros((N + 1, 2), dtype=np.float32) for _ in range(M)]   # bypasses the shape check
    env.workers.step_async(bad)
    with pytest.raises(RuntimeError, match="Traceback") as exc:
        env.step_wait()
    assert "actions must have shape" in str(exc.value)
    assert _wait_dead(procs) == []
    env.close()


def test_managed_workers(tmp_path):
    import multiprocessing
    from stable_baselines3 import PPO
    from tests.train.smoke import ENV_CFG, smoke_config
    from racing.train.run import train
    before = set(multiprocessing.active_children())
    (tmp_path / "stop").touch()
    cfg = smoke_config(tmp_path,mode="workers",n_procs=2)
    run = train(cfg, ENV_CFG, control_dir=tmp_path)
    assert not set(multiprocessing.active_children()) - before
    assert PPO.load(run / "checkpoints/interrupted.zip").num_timesteps == 0

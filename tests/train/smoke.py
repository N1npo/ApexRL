"""Settings of the smoke training run shared by the training tests (design D13)."""

from __future__ import annotations

from racing.env import EnvConfig
from racing.train.config import TrainConfig

# short episodes and a short lap evaluation keep the smoke run in seconds
ENV_CFG = EnvConfig(time_limit=5.0, eval_time_limit=5.0)


def smoke_config(runs_dir, **kw) -> TrainConfig:
    base = dict(
        name="smoke", runs_dir=str(runs_dir), mode="inproc", n_procs=1, n_cars=8,
        total_steps=2048, n_steps=64, batch_size=256, checkpoint_every=1024, eval_every=1024,
        device="cpu", torch_threads=1, seed=0,
    )
    base.update(kw)
    return TrainConfig(**base)


def make_old_run(smoke_run, dst):
    """A copy of the smoke run whose best.zip has three actions (steer, throttle, brake), as before D14."""
    import shutil

    import gymnasium as gym
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv

    from racing.env.observe import obs_dim

    class _Old(gym.Env):
        observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim(ENV_CFG.n_points),), np.float32)
        action_space = gym.spaces.Box(-1.0, 1.0, (3,), np.float32)

        def reset(self, *, seed=None, options=None):
            return np.zeros(self.observation_space.shape, np.float32), {}

        def step(self, action):
            return np.zeros(self.observation_space.shape, np.float32), 0.0, True, False, {}

    dst.mkdir(parents=True)
    shutil.copy(smoke_run / "config.json", dst / "config.json")
    PPO("MlpPolicy", DummyVecEnv([_Old]), n_steps=8, batch_size=8, device="cpu").save(dst / "best.zip")
    return dst

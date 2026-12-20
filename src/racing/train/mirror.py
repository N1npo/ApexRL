"""Random left/right reflection for entire vectorized episodes."""

import numpy as np
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
from stable_baselines3.common.vec_env.base_vec_env import VecEnvStepReturn

from racing.env.observe import obs_slices


def mirror_observations(obs: np.ndarray, n_points: int) -> np.ndarray:
    """Return a reflected copy of an (N, D) observation batch."""
    sl = obs_slices(n_points)
    out = obs.copy()
    for dst, src in (("left", "right"), ("right", "left")):
        out[:, sl[f"{dst}_x"]] = obs[:, sl[f"{src}_x"]]
        out[:, sl[f"{dst}_y"]] = -obs[:, sl[f"{src}_y"]]
    for key in ("e_lat", "dpsi", "vy", "r", "ay"):
        out[:, sl[key]] *= -1
    out[:, sl["memory"].start] *= -1
    wheels = [1, 0, 3, 2]
    out[:, sl["kappa"]] = obs[:, sl["kappa"]][:, wheels]
    out[:, sl["alpha"]] = -obs[:, sl["alpha"]][:, wheels]
    return out


class MirrorEpisodes(VecEnvWrapper):
    """Choose a fixed orientation independently for each new episode."""

    def __init__(self, venv: VecEnv, n_points: int, seed: int):
        super().__init__(venv)
        self._n_points = n_points
        self._rng = np.random.default_rng(seed)
        self._mask = np.zeros(self.num_envs, dtype=bool)

    def _orient(self, obs: np.ndarray) -> np.ndarray:
        out = obs.copy()
        out[self._mask] = mirror_observations(obs[self._mask], self._n_points)
        return out

    def reset(self) -> np.ndarray:
        obs = self.venv.reset()
        self._mask[:] = self._rng.random(self.num_envs) < 0.5
        return self._orient(obs)

    def step_async(self, actions: np.ndarray) -> None:
        forwarded = actions.copy()
        forwarded[self._mask, 0] *= -1
        self.venv.step_async(forwarded)

    def step_wait(self) -> VecEnvStepReturn:
        obs, rewards, dones, infos = self.venv.step_wait()
        # SB3 has already reset done slots, but their final frames still use the old mask.
        infos = list(infos)
        for i in np.flatnonzero(dones & self._mask):
            terminal = infos[i].get("terminal_observation")
            if terminal is not None:
                reflected = mirror_observations(terminal[None, :], self._n_points)[0]
                infos[i] = dict(infos[i], terminal_observation=reflected)
        self._mask[dones] = self._rng.random(np.count_nonzero(dones)) < 0.5
        return self._orient(obs), rewards, dones, infos

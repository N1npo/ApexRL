"""Gymnasium environment of one car: the core with N = 1 plus rgb_array rendering (design D10 of add-env).

pygame and ``racing.render.draw`` are imported on the first ``render()`` only, so this
module imports without pygame. The frame is a function of the state: a heading-up camera
centred on the car with a fixed scale, no smoothing over time.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from racing.physics import CarParams
from racing.physics import state as st
from racing.track import Track

from .config import EnvConfig
from .core import ACTION_DIM, REASONS, RaceEnvCore
from .vector import single_spaces


class RaceEnv(gym.Env):
    """One car on one track. The episode does not reset by itself: call ``reset()`` after it ends.

    The info of a step holds ``reason`` (a name from ``REASONS``) and ``episode_time``;
    ``lap_time`` and ``lap_valid`` are added only in a step that closed a lap (no NaN
    placeholder, so equal steps give equal infos).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        track: Track,
        params: CarParams | None = None,
        cfg: EnvConfig | None = None,
        render_mode: str | None = None,
    ) -> None:
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.core = RaceEnvCore(track, params if params is not None else CarParams(), 1, cfg)
        self.observation_space, self.action_space = single_spaces(self.core.obs_dim)
        self.render_mode = render_mode
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / self.core.cfg.T))}
        self._frame: dict[str, Any] | None = None

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        self.core.rng = self.np_random
        return self.core.reset()[0], {}

    def step(self, action):
        a = np.asarray(action)
        if a.shape != (ACTION_DIM,):
            raise ValueError(f"action must have shape ({ACTION_DIM},), got {a.shape}")
        obs, reward, terminated, truncated, info = self.core.step(a[None, :], autoreset=False)
        out: dict[str, Any] = {
            "reason": REASONS[int(info["reason"][0])],
            "episode_time": float(info["episode_time"][0]),
        }
        if np.isfinite(info["lap_time"][0]):
            out["lap_time"] = float(info["lap_time"][0])
            out["lap_valid"] = bool(info["lap_valid"][0])
        return obs[0], float(reward[0]), bool(terminated[0]), bool(truncated[0]), out

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        import pygame

        from racing.render.camera import HEADING_UP, Camera, target_phi
        from racing.render.draw import TrackArt, draw_frame, frame_array

        cfg = self.core.cfg
        w, h = (int(v) for v in cfg.render_size)
        if self._frame is None:
            self._frame = {"surface": pygame.Surface((w, h)), "art": TrackArt(self.core.track)}
        sess = self.core.session
        car = sess.state[0]
        cam = Camera(
            cx=float(car[st.X]), cy=float(car[st.Y]), phi=target_phi(HEADING_UP, float(car[st.PSI])),
            scale=cfg.render_scale, W=w, H=h, mode=HEADING_UP,
        )
        surface = self._frame["surface"]
        draw_frame(surface, self._frame["art"], sess, cam, steer=self.core.u * self.core.params.delta_max,
                   params=self.core.params)
        return frame_array(surface)

    def close(self) -> None:
        self._frame = None

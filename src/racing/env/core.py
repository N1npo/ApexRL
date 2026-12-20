"""Batched environment core: N cars on one track, numpy only (design D1, D3, D4, D6-D9 of add-env).

The computations are pure functions over (N, ...) arrays; the mutable state of an episode
(session, steering position, counters, random generator) lives only in :class:`RaceEnvCore`,
because the Gymnasium interface is mutable itself. Physics and the session stay pure.
"""

from __future__ import annotations

import numpy as np

from racing.physics import CarParams
from racing.physics import state as st
from racing.sim import Session, advance, make_session, place
from racing.track import Track, wrap_angle

from .config import EnvConfig
from .observe import Scales, obs_dim, observe
from .profile import max_speed, profile_at, safe_speed_profile

ACTION_DIM = 2   # steering target, pedal (> 0 throttle, < 0 brake)

# reasons of the end of an episode, in priority order (design D7); 0 = the episode goes on
NONE, OFF, SPIN, STOP, TIME = 0, 1, 2, 3, 4
REASONS = ("none", "off", "spin", "stop", "time")


def apply_actions(actions, u, cfg: EnvConfig, params: CarParams) -> tuple[np.ndarray, np.ndarray]:
    """Physics controls (N, 4) and the new steering position u (N,) for actions (N, 2) (design D3, D14 of add-training).

    Actions are clipped to [-1, 1]. u moves towards the steering target by at most
    steer_rate * T per agent step (reaching it exactly when it is closer); the wheel angle
    is u * delta_max with no grip-limit assist. One pedal axis p: throttle max(p, 0), brake
    brake_gain * max(-p, 0) (design D1 of add-brake-gain: full pedal stays below the front
    lock-up threshold), never both; gear_request 0 keeps gear D. Inputs are not modified.
    """
    a = np.clip(np.asarray(actions, dtype=np.float64), -1.0, 1.0)
    u = np.asarray(u, dtype=np.float64)
    d = cfg.steer_rate * cfg.T
    diff = a[:, 0] - u
    u_new = np.where(np.abs(diff) <= d, a[:, 0], u + np.copysign(d, diff))
    controls = np.zeros((a.shape[0], st.CONTROL_DIM))
    controls[:, st.THROTTLE] = np.maximum(a[:, 1], 0.0)
    controls[:, st.BRAKE] = cfg.brake_gain * np.maximum(-a[:, 1], 0.0)
    controls[:, st.STEER] = u_new * params.delta_max
    return controls, u_new


class RaceEnvCore:
    """N cars of one car model on one track; reset by mask and step for the whole batch.

    ``session`` is the current race session, ``u`` (N,) the steering positions and
    ``pedals`` (N, 2) the throttle and brake of the last step. Observations are float32
    (N, D), rewards float64 (N,).
    """

    def __init__(self, track: Track, params: CarParams, n: int, cfg: EnvConfig | None = None) -> None:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"n must be an int >= 1, got {n!r}")
        self.track = track
        self.params = params
        self.n = int(n)
        self.cfg = cfg if cfg is not None else EnvConfig()
        self.v_max = max_speed(params)
        self.profile = safe_speed_profile(track, params, self.cfg.a_ref)
        self.scales = Scales.make(self.cfg, params)
        self.obs_dim = obs_dim(self.cfg.n_points)
        self.reward_scale = self.cfg.reward_scale if self.cfg.reward_scale is not None else self.v_max * self.cfg.T
        self.session: Session | None = None
        self.u = np.zeros(self.n)
        self.pedals = np.zeros((self.n, 2))
        self.ticks_stopped = np.zeros(self.n, dtype=np.int64)
        self.rng = np.random.default_rng()

    # --- observation ---
    def observe(self) -> np.ndarray:
        """Observations (N, D) of the current state."""
        return observe(self.track, self.params, self._require(), self.u, self.pedals, self.cfg, self.scales)

    def _require(self) -> Session:
        if self.session is None:
            raise RuntimeError("call reset() before step()")
        return self.session

    # --- resets ---
    def reset(self, seed: int | None = None) -> np.ndarray:
        """Start a new episode for every car from the start distribution; returns the observations (N, D).

        ``seed`` re-creates the random generator of the core (design D8); without it the
        generator continues.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mask = np.ones(self.n, dtype=bool)
        return self.reset_cars(mask, *self.draw_starts(self.n))

    def draw_starts(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Random starts (s, e_lat, dpsi, vx), each (count,), for cars in index order (design D8).

        With probability p_line a standing start on the start line, otherwise s ~ U(0, L) on
        the centerline along the tangent with vx ~ U(0, f * v_safe(s)).
        """
        cfg = self.cfg
        line = self.rng.random(count) < cfg.p_line
        m = int(np.count_nonzero(~line))
        s = np.zeros(count)
        vx = np.zeros(count)
        s_r = self.rng.random(m) * self.track.L
        s[~line] = s_r
        vx[~line] = self.rng.random(m) * cfg.start_speed_frac * profile_at(self.track, self.profile, s_r)
        z = np.zeros(count)
        return s, z, z.copy(), vx

    def reset_cars(self, mask, s, e_lat, dpsi, vx) -> np.ndarray:
        """Start a new episode for the cars in ``mask`` at track coordinates rolling at ``vx``.

        The coordinates broadcast to (number of selected cars,). Before the first reset the
        mask must select every car. Returns the observations (N, D).
        """
        m = np.asarray(mask, dtype=bool)
        if m.shape != (self.n,):
            raise ValueError(f"mask must have shape ({self.n},), got {m.shape}")
        if self.session is None:
            if not m.all():
                raise RuntimeError("the first reset must start every car")
            coords = [np.broadcast_to(np.asarray(a, dtype=np.float64), (self.n,)) for a in (s, e_lat, dpsi, vx)]
            self.session = make_session(self.track, self.params, *coords, dt=self.cfg.dt)
        else:
            self.session = place(self.track, self.params, self.session, m, s, e_lat, dpsi, vx)
        self.u[m] = 0.0
        self.pedals[m] = 0.0
        self.ticks_stopped[m] = 0
        return self.observe()

    # --- step ---
    def step(self, actions, autoreset: bool = True):
        """One agent step of all cars: (obs, reward, terminated, truncated, info) (design D3, D6, D7, D9).

        Cars whose episode ended get a new random start in the same step (unless
        ``autoreset`` is False); their returned observation is the first one of the new
        episode and the last one of the finished episode is ``info["final_obs"]`` (rows
        selected by ``info["_final_obs"]``). The info also holds ``lap_time`` of a lap
        closed in this step (NaN if none), ``lap_valid``, the ``reason`` code (``REASONS``)
        and ``episode_time``, the time of the episode before any reset.
        """
        sess = self._require()
        a = np.asarray(actions)
        if a.shape != (self.n, ACTION_DIM):
            raise ValueError(f"actions must have shape ({self.n}, {ACTION_DIM}), got {a.shape}")
        controls, self.u = apply_actions(a, self.u, self.cfg, self.params)
        new, events = advance(self.track, self.params, sess, controls, self.cfg.k)
        self.session = new
        self.pedals = controls[:, [st.THROTTLE, st.BRAKE]].copy()
        reward = (new.progress - sess.progress) / self.reward_scale

        lap_time = np.full(self.n, np.nan)
        lap_valid = np.zeros(self.n, dtype=bool)
        lap_time[events.lap_car] = events.lap_time
        lap_valid[events.lap_car] = events.lap_valid
        reason = self._end_reason(new)
        terminated = (reason > NONE) & (reason < TIME)
        truncated = reason == TIME
        done = terminated | truncated
        obs = self.observe()
        final_obs = np.where(done[:, None], obs, np.float32(0.0))
        info = {
            "lap_time": lap_time,
            "lap_valid": lap_valid,
            "reason": reason,
            "episode_time": new.time.copy(),
            "final_obs": final_obs,
            "_final_obs": done,
        }
        if autoreset and done.any():
            obs = self.reset_cars(done, *self.draw_starts(int(np.count_nonzero(done))))
        return obs, reward, terminated, truncated, info

    def _end_reason(self, new: Session) -> np.ndarray:
        """Reason code (N,) int8 of the end of each episode after a step; counters in whole steps (design D7)."""
        cfg = self.cfg
        state = new.state
        self.ticks_stopped = np.where(state[:, st.VX] < cfg.stop_speed, self.ticks_stopped + 1, 0)
        episode_ticks = new.steps // cfg.k
        checks = (
            (OFF, new.off),
            (SPIN, np.abs(wrap_angle(state[:, st.PSI] - new.theta)) > cfg.spin_angle),
            (STOP, self.ticks_stopped > cfg.stop_ticks),
            (TIME, episode_ticks >= cfg.limit_ticks),
        )
        reason = np.zeros(self.n, dtype=np.int8)
        for code, hit in reversed(checks):          # the highest priority is written last
            reason[hit] = code
        return reason

"""Observation of N cars: track edges ahead in car axes, pose, dynamics, control memory (design D4 of add-env).

Layout of the vector (D = 4P + 18)::

    [ left_x(P), left_y(P), right_x(P), right_y(P),     edges in car axes (x forward, y left)
      e_lat/w_half, dpsi,                               pose on the track
      vx, vy, r, ax_f, ay_f, kappa(4), alpha(4),        dynamics
      u, throttle_prev, brake_prev ]                    memory

Normalization divides by constants derived from the config and the car (:class:`Scales`);
only e_lat is divided by the local half-width of the track. There is no s and no lap number.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from racing.physics import CarParams
from racing.physics import state as st
from racing.sim import Session
from racing.track import Track, pose_at, width_at, wrap_angle

from .config import EnvConfig
from .profile import max_speed

_TAIL = (("e_lat", 1), ("dpsi", 1), ("vx", 1), ("vy", 1), ("r", 1), ("ax", 1), ("ay", 1),
         ("kappa", 4), ("alpha", 4), ("memory", 3))


def obs_dim(n_points: int) -> int:
    """Length of the observation vector for P points per edge."""
    return 4 * n_points + sum(w for _, w in _TAIL)


def obs_slices(n_points: int) -> dict[str, slice]:
    """Named parts of the observation vector."""
    out, i = {}, 0
    for name in ("left_x", "left_y", "right_x", "right_y"):
        out[name] = slice(i, i + n_points)
        i += n_points
    for name, w in _TAIL:
        out[name] = slice(i, i + w)
        i += w
    return out


def lookahead_offsets(cfg: EnvConfig) -> np.ndarray:
    """Offsets of the edge points along s: d_i = H (i / (P - 1))^2, from 0 to H."""
    i = np.arange(cfg.n_points, dtype=np.float64)
    return cfg.horizon * (i / (cfg.n_points - 1)) ** 2


@dataclass(frozen=True, eq=False)
class Scales:
    """Constant observation scales (no running statistics).

    ``div`` (D,) divides the raw vector element-wise; its e_lat entry is 1 because e_lat is
    divided by the half-width of the track at the projection, which depends on s.
    """

    edge: np.ndarray      # (P,) m, scale of edge point i (x and y alike): max(d_i, edge_scale_min)
    dpsi: float           # rad
    v: float              # m/s, v_max of the car
    r: float              # rad/s
    a: float              # m/s^2, peak lateral acceleration at v_max with downforce
    kappa: float
    alpha: float          # rad
    div: np.ndarray       # (D,)

    @classmethod
    def make(cls, cfg: EnvConfig, params: CarParams) -> Scales:
        p = params
        edge = np.maximum(lookahead_offsets(cfg), cfg.edge_scale_min)
        v = max_speed(p)
        a = p.mu_y0 * (p.m * p.g + 0.5 * p.rho * p.ClA * v * v) / p.m
        sl = obs_slices(cfg.n_points)
        div = np.ones(obs_dim(cfg.n_points))
        for name in ("left_x", "left_y", "right_x", "right_y"):
            div[sl[name]] = edge
        div[sl["dpsi"]] = np.pi
        div[sl["vx"]] = div[sl["vy"]] = v
        div[sl["r"]] = cfg.r_scale
        div[sl["ax"]] = div[sl["ay"]] = a
        div[sl["kappa"]] = p.kappa_peak
        div[sl["alpha"]] = p.alpha_peak
        # memory [u, throttle, brake]: the brake is physical (brake_gain * pedal), dividing by
        # brake_gain gives the brake part of the action in [0, 1] (design D2 of add-brake-gain)
        div[sl["memory"].start + 2] = cfg.brake_gain
        for arr in (edge, div):
            arr.flags.writeable = False
        return cls(edge=edge, dpsi=np.pi, v=v, r=cfg.r_scale, a=a, kappa=p.kappa_peak, alpha=p.alpha_peak, div=div)


def observe(
    track: Track,
    params: CarParams,
    session: Session,
    u,
    pedals,
    cfg: EnvConfig,
    scales: Scales,
    dtype=np.float32,
) -> np.ndarray:
    """Normalized observations (N, D) of all cars of the session.

    ``u`` (N,) is the steering position after the last agent step, ``pedals`` (N, 2) the
    throttle and brake of that step. Edge point i lies on the edge at s + d_i from the
    last CG projection of the session and is expressed in car axes: R(-psi) (p - [x, y]).
    ``params`` is accepted for symmetry with the other functions; the scales already
    carry what the observation needs from the car.
    """
    state = session.state
    d = lookahead_offsets(cfg)
    s_i = session.s[:, None] + d[None, :]
    wl, wr = width_at(track, s_i)
    zero = np.zeros_like(s_i)
    lx, ly, _ = pose_at(track, s_i, wl, zero)
    rx, ry, _ = pose_at(track, s_i, -wr, zero)
    x, y, psi = state[:, st.X, None], state[:, st.Y, None], state[:, st.PSI]
    c, s = np.cos(psi)[:, None], np.sin(psi)[:, None]

    wl0, wr0 = width_at(track, session.s)
    raw = np.concatenate(
        [
            c * (lx - x) + s * (ly - y),
            -s * (lx - x) + c * (ly - y),
            c * (rx - x) + s * (ry - y),
            -s * (rx - x) + c * (ry - y),
            (session.e_lat / (0.5 * (wl0 + wr0)))[:, None],
            wrap_angle(psi - session.theta)[:, None],
            state[:, [st.VX, st.VY, st.R, st.AX_F, st.AY_F]],
            state[:, st.KAPPA],
            state[:, st.ALPHA],
            np.asarray(u, dtype=np.float64)[:, None],
            np.asarray(pedals, dtype=np.float64),
        ],
        axis=1,
    )
    return (raw / scales.div).astype(dtype)

"""Race session state of N cars and its creation in track coordinates (design D2, D3).

The session holds what the track leaves to the caller: search hints, the last CG
projection (s, e_lat and the tangent heading theta), the accumulated and maximum
progress, time, track-limit flags and lap timing. Functions are pure: they return a new
:class:`Session` and never modify the input one.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import NamedTuple

import numpy as np

from racing.physics import CarParams, make_state, step_n
from racing.physics import state as st
from racing.track import (
    Track, crossings, off_track, pose_at, progress_delta, project, wheels_on_track, width_at,
)


@dataclass(frozen=True, eq=False)
class Session:
    """Immutable state of N cars on one track (all arrays are read-only, first dimension N).

    Time is stored as an integer step count, ``time = steps * dt``, so it does not
    accumulate round-off. ``lap_T`` and ``best_T`` hold boundary times (K + 1 columns:
    boundaries 0..K-1 of the lap and the start line closing it), NaN where not crossed.
    """

    state: np.ndarray        # (N, 21) physical state
    dt: float                # physics step, s
    steps: np.ndarray        # (N,) int64, physics steps since creation or restart of the car
    hint: np.ndarray         # (N,) int64, segment of the last CG projection
    s: np.ndarray            # (N,) s of the last CG projection
    e_lat: np.ndarray        # (N,) lateral offset of the last CG projection, m
    theta: np.ndarray        # (N,) tangent heading of the last CG projection (unwrapped table heading)
    progress: np.ndarray     # (N,) accumulated progress, m
    h: np.ndarray            # (N,) maximum progress reached, m
    off: np.ndarray          # (N,) bool, all 4 wheels beyond the edge at the end of the last advance
    timed: np.ndarray        # (N,) bool, the current lap is timed (not an out lap)
    valid: np.ndarray        # (N,) bool, the current lap is valid
    lap_T: np.ndarray        # (N, K + 1) boundary times of the current lap
    last_lap: np.ndarray     # (N,) last closed lap time (NaN if none)
    last_valid: np.ndarray   # (N,) bool, validity of the last closed lap
    best_lap: np.ndarray     # (N,) best valid lap time (NaN if none)
    best_T: np.ndarray       # (N, K + 1) boundary times of the best lap

    def __post_init__(self) -> None:
        for f in fields(self):
            a = getattr(self, f.name)
            if isinstance(a, np.ndarray):
                a.flags.writeable = False

    @property
    def n(self) -> int:
        return self.state.shape[0]

    @property
    def time(self) -> np.ndarray:
        """Time of each car since its creation or restart, s."""
        return self.steps * self.dt


def _arrays(session: Session) -> dict:
    """Writable copies of all fields (for building the next session)."""
    out = {}
    for f in fields(session):
        a = getattr(session, f.name)
        out[f.name] = a.copy() if isinstance(a, np.ndarray) else a
    return out


def _place(track: Track, params: CarParams, s, e_lat, dpsi, vx, cars=None) -> dict:
    """Fields of freshly placed cars (design D3); validates the placement.

    ``cars`` are the session indices of the placed cars, used in error messages (default 0..n-1).
    """
    s, e_lat, dpsi, vx = np.broadcast_arrays(
        *(np.atleast_1d(np.asarray(a, dtype=np.float64)) for a in (s, e_lat, dpsi, vx))
    )
    n = s.shape[0]
    if s.ndim != 1:
        raise ValueError(f"car coordinates must be 1-D, got shape {s.shape}")
    wl, wr = width_at(track, s)
    bad = np.nonzero((e_lat < -wr) | (e_lat > wl))[0]
    if bad.size:
        i = int(bad[0])
        car = i if cars is None else int(cars[i])
        raise ValueError(
            f"car {car}: e_lat = {e_lat[i]:g} m is outside the track [-{wr[i]:g}, {wl[i]:g}] m at s = {s[i]:g} m"
        )

    x, y, psi = pose_at(track, s, e_lat, dpsi)
    state = make_state(n, params=params)
    state[:, st.X], state[:, st.Y], state[:, st.PSI] = x, y, psi
    state[:, st.VX] = vx
    state[:, st.OMEGA] = vx[:, None] / np.asarray(params.wheel_radius)[None, :]

    proj = project(track, x, y)
    on, _ = wheels_on_track(track, state, params, hint=proj.seg)
    off = off_track(on)
    s_mod = np.mod(s, track.L)
    timed = s_mod == 0.0
    k = track.minisector_s.size
    lap_T = np.full((n, k + 1), np.nan)
    lap_T[timed, 0] = 0.0
    return dict(
        state=state,
        steps=np.zeros(n, dtype=np.int64),
        hint=proj.seg.astype(np.int64),
        s=proj.s,
        e_lat=proj.e_lat,
        theta=proj.theta,
        progress=s_mod.copy(),
        h=s_mod.copy(),
        off=off,
        timed=timed,
        valid=~off,
        lap_T=lap_T,
    )


def make_session(track: Track, params: CarParams, s, e_lat, dpsi, vx, dt: float = 1e-3) -> Session:
    """Session of N cars placed at track coordinates (s, e_lat, dpsi) rolling at ``vx``.

    Inputs broadcast to (N,). The wheels roll without slip, gear D, time 0, progress = s.
    A car exactly on the start line (s mod L == 0) starts a timed lap at t = 0, the others
    drive an out lap. Raises ``ValueError`` (with the car index and e_lat) if a car is
    placed beyond the track edge.
    """
    f = _place(track, params, s, e_lat, dpsi, vx)
    n = f["state"].shape[0]
    k = track.minisector_s.size
    return Session(
        dt=float(dt),
        last_lap=np.full(n, np.nan),
        last_valid=np.zeros(n, dtype=bool),
        best_lap=np.full(n, np.nan),
        best_T=np.full((n, k + 1), np.nan),
        **f,
    )


class Events(NamedTuple):
    """Events of one advance as flat arrays with the car index (design D6)."""

    car: np.ndarray         # (C,) int64, boundaries passed for the first time (incl. the start line)
    lap: np.ndarray         # (C,) int64, lap number of the boundary (from the accumulated progress)
    boundary: np.ndarray    # (C,) int64, boundary index on the lap (0 = start line)
    time: np.ndarray        # (C,) crossing time, steps * dt + alpha * k * dt
    lap_car: np.ndarray     # (Q,) int64, closed timed laps: car index
    lap_index: np.ndarray   # (Q,) int64, number of the closed lap
    lap_time: np.ndarray    # (Q,) lap time, s
    lap_valid: np.ndarray   # (Q,) bool, the lap is valid
    went_off: np.ndarray    # (N,) bool, the car left the track during this advance


def advance(track: Track, params: CarParams, session: Session, controls, k: int) -> tuple[Session, Events]:
    """k physics steps with constant controls, then localization, progress, track limits and timing.

    Order (design D4): physics -> CG projection with hints -> progress over the start line
    -> wheels (track limits checked once, at the end) -> boundary crossings with the time
    inside the advance -> lap timing (design D5). The input session is not modified.
    """
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    state = step_n(session.state, controls, params, session.dt, k)
    return _finish_advance(track, params, session, state, k)


def advance_with_abs(track, params, session, controls, k, car, history):
    """Manual only. Return session, events and last-step ABS state for the next frame."""
    from racing.physics.dynamics import step_n_abs

    state, history = step_n_abs(session.state, controls, params, session.dt, k, car, history)
    result, events = _finish_advance(track, params, session, state, k)
    return result, events, history


def _finish_advance(track, params, session, state, k):
    """Localize and account for timing once for the whole frame."""
    dt = session.dt
    f = _arrays(session)
    proj = project(track, state[:, st.X], state[:, st.Y], hint=session.hint)
    p_new = session.progress + progress_delta(track, session.s, proj.s)
    on, _ = wheels_on_track(track, state, params, hint=proj.seg)
    off = off_track(on)
    went_off = off & ~session.off
    cr = crossings(track, session.progress, p_new, session.h)
    t_cross = session.steps[cr.car] * dt + cr.alpha * (k * dt)

    lap_T, timed, valid = f["lap_T"], f["timed"], f["valid"]
    n_b = lap_T.shape[1] - 1
    lap_car, lap_index, lap_time, lap_valid = [], [], [], []
    for i, lap, b, t in zip(cr.car.tolist(), cr.lap.tolist(), cr.boundary.tolist(), t_cross.tolist()):
        if b > 0:
            if timed[i]:
                lap_T[i, b] = t
            continue
        if timed[i]:                                          # close the timed lap
            lap_T[i, n_b] = t
            t_lap = t - lap_T[i, 0]
            f["last_lap"][i], f["last_valid"][i] = t_lap, valid[i]
            lap_car.append(i)
            lap_index.append(lap - 1)
            lap_time.append(t_lap)
            lap_valid.append(bool(valid[i]))
            if valid[i] and not t_lap >= f["best_lap"][i]:     # NaN best: any valid lap is better
                f["best_lap"][i] = t_lap
                f["best_T"][i] = lap_T[i]
        lap_T[i] = np.nan                                     # open the next timed lap
        lap_T[i, 0] = t
        timed[i] = True
        valid[i] = not off[i]                                 # decided by the state at the end (D4)
    valid &= ~off                                             # leaving the track invalidates the open lap

    f.update(
        state=state,
        steps=session.steps + k,
        hint=proj.seg.astype(np.int64),
        s=proj.s,
        e_lat=proj.e_lat,
        theta=proj.theta,
        progress=p_new,
        h=cr.h_new,
        off=off,
    )
    events = Events(
        car=cr.car, lap=cr.lap, boundary=cr.boundary, time=t_cross,
        lap_car=np.array(lap_car, dtype=np.int64),
        lap_index=np.array(lap_index, dtype=np.int64),
        lap_time=np.array(lap_time, dtype=np.float64),
        lap_valid=np.array(lap_valid, dtype=bool),
        went_off=went_off,
    )
    return Session(**f), events


def _selected(session: Session, mask) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    if m.shape != (session.n,):
        raise ValueError(f"mask must have shape ({session.n},), got {m.shape}")
    return np.nonzero(m)[0]


def recover(track: Track, params: CarParams, session: Session, mask) -> Session:
    """Put the selected cars standing on the centerline at their current s, heading along the tangent.

    Velocities, wheel speeds, slips and filtered accelerations become 0, gear D. Time,
    progress and lap timing continue; the current lap becomes invalid (design D7). The
    other cars are copied unchanged.
    """
    idx = _selected(session, mask)
    f = _arrays(session)
    if idx.size:
        x, y, psi = pose_at(track, session.s[idx], 0.0, 0.0)
        state = make_state(idx.size, params=params)
        state[:, st.X], state[:, st.Y], state[:, st.PSI] = x, y, psi
        f["state"][idx] = state
        proj = project(track, x, y)
        f["hint"][idx] = proj.seg
        f["s"][idx] = proj.s
        f["e_lat"][idx] = proj.e_lat
        f["theta"][idx] = proj.theta
        f["off"][idx] = False
        f["valid"][idx] = False
    return Session(**f)


def place(track: Track, params: CarParams, session: Session, mask, s, e_lat, dpsi, vx) -> Session:
    """Place the selected cars at track coordinates (s, e_lat, dpsi) rolling at ``vx`` (design D2 of add-env).

    The coordinates broadcast to (number of selected cars,). The cars are set up exactly as
    by :func:`make_session`: time 0, progress s mod L, a timed lap only on the start line,
    an out lap elsewhere. The last and the best lap are kept; the other cars are copied
    unchanged. Raises ``ValueError`` (with the car index and e_lat) for a placement beyond
    the track edge.
    """
    idx = _selected(session, mask)
    f = _arrays(session)
    if idx.size:
        coords = [np.asarray(a, dtype=np.float64) for a in (s, e_lat, dpsi, vx)]
        try:
            coords = [np.broadcast_to(a, (idx.size,)) for a in coords]
        except ValueError:
            shapes = ", ".join(str(a.shape) for a in coords)
            raise ValueError(f"coordinates {shapes} do not broadcast to the {idx.size} selected cars") from None
        for name, value in _place(track, params, *coords, cars=idx).items():
            f[name][idx] = value
    return Session(**f)


def restart(track: Track, params: CarParams, session: Session, mask) -> Session:
    """Restart the selected cars standing on the start line (s = e_lat = dpsi = 0).

    Time and progress become 0 and a timed valid lap opens at t = 0, as in
    :func:`make_session`; the last and the best lap are kept (design D7). The other cars
    are copied unchanged. Same as :func:`place` with zero coordinates and speed.
    """
    return place(track, params, session, mask, 0.0, 0.0, 0.0, 0.0)

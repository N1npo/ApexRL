"""Integration: a car laps the stadium under step_n with hinted projection and timing (tasks 8.1)."""

from __future__ import annotations

import numpy as np

from racing.physics import CarParams, make_controls, make_state, step_n
from racing.physics import state as st
from racing.track import (
    crossings,
    heading_error,
    lap_table,
    off_track,
    pose_at,
    progress_delta,
    project,
    split_times,
    stadium,
    wheels_on_track,
)
from tests.physics.helpers import SpeedPI

K = 30
DT = 1e-3
DT_AGENT = K * DT
V_TARGET = 25.0
K_E = 0.06       # rad of steer per m of lateral offset
K_PSI = 0.6      # rad of steer per rad of heading error


def test_two_laps_on_stadium():
    track = stadium()
    p = CarParams()
    x, y, psi = pose_at(track, np.array([0.0]), np.array([0.0]), np.array([0.0]))
    s = make_state(1, x=float(x[0]), y=float(y[0]), psi=float(psi[0]), vx=V_TARGET, params=p)

    proj = project(track, s[:, st.X], s[:, st.Y])
    hint = proj.seg
    s_track = proj.s
    progress = np.zeros(1)
    h = np.zeros(1)
    speed = SpeedPI(V_TARGET)

    # the car starts standing on the start line: lap 0 begins at t = 0
    laps_l, bnd_l, time_l = [0], [0], [0.0]
    t = 0.0
    n_steps = 0
    while progress[0] < 2.0 * track.L + 5.0:
        dpsi = heading_error(proj, s[:, st.PSI])
        kappa = track.kappa[proj.seg]
        steer = p.L * kappa - K_E * proj.e_lat - K_PSI * dpsi
        thr, brk = speed(s, DT_AGENT)
        c = make_controls(1, throttle=thr, brake=brk, steer=float(steer[0]))

        v_old = float(np.hypot(s[0, st.VX], s[0, st.VY]))
        s = step_n(s, c, p, DT, K)
        v_new = float(np.hypot(s[0, st.VX], s[0, st.VY]))

        proj = project(track, s[:, st.X], s[:, st.Y], hint=hint)
        assert not proj.fallback[0], f"fallback to global search at step {n_steps}"
        hint = proj.seg

        ds = progress_delta(track, s_track, proj.s)
        assert abs(ds[0] - 0.5 * (v_old + v_new) * DT_AGENT) <= 0.2, f"s jump at step {n_steps}"
        s_track = proj.s

        on, _ = wheels_on_track(track, s, p, hint=hint)
        assert not off_track(on)[0]

        p_new = progress + ds
        cr = crossings(track, progress, p_new, h)
        laps_l += list(cr.lap)
        bnd_l += list(cr.boundary)
        time_l += list(t + cr.alpha * DT_AGENT)
        progress, h = p_new, cr.h_new
        t += DT_AGENT
        n_steps += 1

    k = len(track.minisector_s)
    T, complete = lap_table(np.array(laps_l), np.array(bnd_l), np.array(time_l), k)
    assert complete[0] and complete[1]
    for q in (0, 1):
        assert np.count_nonzero(np.isfinite(T[q])) == k + 1
    # every boundary of laps 0 and 1 is counted exactly once
    pairs = list(zip(laps_l, bnd_l))
    assert len(pairs) == len(set(pairs))
    ms, sec, lap_time = split_times(T[:2], track.sector_start)
    np.testing.assert_allclose(ms.sum(axis=1), lap_time, atol=1e-9)
    np.testing.assert_allclose(sec.sum(axis=1), lap_time, atol=1e-9)
    assert np.all(np.abs(lap_time - track.L / V_TARGET) < 0.1 * track.L / V_TARGET)

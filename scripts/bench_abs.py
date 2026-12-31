"""Paired manual braking replays. Run alone, without pytest or rendering."""
import argparse
import csv
import hashlib
import math
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pygame

from racing.physics import CarParams, make_controls, make_state, step_n
from racing.physics import state as st
from racing.physics.abs import AbsState, modulate
from racing.physics.dynamics import _control_terms, _step_consts, _step_inplace, step_n_abs
from racing.physics.loads import wheel_loads
from racing.physics.powertrain import brake_torques
from racing.physics.tire import _wheel_velocities_cs
from racing.render.__main__ import TRACKS
from racing.render.assist import Assistance, correct
from racing.render.config import DriveConfig
from racing.render.controls import delta_cap, steer_angle
from racing.render.devices import InputDevices
from racing.track import off_track, pose_at, project, wheels_on_track, wrap_angle

P, CFG = CarParams(), DriveConfig()
MODES = ("off", "esp", "abs", "fixed")
DT = .001
WHEELS = ("fl", "fr", "rl", "rr")


def locks(v, slip):
    blocked = (v >= 5.) & (slip >= .9)
    longest = []
    for mask in blocked.T:
        edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
        longest.append((edges[1::2] - edges[::2]).max(initial=0) * DT)
    return blocked.sum(axis=0) * DT, longest


def stop_index(speed):
    edges = np.flatnonzero(np.diff(np.r_[False, speed < .1, False]))
    return next((int(i) for i, j in zip(edges[::2], edges[1::2]) if j-i >= 1000), None)


def cases():
    for speed, turn, device in product((20, 30, 40), (-1, 0, 1), ("keys", "pad", "ramp")):
        yield speed, turn, device, "full"
    yield 30, 0, "pad", "weak"
    yield 30, 1, "pad", "release"
    yield 20, 1, "pad", "road"


def prepare(track, jobs):
    # Settle the lateral dynamics, then place the same rolling snapshot at the start.
    speed = np.array([j[0] for j in jobs], dtype=float)
    curvature = np.array([j[1]/150 for j in jobs])
    start = np.zeros(len(jobs))
    apex = np.argmax(track.kappa >= .019)
    for i, j in enumerate(jobs):
        if j[3] == "road":
            start[i] = track.s[apex]
            curvature[i] = track.kappa[apex]
    delta = np.arctan(P.L*curvature)
    for _ in range(3):
        state = make_state(len(jobs))
        state[:, st.VX] = speed
        state[:, st.OMEGA] = speed[:, None] / P.wheel_radius
        state = step_n(state, make_controls(len(jobs), steer=delta), P, k=600)
        # Calibrate the reference arc only with the unbraked car.
        error = curvature - state[:, st.R]/state[:, st.VX]
        delta += P.L * error
    state[:, :3] = np.column_stack(pose_at(track, start, 0., 0.))
    state[:, st.OMEGA] *= (speed/state[:, st.VX])[:, None]
    state[:, st.VX] = speed
    u = [angle/delta_cap(v, P, CFG) for angle, v in zip(delta, speed)]
    return state, u, curvature


def brake(device, kind, dev, t, dt):
    if device == "keys":
        dev.keys = {pygame.K_s}
    else:
        value = min(1., (t+dt)/.15) if device == "ramp" else 1.
        if kind == "weak":
            value = .15
        if kind == "release" and t >= .4:
            value = 0.
        dev.active = 0
        dev.axes[0] = {pygame.CONTROLLER_AXIS_TRIGGERLEFT: round(32767*value)}
    return dev.command(dt).brake


def replay(job):
    name, fps, folder, save = job
    track = TRACKS[name]()
    jobs = list(cases())
    initial, u, curvature = prepare(track, jobs)
    # Consecutive rows differ only in assist mode. No track data reaches either controller.
    state = np.repeat(initial, 4, axis=0)
    n = len(state)
    devices = [InputDevices(use_pad=False) for _ in jobs]
    esp = [Assistance() for _ in range(n)]
    history = [AbsState() for _ in range(n)]
    const = _step_consts(P, DT)
    controls = make_controls(n)
    trace = np.empty((11000, n, 6+4*7))
    frames = []
    tick = 0
    full = np.repeat([j[3] in ("full", "road") for j in jobs], 4)
    stopped = np.zeros(n, dtype=int)
    for frame in range(1, fps*11+1):
        k = frame*1000//fps - tick
        frames.append(k)
        for j, (_, _, device, kind) in enumerate(jobs):
            i = j*4
            controls[i:i+4, st.BRAKE] = brake(device, kind, devices[j], tick*DT, k*DT)
            for m in range(3):
                row = i+m
                car = state[row]
                base = steer_angle(u[j], math.hypot(*car[3:5]), P, m != 0, CFG)
                if m:
                    esp[row] = correct(car, P, CFG, base, 0., k*DT, esp[row])
                    base = esp[row].delta
                controls[row, st.STEER] = base
            # Replay the ESP-only steering command exactly, changing only ABS.
            controls[i+3] = controls[i+1]
        terms = _control_terms(controls, P, const)
        q = brake_torques(controls[:, st.BRAKE], P)
        applied = q.copy()
        # Cross-check the batched harness against the production manual path,
        # including pressure history during an active stop.
        check = frame == 1 or frame == fps//2
        if check:
            reference, sample = step_n_abs(state, controls, P, DT, k, 2, history[2])
        for _ in range(k):
            v, _ = _wheel_velocities_cs(state[:, 3], state[:, 4], state[:, 5],
                                        terms.cos_d, terms.sin_d, P)
            rim = state[:, st.OMEGA] * P.wheel_radius
            for i in range(n):
                if i % 4 < 2:
                    continue
                history[i] = modulate(history[i], q[i], P, DT, state[i, st.VX],
                                      state[i, st.GEAR], False, v[i], rim[i])
                applied[i] = history[i].applied
            slip = np.divide(rim, v, out=np.ones_like(v), where=np.abs(v) > 1.e-9)
            slip = 1. - slip
            trace[tick] = np.column_stack((state[:, :6], q, applied, v, rim, slip,
                                           state[:, st.KAPPA], wheel_loads(state, P)))
            _step_inplace(state, terms._replace(brake_dw=applied*const.dt_over_inertia), P, const)
            stopped = np.where(np.hypot(state[:, 3], state[:, 4]) < .1, stopped+1, 0)
            tick += 1
        if check:
            assert sample == history[2]
            np.testing.assert_array_equal(reference[2], state[2])
        if (stopped[full] > 1000).all():
            break
    trace = trace[:tick]
    path = folder / f"{name}-{fps}"
    if save:
        np.savez(path, trace=trace, frames=frames, initial=initial, steering=u, curvature=curvature)
    # Check boundaries only on the real road and on genuine straights.
    road = [i for i, (_, turn, _, kind) in enumerate(jobs)
            if kind == "road" or (name != "circle" and turn == 0 and kind == "full")]
    indices = [4*j+m for j in road for m in range(4)]
    outside = np.zeros(n, bool)
    hint = None
    for end in np.cumsum(frames):
        cars = trace[end, indices, :6] if end < tick else state[indices, :6]
        hint = project(track, cars[:, 0], cars[:, 1], hint=hint).seg
        outside[indices] |= off_track(wheels_on_track(track, cars, P, hint=hint)[0])
    rows = []
    for i in range(n):
        j = i//4
        speed, turn, device, kind = jobs[j]
        data = trace[:, i]
        v = np.hypot(data[:, 3], data[:, 4])
        distance = np.r_[0., np.cumsum(v[:-1]*DT)]
        end = stop_index(v)
        point = np.searchsorted(distance, 10.)
        if point == len(distance):
            raise AssertionError(f'car {i} stopped before the 10 m heading sample')
        heading = abs(wrap_angle(data[point, 2]-data[0, 2]-10*curvature[j]))
        dx, dy = data[point, :2]-data[0, :2]
        lateral = dy*math.cos(data[0, 2])-dx*math.sin(data[0, 2])
        c = curvature[j]
        target = (1-math.cos(10*c))/c if c else 0.
        beta = np.abs(np.arctan2(data[:, 4], data[:, 3]))[v >= 5]
        total, longest = locks(data[:, 14:18], data[:, 22:26])
        row = dict(track=name, fps=fps, speed=speed, turn=turn, device=device, kind=kind,
                   mode=MODES[i%4], stop=end*DT if end is not None else None,
                   distance=distance[end] if end is not None else None, lock=total.sum(),
                   heading=float(heading), lateral=abs(lateral-target), beta=max(beta),
                   yaw=max(abs(data[:, 5])), spin=int(max(beta) >= math.pi/2), off=int(outside[i]),
                   active=int((data[:, 10:14] < data[:, 6:10]).any(axis=1).sum()),
                   sha256=hashlib.sha256(data.tobytes()).hexdigest())
        for h, wheel in enumerate(WHEELS):
            row["lock_"+wheel] = total[h]
            row["longest_"+wheel] = longest[h]
            row["min_load_"+wheel] = data[:, 30+h].min()
            row["max_load_"+wheel] = data[:, 30+h].max()
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs") / "abs")
    parser.add_argument("--trace", action="store_true", help="retain per-ms arrays as NPZ")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(name, fps, args.out, args.trace) for name, fps in product(TRACKS, (30, 60, 120))]
    with ProcessPoolExecutor(args.workers) as pool, (args.out / "results.csv").open("w", newline="") as out:
        for rows in pool.map(replay, jobs):
            if not out.tell():
                writer = csv.DictWriter(out, fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            out.flush()
            print(rows[0]["track"], rows[0]["fps"], len(rows), flush=True)

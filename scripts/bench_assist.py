"""Replay actual manual input curves and physics, excluding rasterization. See docs/design/driving-assist.md."""
import argparse
import csv
import hashlib
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pygame

from racing.physics import CarParams, state as st
from racing.render import app
from racing.render.__main__ import TRACKS
from racing.render.controls import delta_cap
from racing.render.devices import Command, InputDevices
from racing.sim import make_session
from racing.track import pose_at

# speed, turn sign, end of steering pulse, end of throttle, pad stick
CASES = {
    "power": (22, 1, .80, 1.10, .80),
    "lift": (31, -1, .90, .70, .92),
    "reverse_lock": (26, 1, .65, .95, .85),
    "holdout": (28, -1, .75, 1.25, .73),
    "front": (34, 1, .55, 0., 1.),
    "straight": (22, 0, 0., .80, 0.),
    "arc": (18, 1, .10, 0., .36),
}


def metrics(rows, end):
    """Rows are (time, vx, vy, yaw, target, u, off). Times in seconds."""
    spin = stop = off = False
    peak_beta = peak_r = 0.
    recovery = 5.
    since = None
    for t, vx, vy, r, target, u, outside in rows:
        speed = math.hypot(vx, vy)
        beta = abs(math.atan2(vy, vx))
        peak_beta = max(peak_beta, beta)
        peak_r = max(peak_r, abs(r))
        spin |= bool(speed > 5 and beta >= math.pi/2)
        stop |= bool(speed <= 5)
        off |= bool(outside)
        if t < end or abs(u) > 1e-8 or beta >= .05 or abs(r-target) >= .15:
            since = None
        elif since is None:
            since = t
        elif t - since >= .5:
            recovery = min(recovery, since-end)
    return dict(spin=int(spin), stop=int(stop), off=int(off), beta=peak_beta, yaw=peak_r,
                recovery=5. if spin or stop else recovery, exit=math.hypot(vx, vy))


def input_at(dev, device, case, t):
    _, sign, lock, gas, stick = CASES[case]
    direction = sign if t < lock else 0
    if case == "reverse_lock" and lock <= t < 1.05:
        direction = -sign
    if device == "keys":
        dev.keys = {pygame.K_w} if t < gas else set()
        if direction:
            dev.keys.add(pygame.K_a if direction > 0 else pygame.K_d)
    else:
        dev.active = 0
        dev.axes[0] = {pygame.CONTROLLER_AXIS_LEFTX: round(-32767*stick*direction),
                       pygame.CONTROLLER_AXIS_TRIGGERRIGHT: 32767 if t < gas else 0}


@lru_cache
def track_for(name):
    pygame.font.init()
    return TRACKS[name]()


def replay(track, device, case, fps, mode, trace=None):
    course = track_for(track)
    speed, sign, lock, gas, _ = CASES[case]
    end = max(lock, gas, 1.05 if case == "reverse_lock" else 0.)
    params = CarParams()
    session = make_session(course, params, 0., 0., 0., speed)
    dev = InputDevices(use_pad=False)
    dev.poll = lambda: []
    i = 0
    driver = app.ManualDriving(course, params, pygame.Surface((640, 360)), dev, session=session,
                               wall_clock=lambda: i/fps, assist=mode != "off")
    rows = []
    digest = hashlib.sha256()
    active = cut = correction = 0.
    response = None
    for i in range(1, math.ceil((end+5)*fps)+1):
        input_at(dev, device, case, (i-1)/fps)
        before = driver.session.state[0]
        v = math.hypot(before[st.VX], before[st.VY])
        cap = delta_cap(v, params, driver.dcfg)
        driver.frame()
        car = driver.session.state[0]
        t = driver.session.time[0]
        base = driver.u * cap
        target = before[st.VX]*math.tan(base)/params.L
        limit = params.mu_y0*(params.g + .5*params.rho*params.ClA*v*v/params.m)/max(v, .5)
        target = min(limit, max(-limit, target))
        rows.append((t, *car[3:6], target, driver.u, driver.session.off[0]))
        if case == "reverse_lock" and t > lock and car[st.R]*sign < 0 and response is None:
            response = t-lock
        applied = driver.dashboard.readings
        digest.update(car.tobytes())
        digest.update(repr((driver.last_k, applied.u, applied.delta, applied.throttle, applied.brake)).encode())
        if mode == "new":
            sample = driver.assistance
            if trace is not None:
                trace.append(dict(time=t, steps=driver.last_k, speed=v, u=driver.u,
                                  brake=applied.brake, amber=int(sample.amber), **asdict(sample)))
            if sample.active:
                active += driver.last_k*.001
                cut = max(cut, sample.request - applied.throttle)
                correction = max(correction, abs(base-applied.delta))
    result = metrics(rows, end)
    return dict(track=track, device=device, case=case, fps=fps, mode=mode, **result,
                reversal=response, active=active, cut=cut, correction=correction, sha256=digest.hexdigest())


def run(job):
    # Keep dashboard sampling, device curves, clock and advance intact.
    with patch.object(app, "draw_frame", lambda *a, **k: None), patch.object(app, "draw_hud", lambda *a: None):
        result = replay(*job)
        if result != replay(*job):
            raise AssertionError(job)
        return result


def normal_lap(track, recording=None):
    """Negative control. A test driver follows a moderate speed profile for one lap."""
    from racing.env import safe_speed_profile

    course = track_for(track)
    p = CarParams()
    profile = safe_speed_profile(course, p, a_ref=8.)
    dev = InputDevices(use_pad=False)
    dev.poll = lambda: []
    i = 0
    driver = app.ManualDriving(course, p, pygame.Surface((640, 360)), dev, wall_clock=lambda: i/60)

    def command(dt):
        car = driver.session.state[0]
        s = driver.session.s[0]
        speed = car[st.VX]
        ahead = min(25., max(10., speed*.46))
        x, y, _ = pose_at(course, s+ahead, 0., 0.)
        heading = math.atan2(y-car[st.Y], x-car[st.X])-car[st.PSI]
        cap = delta_cap(math.hypot(car[st.VX], car[st.VY]), p, driver.dcfg)
        u = math.atan2(2*p.L*math.sin(heading), ahead)/cap
        err = np.interp(s+max(0., speed*.12), course.s, profile, period=course.L)-speed
        cmd = Command(min(1., max(0., err*.55)), min(.32, max(0., -err*.12)), min(1., max(-1., u)))
        if recording is not None:
            recording.append((driver.session, driver.u, cmd))
        return cmd

    dev.command = command
    digest = hashlib.sha256()
    active = outside = 0
    with patch.object(app, "draw_frame", lambda *a, **k: None), patch.object(app, "draw_hud", lambda *a: None):
        for i in range(1, 12001):
            driver.frame()
            digest.update(driver.session.state.tobytes())
            sample = getattr(driver, "assistance", None)
            active += int(sample is not None and sample.active)
            outside += int(driver.session.off[0])
            if driver.session.progress[0] >= course.L:
                return dict(track=track, frames=i, active=active, outside=outside, sha256=digest.hexdigest())
    raise RuntimeError(f"No finish on {track}")


def corners(track):
    """Replay a real bend, including its steering unwind, with a throttle pulse at entry."""
    recording = []
    lap = normal_lap(track, recording)
    if lap["active"] or lap["outside"]:
        raise RuntimeError("Need an undisturbed reference lap")
    # Keep one second before and two seconds after the peak yaw rate.
    peak = max(range(60, len(recording)-120), key=lambda i: abs(recording[i][0].state[0, st.R]))
    start = peak-60
    session, u, _ = recording[start]
    for pulse in (24, 48, 72):
        for enabled in (False, True):
            dev = InputDevices(use_pad=False)
            dev.poll = lambda: []
            i = 0
            driver = app.ManualDriving(track_for(track), CarParams(), pygame.Surface((640, 360)), dev,
                                       session=session, wall_clock=lambda: i/60, assist=enabled)
            driver.u = u
            outside = spin = active = False
            peak_beta = peak_r = 0.
            digest = hashlib.sha256(session.state.tobytes())
            for i in range(1, 181):
                cmd = recording[start+i-1][2]
                if 30 < i <= 30+pulse:
                    cmd = Command(1., 0., cmd.x_target)
                digest.update(repr(cmd).encode())
                dev.command = lambda dt: cmd
                driver.frame()
                car = driver.session.state[0]
                beta = abs(math.atan2(car[st.VY], car[st.VX]))
                speed = math.hypot(car[st.VX], car[st.VY])
                peak_beta = max(peak_beta, beta)
                peak_r = max(peak_r, abs(car[st.R]))
                outside |= bool(driver.session.off[0])
                spin |= speed > 5 and beta >= math.pi/2
                active |= bool(getattr(driver, "assistance", None) and driver.assistance.active)
            yield dict(track=track, s=session.s[0], vx=session.state[0, st.VX], pulse=pulse/60,
                       mode=("new" if hasattr(app, "Assistance") else "old") if enabled else "off",
                       off=int(outside), spin=int(spin), beta=peak_beta, yaw=peak_r, exit=speed,
                       active=int(active), input_hash=digest.hexdigest())


if __name__ == "__main__":
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("modes", nargs="+", choices=["off", "old", "new"])
    parser.add_argument("--workers", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tune", action="store_true")
    group.add_argument("--laps", action="store_true")
    group.add_argument("--corners", action="store_true")
    group.add_argument("--trace", choices=CASES, help="Record a 60 Hz keyboard run on Technical")
    args = parser.parse_args()
    current = hasattr(app, "Assistance")
    if ("old" in args.modes and current) or ("new" in args.modes and not current):
        parser.error("Use old with the archived 7710bd9 source, new with the current source.")
    if args.trace:
        if args.modes != ["new"]:
            parser.error("--trace requires new")
        trace = []
        replay("technical", "keys", args.trace, 60, "new", trace)
        with args.output.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=trace[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(trace)
        raise SystemExit
    if args.laps and args.modes != (["new"] if current else ["old"]):
        parser.error("--laps compares enabled modes only")
    if args.corners:
        if set(args.modes) != {"off", "new" if current else "old"}:
            parser.error("--corners requires off and the enabled mode")
        with args.output.open("w", newline="") as out:
            for track in TRACKS:
                for row in corners(track):
                    if not out.tell():
                        writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
        raise SystemExit
    jobs = [(track, device, case, fps, mode)
            for fps in ([60] if args.tune else [60, 30, 120])
            for track in (["technical"] if args.tune else TRACKS)
            for case in CASES if not args.tune or case != "holdout"
            for device in ("keys", "pad") for mode in args.modes]
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("w", newline="") as out:
        results = pool.map(normal_lap, TRACKS) if args.laps else pool.map(run, jobs)
        for index, row in enumerate(results):
            if not index:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()

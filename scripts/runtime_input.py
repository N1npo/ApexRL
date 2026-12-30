"""Produce a repeatable 60 Hz axis trace for the Technical manual client."""
import argparse
from pathlib import Path
import math
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from racing.env import safe_speed_profile
from racing.physics import CarParams, state as st
from racing.render.config import DriveConfig
from racing.render.controls import rate_limit
from racing.render.devices import Action, Command
from racing.sim import advance, make_session
from racing.track import pose_at, technical

TRACE = ROOT / "docs/design/runtime-input.csv"
CHECKPOINT = "step_12001280.zip"
RUN = ROOT / "runs" / "mirror-scratch-05"


class Replay:
    def __init__(self, trace=TRACE):
        data = np.loadtxt(trace, delimiter=",")
        self.commands = {int(ms): Command(*axes) for ms, *axes in data}
        self.ms = 0

    def poll(self):
        import pygame
        return [Action.QUIT for e in pygame.event.get() if e.type == pygame.QUIT]

    def command(self, dt):
        result = self.commands[self.ms]
        self.ms += round(dt * 1000)
        return result


def record(compare=False, *, track=None, trace=TRACE):
    if track is None:
        track = technical()
    p = CarParams()
    profile = safe_speed_profile(track, p, a_ref=9.5)
    session = make_session(track, p, 0., 0., 0., 0.)
    rate = DriveConfig().steer_rate
    u = 0.
    rows = []
    laps = []
    for frame in range(12000 if compare else 6000):
        ms = frame * 1000 // 60
        k = (frame+1)*1000//60 - ms
        s = session.s[0]
        car = session.state[0]
        v = car[st.VX]
        ahead = min(25., max(10., v*.46))
        x, y, _ = pose_at(track, s+ahead, 0., 0.)
        angle = math.atan2(y-car[st.Y], x-car[st.X]) - car[st.PSI]
        target = math.atan2(2*p.L*math.sin(angle), ahead)/p.delta_max
        speed = np.interp(s+max(0., v*.12), track.s, profile, period=track.L)
        pedal = speed-v
        throttle, brake = min(1., max(0., pedal*.55)), min(.32, max(0., -pedal*.12))
        row = tuple(round(float(z), 7) for z in (throttle, brake, target))
        rows.append((ms, *row))
        u = rate_limit(u, row[2], k*.001, rate)
        session, events = advance(track, p, session, np.array([[row[0], row[1], u*p.delta_max, 0.]]), k)
        if session.off[0]:
            raise RuntimeError((ms, s, v, session.e_lat[0]))
        if compare:
            if events.lap_time.size:
                if not events.lap_valid[0]:
                    raise RuntimeError("Invalid lap")
                laps.append(float(events.lap_time[0]))
                print("Lap", len(laps), laps[-1], flush=True)
                if len(laps) == 2:
                    from racing.train.reference import reference_lap_time
                    ref = reference_lap_time(track, p)
                    print("Reference", ref, "Flying lap minus reference", laps[1]-ref)
                    return
        elif session.progress[0] >= track.L+5 and ms >= 60000:
            print(ms, session.progress[0])
            np.savetxt(trace, rows, fmt="%d,%.7f,%.7f,%.7f", header="ms,throttle,brake,steer")
            return
    raise RuntimeError(session.progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="time two laps without writing the trace")
    record(parser.parse_args().compare)

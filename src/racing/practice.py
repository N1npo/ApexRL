"""Live practice. Physics shares a clock, accounting snapshots belong to each slot."""

from dataclasses import replace
import math

import numpy as np

from racing.env.core import apply_actions
from racing.env.observe import observe, Scales
from racing.physics import make_controls, state as st, step_n
from racing.physics.abs import AbsState
from racing.physics.dynamics import step_n_abs
from racing.render.assist import Assistance, correct
from racing.render.config import DriveConfig
from racing.render.controls import rate_limit, steer_angle
from racing.sim import make_session, recover, restart
from racing.sim.session import finish_advance
from racing.track import split_times, wrap_angle


class Practice:
    def __init__(self, track, params, policies, configs):
        self.track, self.params = track, params
        self.policies, self.configs = policies, configs
        self.driver = policies.index(None) if None in policies else None
        self.agents = [i for i, p in enumerate(policies) if p is not None]
        cfg = configs[self.agents[0]]
        self.k, self.dt = cfg.k, cfg.dt
        self.scales = {i: Scales.make(configs[i], params) for i in self.agents}
        self.drive = DriveConfig()
        self.assist = True
        self.sessions = [make_session(track, params, 0, 0, 0, 0, self.dt) for _ in policies]
        self.laps = [0] * len(policies)
        self._reset()

    def _reset(self):
        n = len(self.sessions)
        self.steps = self.remainder = 0
        self.state = np.concatenate([s.state for s in self.sessions])
        self.controls = make_controls(n)
        self.u = np.zeros(n)
        self.stopped = [0] * n
        self.reasons = [None] * n
        self.until = [0] * n
        self.restored = set()
        self.last_T = [np.full_like(s.lap_T[0], np.nan) for s in self.sessions]
        self.gear_pending = False
        self.assistance = Assistance()
        self.abs_state = AbsState()

    def restart(self):
        self.sessions = [restart(self.track, self.params, s, [True]) for s in self.sessions]
        self._reset()

    def toggle_assist(self):
        self.assist = not self.assist
        self.assistance = Assistance()
        self.abs_state = AbsState()

    def restore(self, i):
        self.sessions[i] = recover(self.track, self.params, self.sessions[i], [True])
        self.state[i] = self.sessions[i].state[0]
        self.stopped[i] = self.until[i] = 0
        self.reasons[i] = None
        self.u[i] = 0
        self.controls[i] = 0
        self.restored.add(i)
        if i == self.driver:
            self.gear_pending = False
            self.assistance = Assistance()
            self.abs_state = AbsState()

    def _manual(self, cmd, dt):
        i = self.driver
        car, cfg = self.state[i], self.drive
        self.u[i] = rate_limit(self.u[i], cmd.x_target, dt, cfg.steer_rate)
        speed = math.hypot(car[st.VX], car[st.VY])
        delta = steer_angle(self.u[i], speed, self.params, self.assist, cfg)
        if self.assist and not self.gear_pending:
            self.assistance = correct(car, self.params, cfg, delta, cmd.throttle, dt, self.assistance)
        else:
            self.assistance = Assistance(cmd.throttle, cmd.throttle, delta, delta)
        self.controls[i] = (self.assistance.throttle, cmd.brake, self.assistance.delta,
                            -car[st.GEAR] if self.gear_pending else 0.)
        self.gear_pending = False
        if not self.assist or not cmd.brake:
            self.abs_state = AbsState()

    def _decide(self, i):
        cfg = self.configs[i]
        u = self.u[i:i+1]
        obs = observe(self.track, self.params, self.sessions[i], u, self.controls[i:i+1, :2],
                      cfg, self.scales[i])
        controls, steering = apply_actions(self.policies[i](obs), u, cfg, self.params)
        self.controls[i], self.u[i] = controls[0], steering[0]

    def _finish(self, i, steps):
        # Copy the live pose: subsequent frames must never mutate this snapshot.
        s, events = finish_advance(self.track, self.params, self.sessions[i],
                                   self.state[i:i+1].copy(), steps)
        if events.lap_time.size:
            # finish_advance has already opened the next lap. Include boundaries
            # reached within this interval up to and including the finish line.
            closed = self.sessions[i].lap_T[0].copy()
            for boundary, crossing in zip(events.boundary, events.time):
                closed[boundary or -1] = crossing
                if boundary == 0:
                    break
            self.last_T[i] = closed
            self.laps[i] += len(events.lap_time)
        if i != self.driver:
            cfg = self.configs[i]
            self.stopped[i] = self.stopped[i] + 1 if self.state[i, st.VX] < cfg.stop_speed else 0
            if s.off[0]:
                self.reasons[i] = "off"
            elif abs(wrap_angle(self.state[i, st.PSI] - s.theta[0])) > cfg.spin_angle:
                self.reasons[i] = "spin"
            elif self.stopped[i] > cfg.stop_ticks:
                self.reasons[i] = "stop"
            if self.reasons[i]:
                self.until[i] = self.steps + round(2 / self.dt)
                s = replace(s, valid=np.array([False]))
        self.sessions[i] = s

    def frame(self, elapsed, cmd=None, paused=False):
        if paused:
            return 0
        total = self.remainder + elapsed / self.dt
        steps = int(total + 1e-9)
        self.remainder = total - steps
        if not steps:
            return 0
        driver = self.driver
        if driver is not None:
            if cmd is None:
                self.controls[driver] = 0
                self.abs_state = AbsState()
            else:
                self._manual(cmd, steps * self.dt)
        end = self.steps + steps
        while self.steps < end:
            offset = self.steps % self.k
            count = min(self.k - offset, end - self.steps)
            active = [i for i, reason in enumerate(self.reasons) if not reason]
            if not offset:
                for i in self.agents:
                    if i in active:
                        self._decide(i)
            if driver is not None and self.assist and self.controls[driver, st.BRAKE]:
                self.state[active], self.abs_state = step_n_abs(
                    self.state[active], self.controls[active], self.params, self.dt,
                    count, active.index(driver), self.abs_state)
            elif active:
                self.state[active] = step_n(self.state[active], self.controls[active],
                                            self.params, self.dt, count)
            self.steps += count
            for i in self.agents:
                if self.reasons[i]:
                    self.sessions[i] = replace(self.sessions[i], steps=np.array([self.steps]))
                    if self.steps == self.until[i]:
                        self.restore(i)
                elif self.steps % self.k == 0:
                    self._finish(i, self.k)
        if driver is not None:
            self._finish(driver, steps)
        return steps

    def standings(self):
        best = [s.best_lap[0] for s in self.sessions]
        order = sorted(range(len(best)), key=lambda i: best[i] if np.isfinite(best[i]) else math.inf)
        return [(i, best[i], best[i] - best[order[0]], self.laps[i]) for i in order]

    def sectors(self, i):
        s = self.sessions[i]
        return split_times(np.stack([s.lap_T[0], s.best_T[0]]), self.track.sector_start)[1]

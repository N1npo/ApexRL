"""Manual ABS. All torques are positive magnitudes in FL, FR, RL, RR order."""
from dataclasses import dataclass

from .params import CarParams


@dataclass(frozen=True, slots=True)
class AbsConfig:
    enter: float = 5.       # m/s
    exit: float = 3.
    release: float = 1.3    # multiples of peak longitudinal slip
    restore: float = .8
    dump_rate: float = 40.  # fractions of maximum wheel torque per second
    fill_rate: float = 6.


@dataclass(frozen=True, slots=True)
class AbsState:
    requested: tuple = (0.,)*4
    applied: tuple = (0.,)*4
    enabled: tuple = (False,)*4
    duration: int = 0       # consecutive 1 ms steps with actual modulation

    @property
    def active(self):
        return self.duration > 0

    @property
    def amber(self):
        return self.active and (self.duration - 1) % 250 < 125

    def brake(self, pedal, params):
        return sum(self.applied) / params.T_brake_max if self.active else pedal


def modulate(last: AbsState, request, p: CarParams, dt, vx, gear, shift, local_v, rim_v,
             cfg=AbsConfig()) -> AbsState:
    """Update four independent channels from signed wheel-frame and rim speeds."""
    q = tuple(request)
    if not any(q):
        return AbsState()
    if shift or gear < 0 or vx <= cfg.exit:
        return AbsState(q, q)
    applied, enabled = [], []
    for i, target in enumerate(q):
        speed = min(vx, local_v[i])
        ready = target > 0 and (speed >= cfg.enter or (last.enabled[i] and speed > cfg.exit))
        enabled.append(bool(ready))
        pressure = target
        if ready:
            slip = 1. - rim_v[i] / local_v[i]
            previous = last.applied[i]
            limit = p.T_brake_max * p.brake_share[i] * dt
            if slip >= cfg.release * p.kappa_peak:
                start = min(previous, target) if last.enabled[i] else target
                pressure = max(0., start - cfg.dump_rate * limit)
            elif previous < last.requested[i]:
                rise = cfg.fill_rate * limit if slip <= cfg.restore * p.kappa_peak else 0.
                pressure = min(target, previous + rise)
        applied.append(pressure)
    values = tuple(applied)
    return AbsState(q, values, tuple(enabled), last.duration + 1 if values != q else 0)

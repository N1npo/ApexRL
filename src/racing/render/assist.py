"""Manual-only stability aid. One immutable sample per completed input interval."""
from dataclasses import dataclass
import math

from racing.physics import CarParams, state as st

from .config import DriveConfig
from .controls import delta_cap, rate_limit


@dataclass(frozen=True, slots=True)
class Assistance:
    request: float = 0.
    throttle: float = 0.
    base: float = 0.
    delta: float = 0.
    reason: str = "idle"
    beta: float = 0.
    yaw: float = 0.
    reference: float = 0.
    front: float = 0.
    rear: float = 0.
    spin: float = 0.
    enabled: bool = False
    reduction: float = 0.
    push_time: float = 0.
    elapsed: float = 0.

    @property
    def active(self):
        return self.throttle < self.request or self.delta != self.base

    @property
    def amber(self):
        return self.active and round(self.elapsed*1000) % 250 < 125


def correct(car, p: CarParams, cfg: DriveConfig, base: float, gas: float, dt: float,
            last: Assistance) -> Assistance:
    """Correct only the excess over the driver's own response, never the input history."""
    vx, vy, r = map(float, car[st.VX:st.R+1])
    c = cfg.stability
    if car[st.GEAR] != st.GEAR_D or vx <= p.v_low + (c.exit_margin if last.enabled else c.entry_margin):
        return Assistance(gas, gas, base, base)

    speed = math.hypot(vx, vy)
    cap = delta_cap(speed, p, cfg)
    beta = math.atan2(vy, vx)
    bound = p.mu_y0*(p.g + .5*p.rho*p.ClA*speed*speed/p.m)/speed
    target = min(bound, max(-bound, vx*math.tan(base)/p.L))
    ref = target + (last.reference-target)*math.exp(-dt/c.yaw_tau)
    fl, fr, rl, rr = (abs(float(a))/p.alpha_peak for a in car[st.ALPHA])
    front, rear = (fl+fr)/2, (rl+rr)/2
    spin = max(0., max(map(float, car[st.KAPPA][2:]))/p.kappa_peak)
    side = math.copysign(1., r)
    excess = side*(r-ref)
    # Both rear slip angles must agree. A single unloaded tyre can spin freely.
    slip_factor = c.release_ratio if last.reason == "traction" else 1.
    yaw_factor = c.release_ratio if last.reason == "oversteer" and last.yaw*r > 0 else 1.
    traction = min(rl, rr) > c.rear_start*slip_factor and spin > c.spin_start*slip_factor
    sliding = (min(rl, rr) > c.rear_start*yaw_factor and -side*beta > c.beta_start*yaw_factor
               and side*(p.b*r-vy) > 0 and excess > c.yaw_error*yaw_factor)
    pushing = (min(fl, fr) > c.front_start and front > rear and
               abs(ref)-math.copysign(1., ref)*r > c.yaw_error and ref*base > 0)
    push_time = last.push_time+dt if pushing else 0.
    # A sign reversal must unwind the previous offset before building a new one.
    desired = reduction = 0.
    reason = "idle"
    if sliding:
        reason = "oversteer"
        amount = c.beta_gain*abs(beta) + c.yaw_gain*excess
        desired = -side*min(c.authority*cap, max(0., amount + min(0., base*side)))
        reduction = min(c.max_cut, c.cut_gain*rear)
    elif traction:
        reason = "traction"
        reduction = min(c.max_cut, c.cut_gain*rear)
    elif push_time >= c.push_delay:
        reason = "understeer"
        reduction = c.push_cut

    old = last.delta-last.base
    if desired*old < 0:
        desired = 0.
    offset = rate_limit(old, desired, dt, c.steer_rate)
    if abs(offset) < 1e-10:
        offset = 0.
    delta = max(-cap, min(cap, base+offset))
    rate = c.attack if reduction > last.reduction else c.release
    cut = min(1., max(0., rate_limit(last.reduction, reduction, dt, rate)))
    if cut < 1e-10 or not gas:
        cut = 0.
    throttle = gas*(1-cut)
    active = throttle < gas or delta != base
    if reason == "idle" and active:
        reason = "release"
    elapsed = last.elapsed+dt if active and last.active else 0.
    return Assistance(gas, throttle, base, delta, reason, beta, r, ref, front, rear, spin,
                      True, cut, push_time, elapsed)

"""GT3-class plausibility checks (wide tolerances, catch bad parameters)."""

import numpy as np
import pytest

from racing.physics import CarParams, make_controls, make_state, step, step_n
from racing.physics import state as st

from .helpers import SpeedPI, SteerRamp, controls

pytestmark = pytest.mark.slow

P = CarParams()
DT = 1e-3


def power_balance_speed(p: CarParams) -> float:
    """Root of P_max = (q*CdA + c_rr*(m*g + q*ClA))*v, q = rho*v^2/2."""
    k = 0.5 * p.rho * (p.CdA + p.c_rr * p.ClA)
    roots = np.roots([k, 0.0, p.c_rr * p.m * p.g, -p.P_max])
    return float(max(r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0))


def top_speed(p: CarParams = P) -> float:
    s = make_state(1, vx=60.0, params=p)
    c = make_controls(1, throttle=1.0)
    for _ in range(80):                # 80 s
        s = step_n(s, c, p, DT, 1000)
    return float(s[0, st.VX])


def zero_to_100(p: CarParams = P) -> float:
    s = make_state(1, params=p)
    c = make_controls(1, throttle=1.0)
    for i in range(10_000):
        s = step(s, c, p, DT)
        if s[0, st.VX] >= 100 / 3.6:
            return (i + 1) * DT
    return np.inf


def max_lateral_g(v: float, p: CarParams = P, t_max: float = 25.0) -> float:
    """Slow steering ramp at constant speed; max steady lateral acceleration in g."""
    s = make_state(1, vx=v, params=p)
    pi, ramp = SpeedPI(v), SteerRamp(rate=0.02)
    best = 0.0
    for i in range(round(t_max / DT)):
        t = i * DT
        th, br = pi(s, DT)
        s = step(s, controls(th, br, ramp(t)), p, DT)
        ay = abs(s[0, st.AY_F])
        beta = abs(np.arctan2(s[0, st.VY], s[0, st.VX]))
        if beta > 0.2 or abs(s[0, st.VX] - v) > 0.05 * v:
            break                       # spun or lost the speed: past the limit
        best = max(best, ay)
        if best > 0 and ay < 0.9 * best:
            break                       # clearly past the peak
    return best / p.g


def test_top_speed():
    v = top_speed()
    v_eq = power_balance_speed(P)
    assert 270 <= v * 3.6 <= 300, v * 3.6
    assert v == pytest.approx(v_eq, rel=0.02)


def test_zero_to_100():
    t = zero_to_100()
    assert 2.7 <= t <= 4.0, t


@pytest.mark.parametrize("kmh,lo,hi", [(100, 1.5, 2.0), (250, 2.0, 2.9)])
def test_max_lateral_acceleration(kmh, lo, hi):
    g = max_lateral_g(kmh / 3.6)
    assert lo <= g <= hi, g

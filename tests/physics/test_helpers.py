import numpy as np

from racing.physics import CarParams, make_state, step
from racing.physics import state as st

from .helpers import SpeedPI, SteerRamp, controls


def test_speed_pi_holds_100_kmh():
    p, dt = CarParams(), 1e-3
    s = make_state(1, vx=27.8, params=p)
    pi = SpeedPI(27.8)
    errs = []
    for i in range(10_000):
        th, br = pi(s, dt)
        s = step(s, controls(th, br, 0.0), p, dt)
        if i >= 2000:
            errs.append(abs(s[0, st.VX] - 27.8))
    assert max(errs) < 0.2


def test_steer_ramp_rate():
    ramp = SteerRamp()
    assert ramp(0.0) == 0.0
    assert np.isclose(ramp(5.0), 0.1)
    assert ramp(1e3) == 0.4

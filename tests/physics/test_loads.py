import numpy as np
import pytest

from racing.physics import state as st
from racing.physics.loads import filter_accel, wheel_loads
from racing.physics.params import CarParams

P = CarParams()


def loads(vx=0.0, vy=0.0, ax=0.0, ay=0.0):
    s = st.make_state(1)
    s[:, st.VX], s[:, st.VY], s[:, st.AX_F], s[:, st.AY_F] = vx, vy, ax, ay
    return wheel_loads(s, P)[0]


def test_static():
    fz = loads()
    assert fz.sum() == pytest.approx(P.m * P.g, rel=1e-9)
    assert (fz[0] + fz[1]) / fz.sum() == pytest.approx(0.45, abs=1e-3)
    assert abs(fz[0] - fz[1]) <= 1e-9 and abs(fz[2] - fz[3]) <= 1e-9


def test_downforce():
    fz0 = loads()
    fz = loads(vx=60.0)
    aero = 0.5 * 1.225 * 3.3 * 60.0 ** 2
    assert fz.sum() == pytest.approx(P.m * P.g + aero, rel=1e-3)
    gain = fz - fz0
    assert (gain[0] + gain[1]) / gain.sum() == pytest.approx(0.42, abs=1e-3)


def test_longitudinal_transfer():
    fz0 = loads()
    fz = loads(ax=-10.0)
    d = P.m * 10.0 * P.h_cg / P.L
    assert (fz[0] + fz[1]) - (fz0[0] + fz0[1]) == pytest.approx(d, rel=1e-3)
    assert (fz0[2] + fz0[3]) - (fz[2] + fz[3]) == pytest.approx(d, rel=1e-3)


def test_lateral_transfer_by_axle():
    fz0 = loads()
    fz = loads(ay=15.0)   # acceleration to the left -> right wheels (FR, RR) are outer
    f = P.roll_stiffness_front_frac
    df = f * P.m * 15.0 * P.h_cg / P.t_f
    dr = (1 - f) * P.m * 15.0 * P.h_cg / P.t_r
    assert fz[1] - fz0[1] == pytest.approx(df, rel=1e-3)
    assert fz0[0] - fz[0] == pytest.approx(df, rel=1e-3)
    assert fz[3] - fz0[3] == pytest.approx(dr, rel=1e-3)
    assert fz0[2] - fz[2] == pytest.approx(dr, rel=1e-3)


def test_wheel_lift():
    fz = loads(ax=-30.0, ay=50.0)
    assert np.all(np.isfinite(fz)) and np.all(fz >= 0.0)
    assert np.any(fz == 0.0)


def test_vectorized_shape():
    s = st.make_state(5)
    assert wheel_loads(s, P).shape == (5, 4)


def test_filter_time_constant():
    dt = 1e-3
    a_f = np.zeros(1)
    for _ in range(round(P.tau_load / dt)):
        a_f = filter_accel(a_f, np.array([10.0]), dt, P.tau_load)
    assert a_f[0] == pytest.approx(6.32, abs=0.15)

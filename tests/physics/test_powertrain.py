import dataclasses

import numpy as np
import pytest

from racing.physics.params import CarParams
from racing.physics.powertrain import brake_torques, drive_torques, update_gear

P = CarParams()
D, R = 1.0, -1.0


def total(throttle, omega, gear=D, vx=0.0, p=P):
    omega = np.broadcast_to(np.asarray(omega, float), (1, 4)).copy()
    t = drive_torques(np.array([throttle], float), np.array([gear]), omega, np.array([vx]), p)
    return t[0]


# ---------- 5.1 torque/power limit ----------

@pytest.mark.parametrize("omega,expected", [(10.0, 4000.0), (200.0, 1850.0), (0.0, 4000.0)])
def test_torque_and_power_limit(omega, expected):
    t = total(1.0, omega)
    assert np.all(np.isfinite(t))
    assert t.sum() == pytest.approx(expected, abs=1e-9)


def test_power_never_exceeded():
    th, om = np.meshgrid(np.linspace(0, 1, 21), np.linspace(-300, 300, 241))
    th, om = th.ravel(), om.ravel()
    omega = np.repeat(om[:, None], 4, axis=1)
    for gear in (D, R):
        t = drive_torques(th, np.full_like(th, gear), omega, np.zeros_like(th), P)
        power = np.abs((t * omega).sum(axis=1))
        assert np.all(power <= P.P_max * (1 + 1e-9))


def test_throttle_proportional_and_clipped():
    assert total(0.5, 10.0).sum() == pytest.approx(2000.0, abs=1e-9)
    assert total(1.7, 10.0).sum() == pytest.approx(total(1.0, 10.0).sum(), abs=1e-12)
    assert total(-0.3, 10.0).sum() == 0.0


# ---------- 5.3 distribution ----------

def test_rwd_default():
    t = total(1.0, 10.0)
    assert t[0] == 0.0 and t[1] == 0.0
    assert abs(t[2] - t[3]) <= 1e-9


def test_awd_split():
    p = dataclasses.replace(P, drive_split_front=0.4)
    t = total(1.0, 10.0, p=p)
    assert (t[0] + t[1]) / t.sum() == pytest.approx(0.4, abs=1e-9)
    assert t[0] == pytest.approx(t[1], abs=1e-9) and t[2] == pytest.approx(t[3], abs=1e-9)


def test_open_diff():
    t = total(1.0, [0.0, 0.0, 50.0, 150.0])
    assert abs(t[2] - t[3]) <= 1e-9
    assert t.sum() == pytest.approx(min(P.T_max, P.P_max / 100.0), abs=1e-9)
    t_ref = total(1.0, 100.0)
    assert t.sum() == pytest.approx(t_ref.sum(), abs=1e-9)


# ---------- 5.4 reverse gear ----------

def test_reverse_from_standstill():
    assert total(1.0, 0.0, gear=R).sum() == pytest.approx(-1500.0, abs=1e-9)


def test_reverse_fade():
    om = -4.5 / P.R_r
    t = total(1.0, om, gear=R, vx=-4.5).sum()
    expected = 1500.0 * (5.0 - 4.5) / (0.2 * 5.0)
    assert P.P_max / abs(om) >= expected
    assert abs(t) == pytest.approx(expected, abs=1e-9)
    assert t < 0
    assert total(1.0, -6.0 / P.R_r, gear=R, vx=-6.0).sum() == 0.0


def gear_after(gear, req, vx):
    return update_gear(np.array([gear]), np.array([req]), np.array([vx]), P)[0]


def test_gear_switch_near_standstill():
    assert gear_after(D, R, 0.2) == R
    assert gear_after(R, D, -0.2) == D


def test_gear_switch_refused_when_moving():
    assert gear_after(D, R, 3.0) == D
    assert total(1.0, 3.0 / P.R_r, gear=gear_after(D, R, 3.0), vx=3.0).sum() > 0


def test_gear_kept_without_request():
    g = np.array([R])
    for _ in range(100):
        g = update_gear(g, np.array([0.0]), np.array([0.0]), P)
    assert g[0] == R


# ---------- 5.5 brakes ----------

def test_brake_distribution():
    t = brake_torques(np.array([1.0]), P)[0]
    assert t[0] == pytest.approx(4340.0, abs=1e-9) and t[1] == pytest.approx(4340.0, abs=1e-9)
    assert t[2] == pytest.approx(2660.0, abs=1e-9) and t[3] == pytest.approx(2660.0, abs=1e-9)


def test_brake_clip_and_non_negative():
    t = brake_torques(np.array([1.5, -0.4, 0.5]), P)
    assert np.allclose(t[0], brake_torques(np.array([1.0]), P)[0])
    assert np.all(t[1] == 0.0)
    assert np.all(t >= 0.0)

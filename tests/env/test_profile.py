"""Maximum speed of the car and the safe-speed profile of a track (spec: safe-speed profile)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from racing.env.profile import max_speed, profile_at, safe_speed_profile
from racing.physics import CarParams
from racing.track import circle, stadium, technical

A_REF = 9.81


def _resistance_power(p: CarParams, v: float) -> float:
    q = 0.5 * p.rho * v * v
    return (q * p.CdA + p.c_rr * (p.m * p.g + q * p.ClA)) * v


def test_max_speed_balances_power():
    p = CarParams()
    v = max_speed(p)
    assert 75.0 <= v <= 90.0
    assert _resistance_power(p, v) == pytest.approx(p.P_max, rel=1e-3)


def test_max_speed_grows_with_power():
    assert max_speed(CarParams(P_max=500_000.0)) > max_speed(CarParams())


def test_circle():
    tr = circle(R=50.0)
    v = safe_speed_profile(tr, CarParams(), A_REF)
    assert v.shape == (tr.M,)
    np.testing.assert_allclose(v, math.sqrt(A_REF * 50.0), rtol=0.01)


def test_braking_before_corner():
    tr = stadium()
    v = safe_speed_profile(tr, CarParams(), A_REF)
    # the start straight runs to s = 125 m; include the corner entry up to its apex
    j = np.nonzero(tr.s <= 125.0 + 30.0 + 0.5 * math.pi * 50.0)[0]
    s, v2 = tr.s[j], v[j] ** 2
    i1, i2 = np.triu_indices(j.size, k=1)
    assert np.all(v2[i1] <= v2[i2] + 2.0 * A_REF * (s[i2] - s[i1]) + 1e-6)
    # the profile actually brakes on the straight
    assert v[j[0]] > v[j[-1]] + 10.0


def test_technical_bounds():
    tr = technical()
    p = CarParams()
    v = safe_speed_profile(tr, p, A_REF)
    v_max = max_speed(p)
    assert np.all(v > 0.0)
    assert np.all(v <= v_max + 1e-12)
    with np.errstate(divide="ignore"):
        v_curve = np.sqrt(A_REF / np.abs(tr.kappa))
    assert np.all(v <= v_curve + 1e-12)
    # neighbouring points (cyclically): |v_j+1^2 - v_j^2| <= 2 a_ref ds
    d = np.abs(np.roll(v, -1) ** 2 - v**2)
    assert np.all(d <= 2.0 * A_REF * tr.ds + 1e-9)


def test_profile_at_interpolates_cyclically():
    tr = stadium()
    v = safe_speed_profile(tr, CarParams(), A_REF)
    np.testing.assert_allclose(profile_at(tr, v, tr.s), v, rtol=0, atol=1e-9)
    s = np.array([-3.0, 0.25, tr.L + 0.25, tr.L - 0.1])
    out = profile_at(tr, v, s)
    np.testing.assert_allclose(out[1], out[2], atol=1e-9)
    lo, hi = np.minimum(v[-1], v[0]), np.maximum(v[-1], v[0])
    assert lo - 1e-9 <= out[3] <= hi + 1e-9

import dataclasses
import math
import pickle

import numpy as np
import pytest

from racing.physics.params import CarParams


def test_defaults_match_design_table():
    p = CarParams()
    expected = dict(
        m=1300.0, front_weight_frac=0.45, I_z=2200.0, h_cg=0.40, L=2.65,
        t_f=1.65, t_r=1.60, delta_max=0.40, R_f=0.340, R_r=0.345,
        I_w_f=1.2, I_w_r=1.5, drivetrain_inertia_rear=2.0, drive_split_front=0.0,
        gear_switch_speed=0.5, Fz0=3500.0, mu_x0=1.7, mu_y0=1.7,
        pDx2=-0.12, pDy2=-0.12, Cx=1.65, Cy=1.30, Ex=0.0, Ey=0.0,
        kappa_peak=0.10, alpha_peak=0.122, sigma_x=0.10, sigma_y=0.25,
        kappa_lim=10.0, v_low=3.0, v_rr_eps=0.05, CdA=1.10, ClA=3.3,
        aero_balance_front=0.42, rho=1.225, c_rr=0.013,
        roll_stiffness_front_frac=0.55, tau_load=0.050, T_max=4000.0,
        P_max=370_000.0, T_max_R=1500.0, v_R_max=5.0, T_brake_max=14000.0,
        brake_bias_front=0.62,
    )
    for name, value in expected.items():
        assert getattr(p, name) == pytest.approx(value), name


def test_derived_geometry():
    p = CarParams()
    assert p.a == pytest.approx(1.4575, abs=1e-12)
    assert p.b == pytest.approx(1.1925, abs=1e-12)
    assert p.a + p.b == pytest.approx(p.L)
    x, y = p.wheel_x, p.wheel_y
    assert list(x) == pytest.approx([p.a, p.a, -p.b, -p.b])
    assert list(y) == pytest.approx([p.t_f / 2, -p.t_f / 2, p.t_r / 2, -p.t_r / 2])


def test_B_from_peak_slip():
    p = CarParams()
    assert p.Bx == pytest.approx(math.tan(math.pi / (2 * p.Cx)) / p.kappa_peak)
    assert p.By == pytest.approx(math.tan(math.pi / (2 * p.Cy)) / p.alpha_peak)
    assert p.Bx == pytest.approx(13.9, abs=0.2)  # design: "~13.9"
    assert p.By == pytest.approx(21.7, abs=0.2)


def test_static_loads():
    p = CarParams()
    fz = p.fz_static
    assert sum(fz) == pytest.approx(p.m * p.g, rel=1e-12)
    assert (fz[0] + fz[1]) / sum(fz) == pytest.approx(0.45, abs=1e-12)


@pytest.mark.parametrize("name", [
    "front_weight_frac", "aero_balance_front", "brake_bias_front",
    "drive_split_front", "roll_stiffness_front_frac",
])
@pytest.mark.parametrize("value", [-0.01, 1.01])
def test_fraction_out_of_range_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        CarParams(**{name: value})


@pytest.mark.parametrize("name", ["m", "L", "R_f", "R_r"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_nonpositive_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        CarParams(**{name: value})


def test_frozen():
    p = CarParams()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.m = 1000.0


# ---------- optimize-physics-overhead D1: cached derived parameters ----------

ARRAY_PROPS = ("wheel_x", "wheel_y", "wheel_radius", "wheel_inertia", "fz_static")


@pytest.mark.parametrize("name", ARRAY_PROPS + ("Bx", "By"))
def test_derived_cached(name):
    p = CarParams()
    assert getattr(p, name) is getattr(p, name)


@pytest.mark.parametrize("name", ARRAY_PROPS)
def test_derived_arrays_read_only(name):
    p = CarParams()
    arr = getattr(p, name)
    before = arr.copy()
    with pytest.raises(ValueError):
        arr[0] = 1.0
    assert np.array_equal(getattr(p, name), before)


def test_replace_gets_fresh_derived():
    p = CarParams()
    _ = p.wheel_radius, p.Bx
    q = dataclasses.replace(p, R_f=0.30, Cx=1.5)
    assert q.wheel_radius[0] == 0.30
    assert p.wheel_radius[0] == pytest.approx(0.340)
    assert q.Bx == pytest.approx(math.tan(math.pi / (2 * 1.5)) / q.kappa_peak)


def test_pickle_roundtrip_keeps_derived():
    p = CarParams(m=1250.0)
    _ = p.fz_static  # populate the cache before pickling
    q = pickle.loads(pickle.dumps(p))
    assert q == p
    for name in ARRAY_PROPS:
        assert np.array_equal(getattr(q, name), getattr(p, name)), name
    assert q.Bx == p.Bx and q.By == p.By


def test_eq_and_hash_unaffected_by_cache():
    p, q = CarParams(), CarParams()
    _ = p.wheel_x, p.fz_static, p.Bx
    assert p == q
    assert hash(p) == hash(q)
    assert p != CarParams(m=1000.0)
    assert len({p, q}) == 1

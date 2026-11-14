import numpy as np
import pytest

from racing.physics.params import CarParams
from racing.physics.tire import relax_slip, tire_forces, wheel_velocities

P = CarParams()


def forces(kappa, alpha, fz, p=P):
    return tire_forces(np.asarray(kappa, float), np.asarray(alpha, float),
                       np.asarray(fz, float), p)


# ---------- 3.1 pure slip ----------

def test_zero_slip_zero_force():
    fx, fy = forces(0.0, 0.0, 3500.0)
    assert abs(fx) < 1e-9 and abs(fy) < 1e-9


@pytest.mark.parametrize("k", [0.02, 0.1, 0.5, 1.0])
def test_fx_odd(k):
    fp, _ = forces(k, 0.0, 3500.0)
    fm, _ = forces(-k, 0.0, 3500.0)
    assert abs(fm + fp) <= 1e-12 * abs(fp)


def test_fx_peak_position_and_value():
    k = np.arange(0.0, 1.0 + 1e-12, 0.001)
    fx, _ = forces(k, np.zeros_like(k), np.full_like(k, P.Fz0))
    i = np.argmax(fx)
    assert k[i] == pytest.approx(0.10, abs=0.02)
    assert fx[i] == pytest.approx(P.mu_x0 * P.Fz0, rel=0.01)


def test_fy_direction_and_odd():
    alpha = 0.05
    _, fy = forces(0.0, alpha, 3500.0)
    _, fym = forces(0.0, -alpha, 3500.0)
    # alpha = -Vy/|Vx| > 0  <=>  contact patch slides to the right (Vy < 0)
    vy_patch = -alpha
    assert np.sign(fy) == -np.sign(vy_patch)
    assert abs(fym + fy) <= 1e-12 * abs(fy)


def test_fy_peak_position_and_value():
    a = np.arange(0.0, 0.5 + 1e-12, 0.0005)
    _, fy = forces(np.zeros_like(a), a, np.full_like(a, P.Fz0))
    i = np.argmax(np.abs(fy))
    assert a[i] == pytest.approx(0.122, abs=0.03)
    assert abs(fy[i]) == pytest.approx(P.mu_y0 * P.Fz0, rel=0.01)


# ---------- 3.3 load sensitivity, no load ----------

def _peak_fx(fz):
    k = np.arange(0.0, 1.0, 0.0005)
    fx, _ = forces(k, np.zeros_like(k), np.full_like(k, fz))
    return fx.max()


def _peak_fy(fz):
    a = np.arange(0.0, 0.5, 0.0002)
    _, fy = forces(np.zeros_like(a), a, np.full_like(a, fz))
    return np.abs(fy).max()


def test_load_sensitivity_doubled_load():
    for peak in (_peak_fx, _peak_fy):
        mu1 = peak(P.Fz0) / P.Fz0
        mu2 = peak(2 * P.Fz0) / (2 * P.Fz0)
        assert mu2 / mu1 == pytest.approx(0.88, abs=0.005)


def test_lateral_transfer_reduces_axle_grip():
    equal = 2 * _peak_fy(P.Fz0)
    unequal = _peak_fy(1.5 * P.Fz0) + _peak_fy(0.5 * P.Fz0)
    assert unequal <= 0.98 * equal


def test_no_load_no_force():
    fx, fy = forces(0.5, 0.2, 0.0)
    assert fx == 0.0 and fy == 0.0
    fx, fy = forces(0.5, 0.2, -100.0)
    assert fx == 0.0 and fy == 0.0


# ---------- 3.4 combined slip ----------

GRID_K, GRID_A = np.meshgrid(np.linspace(-1, 1, 101), np.linspace(-0.5, 0.5, 101))


@pytest.mark.parametrize("fz", [1000.0, 3500.0, 8000.0])
def test_combined_inside_friction_ellipse(fz):
    k, a = GRID_K.ravel(), GRID_A.ravel()
    fx, fy = forces(k, a, np.full_like(k, fz))
    dfz = (fz - P.Fz0) / P.Fz0
    dx = P.mu_x0 * (1 + P.pDx2 * dfz) * fz
    dy = P.mu_y0 * (1 + P.pDy2 * dfz) * fz
    assert np.all((fx / dx) ** 2 + (fy / dy) ** 2 <= 1 + 1e-6)


@pytest.mark.parametrize("fz", [1000.0, 3500.0, 8000.0])
def test_combined_reduces_to_pure(fz):
    k = np.linspace(-1, 1, 101)
    a = np.linspace(-0.5, 0.5, 101)
    f = np.full_like(k, fz)
    z = np.zeros_like(k)
    fx_comb, fy_zero = forces(k, z, f)
    fx_zero, fy_comb = forces(z, a, f)
    dfz = (fz - P.Fz0) / P.Fz0
    dx = P.mu_x0 * (1 + P.pDx2 * dfz) * fz
    dy = P.mu_y0 * (1 + P.pDy2 * dfz) * fz
    fx_pure = dx * np.sin(P.Cx * np.arctan(P.Bx * k))
    fy_pure = dy * np.sin(P.Cy * np.arctan(P.By * a))
    assert np.max(np.abs(fx_comb - fx_pure)) <= 1e-9
    assert np.max(np.abs(fy_comb - fy_pure)) <= 1e-9
    assert np.all(fy_zero == 0.0) and np.all(fx_zero == 0.0)


def test_combined_slip_reduces_each_component():
    fx_pure, _ = forces(0.08, 0.0, 3500.0)
    fx_c, fy_c = forces(0.08, 0.08, 3500.0)
    assert 0 < fx_c < fx_pure and fy_c > 0


# ---------- 3.6 relaxation ----------

def _relax_run(vx, omega, radius, sigma_t, dt, n_steps, kappa0=0.0):
    k = np.array([kappa0])
    a = np.array([0.0])
    hist = []
    for _ in range(n_steps):
        k, a = relax_slip(k, a, np.array([omega]), np.array([radius]),
                          np.array([vx]), np.array([0.0]), P, dt)
        hist.append(k[0])
    return np.array(hist)


def test_relaxation_first_order_in_distance():
    vx, dt, radius = 20.0, 1e-4, P.R_f
    omega = vx * 1.05 / radius          # constant slip velocity, kappa_ss = 0.05
    k_ss = (omega * radius - vx) / vx
    n1 = round(P.sigma_x / vx / dt)
    hist = _relax_run(vx, omega, radius, P.sigma_x, dt, 5 * n1)
    assert hist[n1 - 1] / k_ss == pytest.approx(0.632, abs=0.02)
    assert hist[5 * n1 - 1] / k_ss == pytest.approx(0.993, abs=0.01)


def test_relaxation_alpha_first_order():
    vx, vy, dt = 20.0, -1.0, 1e-4
    a_ss = -vy / vx
    n1 = round(P.sigma_y / vx / dt)
    k, a = np.zeros(1), np.zeros(1)
    hist = []
    for _ in range(5 * n1):
        k, a = relax_slip(k, a, np.array([vx / P.R_f]), np.array([P.R_f]),
                          np.array([vx]), np.array([vy]), P, dt)
        hist.append(a[0])
    assert hist[n1 - 1] / a_ss == pytest.approx(0.632, abs=0.02)
    assert hist[5 * n1 - 1] / a_ss == pytest.approx(0.993, abs=0.01)


def test_zero_speed_derivative_finite():
    dt, omega = 1e-3, 5.0
    k1, a1 = relax_slip(np.zeros(1), np.zeros(1), np.array([omega]), np.array([P.R_f]),
                        np.zeros(1), np.zeros(1), P, dt)
    dk = k1[0] / dt
    assert np.isfinite(dk) and np.isfinite(a1[0])
    assert dk == pytest.approx(omega * P.R_f / P.sigma_x, rel=1e-9)
    assert a1[0] == 0.0


def test_spin_on_the_spot_clamped():
    hist = _relax_run(0.0, 100.0, P.R_r, P.sigma_x, 1e-3, 2000)
    assert np.all(np.isfinite(hist))
    assert hist[-1] == pytest.approx(P.kappa_lim, abs=1e-9)
    assert np.all(np.abs(hist) <= P.kappa_lim)


def test_alpha_clamped():
    k, a = relax_slip(np.zeros(1), np.zeros(1), np.zeros(1), np.array([P.R_f]),
                      np.zeros(1), np.array([1e6]), P, 1e-3)
    assert abs(a[0]) == pytest.approx(np.pi / 2)


# ---------- wheel velocities (design D8) ----------

def test_wheel_velocities_straight_and_yaw():
    vx = np.array([10.0]); vy = np.array([0.0]); r = np.array([0.5]); d = np.array([0.0])
    wx, wy = wheel_velocities(vx, vy, r, d, P)
    assert np.allclose(wx, 10.0 - 0.5 * P.wheel_y)
    assert np.allclose(wy, 0.5 * P.wheel_x)


def test_wheel_velocities_steered():
    d = np.array([0.1])
    wx, wy = wheel_velocities(np.array([10.0]), np.zeros(1), np.zeros(1), d, P)
    assert np.allclose(wx[0, :2], 10 * np.cos(0.1)) and np.allclose(wy[0, :2], -10 * np.sin(0.1))
    assert np.allclose(wx[0, 2:], 10.0) and np.allclose(wy[0, 2:], 0.0)

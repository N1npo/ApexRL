"""Tire model: Magic Formula, load sensitivity, friction-ellipse combination,
relaxation-length slip states.

References: Pacejka H.B., Besselink I.J.M., *Tire and Vehicle Dynamics*, 3rd ed.,
2012 (ch. 4 Magic Formula, ch. 7 transient); Bernard J.E., Clover C.L., SAE 950311.

Sign conventions (wheel frame): kappa > 0 is drive slip, Fx > 0 pushes forward;
alpha = -Vy/|Vx| > 0 when the contact patch slides to the right, then Fy > 0
(to the left), i.e. the lateral force opposes the lateral sliding.
"""

from __future__ import annotations

import numpy as np

from .params import CarParams


def peak_forces(fz: np.ndarray, p: CarParams) -> tuple[np.ndarray, np.ndarray]:
    """Peak forces Dx, Dy with linear load sensitivity; Fz < 0 is clipped to 0."""
    return _peak_forces_nonneg(np.maximum(fz, 0.0), p)


def _peak_forces_nonneg(fz: np.ndarray, p: CarParams) -> tuple[np.ndarray, np.ndarray]:
    """``peak_forces`` for loads already >= 0 (as returned by ``wheel_loads``)."""
    # D = mu0*(1 + pD2*(Fz - Fz0)/Fz0)*Fz, rewritten as Fz*(D_a + D_b*Fz) (CarParams)
    dx = fz * (p.peak_x_a + p.peak_x_b * fz)
    dy = fz * (p.peak_y_a + p.peak_y_b * fz)
    return dx, dy


def _mf(slip: np.ndarray, B: float, C: float, E: float) -> np.ndarray:
    """Normalized Magic Formula sin(C*atan(B*s - E*(B*s - atan(B*s))))."""
    return _mf_bs(B * slip, C, E)


def _mf_bs(bs: np.ndarray, C: float, E: float) -> np.ndarray:
    """``_mf`` with bs = B*slip given. For E = 0 the E-term is skipped: it is exactly 0."""
    if E != 0.0:
        bs = bs - E * (bs - np.arctan(bs))
    return np.sin(C * np.arctan(bs))


def _pure_fx_from_peak(kappa: np.ndarray, dx: np.ndarray, p: CarParams) -> np.ndarray:
    return dx * _mf(kappa, p.Bx, p.Cx, p.Ex)


def _pure_fy_from_peak(alpha: np.ndarray, dy: np.ndarray, p: CarParams) -> np.ndarray:
    return dy * _mf(alpha, p.By, p.Cy, p.Ey)


def pure_fx(kappa: np.ndarray, fz: np.ndarray, p: CarParams) -> np.ndarray:
    dx, _ = peak_forces(fz, p)
    return _pure_fx_from_peak(kappa, dx, p)


def pure_fy(alpha: np.ndarray, fz: np.ndarray, p: CarParams) -> np.ndarray:
    _, dy = peak_forces(fz, p)
    return _pure_fy_from_peak(alpha, dy, p)


def tire_forces(
    kappa: np.ndarray, alpha: np.ndarray, fz: np.ndarray, p: CarParams
) -> tuple[np.ndarray, np.ndarray]:
    """Tire forces (Fx, Fy) in the wheel frame (arrays of the same shape).

    Combined slip by normalization to the peak slip (similarity method,
    Pacejka 2012 sec. 4.3.2): s = |(kappa/kappa_peak, alpha/alpha_peak)|,
    Fx = Fx0(kappa_peak*s)*sx/s, Fy = Fy0(alpha_peak*s)*sy/s. The force stays inside
    the ellipse with semi-axes (Dx, Dy) and is exact for pure slip.
    """
    dx, dy = peak_forces(fz, p)
    return _tire_forces_from_peaks(kappa, alpha, dx, dy, p)


def _tire_forces_from_peaks(
    kappa: np.ndarray, alpha: np.ndarray, dx: np.ndarray, dy: np.ndarray, p: CarParams
) -> tuple[np.ndarray, np.ndarray]:
    """``tire_forces`` with precomputed peak forces ``dx, dy = peak_forces(fz, p)``."""
    sx = kappa / p.kappa_peak
    sy = alpha / p.alpha_peak
    s = np.hypot(sx, sy)
    # unit slip direction; where s == 0 also sx = sy = 0, so sx / 1 = 0 there
    s_safe = np.where(s > 0.0, s, 1.0)
    ux = sx / s_safe
    uy = sy / s_safe
    # Fx0(kappa_peak*s) = Dx*MF(Bx*kappa_peak*s), with Bx*kappa_peak precomputed
    fx = dx * _mf_bs(p.Bx_kappa_peak * s, p.Cx, p.Ex) * ux
    fy = dy * _mf_bs(p.By_alpha_peak * s, p.Cy, p.Ey) * uy
    return fx, fy


def relax_slip(
    kappa: np.ndarray,
    alpha: np.ndarray,
    omega: np.ndarray,
    radius: np.ndarray,
    vx_w: np.ndarray,
    vy_w: np.ndarray,
    p: CarParams,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One step of the slip states with relaxation length (design D4).

    sigma_x*dkappa/dt + |Vx|*kappa = omega*R - Vx
    sigma_y*dalpha/dt + |Vx|*alpha = -Vy
    Linearly implicit in the decay term: no division by Vx, unconditionally stable.
    ``omega`` should already be the updated wheel speed (symplectic coupling).
    """
    return _relax_slip_gains(kappa, alpha, omega, radius, vx_w, vy_w, np.abs(vx_w), p,
                             dt / p.sigma_x, dt / p.sigma_y)


def _relax_slip_gains(
    kappa: np.ndarray,
    alpha: np.ndarray,
    omega: np.ndarray,
    radius: np.ndarray,
    vx_w: np.ndarray,
    vy_w: np.ndarray,
    speed: np.ndarray,
    p: CarParams,
    gx: float,
    gy: float,
) -> tuple[np.ndarray, np.ndarray]:
    """``relax_slip`` with speed = |vx_w| and the gains gx = dt/sigma_x, gy = dt/sigma_y given."""
    k_new = (kappa + gx * (omega * radius - vx_w)) / (1.0 + gx * speed)
    a_new = (alpha - gy * vy_w) / (1.0 + gy * speed)
    k_new = np.minimum(np.maximum(k_new, -p.kappa_lim), p.kappa_lim)
    a_new = np.minimum(np.maximum(a_new, -0.5 * np.pi), 0.5 * np.pi)
    return k_new, a_new


def wheel_velocities(
    vx: np.ndarray, vy: np.ndarray, r: np.ndarray, delta_f: np.ndarray, p: CarParams
) -> tuple[np.ndarray, np.ndarray]:
    """Wheel-centre velocities in the wheel frames, shape (N, 4) each (design D8).

    Front wheels are steered by ``delta_f`` (parallel steer), rear wheels by 0.
    """
    c, s = wheel_angle_cos_sin(delta_f)
    return _wheel_velocities_cs(vx, vy, r, c, s, p)


def _wheel_velocities_cs(
    vx: np.ndarray, vy: np.ndarray, r: np.ndarray, c: np.ndarray, s: np.ndarray, p: CarParams
) -> tuple[np.ndarray, np.ndarray]:
    """``wheel_velocities`` with c, s = wheel_angle_cos_sin(delta_f) precomputed."""
    rc = r[:, None]
    u = vx[:, None] - rc * p.wheel_y
    w = vy[:, None] + rc * p.wheel_x
    return c * u + s * w, -s * u + c * w


def wheel_angle_cos_sin(delta_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cos/sin of the 4 wheel steer angles, shape (N, 4)."""
    n = delta_f.shape[0]
    c = np.ones((n, 4))
    s = np.zeros((n, 4))
    cf, sf = np.cos(delta_f), np.sin(delta_f)
    c[:, 0] = cf
    c[:, 1] = cf
    s[:, 0] = sf
    s[:, 1] = sf
    return c, s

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
    fz = np.maximum(fz, 0.0)
    dfz = (fz - p.Fz0) / p.Fz0
    dx = p.mu_x0 * (1.0 + p.pDx2 * dfz) * fz
    dy = p.mu_y0 * (1.0 + p.pDy2 * dfz) * fz
    return dx, dy


def _mf(slip: np.ndarray, B: float, C: float, E: float) -> np.ndarray:
    """Normalized Magic Formula sin(C*atan(B*s - E*(B*s - atan(B*s))))."""
    bs = B * slip
    return np.sin(C * np.arctan(bs - E * (bs - np.arctan(bs))))


def pure_fx(kappa: np.ndarray, fz: np.ndarray, p: CarParams) -> np.ndarray:
    dx, _ = peak_forces(fz, p)
    return dx * _mf(kappa, p.Bx, p.Cx, p.Ex)


def pure_fy(alpha: np.ndarray, fz: np.ndarray, p: CarParams) -> np.ndarray:
    _, dy = peak_forces(fz, p)
    return dy * _mf(alpha, p.By, p.Cy, p.Ey)


def tire_forces(
    kappa: np.ndarray, alpha: np.ndarray, fz: np.ndarray, p: CarParams
) -> tuple[np.ndarray, np.ndarray]:
    """Tire forces (Fx, Fy) in the wheel frame (arrays of the same shape).

    Combined slip by normalization to the peak slip (similarity method,
    Pacejka 2012 sec. 4.3.2): s = |(kappa/kappa_peak, alpha/alpha_peak)|,
    Fx = Fx0(kappa_peak*s)*sx/s, Fy = Fy0(alpha_peak*s)*sy/s. The force stays inside
    the ellipse with semi-axes (Dx, Dy) and is exact for pure slip.
    """
    sx = kappa / p.kappa_peak
    sy = alpha / p.alpha_peak
    s = np.hypot(sx, sy)
    nonzero = s > 0.0
    s_safe = np.where(nonzero, s, 1.0)
    ux = np.where(nonzero, sx / s_safe, 0.0)
    uy = np.where(nonzero, sy / s_safe, 0.0)
    fx = pure_fx(p.kappa_peak * s, fz, p) * ux
    fy = pure_fy(p.alpha_peak * s, fz, p) * uy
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
    speed = np.abs(vx_w)
    k_new = (kappa + dt * (omega * radius - vx_w) / p.sigma_x) / (1.0 + dt * speed / p.sigma_x)
    a_new = (alpha - dt * vy_w / p.sigma_y) / (1.0 + dt * speed / p.sigma_y)
    k_new = np.clip(k_new, -p.kappa_lim, p.kappa_lim)
    a_new = np.clip(a_new, -0.5 * np.pi, 0.5 * np.pi)
    return k_new, a_new


def wheel_velocities(
    vx: np.ndarray, vy: np.ndarray, r: np.ndarray, delta_f: np.ndarray, p: CarParams
) -> tuple[np.ndarray, np.ndarray]:
    """Wheel-centre velocities in the wheel frames, shape (N, 4) each (design D8).

    Front wheels are steered by ``delta_f`` (parallel steer), rear wheels by 0.
    """
    u = vx[:, None] - r[:, None] * p.wheel_y[None, :]
    w = vy[:, None] + r[:, None] * p.wheel_x[None, :]
    c, s = wheel_angle_cos_sin(delta_f)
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

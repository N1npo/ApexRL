"""Planar 3-DOF body + 4 wheel spins + slip states; semi-implicit Euler step (design D9).

References: Pacejka 2012 ch. 1 (planar vehicle model); Milliken & Milliken 1995;
Hairer, Lubich, Wanner, *Geometric Numerical Integration*, 2006, ch. VI.
"""

from __future__ import annotations

import numpy as np

from . import state as st
from .loads import filter_accel, wheel_loads
from .params import CarParams
from .powertrain import brake_torques, drive_torques, update_gear
from .tire import peak_forces, relax_slip, tire_forces, wheel_angle_cos_sin, wheel_velocities


def _step_inplace(s: np.ndarray, c: np.ndarray, p: CarParams, dt: float) -> None:
    """Advance the state array ``s`` (owned by the caller) by one step, in place."""
    vx, vy, r = s[:, st.VX], s[:, st.VY], s[:, st.R]
    psi = s[:, st.PSI]
    omega = s[:, st.OMEGA]
    radius = p.wheel_radius
    x_w, y_w = p.wheel_x, p.wheel_y

    # 1. powertrain
    throttle = c[:, st.THROTTLE]
    brake = c[:, st.BRAKE]
    delta = np.clip(c[:, st.STEER], -p.delta_max, p.delta_max)
    gear = update_gear(s[:, st.GEAR], c[:, st.GEAR_REQUEST], vx, p)
    t_drive = drive_torques(throttle, gear, omega, vx, p)
    t_brake = brake_torques(brake, p)

    # 2. normal loads from the filtered accelerations of the previous step
    fz = wheel_loads(s, p)

    # 3. wheel-centre velocities in the wheel frames
    vx_w, vy_w = wheel_velocities(vx, vy, r, delta, p)

    # 4. tire forces, blended below v_low with a viscous force capped by the
    #    peak forces (design D5): no stored slip is released at standstill
    fx, fy = tire_forces(s[:, st.KAPPA], s[:, st.ALPHA], fz, p)
    fade = np.clip(1.0 - np.abs(vx_w) / p.v_low, 0.0, 1.0)
    dx, dy = peak_forces(fz, p)
    fx_v = np.clip(-p.c_x * (vx_w - omega * radius), -dx, dx)
    fy_v = np.clip(-p.c_y * vy_w, -dy, dy)
    fx = (1.0 - fade) * fx + fade * fx_v
    fy = (1.0 - fade) * fy + fade * fy_v

    # 5. wheel spin with the brake stick clamp (design D6)
    inertia = p.wheel_inertia
    omega_star = omega + dt * (t_drive - fx * radius) / inertia
    b = dt * t_brake / inertia
    omega_new = np.where(np.abs(omega_star) <= b, 0.0, omega_star - np.sign(omega_star) * b)

    # 6. slip states, implicit, with the updated wheel speed (design D4)
    kappa_new, alpha_new = relax_slip(s[:, st.KAPPA], s[:, st.ALPHA], omega_new, radius,
                                      vx_w, vy_w, p, dt)

    # 7. body (design D8): rolling resistance along the wheel axis, drag along v
    f_rr = -p.c_rr * fz * np.clip(vx_w / p.v_rr_eps, -1.0, 1.0)
    fx_w = fx + f_rr
    cos_d, sin_d = wheel_angle_cos_sin(delta)
    fxb = cos_d * fx_w - sin_d * fy
    fyb = sin_d * fx_w + cos_d * fy
    speed = np.hypot(vx, vy)
    k_drag = 0.5 * p.rho * p.CdA * speed
    # explicit wheel-by-wheel sums keep batch and single-car results identical
    fx_tot = fxb[:, 0] + fxb[:, 1] + fxb[:, 2] + fxb[:, 3] - k_drag * vx
    fy_tot = fyb[:, 0] + fyb[:, 1] + fyb[:, 2] + fyb[:, 3] - k_drag * vy
    mz_i = x_w * fyb - y_w * fxb
    mz = mz_i[:, 0] + mz_i[:, 1] + mz_i[:, 2] + mz_i[:, 3]

    ax_cg = fx_tot / p.m
    ay_cg = fy_tot / p.m
    vx_new = vx + dt * (ax_cg + r * vy)
    vy_new = vy + dt * (ay_cg - r * vx)
    r_new = r + dt * mz / p.I_z

    # 8. pose with the new velocities
    psi_new = psi + dt * r_new
    cp, sp = np.cos(psi_new), np.sin(psi_new)
    s[:, st.X] += dt * (vx_new * cp - vy_new * sp)
    s[:, st.Y] += dt * (vx_new * sp + vy_new * cp)
    s[:, st.PSI] = psi_new

    # 9. load-transfer filter (used by the next step)
    s[:, st.AX_F] = filter_accel(s[:, st.AX_F], ax_cg, dt, p.tau_load)
    s[:, st.AY_F] = filter_accel(s[:, st.AY_F], ay_cg, dt, p.tau_load)

    s[:, st.VX] = vx_new
    s[:, st.VY] = vy_new
    s[:, st.R] = r_new
    s[:, st.OMEGA] = omega_new
    s[:, st.KAPPA] = kappa_new
    s[:, st.ALPHA] = alpha_new
    s[:, st.GEAR] = gear


def step(state: np.ndarray, controls: np.ndarray, params: CarParams, dt: float = 1e-3) -> np.ndarray:
    """Pure physics step for N cars: returns a new (N, 21) state, inputs are not modified."""
    s = np.array(state, dtype=np.float64, copy=True)
    _step_inplace(s, np.asarray(controls, dtype=np.float64), params, dt)
    return s


def step_n(
    state: np.ndarray, controls: np.ndarray, params: CarParams, dt: float = 1e-3, k: int = 1
) -> np.ndarray:
    """k steps with constant controls (frame skip); the state is copied once."""
    s = np.array(state, dtype=np.float64, copy=True)
    c = np.asarray(controls, dtype=np.float64)
    for _ in range(k):
        _step_inplace(s, c, params, dt)
    return s

"""Planar 3-DOF body + 4 wheel spins + slip states; semi-implicit Euler step (design D9).

References: Pacejka 2012 ch. 1 (planar vehicle model); Milliken & Milliken 1995;
Hairer, Lubich, Wanner, *Geometric Numerical Integration*, 2006, ch. VI.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import state as st
from .abs import AbsState, modulate
from .loads import wheel_loads
from .params import CarParams
from .powertrain import _drive_torques_clipped, brake_torques
from .tire import (
    _peak_forces_nonneg,
    _relax_slip_gains,
    _tire_forces_from_peaks,
    _wheel_velocities_cs,
    wheel_angle_cos_sin,
)


class _StepConsts(NamedTuple):
    """dt-dependent constants, computed once per step/step_n call (local, no caching)."""

    dt: float
    dt_over_inertia: np.ndarray  # dt / I_w per wheel, (4,)
    slip_gain_x: float           # dt / sigma_x
    slip_gain_y: float           # dt / sigma_y
    dt_over_iz: float            # dt / I_z
    accel_filter_gain: float     # 1 - e^(-dt/tau_load), see loads.filter_accel


def _step_consts(p: CarParams, dt: float) -> _StepConsts:
    return _StepConsts(
        dt=dt,
        dt_over_inertia=dt / p.wheel_inertia,
        slip_gain_x=dt / p.sigma_x,
        slip_gain_y=dt / p.sigma_y,
        dt_over_iz=dt / p.I_z,
        accel_filter_gain=1.0 - math.exp(-dt / p.tau_load),
    )


class _ControlTerms(NamedTuple):
    """Terms that depend only on the controls (constant within one step_n call)."""

    throttle: np.ndarray       # clipped to [0, 1], (N,)
    gear_request: np.ndarray   # sign of the request: +1 D, -1 R, 0 keep, (N,)
    gear_requested: np.ndarray  # gear_request != 0, (N,)
    any_gear_request: bool
    cos_d: np.ndarray          # cos of the 4 wheel steer angles, (N, 4)
    sin_d: np.ndarray          # sin, (N, 4)
    brake_dw: np.ndarray       # dt*T_brake/I_w, (N, 4): wheel-speed change by the brake


def _control_terms(c: np.ndarray, p: CarParams, k: _StepConsts) -> _ControlTerms:
    # np.minimum/np.maximum instead of np.clip: same result, much cheaper dispatch on
    # small arrays (design D3 of optimize-physics-overhead)
    delta = np.minimum(np.maximum(c[:, st.STEER], -p.delta_max), p.delta_max)
    cos_d, sin_d = wheel_angle_cos_sin(delta)
    req = np.sign(c[:, st.GEAR_REQUEST])
    requested = req != 0.0
    return _ControlTerms(
        throttle=np.minimum(np.maximum(c[:, st.THROTTLE], 0.0), 1.0),
        gear_request=req,
        gear_requested=requested,
        any_gear_request=bool(requested.any()),
        cos_d=cos_d,
        sin_d=sin_d,
        brake_dw=brake_torques(c[:, st.BRAKE], p) * k.dt_over_inertia,
    )


def _step_inplace(s: np.ndarray, u: _ControlTerms, p: CarParams, k: _StepConsts,
                  manual=None) -> AbsState | None:
    """Advance the state array ``s`` (owned by the caller) by one step, in place."""
    dt = k.dt
    vx, vy, r = s[:, st.VX], s[:, st.VY], s[:, st.R]
    omega = s[:, st.OMEGA]
    radius = p.wheel_radius
    x_w, y_w = p.wheel_x, p.wheel_y

    # 1. powertrain
    # (throttle and steer clamps, steer angles, brake torques: see _control_terms)
    # powertrain.update_gear with the control-only part precomputed
    gear = s[:, st.GEAR]
    if u.any_gear_request:
        switch = u.gear_requested & (np.abs(vx) < p.gear_switch_speed)
        gear = np.where(switch, u.gear_request, gear)
    t_drive = _drive_torques_clipped(u.throttle, gear, omega, vx, p)

    # 2. normal loads from the filtered accelerations of the previous step
    fz = wheel_loads(s, p)

    # 3. wheel-centre velocities in the wheel frames
    cos_d, sin_d = u.cos_d, u.sin_d
    vx_w, vy_w = _wheel_velocities_cs(vx, vy, r, cos_d, sin_d, p)

    # 4. tire forces, blended below v_low with a viscous force capped by the
    #    peak forces (design D5): no stored slip is released at standstill
    dx, dy = _peak_forces_nonneg(fz, p)  # once per step, shared with the viscous cap; fz >= 0
    fx, fy = _tire_forces_from_peaks(s[:, st.KAPPA], s[:, st.ALPHA], dx, dy, p)
    speed_w = np.abs(vx_w)
    fade = np.maximum(1.0 - speed_w / p.v_low, 0.0)  # <= 1 since |vx_w| >= 0
    fx_v = np.minimum(np.maximum(-p.c_x * (vx_w - omega * radius), -dx), dx)
    fy_v = np.minimum(np.maximum(-p.c_y * vy_w, -dy), dy)
    fx = fx + fade * (fx_v - fx)  # = (1 - fade)*fx + fade*fx_v
    fy = fy + fade * (fy_v - fy)

    # 5. wheel spin with the brake stick clamp (design D6)
    omega_star = omega + (t_drive - fx * radius) * k.dt_over_inertia  # dt*(T - Fx*R)/I_w
    b = u.brake_dw
    history = None
    if manual is not None:
        car, last, request = manual
        history = modulate(last, request, p, dt, vx[car], gear[car], u.gear_requested[car],
                           vx_w[car], omega[car] * radius)
        if history.active:
            b = b.copy()
            b[car] = history.applied * k.dt_over_inertia
    # = where(|omega*| <= b, 0, omega* - sign(omega*)*b)
    omega_new = np.sign(omega_star) * np.maximum(np.abs(omega_star) - b, 0.0)

    # 6. slip states, implicit, with the updated wheel speed (design D4)
    kappa_new, alpha_new = _relax_slip_gains(s[:, st.KAPPA], s[:, st.ALPHA], omega_new, radius,
                                             vx_w, vy_w, speed_w, p, k.slip_gain_x, k.slip_gain_y)

    # 7. body (design D8): rolling resistance along the wheel axis, drag along v
    f_rr = -p.c_rr * fz * np.minimum(np.maximum(vx_w / p.v_rr_eps, -1.0), 1.0)
    fx_w = fx + f_rr
    fxb = cos_d * fx_w - sin_d * fy
    fyb = sin_d * fx_w + cos_d * fy
    # Avoid allocating single-element arrays for every body operation in
    # interactive sessions. Keep the same float64 arithmetic and sum order.
    row = 0 if len(s) == 1 else slice(None)
    if row == 0:
        vx, vy, r = vx[0], vy[0], r[0]
    psi = s[row, st.PSI]
    speed = np.hypot(vx, vy)
    k_drag = 0.5 * p.rho * p.CdA * speed
    # explicit wheel-by-wheel sums keep batch and single-car results identical
    fx_tot = fxb[row, 0] + fxb[row, 1] + fxb[row, 2] + fxb[row, 3] - k_drag * vx
    fy_tot = fyb[row, 0] + fyb[row, 1] + fyb[row, 2] + fyb[row, 3] - k_drag * vy
    mz_i = x_w * fyb - y_w * fxb
    mz = mz_i[row, 0] + mz_i[row, 1] + mz_i[row, 2] + mz_i[row, 3]

    ax_cg = fx_tot / p.m
    ay_cg = fy_tot / p.m
    vx_new = vx + dt * (ax_cg + r * vy)
    vy_new = vy + dt * (ay_cg - r * vx)
    r_new = r + mz * k.dt_over_iz

    # 8. pose with the new velocities
    psi_new = psi + dt * r_new
    cp, sp = np.cos(psi_new), np.sin(psi_new)
    s[row, st.X] += dt * (vx_new * cp - vy_new * sp)
    s[row, st.Y] += dt * (vx_new * sp + vy_new * cp)
    s[row, st.PSI] = psi_new

    # 9. load-transfer filter (used by the next step)
    # loads.filter_accel with the gain precomputed: a_f += (1 - e^(-dt/tau))(a - a_f)
    ax_f, ay_f = s[row, st.AX_F], s[row, st.AY_F]
    s[row, st.AX_F] = ax_f + k.accel_filter_gain * (ax_cg - ax_f)
    s[row, st.AY_F] = ay_f + k.accel_filter_gain * (ay_cg - ay_f)

    s[row, st.VX] = vx_new
    s[row, st.VY] = vy_new
    s[row, st.R] = r_new
    s[:, st.OMEGA] = omega_new
    s[:, st.KAPPA] = kappa_new
    s[:, st.ALPHA] = alpha_new
    s[:, st.GEAR] = gear
    return history


def step_n_abs(state, controls, params, dt, k, car, history: AbsState):
    """Opt-in manual integration. Never share pressure history between cars."""
    if k < 1 or dt != .001 or not 0 <= car < len(state):
        raise ValueError("ABS requires positive steps, 1 ms and a valid car index")
    c = np.asarray(controls, dtype=np.float64)
    if c[car, st.BRAKE] <= 0:
        return step_n(state, c, params, dt, k), AbsState()
    s = np.array(state, dtype=np.float64, copy=True)
    consts = _step_consts(params, dt)
    u = _control_terms(c, params, consts)
    request = brake_torques(c[car:car+1, st.BRAKE], params)[0]
    for _ in range(k):
        history = _step_inplace(s, u, params, consts, (car, history, request))
    return s, history


def step(state: np.ndarray, controls: np.ndarray, params: CarParams, dt: float = 1e-3) -> np.ndarray:
    """Pure physics step for N cars: returns a new (N, 21) state, inputs are not modified."""
    s = np.array(state, dtype=np.float64, copy=True)
    consts = _step_consts(params, dt)
    c = np.asarray(controls, dtype=np.float64)
    _step_inplace(s, _control_terms(c, params, consts), params, consts)
    return s


def step_n(
    state: np.ndarray, controls: np.ndarray, params: CarParams, dt: float = 1e-3, k: int = 1
) -> np.ndarray:
    """k steps with constant controls (frame skip); the state is copied once."""
    s = np.array(state, dtype=np.float64, copy=True)
    c = np.asarray(controls, dtype=np.float64)
    consts = _step_consts(params, dt)
    u = _control_terms(c, params, consts)
    for _ in range(k):
        _step_inplace(s, u, params, consts)
    return s

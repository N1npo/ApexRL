"""From inputs to the steering angle: pure functions without pygame (design D9 of add-render).

Chain per frame (dt = simulation time of the frame, k * dt; 0 while paused)::

    pad:       x_pad = stick_curve(x)                      dead zone + exponent
    keyboard:  x_kb  = kb_steer(x_kb, left, right, dt)     towards +-1 / back to 0
    target:    x*    = x_pad if |x| > d else x_kb
    steering:  u     = rate_limit(u, x*, dt, steer_rate)
    angle:     delta = steer_angle(u, v, params, assist)   u * delta_cap(v) or u * delta_max
"""

from __future__ import annotations

import math

from racing.physics import CarParams

from .config import DriveConfig


def stick_curve(x: float, cfg: DriveConfig) -> float:
    """0 for |x| <= d, otherwise sign(x) * ((|x| - d) / (1 - d))^e (x clipped to [-1, 1])."""
    a = min(abs(float(x)), 1.0)
    if a <= cfg.deadzone:
        return 0.0
    return math.copysign(((a - cfg.deadzone) / (1.0 - cfg.deadzone)) ** cfg.expo, x)


def rate_limit(value: float, target: float, dt: float, rate: float) -> float:
    """``value`` moved towards ``target`` by at most ``rate * dt``."""
    step = rate * max(dt, 0.0)
    return value + min(max(target - value, -step), step)


def pedal_ramp(value: float, held: bool, dt: float, cfg: DriveConfig) -> float:
    """Keyboard throttle/brake: linear 0 -> 1 in pedal_ramp_time while held, 1 -> 0 after release."""
    return rate_limit(value, 1.0 if held else 0.0, dt, 1.0 / cfg.pedal_ramp_time)


def kb_steer(x: float, left: bool, right: bool, dt: float, cfg: DriveConfig) -> float:
    """Keyboard steering target: towards +1 (left) / -1 (right) at kb_steer_rate while one key is
    held, back to 0 at kb_return_rate without keys or with both keys."""
    if left != right:
        return rate_limit(x, 1.0 if left else -1.0, dt, cfg.kb_steer_rate)
    return rate_limit(x, 0.0, dt, cfg.kb_return_rate)


def delta_cap(v: float, params: CarParams, cfg: DriveConfig) -> float:
    """Steering cap min(delta_max, alpha_peak + L * a_max(v) / v^2) with
    a_max(v) = mu_y0 * (m g + 1/2 rho ClA v^2) / m; delta_max for v <= v_eps.

    Steady-state bicycle model: delta ~ L * kappa_path + alpha_f - alpha_r (Milliken &
    Milliken, RCVD ch. 5) at the limit curvature a_max / v^2; alpha_r and load sensitivity
    are dropped, so the cap is slightly above the true peak on purpose (design D9).
    """
    v = abs(float(v))
    if v <= cfg.v_eps:
        return params.delta_max
    p = params
    a_max = p.mu_y0 * (p.m * p.g + 0.5 * p.rho * p.ClA * v * v) / p.m
    return min(p.delta_max, p.alpha_peak + p.L * a_max / (v * v))


def steer_angle(u: float, v: float, params: CarParams, assist: bool, cfg: DriveConfig) -> float:
    """Front wheel angle, rad: u * delta_cap(v) with the assist, u * delta_max without it."""
    return float(u) * (delta_cap(v, params, cfg) if assist else params.delta_max)

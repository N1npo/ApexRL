"""Car parameters: one immutable dataclass, no magic numbers elsewhere."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class CarParams:
    """All physical parameters of the car (SI units).

    Defaults describe a generic GT3-like car (estimates for the class, not data
    of a specific model). Wheel order everywhere: FL, FR, RL, RR.

    Low-speed tire force (``c_x``, ``c_y``, design D5). Below ``v_low`` the tire
    force is blended from the Magic Formula to a viscous force
    -c*(slip velocity), capped by the peak force. Values (ζ ≈ 0.7 at static load):

    * c_y = 20000 N*s/m per wheel. Lateral mode "body on tires":
      K = 4*C_alpha/sigma_y ≈ 2*(1.41e5 + 1.68e5)/0.25 ≈ 2.47e6 N/m, m = 1300 kg,
      c_crit = 2*sqrt(K*m) ≈ 1.13e5 -> 0.7*c_crit/4 ≈ 1.98e4.
      Explicit step: dt*4*c_y/m ≈ 0.06, dt*sum(c_y*x_i^2)/I_z ≈ 0.064 (both << 1).
    * c_x = 15000 N*s/m per wheel. ζ = 0.7 for the mode "wheel on tire"
      (k_rot = C_kappa*R^2/sigma_x) would give only 4800 (front) ... 7500 (rear),
      but at launch (fade ≈ 1) the viscous force must carry the drive force
      T_max/(2*R_r) ≈ 5800 N per rear wheel at a small slip velocity. With
      c_x = 6000 that takes ~1 m/s of slip, the kappa state passes the peak
      before the fade-out and full throttle ends in a runaway wheelspin
      (0-100 km/h 4.5 s instead of 3.4 s). Scan (0-100 km/h, s) over c_x x v_low:
      6000: 4.6/4.5/4.5 (v_low 1/2/3 m/s); 10000: 4.6/4.5/3.4; 13000: 4.6/3.4/3.4;
      15000: 3.4 for all. 15000 is the smallest value without the runaway for
      any v_low. Explicit step: dt*c_x*R^2/I ≈ 1.45 (front), 0.72 (rear): < 2,
      stable (the front-wheel slip velocity decays with alternating sign).
    Checked by the standstill (10 s at rest), vy = 0.05 m/s decay, braking and
    plausibility tests.
    """

    # --- chassis ---
    m: float = 1300.0                     # kg
    front_weight_frac: float = 0.45       # static share of weight on the front axle
    I_z: float = 2200.0                   # kg*m^2
    h_cg: float = 0.40                    # m
    L: float = 2.65                       # wheelbase, m
    t_f: float = 1.65                     # front track, m
    t_r: float = 1.60                     # rear track, m
    delta_max: float = 0.40               # rad
    g: float = 9.81                       # m/s^2

    # --- wheels ---
    R_f: float = 0.340                    # m
    R_r: float = 0.345                    # m
    I_w_f: float = 1.2                    # kg*m^2 per wheel
    I_w_r: float = 1.5                    # kg*m^2 per wheel
    drivetrain_inertia_rear: float = 2.0  # kg*m^2, split equally over rear wheels

    # --- powertrain / brakes ---
    drive_split_front: float = 0.0
    gear_switch_speed: float = 0.5        # m/s
    T_max: float = 4000.0                 # N*m (total at wheels)
    P_max: float = 370_000.0              # W
    T_max_R: float = 1500.0               # N*m
    v_R_max: float = 5.0                  # m/s
    T_brake_max: float = 14000.0          # N*m (total); 12000 could not lock the rear in 0.2 s
    brake_bias_front: float = 0.62

    # --- tire (Magic Formula) ---
    Fz0: float = 3500.0                   # nominal load, N
    mu_x0: float = 1.7
    mu_y0: float = 1.7
    pDx2: float = -0.12
    pDy2: float = -0.12
    Cx: float = 1.65
    Cy: float = 1.30
    Ex: float = 0.0
    Ey: float = 0.0
    kappa_peak: float = 0.10
    alpha_peak: float = 0.122             # rad
    sigma_x: float = 0.10                 # relaxation length, m
    sigma_y: float = 0.25                 # m
    kappa_lim: float = 10.0
    v_low: float = 3.0                    # low-speed damper fade-out speed, m/s
    c_x: float = 15000.0                  # low-speed damper, N*s/m per wheel
    c_y: float = 20000.0                  # N*s/m per wheel

    # --- resistances / aero ---
    v_rr_eps: float = 0.05                # rolling resistance linear zone, m/s
    CdA: float = 1.10                     # m^2
    ClA: float = 3.3                      # m^2
    aero_balance_front: float = 0.42
    rho: float = 1.225                    # kg/m^3
    c_rr: float = 0.013

    # --- load transfer ---
    roll_stiffness_front_frac: float = 0.55
    tau_load: float = 0.050               # s

    _FRACTIONS = (
        "front_weight_frac", "aero_balance_front", "brake_bias_front",
        "drive_split_front", "roll_stiffness_front_frac",
    )
    _POSITIVE = (
        "m", "I_z", "L", "t_f", "t_r", "delta_max", "g", "R_f", "R_r", "I_w_f", "I_w_r",
        "T_max", "P_max", "T_max_R", "v_R_max", "Fz0", "mu_x0", "mu_y0", "Cx", "Cy",
        "kappa_peak", "alpha_peak", "sigma_x", "sigma_y", "kappa_lim", "v_low",
        "v_rr_eps", "rho", "tau_load", "gear_switch_speed",
    )
    _NON_NEGATIVE = (
        "h_cg", "drivetrain_inertia_rear", "T_brake_max", "c_x", "c_y", "CdA", "ClA", "c_rr",
    )

    def __post_init__(self) -> None:
        for f in fields(self):
            if not math.isfinite(getattr(self, f.name)):
                raise ValueError(f"{f.name} must be finite")
        for name in self._FRACTIONS:
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")
        for name in self._POSITIVE:
            v = getattr(self, name)
            if v <= 0.0:
                raise ValueError(f"{name} must be > 0, got {v}")
        for name in self._NON_NEGATIVE:
            v = getattr(self, name)
            if v < 0.0:
                raise ValueError(f"{name} must be >= 0, got {v}")
        for name in ("Cx", "Cy"):
            if getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be > 1 so that the force curve has a peak")

    # --- derived geometry ---
    @property
    def a(self) -> float:
        """CG to front axle, m."""
        return (1.0 - self.front_weight_frac) * self.L

    @property
    def b(self) -> float:
        """CG to rear axle, m."""
        return self.front_weight_frac * self.L

    @property
    def wheel_x(self) -> np.ndarray:
        return np.array([self.a, self.a, -self.b, -self.b])

    @property
    def wheel_y(self) -> np.ndarray:
        return np.array([self.t_f / 2, -self.t_f / 2, self.t_r / 2, -self.t_r / 2])

    @property
    def wheel_radius(self) -> np.ndarray:
        return np.array([self.R_f, self.R_f, self.R_r, self.R_r])

    @property
    def wheel_inertia(self) -> np.ndarray:
        """Wheel inertia incl. reduced drivetrain inertia on the rear wheels."""
        ir = self.I_w_r + self.drivetrain_inertia_rear / 2.0
        return np.array([self.I_w_f, self.I_w_f, ir, ir])

    # --- derived tire coefficients (E = 0 peak position: tan(pi/(2C))/B) ---
    @property
    def Bx(self) -> float:
        return math.tan(math.pi / (2.0 * self.Cx)) / self.kappa_peak

    @property
    def By(self) -> float:
        return math.tan(math.pi / (2.0 * self.Cy)) / self.alpha_peak

    @property
    def fz_static(self) -> np.ndarray:
        """Static wheel loads [FL, FR, RL, RR], N."""
        f = self.m * self.g * self.b / self.L / 2.0
        r = self.m * self.g * self.a / self.L / 2.0
        return np.array([f, f, r, r])

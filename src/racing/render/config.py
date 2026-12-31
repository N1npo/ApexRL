"""Rendering and manual-driving settings: two immutable dataclasses, no magic numbers elsewhere.

``RenderConfig`` holds what the picture looks like (camera following, track chunks, car
and minimap geometry, colours, HUD sizes, frame budget). ``DriveConfig`` holds the input
and the real-time loop (stick curve, keyboard ramps, steering rate, frame clock). Values
are chosen in design D2-D14 of ``add-render``; the open ones are tuned after the first
drives (design, Open Questions).
"""

from __future__ import annotations

from dataclasses import dataclass

Color = tuple[int, int, int]


@dataclass(frozen=True)
class RenderConfig:
    # --- camera following (design D2) ---
    look_ahead_time: float = 0.5        # s, centre target = position + T_la * v_world
    look_ahead_max: float = 40.0        # m, limit of the look-ahead offset
    view_half_height: float = 30.0      # m, H0: visible half-height at standstill
    view_time: float = 1.2              # s, T_view: visible half-height grows by T_view * v
    tau_center: float = 0.25            # s, smoothing of the centre
    tau_scale: float = 0.5              # s, smoothing of the scale
    tau_angle: float = 0.3              # s, smoothing of the rotation
    zoom_step: float = 1.25             # manual zoom factor per press
    zoom_min: float = 0.25
    zoom_max: float = 4.0

    # --- track (design D3) ---
    chunk_segments: int = 64            # segments per pre-computed edge chunk
    clip_margin_px: float = 8.0         # px added to the visible circle (line widths)
    edge_width_px: int = 2
    start_line_width_px: int = 3
    minisector_width_px: int = 1

    # --- car (design D4); drawing sizes, not physical parameters ---
    body_length: float = 4.6            # m
    body_width: float = 1.95            # m
    wheel_length: float = 0.68          # m
    wheel_width: float = 0.30           # m
    slip_warn: float = 0.5              # slip ratio where the warning colour starts (MF: ~85 % of peak force)
    min_car_px: int = 3                 # px, smaller cars are drawn as a dot of this size

    # --- minimap (design D5) ---
    minimap_frac: float = 0.25          # side of the minimap square / min(W, H)
    minimap_pad_px: int = 8             # px, distance to the screen corner and inner padding
    minimap_line_px: int = 2
    minimap_marker_px: int = 3          # px, radius of a car marker

    # --- colours ---
    background: Color = (34, 70, 38)
    asphalt: Color = (72, 72, 76)
    edge: Color = (235, 235, 235)
    start_line: Color = (250, 250, 250)
    minisector: Color = (200, 180, 60)
    car_colors: tuple[Color, ...] = ((30, 110, 230), (230, 90, 30), (150, 60, 200), (30, 170, 140))
    wheel_neutral: Color = (20, 20, 20)
    wheel_warn: Color = (245, 215, 40)  # warning zone start (r = slip_warn): yellow
    wheel_limit: Color = (255, 130, 0)  # warning zone end (r = 1): orange
    wheel_stall: Color = (230, 20, 20)
    minimap_bg: Color = (16, 16, 16)
    minimap_line: Color = (200, 200, 200)

    # --- HUD (design D6) ---
    hud_font_px: int = 22               # base font size at ui_scale = 1
    hud_big_font_px: int = 40
    hud_pad_px: int = 12
    hud_bar_w_px: int = 120
    hud_bar_h_px: int = 10
    hud_text: Color = (240, 240, 240)
    hud_warn: Color = (255, 80, 60)
    hud_good: Color = (90, 220, 110)
    hud_panel: Color = (0, 0, 0)
    hud_cache_size: int = 512           # rendered text surfaces kept in the cache

    # --- frame budget (design D14) ---
    draw_budget_ms: float = 6.0

    def __post_init__(self) -> None:
        positive = (
            "look_ahead_time", "look_ahead_max", "view_half_height", "tau_center", "tau_scale",
            "tau_angle", "zoom_min", "body_length", "body_width", "wheel_length", "wheel_width",
            "minimap_frac", "draw_budget_ms",
        )
        for name in positive:
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        if not self.view_time >= 0.0:
            raise ValueError(f"view_time must be >= 0, got {self.view_time!r}")
        if not self.zoom_step > 1.0:
            raise ValueError(f"zoom_step must be > 1, got {self.zoom_step!r}")
        if not self.zoom_min <= 1.0 <= self.zoom_max:
            raise ValueError("zoom range must contain 1")
        if self.chunk_segments < 1:
            raise ValueError(f"chunk_segments must be >= 1, got {self.chunk_segments!r}")
        if not 0.0 < self.slip_warn < 1.0:
            raise ValueError(f"slip_warn must be in (0, 1), got {self.slip_warn!r}")


@dataclass(frozen=True)
class StabilityConfig:
    entry_margin: float = 4.0      # m/s above tyre low-speed region
    exit_margin: float = 2.0
    yaw_tau: float = .12           # s
    yaw_error: float = .10         # rad/s
    release_ratio: float = .75     # hysteresis on confirmed slip
    beta_start: float = .028       # rad
    rear_start: float = .38        # fractions of peak slip
    front_start: float = 1.0
    spin_start: float = .85
    push_delay: float = .14        # s
    push_cut: float = .20          # fraction of pedal request
    max_cut: float = .85
    cut_gain: float = .85
    attack: float = 5.0            # fraction/s
    release: float = 1.8
    authority: float = .65         # fraction of current steering cap
    steer_rate: float = .85        # rad/s
    beta_gain: float = 1.1
    yaw_gain: float = .09          # s


@dataclass(frozen=True)
class DriveConfig:
    # --- stick (design D9) ---
    deadzone: float = 0.08              # d
    expo: float = 1.8                   # e
    trigger_max: float = 32767.0        # SDL trigger range 0..32767
    stick_max: float = 32768.0          # SDL stick range -32768..32767

    # --- keyboard (design D9) ---
    pedal_ramp_time: float = 0.15       # s, 0 -> 1 and 1 -> 0 of throttle/brake keys
    kb_steer_rate: float = 2.5          # 1/s, steering target towards full lock while a key is held
    kb_return_rate: float = 5.0         # 1/s, steering target back to centre without keys

    # --- steering (design D9) ---
    steer_rate: float = 3.0             # 1/s, rate limit of the steering position u
    v_eps: float = 0.5                  # m/s, below this the steering cap is delta_max

    # --- real-time loop (design D10, D12) ---
    k_max: int = 50                     # physics steps per frame at most
    fps: int = 60                       # frame cap
    rt_window: float = 1.0              # s, window of the real-time factor
    fps_tau: float = 0.5                # s, smoothing of the displayed FPS
    window_size: tuple[int, int] = (1600, 900)

    stability: StabilityConfig = StabilityConfig()

    def __post_init__(self) -> None:
        if not 0.0 <= self.deadzone < 1.0:
            raise ValueError(f"deadzone must be in [0, 1), got {self.deadzone!r}")
        positive = (
            "expo", "trigger_max", "stick_max", "pedal_ramp_time", "kb_steer_rate",
            "kb_return_rate", "steer_rate", "v_eps", "rt_window", "fps_tau",
        )
        for name in positive:
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)!r}")
        if self.k_max < 1 or self.fps < 1:
            raise ValueError("k_max and fps must be >= 1")

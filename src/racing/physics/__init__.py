"""Vectorized 4-wheel planar vehicle physics (pure functions over (N, 21) arrays)."""

from .dynamics import step, step_n
from .loads import filter_accel, wheel_loads
from .params import CarParams
from .powertrain import brake_torques, drive_torques, update_gear
from .state import STATE_DIM, make_controls, make_state
from .tire import relax_slip, tire_forces, wheel_velocities

__all__ = [
    "CarParams", "STATE_DIM", "make_state", "make_controls", "step", "step_n",
    "wheel_loads", "filter_accel", "tire_forces", "relax_slip", "wheel_velocities",
    "drive_torques", "brake_torques", "update_gear",
]

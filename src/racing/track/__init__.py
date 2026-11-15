"""Race track: geometry, localization and timing (pure numpy functions over immutable tables)."""

from .config import TrackConfig
from .geometry import Track, edges, make_track
from .layouts import circle, stadium, technical
from .localization import (
    Projection,
    heading_error,
    laps,
    off_track,
    pose_at,
    progress_delta,
    project,
    wheel_positions,
    wheels_on_track,
    width_at,
    wrap_angle,
)
from .primitives import Arc, Centerline, Clothoid, Straight, build_centerline, turn
from .timing import Crossings, crossings, delta_to_reference, ideal_lap, lap_table, split_times

__all__ = [
    "TrackConfig", "Track", "make_track", "edges",
    "Straight", "Arc", "Clothoid", "turn", "build_centerline", "Centerline",
    "circle", "stadium", "technical",
    "Projection", "project", "heading_error", "wrap_angle",
    "wheel_positions", "wheels_on_track", "off_track",
    "progress_delta", "laps", "pose_at", "width_at",
    "Crossings", "crossings", "lap_table", "split_times", "delta_to_reference", "ideal_lap",
]

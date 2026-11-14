"""Analytic tracks: circle, stadium and a technical track (design D10).

Default width is 6 m on each side of the centerline (12 m in total).
"""

from __future__ import annotations

import math

from .config import TrackConfig
from .geometry import Track, make_track
from .primitives import Arc, Straight, build_centerline, turn


def circle(
    R: float = 50.0,
    ccw: bool = True,
    w_left: float = 6.0,
    w_right: float = 6.0,
    config: TrackConfig | None = None,
    minisector_s=None,
) -> Track:
    """Circle of radius R centred at the origin; s = 0 at (R, 0), so s = R * polar angle (ccw)."""
    sgn = 1.0 if ccw else -1.0
    center = build_centerline(
        [Arc(2.0 * math.pi * R, sgn / R)], start_pose=(R, 0.0, sgn * math.pi / 2.0), config=config
    )
    return make_track(center, (w_left, w_right), config, minisector_s)


def stadium(
    straight: float = 250.0,
    R: float = 50.0,
    l_clothoid: float = 30.0,
    w: float = 6.0,
    config: TrackConfig | None = None,
    minisector_s=None,
) -> Track:
    """Two straights and two 180 deg corners with clothoids at entry and exit (counter-clockwise).

    The start line is in the middle of the bottom straight (s = 0 at the origin, heading east).
    The layout is closed by symmetry: its two straights are antiparallel and therefore cannot
    serve as the closing pair of design D3; the residual gap is at round-off level.
    """
    half = Straight(straight / 2.0)
    prims = [
        half,
        *turn(math.pi, R, l_clothoid),
        Straight(straight),
        *turn(math.pi, R, l_clothoid),
        half,
    ]
    return make_track(build_centerline(prims, config=config), (w, w), config, minisector_s)


def technical(w: float = 6.0, config: TrackConfig | None = None, minisector_s=None) -> Track:
    """Technical counter-clockwise track (L ~ 2166 m) with a hairpin, a chicane and a fast arc.

    Final layout (start at the origin heading east; turn(angle, R, l_clothoid)):

    | #  | element                                                     | turn  |
    |----|-------------------------------------------------------------|-------|
    | 1  | start/finish straight, closing A (fitted, ~300 m)            |   0   |
    | 2  | turn(+90 deg, R=60, l=30)                                    | +90   |
    | 3  | straight 150 m                                               |   0   |
    | 4  | chicane: turn(+35, R=30, l=10), straight 15, turn(-35, R=30, l=10) | 0 |
    | 5  | fast arc turn(+60, R=150, l=40)                              | +60   |
    | 6  | straight, closing B (fitted, ~200 m)                         |   0   |
    | 7  | turn(+30, R=50, l=20)                                        | +30   |
    | 8  | straight 280 m                                               |   0   |
    | 9  | hairpin turn(+180, R=15, l=15)                               | +180  |
    | 10 | straight 138.4 m                                             |   0   |
    | 11 | turn(-90, R=40, l=20)                                        | -90   |
    | 12 | straight 430.6 m                                             |   0   |
    | 13 | turn(+90, R=40, l=20)                                        | +90   |
    |    | total                                                        | +360  |

    The closing straights are fitted (design D3) and come out at ~300 m and ~200 m.
    The D10 draft (hairpin followed by turn(-60) and turn(+90)) did not close with positive
    lengths; this order keeps the required composition.
    """
    d = math.radians
    prims = [
        Straight(300.0),                                                   # closing A
        *turn(d(90.0), 60.0, 30.0),
        Straight(150.0),
        *turn(d(35.0), 30.0, 10.0), Straight(15.0), *turn(d(-35.0), 30.0, 10.0),
        *turn(d(60.0), 150.0, 40.0),
        Straight(200.0),                                                   # closing B
        *turn(d(30.0), 50.0, 20.0),
        Straight(280.0),
        *turn(d(180.0), 15.0, 15.0),
        Straight(138.4),
        *turn(d(-90.0), 40.0, 20.0),
        Straight(430.6),
        *turn(d(90.0), 40.0, 20.0),
    ]
    closing_b = 15
    center = build_centerline(prims, closing=(0, closing_b), config=config)
    return make_track(center, (w, w), config, minisector_s)

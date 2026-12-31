"""Per-wheel sliding intensity for interactive effects, independent of presentation."""
import math

import numpy as np

from racing.physics import CarParams
from racing.physics import state as st


def smoothstep(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3 - 2 * t)


def slip_response(x, y):
    """Response near peak grip, before effect-specific motion gates."""
    return smoothstep((np.hypot(x, y) - .8) / 1.2)


def slip_intensity(car: np.ndarray, params: CarParams) -> np.ndarray:
    """Combined slip in units of peak slip, with a low-speed gate for residual slip."""
    speed = math.hypot(car[st.VX], car[st.VY])
    strength = slip_response(car[st.KAPPA] / params.kappa_peak, car[st.ALPHA] / params.alpha_peak)
    # Begin near peak grip. Full response even during a slow launch in reverse.
    return strength * smoothstep(speed / .4)

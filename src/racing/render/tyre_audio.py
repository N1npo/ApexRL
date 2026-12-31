"""Four contact patches reduced to a fixed-size, presentation-independent mix."""
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from racing.physics import state as st, wheel_velocities
from racing.track import wheel_positions, wheels_on_track
from .engine import RATE, FADE
from .ground import OBJECT, ROAD, TURF, GRAVEL
from .slip import slip_response, smoothstep


class Contact(NamedTuple):
    road: float = 0.
    turf: float = 0.
    gravel: float = 0.
    spin: float = 0.
    slide: float = 0.
    lock: float = 0.
    speed: float = 0.
    stress: float = 0.


def materials(car, params, art, hint):
    scene = art.circle or art.stadium or art.forest
    state = car[None, :]
    if scene is not None:
        kinds = scene.ground.sample(*wheel_positions(state, params)[0].T)
        if not np.any(kinds == OBJECT):
            return kinds
    on, _ = wheels_on_track(art.track, state, params, hint=hint)
    fallback = np.where(on[0], ROAD, TURF)
    return fallback if scene is None else np.where(kinds == OBJECT, fallback, kinds)


def contact(car, params, steer=0., kinds=None):
    """Use relaxed slips for grip, actual relative motion for direction and rest."""
    u, v = wheel_velocities(*(np.atleast_1d(car[i]) for i in (st.VX, st.VY, st.R)),
                            np.atleast_1d(steer), params)
    u, v = u[0], v[0]
    rim = car[st.OMEGA] * params.wheel_radius
    speed = np.hypot(u, v)
    if kinds is None:
        kinds = np.full(4, ROAD)
    # Share the near-peak response of slip_intensity, but gate the axes
    # independently so a spinning wheel can sound even at zero body speed.
    x = car[st.KAPPA] / params.kappa_peak
    y = car[st.ALPHA] / params.alpha_peak
    # At standstill slip ratio is ill-conditioned. The tread can still scrub
    # rapidly before the relaxed state has had time to catch up.
    stationary = 1 - smoothstep(speed / .4)
    x = np.maximum(np.abs(x), 2 * stationary * smoothstep(np.abs(rim - u) / 3.))
    y = np.abs(y) * (1 - stationary)
    grip = slip_response(x, y) / np.maximum(np.hypot(x, y), 1.e-9)
    longitudinal = grip * x * smoothstep(np.abs(rim - u) / 1.5)
    lateral = grip * y
    # A stationary rim sliding along the road remains locked after pedal release.
    deficit = smoothstep((np.abs(u) - np.abs(rim)) / np.maximum(.55 * np.abs(u), .5))
    excess = np.where(rim * u < 0, np.abs(rim), np.abs(rim) - np.abs(u))
    spin = longitudinal * smoothstep(excess / 1.5) * (1 - deficit)
    lock = longitudinal * deficit
    roll = np.sqrt(np.minimum(speed / 40., 1.)) * smoothstep(speed / .8) * (1 - deficit)
    hard = np.where(kinds == ROAD, 1., .28)

    def rms(weights):
        return float(np.sqrt(weights @ weights * .25))

    return Contact(*(rms(roll * (kinds == kind)) for kind in (ROAD, TURF, GRAVEL)),
                   rms(spin * hard), rms(lateral * hard), rms(lock * hard),
                   min(1., float(speed.mean()) / 55.),
                   float(np.max(np.maximum(longitudinal, lateral))))


@lru_cache(maxsize=1)
def _textures():
    """Periodic noise bands. Only the output process builds these tables."""
    rng = np.random.default_rng(3589)
    n = 4 * RATE
    freq = np.fft.rfftfreq(n, 1 / RATE)

    def band(center, width):
        envelope = np.exp(-.5 * ((freq - center) / width)**2)
        envelope[0] = 0
        wave = np.fft.irfft(envelope * np.exp(2j * np.pi * rng.random(len(freq))))
        return wave / wave.std()

    def loop(wave):
        wave /= wave.std()
        return np.append(wave, wave[0])

    # Rough surfaces have slowly varying clumps and short stone impacts.
    road = band(210, 115) + .5 * band(740, 410) + .18 * band(2200, 900)
    turf = band(340, 230) * (1 + .35 * band(13, 6)) + .3 * band(1400, 500)
    gravel = band(430, 280) + band(2600, 1200) * (.2 + .35 * band(65, 40)**2)
    spin = (band(1040, 48) + .45 * band(2080, 110) + .65 * band(750, 440))
    spin *= 1 + .32 * band(15, 2)
    slide = band(840, 19) + .45 * band(1650, 46) + .55 * band(1120, 380)
    lock = band(640, 350) + .6 * band(1310, 94) + .55 * band(2650, 940)
    return tuple(map(loop, (road, turf, gravel, spin, slide, lock)))


class TyreVoice:
    """Continuous resampling and envelopes in output time, independent of game FPS."""
    levels = (.031, .046, .063, .082, .076, .092)

    def __init__(self):
        self.textures = _textures()
        self.gains = np.zeros(6)
        self.positions = np.zeros(6)
        self.rates = np.ones(6)

    def render(self, contact, n, silent=False):
        result = np.zeros(n)
        t = np.arange(1, n + 1) / RATE
        attack, release = np.exp(-t / .020), np.exp(-t / .060)
        for i, (wave, level) in enumerate(zip(self.textures, self.levels)):
            target = contact[i] * level
            old = self.gains[i]
            if not target and not old:
                continue
            gain = target + (old - target) * (attack if target > old else release)
            self.gains[i] = gain[-1] if gain[-1] > 1.e-7 else 0.
            rate = (.65 + .84 * contact.speed if i < 3 else
                    .72 + .25 * contact.speed + .32 * contact.stress)
            rates = rate + (self.rates[i] - rate) * release
            self.rates[i] = rates[-1]
            pos = (self.positions[i] + np.cumsum(rates)) % (len(wave) - 1)
            self.positions[i] = pos[-1]
            j = pos.astype(np.intp)
            result += gain * (wave[j] + (pos - j) * (wave[j + 1] - wave[j]))
        if silent:
            result *= np.maximum(0., 1 - t * RATE / FADE)
            self.gains.fill(0)
        return result

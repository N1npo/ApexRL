"""Audio-only transmission and a sample-based GT3 RS voice."""
from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path
import wave

import numpy as np

from racing.physics import state as st

RATE = 48000
UP = (75, 108, 148, 190, 235, 285)  # equivalent km/h at 7800 rpm
FADE = RATE // 100


@dataclass(frozen=True)
class Tone:
    rpm: float = 1000
    load: float = 0
    attack: float = 0
    shift: int = 0
    change: int = 0
    burst: int = 0
    strength: float = 0
    stopped: bool = False


class Gearbox:
    """One per run. Event counters survive replacement of intermediate snapshots."""

    def __init__(self, params):
        self.params = params
        self.weights = params.drive_share
        self.gear = 1
        self.reverse = None
        self.cooldown = 0.
        self.disarm()
        self.tone = Tone()

    def disarm(self):
        self.loaded = self.peak = 0.
        self.armed = -1.

    def step(self, car, gas, brake, dt):
        speed = abs(float(car[st.OMEGA] @ self.weights)) * .345 * 3.6
        reverse = bool(car[st.GEAR] < 0)
        load = min(1., max(0., gas)) * (1 - min(1., max(0., brake)))
        if reverse:
            limit = self.params.v_R_max
            load *= min(1., max(0., (limit - max(0., -car[st.VX])) / (.2 * limit)))
        prev = self.tone
        self.cooldown -= dt
        reset = reverse != self.reverse or speed < 1
        shift = 0
        if reset:
            self.gear = 1 if reverse else 1 + sum(speed >= u for u in UP[:-1])
            self.cooldown = 0.
            self.disarm()
        elif not reverse and self.cooldown <= 0:
            if self.gear < len(UP) and speed >= UP[self.gear - 1]:
                shift = 1
            elif self.gear > 1 and speed < .8 * UP[self.gear - 2]:
                shift = -1
            if shift:
                self.gear += shift
                self.cooldown = .18
        self.reverse = reverse
        rpm = min(8000., max(1000., 7800 * speed / UP[self.gear - 1]))
        attack = 0 if reset or shift or not load else min(.1, max(0., (rpm-prev.rpm) / max(dt, .001) / 30000))
        self.armed -= dt
        if load >= .65 and speed >= 1:
            self.loaded += dt
            if self.loaded >= .15:
                self.armed, self.peak = .12, load
        else:
            self.loaded = 0.
        fire = self.armed >= 0 and load <= .1 and rpm >= 4500 and not reset
        if fire:
            self.armed = -1
        self.tone = Tone(
            rpm, load, attack, shift=shift or prev.shift, change=prev.change + bool(shift),
            burst=prev.burst + int(fire), strength=self.peak if fire else prev.strength,
            stopped=speed < 1,
        )
        return self.tone


ASSETS = Path(__file__).with_name("assets") / "gt3rs"
REFERENCE_RPM = 6000
LOOP_SIZE = RATE * 60 * 60 // REFERENCE_RPM  # 60 revolutions


@lru_cache(maxsize=1)
def _samples():
    """Load the pre-aligned recordings once, before the first block."""
    def read(name):
        with wave.open(str(ASSETS / (name + ".wav")), "rb") as src:
            if src.getparams()[:3] != (1, 2, RATE):
                raise ValueError(f"Bad audio format for {name}")
            pcm = np.frombuffer(src.readframes(src.getnframes()), "<i2")
            if not len(pcm) or len(pcm) != src.getnframes():
                raise ValueError(f"Incomplete sample {name}")
            return pcm.astype(np.float64) / 32768

    loops = np.stack([read(name) for name in ("coast", "pull", "mid", "top")])
    if loops.shape[1] != LOOP_SIZE:
        raise ValueError("Invalid GT3 RS loop length")
    return np.concatenate((loops, loops[:, :1]), axis=1), read("cut"), read("pop")


class Voice:
    """Resample all layers on a common crank position. No file IO during playback."""

    def __init__(self):
        self.loops, self.cut, self.pop = _samples()
        self.rpm = 1000.
        self.load = self.position = self.gain = 0.
        self.change = self.burst = 0
        self.shift_age = 1.
        self.rng = np.random.default_rng(816)
        self.tail = np.empty(0)
        self.cut_pos = len(self.cut)

    def _exhaust(self, strength):
        delay = self.rng.uniform(.04, .09)
        hits = []
        for _ in range(self.rng.integers(1, 4)):
            hits.append((round(delay * RATE), self.rng.uniform(1., 1.45)))
            delay += self.rng.uniform(.09, .16)

        # A late third hit can extend past half a second. Mix over any unplayed tail.
        end = hits[-1][0] + len(self.pop)
        tail = np.zeros(max(end, len(self.tail)))
        tail[:len(self.tail)] = self.tail
        indices = np.arange(len(self.pop))
        for i, (start, rate) in enumerate(hits):
            hit = np.interp(indices * rate, indices, self.pop, right=0.)
            tail[start:start+len(hit)] += (.68**i * strength * .78) * hit
        self.tail = tail

    def _layers(self, rpm, load, attack):
        positions = self.position + np.cumsum(rpm)/REFERENCE_RPM
        self.position = positions[-1] % LOOP_SIZE
        positions %= LOOP_SIZE
        pos = positions.astype(np.intp)
        frac = positions - pos

        def layer(index):
            a = self.loops[index]
            return a[pos] * (1-frac) + a[pos+1] * frac

        # The recordings share the firing phase, so linear fades keep the
        # fundamental stable while the exhaust texture changes with throttle.
        mid = np.clip((rpm-3900)/2500, 0, 1)
        high = np.clip((rpm-6400)/1400, 0, 1)
        pull = layer(1)*(1-mid) + layer(2)*(mid-high) + layer(3)*high
        mix = np.minimum(1, load + attack)
        signal = (1-mix)*layer(0) + mix*pull
        # Keep some higher recorded orders audible at low playback rates.
        if rpm.min() < 3500:
            higher = self.loops[1, (positions*2).astype(np.intp) % LOOP_SIZE]
            signal += .42 * np.maximum(0, (3500-rpm)/2500) * higher
        return signal * (.23 + 1.0*load)

    def render(self, tone, n, volume=1., silent=False, *, floating=False):
        t = np.arange(1, n+1) / RATE
        if silent or tone.stopped:
            self.tail = np.empty(0)
            self.shift_age = 1.
            self.cut_pos = len(self.cut)
        elif tone.change != self.change:
            self.shift_age = 0.
            if tone.shift > 0:
                self.cut_pos = 0
        if not silent and not tone.stopped and tone.burst != self.burst:
            self._exhaust(tone.strength)
        self.change, self.burst = tone.change, tone.burst
        age = t + self.shift_age
        self.shift_age += n / RATE
        target = tone.load
        if age[0] < .12:
            if tone.shift > 0:
                target = target * (1 - .95 * (age < .09))
            elif tone.shift < 0:
                target = np.maximum(target, .82*np.sin(np.pi*np.minimum(1, age/.12)))
        rpm = tone.rpm + (self.rpm-tone.rpm)*np.exp(-t/.045)
        if np.isscalar(target):
            load = target + (self.load-target)*np.exp(-t/.02)
        else:
            decay = np.exp(-t/.02)
            load = decay*(self.load + np.cumsum(target * (-math.expm1(-1/(RATE*.02))) / decay))
        self.rpm, self.load = rpm[-1], load[-1]
        signal = self._layers(rpm, load, tone.attack)
        count = min(n, len(self.cut)-self.cut_pos)
        if count:
            signal[:count] += .115 * self.cut[self.cut_pos:self.cut_pos+count]
            self.cut_pos += count
        m = min(n, len(self.tail))
        if m:
            signal[:m] += self.tail[:m]
            self.tail = self.tail[m:]
        gain = np.clip(self.gain + t*(RATE/FADE)*(-1 if silent else 1), 0, 1)
        self.gain = gain[-1]
        pcm = np.tanh(signal)*(.89*32767*volume)*gain
        return pcm if floating else pcm.astype(np.int16)

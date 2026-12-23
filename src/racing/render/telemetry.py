"""Simulation-time history for the dashboard plots."""

from math import ceil

import numpy as np


WINDOW_SECONDS = 20.0


class Telemetry:
    def __init__(self, dt: float) -> None:
        self._capacity = ceil(WINDOW_SECONDS / dt) + 2
        # Mirror each ring slot so even a wrapped window is a single slice.
        self._rows = np.empty((2 * self._capacity, 5), dtype=np.float64)
        self.reset()

    def reset(self) -> None:
        self._start = 0
        self._size = 0
        self.speed_max = 260.0

    @property
    def data(self) -> np.ndarray:
        """Chronological read-only view, valid until the next sample or reset."""
        view = self._rows[self._start : self._start + self._size]
        view.flags.writeable = False
        return view

    def sample(
        self, t: float, speed_kmh: float, throttle: float, brake: float, u: float
    ) -> None:
        if self._size:
            latest = self._rows[self._start + self._size - 1, 0]
            if t < latest:
                self.reset()
            elif t == latest:
                self._size -= 1

        # Keep the last point strictly before the window for line clipping.
        cutoff = t - WINDOW_SECONDS
        while self._size > 1 and self._rows[self._start + 1, 0] < cutoff:
            self._start = (self._start + 1) % self._capacity
            self._size -= 1
        if self._size == self._capacity:
            self._start = (self._start + 1) % self._capacity
            self._size -= 1

        slot = (self._start + self._size) % self._capacity
        row = (t, speed_kmh, throttle, brake, u)
        self._rows[slot] = self._rows[slot + self._capacity] = row
        self._size += 1
        if speed_kmh > self.speed_max:
            self.speed_max = ceil(speed_kmh / 20) * 20.0

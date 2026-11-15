"""Frame clock and real-time factor: pure structures without pygame (design D10 of add-render).

Wall time comes from injected clocks (``time.perf_counter`` in the app), so the loop is
tested with exact frame times and no waiting.
"""

from __future__ import annotations

import math
from collections import deque

_EPS = 1e-9   # in steps: a frame of exactly k * dt must give k despite round-off


class FrameClock:
    """Real-time accumulator -> number of physics steps per frame.

    acc += wall_dt; k = min(floor(acc / dt), k_max); acc -= k * dt; when k hits k_max the
    lag is dropped (acc <= dt), so a hitch never turns into a catch-up spiral. While
    paused acc = 0 and k = 0, so resuming does not replay the pause.
    """

    def __init__(self, dt: float, k_max: int) -> None:
        self.dt = float(dt)
        self.k_max = int(k_max)
        self.acc = 0.0

    def tick(self, wall_dt: float, paused: bool) -> int:
        if paused:
            self.acc = 0.0
            return 0
        self.acc += max(float(wall_dt), 0.0)
        k = min(int(math.floor(self.acc / self.dt + _EPS)), self.k_max)
        self.acc = max(self.acc - k * self.dt, 0.0)
        if k == self.k_max:
            self.acc = min(self.acc, self.dt)
        return k


class RtMeter:
    """Real-time factor sum(sim) / sum(wall) over the frames of the last ``window`` seconds of wall time."""

    def __init__(self, window: float = 1.0) -> None:
        self.window = float(window)
        self._frames: deque[tuple[float, float]] = deque()
        self._sim = 0.0
        self._wall = 0.0

    def add(self, sim_dt: float, wall_dt: float) -> None:
        self._frames.append((float(sim_dt), float(wall_dt)))
        self._sim += sim_dt
        self._wall += wall_dt
        while len(self._frames) > 1 and self._wall - self._frames[0][1] >= self.window:
            s, w = self._frames.popleft()
            self._sim -= s
            self._wall -= w

    def ratio(self) -> float:
        """1.0 before anything is measured."""
        return self._sim / self._wall if self._wall > 0.0 else 1.0

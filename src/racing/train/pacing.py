"""Schedule presentation of ready frames using a monotonic clock."""

import time
from collections.abc import Callable


class FramePacer:
    """Present once per call at a positive target FPS, starting immediately."""

    def __init__(
        self,
        fps: float,
        flip: Callable[[], None],
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._period = 1 / fps
        self._flip = flip
        self._clock = clock
        self._sleep = sleep
        self._deadline: float | None = None

    def __call__(self) -> None:
        deadline = self._deadline
        if deadline is not None:
            while (remaining := deadline - self._clock()) > 0:
                self._sleep(remaining)

        self._flip()
        finished = self._clock()
        # Keep small delays from accumulating, but avoid a burst after a stall.
        if deadline is None or finished - deadline >= self._period / 2:
            deadline = finished
        self._deadline = deadline + self._period

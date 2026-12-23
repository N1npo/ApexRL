from itertools import pairwise

import pytest

from racing.train.pacing import FramePacer


class FakeDisplay:
    def __init__(self, fps: int) -> None:
        self.now = 0.0
        self.wake_error = 0.0
        self.flip_duration = 0.0
        self.waits: list[float] = []
        self.frames: list[float] = []
        self.present = FramePacer(fps, self.flip, clock=lambda: self.now, sleep=self.sleep)

    def sleep(self, seconds: float) -> None:
        assert seconds > 0
        self.waits.append(seconds)
        self.now += seconds + self.wake_error
        self.wake_error = 0.0

    def flip(self) -> None:
        self.now += self.flip_duration
        self.frames.append(self.now)


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_variable_work_keeps_schedule(fps: int) -> None:
    display = FakeDisplay(fps)
    for milliseconds in (15, 4, 4) * 100:
        display.now += milliseconds / 1000 * (60 / fps)
        display.present()

    assert len(display.frames) == 300
    assert display.frames[0] == pytest.approx(0.015 * (60 / fps))
    for start, end in pairwise(display.frames):
        assert end - start == pytest.approx(1 / fps, abs=0.0001)
    assert display.frames[-1] - display.frames[0] == pytest.approx(299 / fps, abs=0.0001)


def test_overload_presents_immediately_and_resumes_without_catch_up() -> None:
    display = FakeDisplay(60)
    display.present()
    for work in (0.080, 0.004, 0.004):
        display.now += work
        display.present()

    assert display.waits == pytest.approx([1 / 60 - 0.004] * 2)
    assert display.frames == pytest.approx([0, 0.080, 0.080 + 1 / 60, 0.080 + 2 / 60])


def test_early_wake_rechecks_remaining_time() -> None:
    display = FakeDisplay(60)
    display.present()
    display.wake_error = -0.003
    display.present()
    assert display.waits == pytest.approx([1 / 60, 0.003])
    assert display.frames == pytest.approx([0, 1 / 60])


@pytest.mark.parametrize("source", ["wake_error", "flip_duration"])
@pytest.mark.parametrize("delay", [0.001, 0.0625, 0.090])
def test_completion_lateness_resets_schedule_at_half_period(source: str, delay: float) -> None:
    # Binary-exact period and first flip duration make the equality case exact.
    display = FakeDisplay(8)
    display.flip_duration = 0.03125
    display.present()
    display.flip_duration = 0.0
    setattr(display, source, delay)
    display.present()
    display.flip_duration = 0.0
    display.present()

    first = 0.03125
    second = first + 0.125 + delay
    third = first + 0.250 if delay < 0.0625 else second + 0.125
    assert display.frames == pytest.approx([first, second, third])

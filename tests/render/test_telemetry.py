import numpy as np

from racing.render.telemetry import Telemetry


def test_startup_and_same_time_replacement():
    history = Telemetry(0.05)
    assert history.data.shape == (0, 5)
    history.sample(0.05, 180.125, 0, 0.15, 0.5)
    history.sample(0.1, 179, 0, 1, -1)
    history.sample(0.1, 179.75, 0.25, 0, -0.05)
    np.testing.assert_array_equal(
        history.data, [[0.05, 180.125, 0, 0.15, 0.5], [0.1, 179.75, 0.25, 0, -0.05]]
    )


def test_window_includes_boundary_and_one_predecessor_after_wrap():
    history = Telemetry(1)
    for t in range(90):
        history.sample(t, t, 0, 0, 0)
    np.testing.assert_array_equal(history.data[:, 0], np.arange(68, 90))
    assert history.data.flags.c_contiguous
    assert not history.data.flags.writeable
    assert np.shares_memory(history.data, history.data)
    history.sample(89, 100, 1, 0, 1)
    np.testing.assert_array_equal(history.data[-1], [89, 100, 1, 0, 1])
    history.sample(111, 0, 0, 0, 0)
    np.testing.assert_array_equal(history.data[:, 0], [89, 111])


def test_capacity_limits_even_oversampled_history():
    history = Telemetry(3)
    for t in range(100):
        history.sample(t, 0, 0, 0, 0)
    np.testing.assert_array_equal(history.data[:, 0], np.arange(91, 100))


def test_speed_scale_persists_until_rollback_or_reset():
    history = Telemetry(1)
    assert history.speed_max == 260.0
    for t, speed, expected in [(0, 260, 260), (1, 260.01, 280), (2, 300, 300)]:
        history.sample(t, speed, 0, 0, 0)
        assert history.speed_max == expected
        assert isinstance(history.speed_max, float)
    history.sample(3, 10, 0, 0, 0)
    history.sample(30, 20, 0, 0, 0)
    assert history.speed_max == 300
    history.sample(1, 265, 1, 0, -1)
    np.testing.assert_array_equal(history.data, [[1, 265, 1, 0, -1]])
    assert history.speed_max == 280
    history.reset()
    assert history.data.shape == (0, 5)
    assert history.speed_max == 260

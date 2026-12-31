import numpy as np

from scripts.bench_abs import locks, stop_index


def test_lock_time_and_continuous_stop():
    v = np.full((300, 4), 20.)
    s = np.zeros_like(v)
    s[:100, 0] = 1.
    s[200:250, 0] = .95
    s[:100, 1] = 1.
    v[:, 1] = 2.
    total, longest = locks(v, s)
    np.testing.assert_allclose(total, [.15, 0, 0, 0])
    np.testing.assert_allclose(longest, [.1, 0, 0, 0])
    assert stop_index(np.ones(11001)) is None
    assert stop_index(np.r_[np.zeros(999), 1., np.zeros(1001)]) == 1000

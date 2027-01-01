import pytest

from scripts.report_practice_gl import METRICS, aggregate


def test_run_medians_keep_repeats_separate():
    rows = [
        dict(case="day", window="all", slot="4" + slot, backend=backend, **dict.fromkeys(METRICS, value))
        for slot, value in zip("ABCD", (5, 1, 7, 90))
        for backend in ("cpu", "gl")
    ]
    assert aggregate(rows, "day", "all", ["4A", "4B", "4C"])["gl_fps"] == 5
    assert aggregate(rows, "day", "all", ["4A"])["sample"] == "single"
    with pytest.raises(ValueError):
        aggregate(rows[:-1], "day", "all", ["4D"])


def test_return_intervals():
    pytest.importorskip("stable_baselines3")
    from scripts.bench_practice_gl import stats

    result = stats([{"wall": t, "sim": t, "cpu": 2 * t} for t in (0, 0.025, 0.075)])
    assert result["late"] == 50
    assert result["cpu"] == 200
    assert result["rt"] == 1
    assert result["fps"] == pytest.approx(2 / 0.075)
    assert result["p50"] == pytest.approx(37.5)
    assert result["p95"] == pytest.approx(48.75)

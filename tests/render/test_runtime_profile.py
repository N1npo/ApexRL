from types import SimpleNamespace

import pytest

from scripts.runtime_report import summarize, Timers


def test_frame_statistics():
    rows = [dict(shown=t, work=w, ticks=k, draw=2., wait=0.)
            for t, w, k in zip([0, 16, 41, 67], [3, 10, 4, 20], [0, 1, 0, 3])]
    report = summarize(rows)
    assert report["ticks"] == 4
    assert report["intervals"] == 3
    assert report["late_pct"] == pytest.approx(100/3)
    assert report["interval_median"] == 25
    assert report["with_tick"]["p95"] == 19.5
    assert report["without_tick"]["mean"] == 3.5
    single = summarize(rows[:1])
    assert single["with_tick"] is None
    assert single["interval_median"] is single["late_pct"] is None
    assert summarize([]) is None


def test_nested_stages_are_exclusive():
    times = iter([0., 1., 3., 6., 7., 8.])
    obj = SimpleNamespace(inner=lambda: 42)
    obj.outer = lambda: obj.inner()
    original = obj.outer
    with Timers(lambda: next(times)) as timer:
        timer.wrap(obj, "inner", "plot")
        timer.wrap(obj, "outer", "instruments")
        assert obj.outer() == obj.inner() == 42
        assert timer.values == {"plot": 3., "instruments": 4.}
    assert obj.outer is original


def test_fallback_is_not_a_forest_measurement(monkeypatch, tmp_path):
    from scripts import bench_runtime as bench
    monkeypatch.setattr(bench, "rss", lambda: 0.)
    monkeypatch.setattr(bench.forest, "ASSETS", tmp_path)
    track = bench.technical()
    _, meta = bench.scenery(track, False)
    assert not meta["valid"] and meta["actual"] == "plain" and meta["warnings"]
    _, meta = bench.scenery(track, True)
    assert meta["valid"] and not meta["warnings"]


def test_physics_timer_preserves_each_step(tmp_path, monkeypatch):
    import numpy as np
    import racing.sim.session as sim
    from racing.physics import CarParams
    from racing.track import technical

    monkeypatch.chdir(tmp_path)
    track, params = technical(), CarParams()
    base = measured = sim.make_session(track, params, track.L-2., 0., 0., 15.)
    advance = sim.advance
    with Timers() as timer:
        timer.wrap(sim, "advance", "session")
        for i in range(1000):
            cmd = np.array([[.4, 0., .02*np.sin(i*.01), 0.]])
            base, expected = advance(track, params, base, cmd, 1)
            measured, actual = sim.advance(track, params, measured, cmd, 1)
            np.testing.assert_array_equal(measured.state, base.state)
            for a, b in zip(actual, expected):
                np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(measured.time, base.time)
    assert timer.values["session"] > 0
    assert not list(tmp_path.iterdir())


def test_single_car_matches_batch_at_every_step():
    import numpy as np
    from racing.physics import CarParams, step_n
    from racing.sim import make_session
    from racing.track import technical

    p = CarParams()
    one = make_session(technical(), p, 0., 0., 0., 30.).state
    batch = np.repeat(one, 3, axis=0)
    for i in range(1000):
        controls = np.array([[.4, .1 if i > 500 else 0., .05*np.sin(.01*i), 0.]])
        one = step_n(one, controls, p)
        batch = step_n(batch, np.repeat(controls, 3, axis=0), p)
        np.testing.assert_array_equal(one[0], batch[0])

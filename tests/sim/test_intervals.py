from dataclasses import fields, replace

import numpy as np
import pytest

from racing.physics import make_controls, step_n, state as st
from racing.sim import make_session, advance
from racing.sim.session import finish_advance


@pytest.mark.parametrize("off", [False, True])
def test_one_check(off):
    from racing.track import stadium
    from racing.physics import CarParams
    track, params = stadium(), CarParams()
    start = make_session(track, params, track.L - .8, 0, 0, 20)
    state, times = start.state.copy(), start.lap_T.copy()
    if off:
        state[0, st.Y] -= 10
    times[0, 0] = -30
    start = replace(start, state=state, timed=np.array([True]), lap_T=times)
    controls = make_controls(1)
    expected, events = advance(track, params, start, controls, 50)
    for k in (17, 16, 17):
        state = step_n(state, controls, params, start.dt, k)
    actual, got = finish_advance(track, params, start, state, 50)
    assert got.lap_valid.tolist() == [True] and got.went_off[0] == off
    for field in fields(start):
        np.testing.assert_equal(getattr(expected, field.name), getattr(actual, field.name))
    for a, b in zip(events, got):
        np.testing.assert_equal(a, b)

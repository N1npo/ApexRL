from unittest.mock import patch

import numpy as np
import pytest

from racing.physics import CarParams, make_controls
from racing.physics.abs import AbsState
from racing.sim import session as sim
from racing.track import stadium


@pytest.mark.parametrize("k", [1, 17, 50])
def test_one_projection_and_crossing(k):
    track, p = stadium(), CarParams()
    session = sim.make_session(track, p, track.L - .01, 0., 0., 30.)
    before = session.state.tobytes()
    controls = make_controls(1, brake=.1)
    reference = sim.advance(track, p, session, controls, k)
    with patch.object(sim, "wheels_on_track", wraps=sim.wheels_on_track) as wheels:
        result, events, history = sim.advance_with_abs(track, p, session, controls, k, 0, AbsState())
    wheels.assert_called_once()
    assert not history.active and session.state.tobytes() == before
    assert len(events.time)
    for actual, expected in zip((result, events), reference):
        for name in (actual._fields if actual is events else actual.__dataclass_fields__):
            np.testing.assert_equal(getattr(actual, name), getattr(expected, name))

from dataclasses import replace

import numpy as np
import pytest

from racing.physics import CarParams, make_controls, make_state, step_n
from racing.physics.abs import AbsState, modulate
from racing.physics.powertrain import brake_torques

P = CarParams()
MAX = brake_torques(np.ones(1), P)[0]


def sample(speed, last=AbsState(), pedal=1., vx=20., gear=1., shift=False, p=P):
    q = brake_torques(np.array([pedal]), p)[0]
    return modulate(last, q, p, .001, vx, gear, shift, np.full(4, vx), np.broadcast_to(speed, 4))


@pytest.mark.parametrize("i", range(4))
@pytest.mark.parametrize("v", [12., 0., -1.])
def test_one_wheel(i, v):
    speeds = np.full(4, 20.)
    speeds[i] = v
    result = sample(speeds)
    assert 0 <= result.applied[i] < MAX[i]
    np.testing.assert_array_equal(np.delete(result.applied, i), np.delete(MAX, i))
    assert result.active and result.amber
    assert speeds[i] == v


def test_recovery_and_limits():
    a = AbsState()
    for _ in range(13):
        a = sample(10., a)
    assert sample(18., a).applied == a.applied
    assert np.all(np.asarray(sample(0., a, .1).applied) <= MAX*.1)
    assert sample(0., a, 0.) == AbsState()
    for _ in range(100):
        b = sample(20., a)
        diff = (np.array(b.applied) - a.applied)/MAX
        assert np.all((0 <= diff) & (diff <= .01))
        a = b
    assert not a.active and a.applied == tuple(MAX)
    assert sample([19., 20., 21., 25.], pedal=.2).applied == tuple(MAX*.2)
    assert not sample(0., p=replace(P, T_brake_max=0.)).active


def test_pressure_for_each_channel_and_direction():
    history = AbsState()
    for _ in range(25):
        history = sample(0., history)
    assert history.active and history.brake(1., P) == pytest.approx(0., abs=1.e-12)
    restored = modulate(history, MAX, P, .001, 20., 1., False,
                        [-5., 2., 20., 20.], [0., 0., 20., 0.])
    assert restored.applied[:2] == tuple(MAX[:2])
    assert 0 < restored.applied[2] < MAX[2]
    assert restored.applied[3] == 0.
    assert not sample(20., pedal=0.).active


def test_speed_and_direction():
    a = sample(0.)
    assert sample(0., a, vx=4.).active
    for kw in [dict(vx=3.), dict(vx=2.), dict(vx=-10.), dict(gear=-1.), dict(shift=True)]:
        b = sample(0., a, **kw)
        assert not b.active and b.applied == tuple(MAX)
        assert not sample(0., b, vx=4.).active


def test_grouping_stop_and_neighbour():
    from racing.physics.dynamics import step_n_abs

    initial = make_state(2, vx=30.)
    c = make_controls(2, brake=1.)
    ref = step_n(initial, c, P, k=1000)
    for k in (1, 10, 50):
        state, history = initial, AbsState()
        for _ in range(1000//k):
            state, history = step_n_abs(state, c, P, .001, k, 0, history)
        assert state[1].tobytes() == ref[1].tobytes()
        assert state[0, 6:10].min() > 0
        if k == 1:
            expected = state.tobytes(), history
        assert (state.tobytes(), history) == expected
    assert initial.tobytes() == make_state(2, vx=30.).tobytes()
    for i in range(7000):
        state, history = step_n_abs(state, c, P, .001, 1, 0, history)
        assert state[0, 3] >= -.01
        if i >= 5999:
            assert np.linalg.norm(state[0, 3:5]) < .1
    for pedal in [0., .1]:
        c = make_controls(2, brake=pedal)
        actual, _ = step_n_abs(initial, c, P, .001, 50, 0, AbsState())
        assert actual.tobytes() == step_n(initial, c, P, k=50).tobytes()

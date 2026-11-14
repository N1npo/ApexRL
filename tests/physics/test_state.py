import numpy as np

from racing.physics import state as st


def test_make_state_shape_and_defaults():
    s = st.make_state(7)
    assert s.shape == (7, st.STATE_DIM) == (7, 21)
    assert s.dtype == np.float64
    assert np.all(s[:, st.GEAR] == 1.0)
    assert np.all(s[:, [st.VX, st.VY, st.R]] == 0.0)
    assert np.all(s[:, st.OMEGA] == 0.0)


def test_make_state_initial_pose_and_speed():
    s = st.make_state(3, x=1.0, y=2.0, psi=0.5, vx=10.0)
    assert np.all(s[:, st.X] == 1.0) and np.all(s[:, st.Y] == 2.0)
    assert np.all(s[:, st.PSI] == 0.5) and np.all(s[:, st.VX] == 10.0)


def test_indices_cover_state_exactly_once():
    idx = [st.X, st.Y, st.PSI, st.VX, st.VY, st.R, *st.OMEGA_IDX, *st.KAPPA_IDX,
           *st.ALPHA_IDX, st.AX_F, st.AY_F, st.GEAR]
    assert sorted(idx) == list(range(21))

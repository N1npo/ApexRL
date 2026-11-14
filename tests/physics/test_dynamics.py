import numpy as np
import pytest

from racing.physics import CarParams, make_controls, make_state, step, step_n, wheel_loads
from racing.physics import state as st

P = CarParams()
DT = 1e-3


def random_batch(n, seed=0):
    rng = np.random.default_rng(seed)
    s = make_state(n)
    s[:, st.X] = rng.uniform(-50, 50, n)
    s[:, st.Y] = rng.uniform(-50, 50, n)
    s[:, st.PSI] = rng.uniform(-np.pi, np.pi, n)
    s[:, st.VX] = rng.uniform(-3, 60, n)
    s[:, st.VY] = rng.uniform(-1, 1, n)
    s[:, st.R] = rng.uniform(-0.3, 0.3, n)
    s[:, st.OMEGA] = s[:, [st.VX]] / P.wheel_radius * rng.uniform(0.95, 1.05, (n, 4))
    s[:, st.GEAR] = np.where(s[:, st.VX] < 0, -1.0, 1.0)
    c = make_controls(n, throttle=rng.uniform(0, 1, n), brake=rng.uniform(0, 0.3, n) * (rng.uniform(size=n) < 0.3),
                      steer=rng.uniform(-0.2, 0.2, n))
    return s, c


# ---------- 6.1 ----------

def test_step_pure_and_deterministic():
    s, c = random_batch(8)
    s_copy, c_copy = s.copy(), c.copy()
    a = step(s, c, P, DT)
    b = step(s, c, P, DT)
    assert np.array_equal(a, b)
    assert np.array_equal(s, s_copy) and np.array_equal(c, c_copy)
    assert a is not s


def test_batch_matches_single_cars():
    s0, c = random_batch(64, seed=1)
    batch = step_n(s0, c, P, DT, 2000)
    for i in range(64):
        single = step_n(s0[i:i + 1], c[i:i + 1], P, DT, 2000)
        scale = np.maximum(np.abs(single[0]), 1.0)
        assert np.all(np.abs(batch[i] - single[0]) <= 1e-9 * scale), i


def test_step_n_equals_loop():
    s0, c = random_batch(16, seed=2)
    a = step_n(s0, c, P, DT, 30)
    b = s0
    for _ in range(30):
        b = step(b, c, P, DT)
    scale = np.maximum(np.abs(b), 1.0)
    assert np.all(np.abs(a - b) <= 1e-12 * scale)


def test_steer_clipped_to_delta_max():
    s, _ = random_batch(4, seed=3)
    c1 = make_controls(4, throttle=0.3, steer=1.0)
    c2 = make_controls(4, throttle=0.3, steer=P.delta_max)
    assert np.array_equal(step(s, c1, P, DT), step(s, c2, P, DT))
    c3 = make_controls(4, throttle=0.3, steer=-1.0)
    c4 = make_controls(4, throttle=0.3, steer=-P.delta_max)
    assert np.array_equal(step(s, c3, P, DT), step(s, c4, P, DT))


def run(s, controls_fn, t_end, dt=DT, p=P):
    """Integrate one-by-one, recording the state after each step."""
    n = round(t_end / dt)
    hist = np.empty((n + 1,) + s.shape)
    hist[0] = s
    for i in range(n):
        s = step(s, controls_fn(i * dt, s), p, dt)
        hist[i + 1] = s
    return hist


def const(**kw):
    c = make_controls(1, **kw)
    return lambda t, s: c


def speed_hold(v_target, gear, steer=0.0, k=0.5):
    """Simple proportional throttle to hold vx at v_target in the given gear."""
    def ctrl(t, s):
        err = (v_target - s[0, st.VX]) * gear
        return make_controls(1, throttle=float(np.clip(k * err + 0.02, 0, 1)), steer=steer)
    return ctrl


# ---------- 6.3 rest and damping ----------

def test_standstill_10s():
    h = run(make_state(1), const(), 10.0)[:, 0]
    assert np.all(np.isfinite(h))
    assert np.all(np.hypot(h[:, st.VX], h[:, st.VY]) < 1e-3)
    assert np.all(np.abs(h[:, st.R]) < 1e-3)
    assert np.all(np.abs(h[:, st.OMEGA]) < 1e-3)


def test_lateral_disturbance_decays():
    s = make_state(1)
    s[:, st.VY] = 0.05
    h = run(s, const(), 1.0)[:, 0]
    vy = np.abs(h[:, st.VY])
    assert vy[-1] < 1e-3
    win = round(0.05 / DT)
    seg = vy[round(0.1 / DT):]
    peaks = [seg[i:i + win].max() for i in range(0, len(seg) - win + 1, win)]
    tol = 1e-6 * 0.05  # numerical noise floor relative to the initial disturbance
    assert all(b <= a + tol for a, b in zip(peaks, peaks[1:])), peaks


# ---------- 6.4 braking ----------

def test_full_brake_from_30_locks_and_stops_without_rollback():
    s = make_state(1, vx=30.0)
    h = run(s, const(brake=1.0), 8.0)[:, 0]
    t = np.arange(len(h)) * DT
    om = h[:, st.OMEGA]
    # every wheel locks within 0.2 s
    i02 = round(0.2 / DT)
    for w in range(4):
        assert np.any(om[:i02 + 1, w] == 0.0), w
    # front wheels stay exactly locked while |vx| > 0.5 after 0.2 s
    moving = (t >= 0.2) & (np.abs(h[:, st.VX]) > 0.5)
    assert np.all(om[moving, 0] == 0.0) and np.all(om[moving, 1] == 0.0)
    # stop and hold 2 s without rolling back
    v = np.hypot(h[:, st.VX], h[:, st.VY])
    i_stop = int(np.argmax(v < 0.01))
    assert v[i_stop] < 0.01 and t[i_stop] < 6.0
    hold = slice(i_stop, i_stop + round(2.0 / DT))
    assert np.all(v[hold] < 0.01)
    assert np.all(h[i_stop:, st.VX] >= -1e-6)


def test_braking_distance_bounds():
    v0 = 10.0
    h = run(make_state(1, vx=v0), const(brake=1.0), 4.0)[:, 0]
    i_stop = int(np.argmax(h[:, st.VX] < 0.01))
    dist = h[i_stop, st.X]
    from racing.physics.tire import tire_forces as tf
    fz = P.fz_static
    mu_lock = abs(tf(np.full(4, -1.0), np.zeros(4), fz, P)[0].sum()) / fz.sum()
    lo = 0.95 * v0 ** 2 / (2 * P.mu_x0 * P.g)
    hi = 1.10 * v0 ** 2 / (2 * mu_lock * P.g)
    assert lo <= dist <= hi, (lo, dist, hi)


def test_throttle_and_brake_at_standstill():
    h = run(make_state(1), const(throttle=1.0, brake=1.0), 1.0)[:, 0]
    assert np.all(np.abs(h[:, st.OMEGA]) < 1e-6)
    assert np.all(np.hypot(h[:, st.VX], h[:, st.VY]) < 1e-3)


# ---------- 6.5 resistances ----------

def test_coastdown_deceleration_at_80():
    v0 = 80.0
    h = run(make_state(1, vx=v0), const(), 0.1)[:, 0]
    decel = (v0 - h[-1, st.VX]) / 0.1
    m_eff = P.m + np.sum(P.wheel_inertia / P.wheel_radius ** 2)
    q = 0.5 * P.rho * v0 ** 2
    expected = (q * P.CdA + P.c_rr * (P.m * P.g + q * P.ClA)) / m_eff
    assert decel == pytest.approx(expected, rel=0.03)


def test_reverse_coast_monotonic():
    s = make_state(1, vx=-4.0)
    s[:, st.GEAR] = -1.0
    h = run(s, const(), 40.0)[:, 0]
    v = np.hypot(h[:, st.VX], h[:, st.VY])
    assert np.all(np.diff(v) <= 1e-6)
    assert np.all(h[:, st.VX] <= 1e-3)
    assert v[-1] < 0.5


# ---------- 6.6 steering kinematics ----------

@pytest.mark.parametrize("v", [2.0, -2.0])
def test_low_speed_kinematic_yaw(v):
    delta = 0.1
    gear = np.sign(v)
    s = make_state(1, vx=v)
    s[:, st.GEAR] = gear
    h = run(s, speed_hold(v, gear, steer=delta), 4.0)[:, 0]
    vx, r = h[-1, st.VX], h[-1, st.R]
    expected = vx * np.tan(delta) / P.L
    assert r == pytest.approx(expected, rel=0.05)
    assert np.sign(r) == np.sign(v)


def test_straight_reverse():
    s = make_state(1, vx=-3.0)
    s[:, st.GEAR] = -1.0
    h = run(s, speed_hold(-3.0, -1.0), 5.0)[:, 0]
    assert np.all(np.abs(h[:, st.PSI] - h[0, st.PSI]) < 1e-3)
    assert np.all(np.abs(h[:, st.VY]) < 1e-3)


def test_reverse_speed_limit():
    h = run(make_state(1), const(throttle=1.0, gear_request=-1.0), 15.0)[:, 0]
    assert h[-1, st.GEAR] == -1.0
    back = -h[:, st.VX]
    assert back.max() <= P.v_R_max + 0.1
    assert 4.0 <= back[-1] <= 5.1


# ---------- 6.7 convergence and robustness ----------

def maneuver(t, s):
    if t < 2.0:
        return make_controls(1, throttle=1.0)
    if t < 4.0:
        return make_controls(1, throttle=0.5, steer=0.1)
    return make_controls(1, brake=1.0)


def test_dt_convergence():
    a = run(make_state(1), maneuver, 5.0, dt=1e-3)[-1, 0]
    b = run(make_state(1), maneuver, 5.0, dt=5e-4)[-1, 0]
    assert np.hypot(a[st.X] - b[st.X], a[st.Y] - b[st.Y]) < 0.10
    assert abs(a[st.PSI] - b[st.PSI]) < 0.01
    assert abs(np.hypot(a[st.VX], a[st.VY]) - np.hypot(b[st.VX], b[st.VY])) < 0.05


def test_random_commands_stay_bounded():
    n, k = 64, 30
    rng = np.random.default_rng(12345)
    s = make_state(n)
    for _ in range(round(60.0 / (k * DT))):
        c = make_controls(
            n,
            throttle=rng.uniform(0, 1, n),
            brake=rng.uniform(0, 1, n) * (rng.uniform(size=n) < 0.3),
            steer=rng.uniform(-0.5, 0.5, n),
            gear_request=rng.choice([-1.0, 0.0, 0.0, 0.0, 1.0], n),
        )
        s = step_n(s, c, P, DT, k)
        assert np.all(np.isfinite(s))
        assert np.all(np.hypot(s[:, st.VX], s[:, st.VY]) < 120.0)
        assert np.all(np.abs(s[:, st.KAPPA]) <= P.kappa_lim)
        assert np.all(np.abs(s[:, st.ALPHA]) <= np.pi / 2)

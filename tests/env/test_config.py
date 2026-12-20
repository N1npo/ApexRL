"""Environment configuration: defaults and validation (spec: environment configuration)."""

from __future__ import annotations

import math

import pytest

from racing.env.config import EnvConfig


def test_defaults():
    c = EnvConfig()
    assert c.k == 50 and c.dt == 1e-3
    assert c.T == pytest.approx(0.05, abs=1e-15)
    assert c.steer_rate == 3.0 and c.brake_gain == 0.3
    assert c.n_points == 20 and c.horizon == 200.0
    assert c.p_line == 0.15 and c.start_speed_frac == 0.8 and c.a_ref == 9.81
    assert c.spin_angle == math.pi / 2
    assert c.stop_speed == 1.0 and c.stop_time == 3.0
    assert c.time_limit == 120.0 and c.eval_time_limit == 300.0


def test_tick_counts():
    c = EnvConfig()
    assert c.stop_ticks == 60
    assert c.limit_ticks == 2400
    assert c.eval_limit_ticks == 6000


@pytest.mark.parametrize(
    "field, value",
    [
        ("k", 0),
        ("p_line", 1.5),
        ("n_points", 1),
        ("horizon", -10.0),
        ("steer_rate", 0.0),
        ("dt", 0.0),
        ("start_speed_frac", -0.1),
        ("a_ref", 0.0),
        ("spin_angle", 4.0),
        ("time_limit", 0.0),
        ("edge_scale_min", 0.0),
        ("reward_scale", -1.0),
        ("render_size", (0, 240)),
    ],
)
def test_invalid_values_name_the_field(field, value):
    with pytest.raises(ValueError, match=field):
        EnvConfig(**{field: value})


def test_k_must_be_int():
    with pytest.raises(ValueError, match="k"):
        EnvConfig(k=2.5)


@pytest.mark.parametrize("value", [0.0, -0.5, 1.5, math.nan, math.inf])
def test_invalid_brake_gain(value):
    with pytest.raises(ValueError, match="brake_gain"):
        EnvConfig(brake_gain=value)


@pytest.mark.parametrize("value", [1.0, 0.4])
def test_valid_brake_gain(value):
    assert EnvConfig(brake_gain=value).brake_gain == value

"""TrackConfig: defaults (design D11), validation, immutability."""

from __future__ import annotations

import dataclasses

import pytest

from racing.track.config import TrackConfig


def test_defaults():
    c = TrackConfig()
    assert c.ds_max == 0.5
    assert c.kappa_w_max == 0.9
    assert c.closure_tol == 1e-6
    assert c.turn_tol == 1e-9
    assert c.min_closing_length == 10.0
    assert c.overlap_sep_factor == 4.0
    assert c.window_back == 5.0
    assert c.window_fwd == 15.0
    assert c.fallback_margin == 10.0
    assert c.quad_max_step == 1.0


@pytest.mark.parametrize(
    "name, value",
    [
        ("ds_max", 0.0),
        ("ds_max", -0.5),
        ("kappa_w_max", 0.0),
        ("kappa_w_max", 1.0),
        ("kappa_w_max", 1.5),
        ("closure_tol", -1e-6),
        ("turn_tol", -1e-9),
        ("fallback_margin", -1.0),
        ("min_closing_length", 0.0),
        ("min_closing_length", -1.0),
        ("overlap_sep_factor", 0.0),
        ("window_back", -1.0),
        ("window_fwd", 0.0),
        ("quad_max_step", 0.0),
    ],
)
def test_invalid_value_names_parameter(name, value):
    with pytest.raises(ValueError, match=name):
        TrackConfig(**{name: value})


def test_frozen():
    c = TrackConfig()
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.ds_max = 1.0  # type: ignore[misc]

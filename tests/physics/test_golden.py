"""Regression against the golden file (optimize-physics-overhead, design D5).

The golden file is recorded from the physics before the optimization by
scripts/make_physics_golden.py. Recreate it only for an intended physics change.
"""

from pathlib import Path

import numpy as np
import pytest

from racing.physics import CarParams, step, step_n

GOLDEN = Path(__file__).resolve().parent / "golden_step.npz"
RTOL = ATOL = 1e-12


def _load() -> dict[str, np.ndarray]:
    with np.load(GOLDEN, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


DATA = _load()
DT = float(DATA["dt"])
K = int(DATA["k"])
SCENARIOS = sorted(key.removesuffix("__state") for key in DATA if key.endswith("__state"))


def test_all_scenarios_present():
    assert set(SCENARIOS) == {
        "rest", "launch", "brake", "turn", "drift", "reverse", "gear_change", "random256",
    }


@pytest.mark.parametrize("name", SCENARIOS)
def test_step_matches_golden(name):
    s, c = DATA[f"{name}__state"], DATA[f"{name}__controls"]
    np.testing.assert_allclose(step(s, c, CarParams(), DT), DATA[f"{name}__step1"], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name", SCENARIOS)
def test_step_n_matches_golden(name):
    s, c = DATA[f"{name}__state"], DATA[f"{name}__controls"]
    np.testing.assert_allclose(step_n(s, c, CarParams(), DT, K), DATA[f"{name}__step{K}"],
                               rtol=RTOL, atol=ATOL)

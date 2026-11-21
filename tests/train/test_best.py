"""Order of evaluation results for the best checkpoint (spec rl-training «Лучший чекпойнт», design D8)."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.env import EvalResult  # noqa: E402
from racing.train.callbacks import best_key, is_better  # noqa: E402


def R(lap1=None, v1=False, lap2=None, v2=False, reason="done"):
    return EvalResult(lap1=lap1, lap1_valid=v1, lap2=lap2, lap2_valid=v2, reason=reason)


FLY_FAST = R(70.0, True, 60.0, True)
FLY_SLOW = R(65.0, True, 64.0, True)
LAP1_ONLY = R(55.0, True, None, False, "off")
LAP1_SLOW = R(80.0, True, None, False, "off")
FLY_INVALID = R(70.0, True, 50.0, False)
OFF = R(reason="off")


def test_valid_flying_lap_beats_anything_without_it():
    assert best_key(FLY_SLOW) < best_key(LAP1_ONLY)
    assert best_key(FLY_SLOW) < best_key(FLY_INVALID)
    assert best_key(FLY_SLOW) < best_key(OFF)


def test_faster_flying_lap_is_better():
    assert best_key(FLY_FAST) < best_key(FLY_SLOW)
    assert is_better(FLY_FAST, best_key(FLY_SLOW))
    assert not is_better(FLY_SLOW, best_key(FLY_FAST))


def test_without_flying_lap_the_standing_lap_counts():
    assert best_key(LAP1_ONLY) < best_key(LAP1_SLOW)
    assert best_key(FLY_INVALID) < best_key(OFF)       # its lap1 is valid
    assert best_key(LAP1_SLOW) < best_key(OFF)


def test_leaving_is_worst_and_never_replaces():
    for r in (FLY_FAST, FLY_SLOW, LAP1_ONLY, FLY_INVALID):
        assert best_key(r) < best_key(OFF)
        assert not is_better(OFF, best_key(r))
    assert not is_better(OFF, best_key(OFF))


def test_first_result_is_always_best():
    assert is_better(OFF, None)

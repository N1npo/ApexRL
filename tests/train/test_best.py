"""Order of evaluation results for the best checkpoint (spec rl-training «Лучший чекпойнт», design D8)."""

import json
from unittest.mock import Mock, call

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


def test_distance_records(tmp_path, monkeypatch, capsys):
    from racing.env import EnvConfig
    from racing.physics import CarParams
    from racing.track import stadium
    from racing.train.callbacks import LapEvalCallback

    cb = LapEvalCallback(tmp_path, 10, stadium(), CarParams(), EnvConfig(), 60.0)
    cb.verbose = 1
    cb.model = Mock()
    assert OFF.distance_m == 0.0
    results = [OFF, EvalResult(None, False, None, False, "spin", 12.5),
               EvalResult(None, False, None, False, "time", 12.5), FLY_FAST]
    monkeypatch.setattr("racing.train.callbacks.evaluate", Mock(side_effect=results))
    for step, result in enumerate(results, 1):
        cb.num_timesteps = step * 10
        cb.evaluate_now()
        peak = 0.0 if step == 1 else 12.5
        cb.logger.record.assert_any_call("eval/distance_m", result.distance_m)
        cb.logger.record.assert_any_call("eval/best_distance_m", peak)
        cb.logger.dump.assert_called_once_with(step * 10)
        cb.logger.reset_mock()
        out = capsys.readouterr().out
        assert f"distance_m {result.distance_m:.3f}, best_distance_m {peak:.3f}" in out
        assert json.loads((tmp_path / "furthest.json").read_text()) == {
            "step": min(step, 2) * 10, "distance_m": peak, "reason": "off" if step == 1 else "spin",
        }
    saves = cb.model.save.call_args_list
    assert saves.count(call(tmp_path / "furthest.zip")) == 2
    assert saves.count(call(tmp_path / "best.zip")) == 2
    assert json.loads((tmp_path / "best.json").read_text())["step"] == 40

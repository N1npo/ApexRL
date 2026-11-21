"""Run evaluation command: printout, verdict and exit codes (spec rl-training «Команда оценки запуска»)."""

import subprocess
import sys

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")

from racing.train.eval import main  # noqa: E402
from tests.train.smoke import make_old_run  # noqa: E402


def test_smoke_run_is_not_successful(smoke_run, capsys):
    code = main([str(smoke_run)])
    out = capsys.readouterr().out
    assert code == 1
    for word in ("lap1", "lap2", "reference", "reason", "verdict"):
        assert word in out, word
    assert "NOT successful" in out
    assert "62.00" in out                       # reference of the technical track


def test_missing_folder(tmp_path, capsys):
    assert main([str(tmp_path / "nope")]) == 2
    assert "not found" in capsys.readouterr().err


def test_module_entry_point(tmp_path):
    r = subprocess.run(
        [sys.executable, "-m", "racing.train.eval", str(tmp_path / "nope")], capture_output=True, text=True,
    )
    assert r.returncode == 2
    assert "not found" in r.stderr


def test_old_checkpoint_exit_2(smoke_run, tmp_path, capsys):
    assert main([str(make_old_run(smoke_run, tmp_path / "old"))]) == 2
    assert "retrain" in capsys.readouterr().err

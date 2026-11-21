"""Training tests: skipped without the "rl" extras; no display and no audio.

The SDL drivers are chosen before pygame is imported anywhere in the test session.
Every test module also starts with ``pytest.importorskip("torch")`` and
``pytest.importorskip("stable_baselines3")``; here the whole directory is ignored when
they are missing, so collection does not fail on module-level imports of ``racing.train``.
"""

import importlib.util
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pytest  # noqa: E402

if any(importlib.util.find_spec(m) is None for m in ("torch", "stable_baselines3")):
    collect_ignore_glob = ["test_*.py"]


@pytest.fixture(scope="session")
def smoke_run(tmp_path_factory):
    """Folder of one smoke training run (design D13), shared by the tests that only read it."""
    from racing.train.run import train
    from tests.train.smoke import ENV_CFG, smoke_config

    return train(smoke_config(tmp_path_factory.mktemp("runs")), ENV_CFG)

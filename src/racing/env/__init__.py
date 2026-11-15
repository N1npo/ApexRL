"""Gymnasium environment for hotlap training: N cars on one track, batched (design D1 of add-env).

Dependency direction::

     physics      track
         \\         /
          racing.sim
              |
          racing.env        config, profile, observe, core, vector, single, evaluate

``racing.env`` imports ``racing.physics``, ``racing.track``, ``racing.sim``, numpy and
gymnasium. ``racing.render`` (and pygame) is imported only lazily by
:class:`~racing.env.single.RaceEnv` on its first ``render()``, so the core and the vector
environment work without pygame. torch and stable-baselines3 are not used here.
"""

from .config import EnvConfig
from .core import REASONS, RaceEnvCore
from .evaluate import EvalResult, evaluate
from .observe import Scales
from .profile import max_speed, safe_speed_profile
from .single import RaceEnv
from .vector import RaceVectorEnv

__all__ = [
    "EnvConfig", "RaceEnvCore", "REASONS", "RaceVectorEnv", "RaceEnv",
    "evaluate", "EvalResult", "Scales", "max_speed", "safe_speed_profile",
]

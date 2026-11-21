"""Training of the hotlap agent with stable-baselines3 (design D1 of add-training).

Dependency direction::

     physics   track   sim
          \\      |     /
            racing.env
                |
          racing.train      config, reference, batch, vecenv, worker, callbacks, run,
                            policy, eval, watch (watch also -> racing.render)

Nothing in the core (``physics``, ``track``, ``sim``, ``env``, ``render``) imports
``racing.train``. This package needs the ``rl`` extras (torch, stable-baselines3,
tensorboard); importing it without them raises an ``ImportError`` that says how to
install them. The check only looks the libraries up and does not import them, so spawned
worker processes (:mod:`racing.train.worker`) stay numpy-only and start fast.
Submodules are imported explicitly (``racing.train.run`` etc.).
"""

import importlib.util

_HINT = 'racing.train needs the "rl" extras: python -m pip install -e ".[rl]"'

for _name in ("torch", "stable_baselines3"):
    try:
        _found = importlib.util.find_spec(_name) is not None
    except (ImportError, ValueError):
        _found = False
    if not _found:
        raise ImportError(f"{_HINT} ({_name} is not installed)", name=_name)

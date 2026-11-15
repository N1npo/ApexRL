"""Rendering of a race session and manual driving in real time (pygame).

Dependency direction: ``render`` -> ``sim``, ``track``, ``physics``; none of them imports
``render``. pygame is imported only by ``draw``, ``hud`` (drawing), ``devices``, ``app``
and ``__main__``; ``camera``, ``controls``, ``clock`` and ``hud.hud_model`` are pure and
importable without pygame (design D1 of ``add-render``). This module therefore exports
only the pygame-free parts; import the drawing modules explicitly.
"""

from .config import DriveConfig, RenderConfig

__all__ = ["RenderConfig", "DriveConfig"]

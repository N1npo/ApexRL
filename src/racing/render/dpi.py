"""DPI awareness on Windows and the UI scale (design D11 of add-render).

Without DPI awareness Windows renders the window at 96 DPI and stretches it (blurry at
125%). Must be called before ``pygame.display.init()``. On other systems nothing is done
and the scale is 1.0. ``windll`` is injectable for tests.
"""

from __future__ import annotations

import sys

BASE_DPI = 96.0
PER_MONITOR_AWARE = 2


def _windll(windll):
    if windll is not None:
        return windll
    if sys.platform != "win32":
        return None
    import ctypes

    return ctypes.windll


def enable_dpi_awareness(windll=None) -> bool:
    """Per-monitor DPI awareness, falling back to system awareness; False if neither is available."""
    w = _windll(windll)
    if w is None:
        return False
    try:
        w.shcore.SetProcessDpiAwareness(PER_MONITOR_AWARE)
        return True
    except (AttributeError, OSError):
        pass
    try:
        w.user32.SetProcessDPIAware()
        return True
    except (AttributeError, OSError):
        return False


def ui_scale(windll=None) -> float:
    """System DPI / 96 (1.25 at 125 %); 1.0 off Windows or when the API is unavailable."""
    w = _windll(windll)
    if w is None:
        return 1.0
    try:
        dpi = float(w.user32.GetDpiForSystem())
    except (AttributeError, OSError):
        return 1.0
    return dpi / BASE_DPI if dpi > 0 else 1.0

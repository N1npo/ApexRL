"""Render tests run without a display and without audio (design D13 of add-render).

The SDL drivers are chosen before pygame is imported anywhere in the test session.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

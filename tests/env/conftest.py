"""Environment tests run without a display and without audio (rgb_array rendering, design D10).

The SDL drivers are chosen before pygame is imported anywhere in the test session.
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

"""Package boundaries: the core and the pure render modules import without pygame (design D1)."""

import subprocess
import sys
import textwrap

import pytest

MODULES = [
    "racing.physics",
    "racing.track",
    "racing.sim",
    "racing.render",
    "racing.render.camera",
    "racing.render.controls",
    "racing.render.clock",
]


@pytest.mark.parametrize("module", MODULES)
def test_imports_without_pygame(module):
    code = textwrap.dedent(
        f"""
        import sys
        sys.modules["pygame"] = None
        import importlib
        importlib.import_module({module!r})
        assert sys.modules["pygame"] is None
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_hud_model_without_pygame():
    code = "import sys; sys.modules['pygame'] = None\nfrom racing.render.hud import hud_model"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_import_draw_without_loading_artwork():
    code = """
import pygame
def forbidden(*args):
    raise AssertionError("unexpected image load")
pygame.image.load = forbidden
from racing.render.draw import TrackArt
from racing.track import circle
TrackArt(circle())
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cpu_env_and_training_do_not_probe_gl():
    code = """
import sys
import importlib.util
import pygame
class Block:
    def find_spec(self, name, *args):
        if name in ('racing.render.practice_gl', 'racing.render.gl_context', 'OpenGL'):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
def forbidden(*args, **kwargs):
    raise AssertionError("unexpected display")
pygame.display.set_mode = forbidden
from racing.render.practice import PracticeViewer
from racing.env import RaceEnv
from racing.track import circle
from racing.physics import CarParams
for mode in (None, 'rgb_array'):
    with RaceEnv(circle(), CarParams(), render_mode=mode) as env:
        env.reset(seed=5)
        if mode:
            assert env.render().ndim == 3
if importlib.util.find_spec("stable_baselines3"):
    from racing.train import eval, run, watch
"""
    subprocess.run([sys.executable, "-c", code], check=True)

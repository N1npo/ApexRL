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

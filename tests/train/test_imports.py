"""Without the training libraries, importing racing.train names the "rl" extras (spec rl-training)."""

import subprocess
import sys
import textwrap

import pytest

pytest.importorskip("torch")
pytest.importorskip("stable_baselines3")


@pytest.mark.parametrize("missing", ["torch", "stable_baselines3"])
def test_import_without_rl_extras_names_them(missing):
    code = textwrap.dedent(
        f"""
        import sys
        sys.modules[{missing!r}] = None
        import racing.env, racing.render
        try:
            import racing.train
        except ImportError as exc:
            msg = str(exc)
            assert '".[rl]"' in msg and "rl" in msg, msg
            print("OK")
        else:
            raise SystemExit("racing.train imported without " + {missing!r})
        """
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout

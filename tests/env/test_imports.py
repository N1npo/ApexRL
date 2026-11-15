"""Package boundaries: the environment imports and runs without pygame, and never pulls in torch or
stable-baselines3 (spec: core without pygame)."""

import subprocess
import sys
import textwrap


def _run(code: str) -> None:
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_without_pygame():
    _run(
        """
        import sys
        sys.modules["pygame"] = None
        import numpy as np
        import racing.env.core, racing.env.vector, racing.env.single, racing.env.evaluate
        from racing.env.vector import RaceVectorEnv
        from racing.env.single import RaceEnv
        from racing.physics import CarParams
        from racing.track import stadium

        track = stadium()
        env = RaceVectorEnv(track, CarParams(), 3)
        env.reset(seed=0)
        for _ in range(10):
            env.step(env.action_space.sample())
        one = RaceEnv(track)
        one.reset(seed=0)
        one.step(np.zeros(3, dtype=np.float32))
        assert sys.modules["pygame"] is None
        assert "racing.render.draw" not in sys.modules
        """
    )


def test_no_torch_or_sb3():
    _run(
        """
        import sys
        import racing.env
        import racing.env.core, racing.env.vector, racing.env.single, racing.env.evaluate
        for name in ("torch", "stable_baselines3"):
            assert name not in sys.modules, name
        """
    )

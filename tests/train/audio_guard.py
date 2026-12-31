"""Run as a module so Windows spawn installs the guard before importing worker code."""
import os
from pathlib import Path
import sys

import pygame


root = Path(os.environ["APEXRL_TEST_AUDIO_DIR"])


def forbidden(*args, **kwargs):
    (root / "audio-attempt").touch()
    raise AssertionError("headless audio access")


pygame.init = pygame.mixer.init = pygame.mixer.Sound = forbidden
sys.modules["racing.render.tyre_audio"] = None
sys.modules["racing.render.audio"] = None
sys.modules["racing.render.engine"] = None
sys.modules["racing.render.assist"] = None
(root / f"guard-{os.getpid()}").touch()


if __name__ == "__main__":
    from racing import preferences
    from racing.env.single import RaceEnv
    from racing.track import circle
    from racing.train.eval import main
    from racing.train.run import train
    from tests.train.smoke import ENV_CFG, smoke_config

    preferences.location = lambda: root / "settings.json"
    preferences.save(dict(engine_enabled=True, engine_volume=100, tyre_volume=100))
    for mode in ("inproc", "workers"):
        cfg = smoke_config(root, name=mode, mode=mode, n_procs=2 if mode == "workers" else 1,
                           total_steps=512, checkpoint_every=512, eval_every=512)
        run = train(cfg, ENV_CFG)
        assert main([str(run), "--checkpoint", "final", "--device", "cpu"]) == 1
    env = RaceEnv(circle(), render_mode="rgb_array")
    env.reset()
    assert env.render().ndim == 3
    env.close()
    assert not pygame.mixer.get_init()

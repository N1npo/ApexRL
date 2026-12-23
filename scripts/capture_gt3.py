"""Save matching on-track close-ups using the production renderer."""

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import pygame  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from racing.physics import CarParams  # noqa: E402
from racing.render.camera import HEADING_UP, Camera, follow  # noqa: E402
from racing.render.config import RenderConfig  # noqa: E402
from racing.render.draw import TrackArt, draw_frame  # noqa: E402
from racing.sim import make_session  # noqa: E402
from racing.track import technical  # noqa: E402


def main() -> None:
    output = ROOT / "docs" / "design"
    output.mkdir(parents=True, exist_ok=True)
    cfg = RenderConfig()
    params = CarParams()
    track = technical()
    session = make_session(track, params, 500.0, 0.0, 0.0, 0.0)
    camera = Camera(0.0, 0.0, 0.0, 1.0, 1600, 900, mode=HEADING_UP, zoom=cfg.zoom_max)
    camera = follow(camera, session.state[0], cfg, 1e3)
    length = cfg.body_length * camera.scale
    if length < 160:
        raise ValueError(f"Body too small for close-up ({length:.1f} px)")

    pygame.init()
    try:
        art = TrackArt(track, cfg)
        surface = pygame.Surface((camera.W, camera.H))
        for view, gt3 in (("diagnostic", False), ("gt3", True)):
            draw_frame(surface, art, session, camera, params=params, gt3=gt3, brakes=(0.15,))
            pixels = pygame.image.tostring(surface, "RGB")
            if not gt3:
                diagnostic = pixels
            elif pixels == diagnostic:
                raise RuntimeError("GT3 matches diagnostic rendering. Check sprite loading.")
            path = output / f"on-track-{view}.png"
            pygame.image.save(surface, str(path))
            print(f"{path} (body {length:.1f} px)")
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()

"""Record once with --record, then replay without training dependencies."""
import argparse
import hashlib
import inspect
import json
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pygame
from racing.physics import CarParams, state as st
from racing.render.camera import Camera, follow, world_to_screen
from racing.render.config import RenderConfig
from racing.render.draw import TrackArt, draw_frame
from racing.render.gt3 import GT3
from racing.sim import make_session
from racing.track import technical

OUT = ROOT / "docs" / "design"
DATA = OUT / "hairpin.json"
SIZE = (1600, 900)
CFG = RenderConfig()
P = CarParams()


def record():
    import torch
    from racing.train.policy import as_policy, load_run
    from racing.train.watch import AgentViewer

    torch.set_num_threads(1)
    run = load_run(ROOT / "runs" / "mirror-scratch-05", "step_12001280.zip", device="cpu")
    assert run.params == P and np.array_equal(run.track.x, technical().x)
    v = AgentViewer(run.track, run.params, run.env_cfg, as_policy(run.model), pygame.Surface(SIZE))
    frames = []
    for i in range(1, 60 * 180):
        v.acc += 1 / 60
        while v.acc + 1e-9 * v.T >= v.T:
            v.acc = max(0, v.acc - v.T)
            v._tick()
            if v.reason:
                raise RuntimeError(v.reason)
        car = v._interpolated()[0]
        v.camera = follow(v.camera, car, v.rcfg, 1 / 60)
        s = float(v.core.session.progress[0])
        # Technical turn 9 ends two quarter turns and two straights before finish.
        end = run.track.L - 138.4 - 430.6 - 2 * (20 + math.pi * 20)
        if s > end + 10:
            break
        if s >= end - (15 + math.pi * 15) - 10:
            frames.append(dict(frame=i, progress=s, state=car.tolist(), camera=asdict(v.camera),
                               brake=float(v.core.pedals[0, 1]), steer=float(v.core.u[0] * P.delta_max)))
    else:
        raise RuntimeError("Hairpin not reached")
    data = dict(checkpoint=run.checkpoint.relative_to(ROOT).as_posix(), fps=60, seed=0,
                sha256=hashlib.sha256(run.checkpoint.read_bytes()).hexdigest(), frames=frames)
    DATA.write_text(json.dumps(data, separators=(",", ":")), encoding="utf8")



def modes(fn):
    return [False, True] if "smooth" in inspect.signature(fn).parameters else [False]


def replay(rows, smooth, frames):
    """Yield the same reused screen surface for each recorded pose."""
    track = technical()
    art = TrackArt(track, CFG)
    session = make_session(track, P, 0., 0., 0., 0.)
    surface = pygame.Surface(SIZE)
    for i, row in enumerate(rows):
        cam, state, brake = row
        session = replace(session, state=state)
        draw_frame(surface, art, session, cam, np.array([frames[i]["steer"]]),
                   params=P, gt3=True, brakes=brake, **({"smooth": True} if smooth else {}))
        yield surface


def world(rows, smooth, frames):
    digest = hashlib.sha256()
    strip = pygame.Surface((320 * 5, 240))
    picks = np.linspace(0, len(rows) - 1, 5, dtype=int).tolist()
    for i, surface in enumerate(replay(rows, smooth, frames)):
        digest.update(pygame.image.tostring(surface, "RGB"))
        if i in picks:
            strip.blit(surface, (320 * picks.index(i), 0), (640, 330, 320, 240))
    return digest.hexdigest(), strip


def play(rows, frames):
    """Lock both views to the same recorded frame, doubling pixels for inspection."""
    from racing.render.window import set_app_icon

    pygame.display.init()
    try:
        set_app_icon()
        screen = pygame.display.set_mode((1280, 480))
        pygame.display.set_caption("Technical | Before / After | Space: pause   Esc: exit")
        clock = pygame.time.Clock()
        paused = False
        while True:
            for pair in zip(replay(rows, False, frames), replay(rows, True, frames)):
                for x, surface in zip((0, 640), pair):
                    crop = surface.subsurface((640, 330, 320, 240))
                    pygame.transform.scale(crop, (640, 480), screen.subsurface((x, 0, 640, 480)))
                pygame.display.flip()
                while True:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                            return
                        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                            paused = not paused
                    clock.tick(60)
                    if not paused:
                        break
    finally:
        pygame.display.quit()


def reference(source, x, y, angle, length, size):
    # Inverse map 8x8 sample centres per pixel into the premultiplied master.
    out = np.full((*size, 3), 80., dtype=np.float32)
    radius = math.ceil(length * .6) + 2
    left, top = int(x) - radius, int(y) - radius
    assert left >= 0 and top >= 0 and left + 2*radius <= size[0] and top + 2*radius <= size[1]
    d = (np.arange(16 * radius) + .5) / 8
    dx, dy = (d + left - x)[:, None], d + top - y
    w, h = source.shape[:2]
    c, s = math.cos(angle) * h / length, math.sin(angle) * h / length
    u, v = c*dx - s*dy + w/2, s*dx + c*dy + h/2
    valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    tile = np.full((*valid.shape, 3), 80., dtype=np.float32)
    tile[valid] = source[u[valid].astype(int), v[valid].astype(int)]
    n = 2 * radius
    out[left:left+n, top:top+n] = tile.reshape(n, 8, n, 8, 3).mean((1, 3))
    return out


def measure(rows, size, picks, name):
    sprite = GT3()
    if not sprite.load():
        raise RuntimeError("Missing GT3")
    sources = []
    for layer in sprite.images:
        rgb = pygame.surfarray.array3d(layer).astype(np.float32)
        sources.append(rgb + (255 - pygame.surfarray.array_alpha(layer)[..., None]) * (80 / 255))
    paths = modes(sprite.draw)
    sheet = pygame.Surface((size[0]*len(picks), size[1]*(len(paths)+1)))
    totals = np.zeros((len(paths), 2))
    prev = {}
    surface = pygame.Surface(size)
    for i, (cam, state, brake) in enumerate(rows):
        cam = replace(cam, W=size[0], H=size[1])
        car = state[0]
        psi = car[st.PSI]
        a = (P.a - P.b)/2
        x, y = world_to_screen(cam, car[st.X]+a*math.cos(psi), car[st.Y]+a*math.sin(psi))
        length = CFG.body_length * cam.scale
        ref = reference(sources[int(brake[0] > 0)], x, y, psi-cam.phi-math.pi/2, length, size)
        for j, smooth in enumerate(paths):
            surface.fill((80,)*3)
            sprite.draw(surface, cam, state, P, length, brake, **({"smooth": True} if smooth else {}))
            diff = pygame.surfarray.array3d(surface) - ref
            totals[j, 0] += np.abs(diff).mean()
            if i:
                totals[j, 1] += np.abs(diff - prev[j]).mean()
            prev[j] = diff
            if i in picks:
                sheet.blit(surface, (size[0]*picks.index(i), size[1]*j))
        if i in picks:
            sheet.blit(pygame.surfarray.make_surface(ref.round().astype(np.uint8)),
                       (size[0]*picks.index(i), size[1]*len(paths)))
    if name == 20:
        sheet = pygame.transform.scale_by(sheet, 4)
    pygame.image.save(sheet, OUT / f"hairpin-{name}.png")
    return totals / [len(rows), len(rows)-1]


def main():

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--play", action="store_true", help="loop both views side by side")
    args = parser.parse_args()
    if args.record:
        record()
    frames = json.loads(DATA.read_text())["frames"]
    rows = [(Camera(**f["camera"]), np.array([f["state"]]), (f["brake"],)) for f in frames]
    if args.play:
        return play(rows, frames)
    report = ["# Technical hairpin · mirror-scratch-05 · step_12001280.zip",
              "", "Baseline 4953d93. Replay with `.venv/Scripts/python.exe scripts/compare_hairpin.py`. "
              "Add `--record` only to replace hairpin.json from the CPU policy (seed 0, watch at 60 Hz).",
              "", f"{len(rows)} frames, {frames[0]['frame']} to {frames[-1]['frame']}. "
              "SHA-256 of concatenated 1600×900 RGB frames, verified over two passes per path.", ""]
    paths = modes(draw_frame)
    sheet = pygame.Surface((1600, 240*len(paths)))
    for j, smooth in enumerate(paths):
        digest, strip = world(rows, smooth, frames)
        if digest != world(rows, smooth, frames)[0]:
            raise RuntimeError("Replay mismatch")
        report.append(f"- {'Smooth' if smooth else 'Legacy'} `{digest}`")
        sheet.blit(strip, (0, 240*j))
    pygame.image.save(sheet, OUT / "hairpin-world.png")
    report += ["", "World crops at quarter intervals, legacy first, smooth below when available.",
               "", "![Technical](hairpin-world.png)", "",
               "GT3 alone on RGB 80. Static MAE and temporal E in RGB levels over each fixed crop. "
               "Reference uses the original GT3 layers with shadow and lamps, inverse rotation and "
               "8×8 block averaging. Synthetic series rotate from 0° to 90° in 1° steps, brakes off.",
               "", "| Series | Path | Static MAE | E |", "|---|---|---:|---:|"]
    for length in (20, 160, None):
        series = rows
        if length:
            series = []
            for degree in range(91):
                state = rows[0][1].copy()
                state[0, [st.X, st.Y, st.PSI]] = 0, 0, math.radians(degree)
                series.append((Camera(0, 0, 0, length/CFG.body_length, *SIZE), state, (0.,)))
        size = {20: (40, 40), 160: (208, 208), None: (320, 240)}[length]
        picks = np.linspace(0, len(series)-1, 5, dtype=int).tolist()
        scores = measure(series, size, picks, length or "car")
        for path, (static, temporal) in zip(["Legacy", "Smooth"], scores):
            report.append(f"| {length or 'Hairpin'} ({size[0]}×{size[1]}) | {path} | {static:.5f} | {temporal:.5f} |")
    report += ["", "Rows show legacy, smooth when available, then reference. "
               "Angles are 0°, 22°, 45°, 67°, 90°. The 20 px sheet is enlarged 4× without filtering.",
               "", "![20 px](hairpin-20.png)", "", "![160 px](hairpin-160.png)", "",
               "![Hairpin](hairpin-car.png)"]
    (OUT / "hairpin.md").write_text("\n".join(report)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()

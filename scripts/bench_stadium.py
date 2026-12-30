"""Windowed Stadium comparison. Run with python -m scripts.bench_stadium."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import platform
from unittest.mock import patch

import pygame

from scripts.bench_runtime import drive
from scripts.runtime_input import ROOT, Replay, record
from racing.physics import CarParams
from racing.render import dpi
from racing.render.app import ManualDriving
from racing.render.camera import HEADING_UP, toggle_mode
from racing.render.draw import TrackArt
from racing.track import stadium
from racing.train.policy import as_policy, load_run
from racing.train.watch import AgentViewer

RUN = ROOT / "runs" / "stadium-gain"
CHECKPOINT = "best"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trace = args.output / "input.csv"
    record(track=stadium(), trace=trace)
    run = load_run(RUN, CHECKPOINT, device="cpu")
    if run.train_cfg.track != "stadium":
        raise ValueError(f"{RUN} is not a Stadium run")
    dpi.enable_dpi_awareness()
    pygame.init()
    screen = pygame.display.set_mode((1600, 900))
    for i in range(args.repeats):
        for manual in (False, True):
            client = "manual" if manual else "agent"
            pygame.display.set_caption(f"ApexRL | Stadium | {client} {i+1}")
            options = dict(track_name="stadium", ui_scale=dpi.ui_scale())
            # Keep the plain control off the resource path, including cold setup.
            with patch.object(TrackArt, "load_scenery", create=True) if args.plain else nullcontext():
                if manual:
                    v = ManualDriving(stadium(), CarParams(), screen, Replay(trace), assist=False, **options)
                else:
                    v = AgentViewer(run.track, run.params, run.env_cfg, as_policy(run.model), screen,
                                    run_name=run.name, checkpoint=CHECKPOINT, reference=run.reference_lap,
                                    **options)
            scene = getattr(v.art, "stadium", None)
            if bool(scene) == args.plain:
                raise RuntimeError("Unexpected Stadium scenery mode")
            if v.camera.mode != HEADING_UP:
                v.camera = toggle_mode(v.camera)
            meta = drive(v, manual, False, 40, warmup=5)
            source = trace if manual else run.checkpoint
            meta.update(client=client, track="stadium", scene="plain" if args.plain else "stadium",
                        size=screen.get_size(), camera=v.camera.mode, warmup_s=5, fps_limit=60,
                        python=platform.python_version(), pygame=pygame.version.ver, cpu=platform.processor(),
                        opencv=scene._cv.__version__ if scene and scene._cv else None,
                        source=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        setup_ms=0 if args.plain else scene.setup_ms,
                        valid=not meta["off"] and meta["distance"] >= v.track.L and meta["wall_s"] >= 30)
            (args.output / f"{client}-{i+1}.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
            print(client, meta["valid"], meta["distance"], meta["fps"], flush=True)
            del v, scene


if __name__ == "__main__":
    try:
        main()
    finally:
        pygame.quit()

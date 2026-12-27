"""Optional live manual timing check. Sample both clocks at the same frame boundary."""
import json
import math
from pathlib import Path

from .app import ManualDriving


def measure_lap(app: ManualDriving, output: Path, max_frames: int | None = None) -> None:
    dt = app.session.dt
    active = False
    wall = lost = peak = 0.0
    steps = frames = capped = pauses = 0
    finished = False
    while max_frames is None or app.frames < max_frames:
        before, carry = app._last, app.clock.acc
        previous = int(app.session.steps[0])
        if not app.frame():
            break
        s = app.session
        k = int(s.steps[0])
        if k < previous:
            active = False
        if not active:
            if app.paused or s.progress[0] <= 0:
                continue
            # Ignore scene load, first paint and idle time before moving.
            active = True
            wall = carry
            lost = peak = 0.0
            steps = frames = capped = pauses = 0
        if app.paused:
            # The normal clock clears its fractional remainder on pause.
            wall -= carry
            pauses += 1
            continue
        elapsed = app._last - before
        wall += elapsed
        steps += app.last_k
        frames += 1
        peak = max(peak, elapsed)
        discarded = elapsed + carry - app.last_k * dt - app.clock.acc
        if discarded > 1e-9:
            lost += discarded
            capped += 1
        if math.isfinite(s.last_lap[0]) and s.progress[0] >= app.track.L:
            finished = True
            break
    report = dict(finished=finished, frames=frames, paused_frames=pauses, steps=steps,
                  wall_s=wall, simulation_s=steps * dt, drift_ms=(wall - steps * dt) * 1000,
                  peak_frame_ms=peak * 1000, dropped_ms=lost * 1000, capped_frames=capped,
                  track_m=float(app.track.L), progress_m=float(app.session.progress[0]))
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)

"""Windows launcher acceptance. Opens real windows and exercises the normal Practice loop.

No mouse or keyboard control outside this process. Uses only the designated
local PPO weights. Does not write preferences or change audio settings.
"""

import gc
import json
from pathlib import Path
from unittest.mock import patch

import pygame

from racing.launcher import app, roster
from racing.render import practice
from racing.render.devices import gamepad_connected
from scripts.bench_practice import CHECKPOINT, RUN, rss


def click(window, point):
    window.draw()
    window.mouse = point
    window.event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=point))


def check(window):
    directory = Path("build") / "glbench" / "launcher"
    directory.mkdir(parents=True, exist_ok=True)
    window.settings["runs"] = str(RUN.parent)
    click(window, (750, 30))
    assert window.page == "practice"
    window.form.update(size="1600x900", fullscreen=False, practice_track="technical")
    slots = [
        roster.Slot(RUN.name, RUN / "checkpoints" / name)
        for name in (CHECKPOINT, "step_14000128.zip", "step_16001024.zip", "step_18001920.zip")
    ]
    rows = []
    original = practice.PracticeViewer.frame
    for index, (count, driver, gl, track, action) in enumerate(
        [
            (4, False, True, "technical", None),
            (4, False, True, "technical", None),
            (4, False, True, "technical", None),
            (4, False, True, "technical", None),
            (4, False, True, "technical", None),
            (4, True, True, "technical", pygame.K_v),
            (3, False, True, "technical", pygame.K_F11),
            (3, True, True, "technical", None),
            (2, False, True, "technical", None),
            (2, True, True, "technical", None),
            (2, True, False, "technical", None),
            (2, False, True, "circle", None),
            (2, False, True, "stadium", None),
        ]
    ):
        window.slots = ([None] if driver else []) + slots[: count - int(driver)]
        window.form["practice_track"] = track
        window.check_grid()
        assert window.setups, window.grid_error
        assert not window.practice_gl
        if gl:
            click(window, (520, 665))
        assert window.practice_gl == gl
        window.draw()
        if index == 0:
            pygame.image.save(window.canvas, str(directory / "form.png"))
        seen = []

        def frame(v, elapsed, events, seen=seen, driver=driver, action=action):
            # Leave actual SDL events intact. Inject local actions between frames only.
            i = len(seen)
            keys = {
                2: pygame.K_UP if driver else pygame.K_2,
                4: pygame.K_h,
                6: pygame.K_c,
                8: pygame.K_MINUS,
                10: pygame.K_p,
                12: pygame.K_p,
                14: action,
                20: pygame.K_RETURN,
            }
            if keys.get(i):
                events.append(pygame.event.Event(pygame.KEYDOWN, key=keys[i]))
            if i >= 26:
                events.append(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_q, mod=pygame.KMOD_CTRL))
            result = original(v, elapsed, events)
            seen.append((type(v.output).__name__, v.race.steps, v.notice, v.audio is not None, v.focus))
            return result

        before = pygame.display.get_window_size()
        with patch.object(practice.PracticeViewer, "frame", frame):
            click(window, (200, 670))
            assert window.loading
            window.loading.result(timeout=90)
            window.tick()
        assert not window.error, (window.error, window.detail)
        assert not window.practice_gl and pygame.display.get_window_size() == before
        assert len(seen) == 27, seen
        gc.collect()
        row = {
            "index": index,
            "count": count,
            "driver": driver,
            "gl": gl,
            "track": track,
            "frames": seen,
            "rss": rss(),
            "pad": gamepad_connected(),
        }
        rows.append(row)
        print(index, seen[0], seen[-1], row["rss"], flush=True)
        (directory / "sessions.json").write_text(json.dumps(rows, indent=2), encoding="utf8")
        expected = "Hardware" if gl and track == "technical" else "Software"
        assert seen[3][0] == expected and seen[-1][0] == ("Software" if action else expected)
        assert seen[20][1] == 0
        assert seen[3][-1] == (0 if driver else 1)
    print("RSS change MiB", rows[4]["rss"] - rows[1]["rss"])


if __name__ == "__main__":

    def loop(self):
        try:
            check(self)
        finally:
            self.executor.shutdown()

    with patch.object(app.Launcher, "loop", loop):
        app.main()

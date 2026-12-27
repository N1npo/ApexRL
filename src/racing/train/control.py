"""Optional per-process link to the desktop launcher."""

import json
import time
from pathlib import Path
from zipfile import ZipFile

from stable_baselines3.common.callbacks import BaseCallback


class StopRequested(Exception):
    pass


def publish(model, path):
    temporary = path.with_suffix(".pending.zip")
    try:
        model.save(temporary)
        with ZipFile(temporary) as archive:
            if not archive.namelist() or archive.testzip() is not None:
                raise ValueError("Invalid checkpoint")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class Control(BaseCallback):
    def __init__(self, folder, run, budget, device):
        super().__init__()
        self.folder = Path(folder)
        self.state = dict(id=self.folder.name, run=str(run.resolve()), budget=budget, device=device, step=0)
        self.last = 0.0
        self.send("preparing")

    def send(self, phase, **fields):
        self.state.update(fields, phase=phase)
        tmp = self.folder / "state.tmp"
        tmp.write_text(json.dumps(self.state), encoding="utf-8")
        for attempt in range(10):
            try:
                tmp.replace(self.folder / "state.json")
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.01)

    def _on_training_start(self):
        self._on_step()

    def _on_step(self):
        self.state["step"] = self.model.num_timesteps
        if (self.folder / "stop").exists():
            raise StopRequested
        now = time.monotonic()
        if now - self.last >= 0.25:
            self.send("training")
            self.last = now
        return True

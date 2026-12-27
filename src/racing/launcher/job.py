"""One supervised training process. No torch imports on the UI thread."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path


def confirmed(state, folder, run, code):
    filename = {"finished": "final.zip", "stopped": "interrupted.zip"}.get(state.get("phase"))
    if code != 0 or not filename or state.get("id") != folder.name or state.get("run") != str(run):
        return None
    file = run / "checkpoints" / filename
    if state.get("path") == str(file) and file.is_file() and file.resolve() == file and file.stat().st_size:
        return file


TAGS = ("rollout/ep_rew_mean", "rollout/ep_len_mean", "episodes/reason_off", "actions/brake_on")


def read_metrics(reader, step):
    reader.Reload()
    tags = reader.Tags()["scalars"]
    return [
        [(v.step, v.value) for v in reader.Scalars(tag) if v.step <= step] if tag in tags else []
        for tag in TAGS
    ]


class Job:
    def __init__(self, run, args):
        self.run = run
        self.temp = tempfile.TemporaryDirectory(prefix="ApexRL-")
        self.folder = Path(self.temp.name)
        self.state = dict(phase="preparing", step=0)
        self.log = deque(maxlen=150)
        self.history = deque(maxlen=120)
        self.metrics = [[], [], [], []]
        self.result = None
        self.error = None
        self.stopping = self.done = False
        self.process = subprocess.Popen(
            [sys.executable, "-u", "-m", "racing.train", *args],
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=dict(os.environ, APEXRL_CONTROL=str(self.folder), PYTHONIOENCODING="utf-8"),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
        self.reader = threading.Thread(target=self._drain, daemon=True)
        self.reader.start()
        threading.Thread(target=self._metrics, daemon=True).start()

    def _drain(self):
        with self.process.stdout as out:
            for line in out:
                self.log.append(line.strip())

    def _metrics(self):
        reader = None
        while True:
            final = self.done
            try:
                if reader is None and (self.run / "tb").is_dir():
                    from tensorboard.backend.event_processing.event_accumulator import (
                        EventAccumulator,
                    )

                    reader = EventAccumulator(str(self.run / "tb"), size_guidance={"scalars": 2000})
                if reader:
                    self.metrics = read_metrics(reader, self.state["step"])
            except (OSError, ImportError, ValueError, KeyError):
                reader = None
            if final:
                return
            time.sleep(2)

    def stop(self):
        if not self.stopping and not self.done:
            (self.folder / "stop").touch()
            self.stopping = True

    def poll(self):
        if self.done:
            return
        code = self.process.poll()
        try:
            state = json.loads((self.folder / "state.json").read_text(encoding="utf-8"))
            if (
                state["id"] != self.folder.name
                or state["run"] != str(self.run)
                or state["phase"]
                not in ("preparing", "training", "evaluating", "saving", "finished", "stopped")
                or type(state["step"]) is not int
                or state["step"] < 0
                or not isinstance(state.get("device", ""), str)
            ):
                raise ValueError("Invalid training state")
            if state["phase"] in ("finished", "stopped"):
                if code is None or self.reader.is_alive():
                    return
            elif state != self.state:
                self.history.append((state["phase"], state["step"]))
            self.state = state
        except (OSError, ValueError, KeyError, TypeError):
            if code is not None:
                self.state = dict(phase="failed", step=self.state["step"])
        if code is None:
            return
        if self.reader.is_alive():
            return
        self.done = True
        try:
            self.result = confirmed(self.state, self.folder, self.run, code)
        except OSError:
            self.result = None
        self.history.append((self.state["phase"] if self.result else "failed", self.state["step"]))
        if not self.result:
            detail = " ".join(self.log).lower()
            self.error = (
                "device_error"
                if "cuda" in detail
                else "busy"
                if "fileexists" in detail
                else "incompatible"
                if "checkpoint" in detail
                else "failed"
            )
        self.temp.cleanup()

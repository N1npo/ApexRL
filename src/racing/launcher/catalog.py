"""Discover only known local checkpoint paths. Never deserialize while browsing."""

import json
import os
import re
from importlib.util import find_spec


def available():
    return all(find_spec(name) is not None for name in ("torch", "stable_baselines3", "tensorboard"))


TRACKS = ("technical", "stadium", "circle")


def catalog(root, metadata=None):
    models, broken = {}, []
    updated = {}
    if not root.exists():
        return models, broken
    for run in sorted(root.iterdir(), reverse=True):
        if not run.is_dir():
            continue
        try:
            config = run / "config.json"
            if not config.exists() and not (run / "checkpoints").exists() and not any(run.glob("*.zip")):
                continue
            if run.resolve().parent != root.resolve() or config.resolve().parent != run.resolve():
                raise ValueError
            raw = json.loads(config.read_text(encoding="utf-8"))
            if not all(isinstance(raw[k], dict) for k in ("train", "env", "car")):
                raise ValueError
            folder = run / "checkpoints"
            paths = [run / "best.zip", run / "furthest.zip", folder / "final.zip", folder / "interrupted.zip"]
            paths.extend(
                sorted(
                    (p for p in folder.glob("step_*.zip") if re.fullmatch(r"step_\d+\.zip", p.name)),
                    key=lambda p: int(p.stem[5:]),
                    reverse=True,
                )
            )
            valid = [p for p in paths if p.is_file() and p.resolve() == p.absolute()]
            if valid:
                times = {p: p.stat().st_mtime for p in valid}
                updated[run.name] = max(times.values())
                if metadata is not None:
                    metadata[run.name] = (raw["train"].get("track", "technical"), updated[run.name])
                    metadata.update(times)
                models[run.name] = valid
        except (OSError, ValueError, TypeError, KeyError, OverflowError, RuntimeError):
            broken.append(run.name)
    return dict(sorted(models.items(), key=lambda item: updated[item[0]], reverse=True)), broken


def arguments(root, name, steps, device, source=None):
    if (
        not name
        or name.startswith("-")
        or name.rstrip(". ") != name
        or re.search(r'[\\/:*?"<>|\x00-\x1f]', name)
        or re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", name.split(".")[0].strip(), re.I)
        or getattr(os.path, "isreserved", lambda _: False)(name)
    ):
        raise ValueError("name_error")
    if (root / name).exists():
        raise ValueError("busy")
    if not steps.isdecimal() or len(steps) > 18 or int(steps) < 1:
        raise ValueError("budget_error")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device_error")
    args = ["--runs-dir", str(root.resolve()), "--name", name, "--steps", steps, "--device", device]
    if source is not None:
        if not any(source in paths for paths in catalog(root)[0].values()):
            raise ValueError("missing")
        args += ["--resume", str(source)]
    return args

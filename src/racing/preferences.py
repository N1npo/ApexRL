"""Preferences shared by the GUI entry points."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

TIMES = ("day", "night")
SIZES = ("1280x720", "1600x900", "1920x1080", "1024x768")


def location():
    return Path(os.getenv("APPDATA") or Path.home()) / "ApexRL" / "settings.json"


def read():
    try:
        data = json.loads(location().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    if data.get("language") not in ("ru", "en"):
        data["language"] = "ru"
    if data.get("time_of_day") not in TIMES:
        data["time_of_day"] = "day"
    if data.get("size") not in SIZES:
        data["size"] = "1600x900"
    data["fullscreen"] = data.get("fullscreen") is True
    if type(data.get("engine_enabled")) is not bool:
        data["engine_enabled"] = True
    volume = data.get("engine_volume")
    if type(volume) is not int or not 0 <= volume <= 100:
        data["engine_volume"] = 50
    tyres = data.get("tyre_volume")
    if type(tyres) is not int or not 0 <= tyres <= 100:
        data["tyre_volume"] = data["engine_volume"]
    if not isinstance(data.get("runs"), str):
        root = Path(__file__).resolve().parents[2]
        data["runs"] = str((root if (root / "pyproject.toml").is_file() else Path.cwd()) / "runs")
    return data


def save(data):
    path = location()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        json.dump({**read(), **data, "version": 1}, f, ensure_ascii=False)
    Path(f.name).replace(path)

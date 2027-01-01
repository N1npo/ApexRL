import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import subprocess
import sys
from pathlib import Path
from string import Formatter

import pygame
import pytest

from racing import preferences
from racing.launcher import app
from racing.launcher.catalog import arguments, catalog
from racing.launcher.job import confirmed, read_metrics
from racing.launcher.strings import LABELS
from racing.render import language


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setattr(preferences, "location", lambda: tmp_path / "prefs.json")
    monkeypatch.setattr(language, "russian", False)
    pygame.display.init()
    pygame.font.init()
    pygame.display.set_mode((1280, 800))
    preferences.save(dict(runs=str(tmp_path / "runs"), future={"sound": 1}))
    shell = app.Launcher()
    yield shell
    shell.executor.shutdown()
    app.face.cache_clear()
    pygame.display.quit()


def test_labels_and_settings(ui):
    for pair in LABELS.values():
        assert len(pair) == 2 and all(pair)
        a, b = [{f for _, f, _, _ in Formatter().parse(text) if f} for text in pair]
        assert a == b
    assert ui.form["language"] == "ru"
    ui.change_language("en")
    assert preferences.read()["language"] == "en"
    ui.navigate("settings")
    ui.change_language("ru")
    ui.form["fullscreen"] = True
    ui.navigate("train")
    assert ui.form["language"] == "en" and not ui.form["fullscreen"]
    ui.navigate("settings")
    ui.form.update(size="1280x720", language="ru")
    ui.save()
    assert preferences.read()["size"] == "1280x720"
    assert preferences.read()["future"] == {"sound": 1}
    preferences.location().write_text("{")
    assert preferences.read()["language"] == "ru"


def test_pages_and_banner(ui):
    assert ui.page == "train"
    assert (app.ASSETS / "apexrl-banner.png").read_bytes() == Path(
        "docs/design/apexrl-banner.png"
    ).read_bytes()
    for lang in ("ru", "en"):
        ui.change_language(lang)
        for page in ("train", "drive", "demo", "settings"):
            ui.navigate(page)
            ui.draw()
            assert ui.canvas.get_at((908, 154)) != pygame.Color("#101318")
    ui.banner = None
    ui.draw()
    pygame.display.set_mode((960, 600), pygame.RESIZABLE)
    pygame.event.post(pygame.event.Event(pygame.QUIT))
    ui.loop()


def test_no_rl(ui):
    ui.rl = False
    for page in ("train", "demo"):
        ui.navigate(page)
        ui.draw()
        ui.launch()
        assert ui.error == "rl"
    ui.navigate("drive")
    ui.form["track"] = "stadium"
    for _ in range(2):
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        ui.launch()
        assert ui.page == "drive" and not ui.error
        assert pygame.display.get_window_size() == (1280, 800)


def test_catalog(tmp_path):
    root = tmp_path / "Путь с пробелами"
    assert catalog(root) == ({}, [])
    run = root / "тест"
    folder = run / "checkpoints"
    folder.mkdir(parents=True)
    (run / "config.json").write_text("bad")
    assert catalog(root)[1] == ["тест"]
    (run / "config.json").write_text('{"train":{},"env":{},"car":{}}')
    for p in (
        run / "best.zip",
        run / "furthest.zip",
        folder / "interrupted.zip",
        folder / "step_90.zip",
        folder / "step_100.zip",
        folder / "final.zip",
        folder / "final.pending.zip",
    ):
        p.touch()
    files = catalog(root)[0]["тест"]
    assert len(files) == 6 and files[-1].name == "step_90.zip"
    for device in ("auto", "cpu", "cuda"):
        assert arguments(root, "new", "1024", device, files[0])[-1] == str(files[0])
    files[0].unlink()
    with pytest.raises(ValueError, match="missing"):
        arguments(root, "new", "1", "auto", files[0])
    for name in ("..", "test.", "a/b", "a:b", "CON", "тест"):
        with pytest.raises(ValueError):
            arguments(root, name, "100", "cpu")
    for steps in ("0", "-1", "1.5"):
        with pytest.raises(ValueError):
            arguments(root, "next", steps, "cpu")


def test_no_false_success(tmp_path):
    run = tmp_path / "run"
    file = run / "checkpoints" / "final.zip"
    file.parent.mkdir(parents=True)
    state = dict(id=tmp_path.name, run=str(run), phase="finished", path=str(file))
    assert not confirmed(state, tmp_path, run, 0)
    file.write_bytes(b"test")
    assert confirmed(state, tmp_path, run, 0) == file
    assert not confirmed(state, tmp_path, run, 1)
    assert not confirmed(dict(state, id="another"), tmp_path, run, 0)


def test_output_and_no_ack(ui, monkeypatch):
    popen = subprocess.Popen

    def fake(cmd, **kwargs):
        return popen([sys.executable, "-c", "for i in range(20000): print('line',i)"], **kwargs)

    monkeypatch.setattr(subprocess, "Popen", fake)
    ui.rl = True
    ui.form["steps"] = "512"
    ui.launch()
    job = ui.job
    ui.launch()
    assert job is ui.job
    ui.close()
    assert ui.confirm
    ui.event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
    assert not ui.confirm
    ui.change_language("en")
    ui.draw()
    job.process.wait(timeout=20)
    job.reader.join(timeout=3)
    ui.tick()
    assert job.done and job.error and not job.result and len(job.log) == 150
    ui.draw()


def test_chart_window():
    from types import SimpleNamespace

    class Events:
        def Reload(self):
            pass

        def Tags(self):
            return {"scalars": ["rollout/ep_rew_mean"]}

        def Scalars(self, tag):
            return [SimpleNamespace(step=n, value=1.0) for n in (10, 20)]

    assert read_metrics(Events(), 0)[0] == []
    assert read_metrics(Events(), 10)[0] == [(10, 1.0)]


@pytest.mark.parametrize("speed", [0, float("inf"), float("nan")])
def test_bad_speed(speed):
    with pytest.raises(ValueError):
        app.load_demo(None, speed)


def test_base_install(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules["torch"]=None
from racing.launcher import app
import pygame
pygame.display.init()
pygame.font.init()
pygame.display.set_mode((1280,800))
shell=app.Launcher()
assert not shell.rl and 'racing.train' not in sys.modules
shell.draw()
shell.navigate('drive')
shell.form['track'] = 'circle'
pygame.event.post(pygame.event.Event(pygame.QUIT))
shell.launch()
assert not shell.error and 'racing.train' not in sys.modules
""",
        ],
        env=dict(os.environ, APPDATA=str(tmp_path), SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy"),
        check=True,
    )


def test_video_failure_and_reconnect(ui, monkeypatch):
    from types import SimpleNamespace

    from racing.render import devices

    closed = []
    pad = SimpleNamespace(
        init=lambda: None,
        get_count=lambda: 1,
        Controller=lambda i: SimpleNamespace(id=i, quit=lambda: closed.append(i)),
    )
    monkeypatch.setattr(devices, "_load_controller_module", lambda: pad)
    ui.navigate("drive")
    ui.form["fullscreen"] = True
    with monkeypatch.context() as patch:

        def fail(*args):
            raise pygame.error("unsupported mode")

        patch.setattr("racing.render.__main__.enter_fullscreen", fail)
        ui.launch()
        assert ui.error == "video"
    ui.form["fullscreen"] = False
    for _ in range(2):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_w))
        pygame.event.post(
            pygame.event.Event(
                pygame.CONTROLLERAXISMOTION, instance_id=0, axis=pygame.CONTROLLER_AXIS_LEFTX, value=12000
            )
        )
        pygame.event.post(pygame.event.Event(pygame.QUIT))
        ui.launch()
        assert not ui.error
        assert pygame.display.get_window_size() == (1280, 800)
    assert closed == [0, 0, 0]


def test_log_switch(ui):
    from types import SimpleNamespace

    ui.job = SimpleNamespace(history=[("training", 34), ("saving", 91)], done=False)
    for i, code in enumerate(("ru", "en")):
        ui.change_language(code)
        assert ui.history_lines()[0].startswith(LABELS["saving"][i])
        assert ui.history_lines()[1].endswith("34")


def test_live_indicator_and_switch(ui, monkeypatch):
    from racing.render import devices

    states = iter([False, True, False])
    monkeypatch.setattr(devices, "gamepad_connected", lambda: next(states))
    ui.navigate("drive")
    for value in (False, True, False):
        ui.pad_next = 0
        ui.draw()
        assert ui.pad_online == value
    ui.mouse = (325, 485)
    ui.event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))
    assert ui.form["fullscreen"]
    ui.navigate("demo")
    ui.draw()


def test_run_dates_and_tracks(ui):
    for name, track, stamp in [("a", "circle", 1700000000), ("z", "stadium", 1600000000)]:
        folder = ui.root / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text('{"train":{"track":"' + track + '"},"env":{},"car":{}}')
        model = folder / "best.zip"
        model.touch()
        os.utime(model, (stamp, stamp))
    ui.refresh()
    assert list(ui.models) == ["a", "z"]
    assert ui.form["demo_track"] == "circle"
    ui.pick("demo_track", "technical")
    assert ui.form["resume_track"] == "circle"
    ui.choose("run", ui.models)
    ui.draw()
    ui.pick("run", "z")
    assert ui.form["demo_track"] == ui.form["resume_track"] == "stadium"


def test_exit_inside_header():
    from racing.render.dashboard_layout import layout, exit_rect

    for size in [(1000, 600), (1280, 720), (1600, 900), (1920, 1080)]:
        button = exit_rect(size)
        assert button.bottom <= layout(size, 1).world.top
        assert button.right == size[0] - 6


def test_engine_settings(ui, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("settings opened mixer")

    monkeypatch.setattr(pygame.mixer, "init", forbidden)
    ui.navigate("settings")
    assert ui.form["engine_enabled"] and ui.form["engine_volume"] == 50
    ui.draw()
    for x, y in [(1160, 605), (1010, 647), (984, 689)]:
        ui.mouse = (x, y)
        ui.event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))
        ui.event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1))
        ui.draw()
    ui.save()
    assert not preferences.read()["engine_enabled"]
    assert preferences.read()["engine_volume"] == 30
    assert preferences.read()["tyre_volume"] == 17
    ui.navigate("settings")
    ui.form.update(engine_volume=80, tyre_volume=0)
    ui.navigate("train")
    assert ui.form["engine_volume"] == 30 and ui.form["tyre_volume"] == 17
    monkeypatch.setattr(pygame, "mixer", None)
    ui.navigate("settings")
    ui.draw()
    assert not any(rect.collidepoint(1050, 647) for rect, _ in ui.buttons)
    preferences.save(dict(engine_enabled=1, engine_volume=-1))
    assert preferences.read()["engine_enabled"] is True
    assert preferences.read()["engine_volume"] == 50


def test_time_of_day(ui, monkeypatch):
    from types import SimpleNamespace
    from racing.render import __main__ as manual

    assert ui.form["time_of_day"] == "day"
    preferences.save({"time_of_day": "fog"})
    assert preferences.read()["time_of_day"] == "day"
    launches = []

    def record(screen, args, *rest):
        launches.append(args.time_of_day)

    monkeypatch.setattr(manual, "drive", record)
    ui.navigate("drive")
    ui.pick("time_of_day", "night")
    ui.launch()
    ui.navigate("demo")
    assert preferences.read()["time_of_day"] == ui.form["time_of_day"] == "night"
    ui.pick("time_of_day", "day")
    ui.session((SimpleNamespace(watch=record), SimpleNamespace(), None))
    assert launches == ["night", "day"]
    assert preferences.read()["time_of_day"] == "day"
    assert preferences.read()["future"] == {"sound": 1}


@pytest.mark.parametrize("language,size", [("ru", (1024, 768)), ("en", (1920, 1080))])
def test_volume_drag_and_focus(ui, language, size):
    ui.navigate("settings")
    ui.change_language(language)
    ui.draw()

    def move(kind, x, y):
        w, h = size
        ui.mouse = (round(x*w/app.WIDTH)*app.WIDTH//w, round(y*h/app.HEIGHT)*app.HEIGHT//h)
        ui.event(pygame.event.Event(kind, button=1))

    move(pygame.MOUSEBUTTONDOWN, 1050, 689)
    move(pygame.MOUSEMOTION, 0, 510)
    assert ui.form["tyre_volume"] == 0
    move(pygame.MOUSEBUTTONUP, 1270, 510)
    move(pygame.MOUSEMOTION, 0, 510)
    assert ui.form["tyre_volume"] == 100
    for key in (pygame.K_TAB, pygame.K_RIGHT, pygame.K_TAB, pygame.K_LEFT):
        ui.event(pygame.event.Event(pygame.KEYDOWN, key=key, mod=0))
    assert ui.form["engine_volume"] == 51 and ui.form["tyre_volume"] == 99
    ui.draw()
    move(pygame.MOUSEBUTTONDOWN, 1050, 647)
    ui.event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
    assert ui.dragging is ui.slider is None


def test_old_muted_preferences(ui):
    preferences.location().write_text('{"engine_volume":0}', encoding="utf8")
    assert preferences.read()["tyre_volume"] == 0
    preferences.save(dict(engine_volume=35, tyre_volume=True))
    assert preferences.read()["tyre_volume"] == 35


@pytest.mark.parametrize("locale", ["ru", "en"])
def test_practice_form(ui, locale, monkeypatch):
    ui.change_language(locale)
    ui.navigate("practice")
    ui.draw()
    assert not ui.setups
    ui.rl = False
    ui.draw()
    ui.launch()
    assert ui.error == "rl"
    pytest.importorskip("racing.train")
    from racing.train.config import TrainConfig, EnvConfig, CarParams, to_json
    from racing.track import circle
    from racing.render.practice import PracticeViewer

    ui.rl = True
    for name in ("technical", "circle"):
        folder = ui.root / name
        (folder / "checkpoints").mkdir(parents=True)
        (folder / "config.json").write_text(to_json(TrainConfig(track=name), EnvConfig(), CarParams()))
        (folder / "best.zip").touch()
        (folder / "checkpoints" / "final.zip").touch()
    ui.navigate("practice")
    ui.change_slot(0, "remove")
    ui.slot_menu(0, "run")
    ui.pick("run", "circle")
    assert ui.form["practice_track"] == "circle"
    ui.change_slot(1, ui.default_agent())
    ui.slot_menu(1, "run")
    ui.pick("run", "circle")
    ui.slot_menu(1, "model")
    ui.draw()
    ui.pick("model", ui.models["circle"][1])
    assert ui.slots[1].path.name == "final.zip"
    ui.change_slot(2, None)
    ui.change_slot(3, ui.default_agent())
    ui.change_slot(4, ui.default_agent())
    ui.pick("practice_track", "technical")
    ui.draw()
    assert len(ui.setups) == 4 and "track" in app.roster.differences(ui.setups, "technical")
    ui.change_slot(3, "remove")
    ui.pick("practice_track", "circle")
    ui.pick("time_of_day", "night")
    ui.draw()
    assert not any(rect.collidepoint(330, 619) for rect, _ in ui.buttons)
    assert not ui.practice_gl
    ui.mouse = (500, 663)
    ui.event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))
    assert ui.practice_gl
    saved = ui.slots.copy()
    calls = []

    def load(*args):
        if not calls:
            raise ValueError("#2 final.zip")
        return circle(), CarParams(), [lambda obs: [[0, 0]], lambda obs: [[0, 0]], None]

    def frame(self, elapsed, events):
        assert self.notice.startswith("CPU") == (len(calls) == 1)
        assert self.night and self.surface.get_size() == tuple(map(int, ui.form["size"].split("x")))
        assert self.race.laps == [0, 0, 0]
        self.race.laps[1] = 1
        assert self.audio is None
        calls.append(self.focus)
        return False

    preferences.save({"engine_enabled": False})
    monkeypatch.setattr(PracticeViewer, "frame", frame)
    monkeypatch.setattr(app.roster, "load_grid", load)
    ui.launch()
    with pytest.raises(ValueError):
        ui.loading.result()
    ui.tick()
    assert "#2 final.zip" in ui.detail
    calls.append("ready")
    for size in ("1600x900", "1280x720"):
        if size != ui.form["size"]:
            ui.navigate("settings")
            ui.pick("size", size)
            ui.form["engine_enabled"] = False
            ui.save()
            ui.navigate("practice")
            assert ui.form["size"] == size
        ui.launch()
        future = ui.loading
        ui.launch()
        assert future is ui.loading
        future.result()
        ui.tick()
        assert ui.page == "practice" and ui.slots == saved and not ui.error and not ui.practice_gl
        assert pygame.display.get_window_size() == (1280, 800)
    assert calls == ["ready", 2, 2]
    assert preferences.read()["size"] == "1280x720"


def test_shared_window_size(ui):
    ui.navigate("settings")
    for i, size in enumerate(preferences.SIZES):
        ui.draw()
        ui.mouse = (330 + i * (444 // len(preferences.SIZES)), 425)
        ui.event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))
        assert ui.form["size"] == size
    ui.save()
    assert preferences.read()["size"] == preferences.SIZES[-1]
    for page in ("drive", "demo", "practice", "settings"):
        ui.navigate(page)
        ui.draw()
        assert ui.form["size"] == preferences.SIZES[-1]
        if page == "drive":
            assert not any(rect.collidepoint(330, 425) for rect, _ in ui.buttons)

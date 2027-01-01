"""ApexRL desktop shell. The SDL display always belongs to the main thread."""

import math
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from racing import __version__, preferences
from racing.render import dpi, language
from racing.render.window import set_app_icon

from .catalog import TRACKS, arguments, available, catalog
from .job import TAGS, Job
from . import roster
from .strings import LABELS
from .view import (
    BG,
    BLUE,
    DIM,
    EDGE,
    HEIGHT,
    PANEL,
    RED,
    TEXT,
    WIDTH,
    View,
    artwork,
    cover,
    face,
)

ASSETS = Path(__file__).resolve().parents[1] / "render" / "assets"
VOLUMES = ("engine_volume", "tyre_volume")
SLIDER_X, SLIDER_WIDTH = 950, 200
METRICS = ("reward", "length", "off", "brake")


CONTROLS = (
    ("Руль", "Steer", "A D / ← →", ("Левый стик", "Left stick")),
    ("Газ", "Throttle", "W / ↑", "RT"),
    ("Тормоз", "Brake", "S / ↓", "LT"),
    ("Передача D/R", "Gear D/R", "R", "Y"),
    ("На трассу", "Recover", "Backspace", "B"),
    ("Рестарт", "Restart", "Enter", "Back"),
    ("Пауза", "Pause", "P / Esc", "Start"),
    ("Камера", "Camera", "C", "LB / RB"),
    ("Масштаб", "Zoom", "+ / −", "D-pad ↑ ↓"),
    ("Фары", "Headlights", "H", "—"),
    ("Вид колёс", "Wheel view", "V", "—"),
    ("Помощь (ESP, ABS)", "Assist (ESP, ABS)", "Tab", ("Стик (наж.)", "Click LS")),
    ("Полный экран", "Fullscreen", "F11", "—"),
    ("Выйти", "Exit", "Ctrl+Q", "—"),
)


def load_demo(path, speed, track=None):
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("speed")
    from racing.train import watch
    from racing.train.policy import load_run

    folder = (
        path.parent.parent
        if path.parent.name == "checkpoints" and not (path.parent / "config.json").is_file()
        else path.parent
    )
    args = watch.parse_args([str(folder), "--checkpoint", str(path), "--speed", str(speed)])
    run = load_run(folder, str(path), device="cpu")
    if track and track != run.train_cfg.track:
        from dataclasses import replace

        from racing.train.config import make_track_by_name

        run = run._replace(
            track=make_track_by_name(track), train_cfg=replace(run.train_cfg, track=track), reference_lap=None
        )
    return watch, args, run


class Launcher(View):
    def __init__(self):
        super().__init__()
        self.settings = preferences.read()
        self.rl = available()
        steps = ""
        if self.rl:
            from racing.train.config import TrainConfig

            steps = str(TrainConfig().total_steps)
        self.form = dict(
            self.settings, track="technical", speed="1", device="auto", steps=steps, name=self.new_name()
        )
        self.form.update(new_track="technical", demo_track="technical", resume_track="technical")
        self.practice_gl = False
        self.pad_next = 0
        self.pad_online = False
        self.track_source = None
        self.page = "train"
        self.active = True
        self.resume = self.confirm = self.recent = self.selected = False
        self.slider = self.dragging = None
        self.job = self.loading = self.popup = self.focus = self.source = None
        self.metric = self.offset = 0
        self.error = self.detail = ""
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.logo = artwork(ASSETS / "apexrl.png")
        if self.logo:
            self.logo = pygame.transform.smoothscale(self.logo, (48, 48))
        self.banner = cover(ASSETS / "apexrl-banner.png")
        self.slots = []
        self.setups = []
        self.grid_error = ""
        self.form["practice_track"] = "technical"
        self.models = {}
        self.broken = []
        self.refresh()

    @staticmethod
    def new_name():
        return datetime.now().strftime("run-%Y%m%d-%H%M%S")

    @property
    def root(self):
        return Path(self.settings["runs"]).expanduser().resolve()

    def tr(self, key):
        return LABELS[key][self.form["language"] == "en"]

    def refresh(self):
        try:
            self.metadata = {}
            self.models, self.broken = catalog(self.root, self.metadata)
        except (OSError, RuntimeError, ValueError):
            self.models = {}
            self.error = "folder_error"
            return
        if self.page != "practice" and not self.source and self.models:
            self.source = next(iter(self.models.values()))[0]
        if self.page != "practice" and self.source and self.source not in self.paths():
            self.error, self.detail = "missing", str(self.source)
            self.source = None

        self.sync_track()
        if self.page == "practice":
            if not self.slots and self.models:
                self.slots = [None, self.default_agent()]
                self.suggest_track()
            self.check_grid()

    def default_agent(self):
        run = next(iter(self.models))
        return roster.Slot(run, self.models[run][0])

    def suggest_track(self):
        first = next((s for s in self.slots if s), None)
        if first:
            track = self.metadata.get(first.run, (None,))[0]
            if track in TRACKS:
                self.form["practice_track"] = track

    def check_grid(self):
        self.setups, self.grid_error = [], ""
        if self.rl and roster.valid(self.slots):
            try:
                self.setups = roster.inspect_slots(self.root, self.slots)
            except Exception as exc:
                self.grid_error = str(exc)

    def change_slot(self, index, slot):
        first = next((s for s in self.slots if s), None)
        if slot == "remove":
            self.slots.pop(index)
        elif index == len(self.slots):
            if index >= 4 or slot is None and None in self.slots:
                return
            self.slots.append(slot)
        else:
            self.slots[index] = slot
        if first != next((s for s in self.slots if s), None):
            self.suggest_track()
        self.check_grid()

    def sync_track(self):
        name = self.current_run()
        if name != self.track_source:
            self.track_source = name
            track = self.metadata[name][0] if name else None
            self.form["demo_track"] = self.form["resume_track"] = track if track in TRACKS else "technical"

    def paths(self):
        return [p for files in self.models.values() for p in files]

    def navigate(self, page):
        if self.loading or self.job and not self.job.done:
            return
        self.form.update(self.settings)
        self.page = page
        self.pad_next = 0
        self.focus = self.popup = None
        self.slider = self.dragging = None
        self.error = self.detail = ""
        if self.job:
            self.job = None
            self.form["name"] = self.new_name()
        self.refresh()

    def save(self):
        data = {k: self.form[k] for k in self.settings}
        if not data["runs"].strip() or not Path(data["runs"]).expanduser().is_absolute():
            self.error = "folder_error"
            return
        root = Path(data["runs"]).expanduser().resolve()
        if root.exists() and not root.is_dir():
            self.error = "folder_error"
            return
        data["runs"] = str(root)
        preferences.save(data)
        if data["runs"] != self.settings["runs"]:
            self.source = None
            self.slots.clear()
        self.settings = data
        self.navigate("train")

    def change_language(self, code):
        self.form["language"] = code
        if self.page != "settings":
            self.settings["language"] = code
            preferences.save(self.settings)

    def launch(self):
        if self.job or self.loading:
            return
        f = self.form
        self.error = self.detail = ""
        if self.page == "drive":
            self.session()
            return
        if not self.rl:
            self.error = "rl"
            return
        if self.page == "practice":
            if self.setups:
                self.loading = self.executor.submit(roster.load_grid, self.root, tuple(self.slots),
                                                    f["practice_track"], tuple(self.setups))
            else:
                self.error, self.detail = "grid_error", self.grid_error
            return
        if self.page == "demo" or self.resume:
            if not self.source or not any(self.source in files for files in catalog(self.root)[0].values()):
                self.error, self.detail = "missing", str(self.source or "")
                return
            if self.page == "demo":
                self.loading = self.executor.submit(
                    load_demo, self.source, float(f["speed"]), f["demo_track"]
                )
                return
        try:
            source = self.source if self.resume else None
            args = arguments(self.root, f["name"], f["steps"], f["device"], source)
            if source:
                from racing.train.config import resume_config

                self.form["origin"] = str(source.relative_to(self.root))
                resume_config(source)
                self.form["train_track"] = f["resume_track"]
            else:
                self.form["train_track"] = f["new_track"]
            args.extend(["--track", self.form["train_track"]])
            self.job = Job(self.root / f["name"], args)
            self.metric = 0
            self.recent = False
        except ValueError as exc:
            self.error = str(exc) if str(exc) in LABELS else "incompatible"

    def session(self, demo=None):
        from racing.render.__main__ import drive, parse_args

        size = pygame.display.get_window_size()
        language.activate()
        pygame.key.set_repeat()
        try:
            period = self.form["time_of_day"]
            practice = self.page == "practice"
            track = self.form["practice_track" if practice else "track"]
            args = parse_args(["--track", track, "--size", self.form["size"],
                               "--time-of-day", period])
            screen = pygame.display.set_mode(args.size, pygame.RESIZABLE)
            if period != self.settings["time_of_day"]:
                preferences.save({"time_of_day": period})
                self.settings["time_of_day"] = period
            if practice:
                from racing.render.practice import drive_grid

                args.practice_gl, self.practice_gl = self.practice_gl, False
                drive_grid(screen, args, dpi.ui_scale(), self.form["fullscreen"], demo, self.slots, self.setups)
            elif demo:
                watch, options, run = demo
                options.time_of_day = period
                watch.watch(screen, options, run, dpi.ui_scale(), self.form["fullscreen"], True)
            else:
                drive(screen, args, dpi.ui_scale(), self.form["fullscreen"])
        except (pygame.error, OSError, ValueError, RuntimeError):
            self.error = "video"
        finally:
            pygame.display.set_mode(size, pygame.RESIZABLE)
            pygame.display.set_caption("ApexRL")
            pygame.event.clear([pygame.MOUSEBUTTONDOWN, pygame.KEYDOWN, pygame.TEXTINPUT])
            self.buttons.clear()
            pygame.key.set_repeat(350, 40)

    def tick(self):
        if self.job and not self.job.done:
            self.job.poll()
            if self.job.done:
                self.confirm = False
                if self.job.result:
                    self.source = self.job.result
                self.refresh()
        if self.loading and self.loading.done():
            future, self.loading = self.loading, None
            try:
                demo = future.result()
            except Exception as exc:
                if self.page == "practice":
                    self.error, self.detail = "grid_error", str(exc)
                else:
                    self.error, self.detail = "incompatible", str(self.source)
            else:
                self.session(demo)

    def close(self):
        if self.job and not self.job.done:
            if not self.job.stopping:
                self.confirm = True
        else:
            self.active = False

    def stop(self):
        self.confirm = False
        self.job.stop()

    def field(self, y, key, values=None, label=None):
        self.text(self.tr(label or key), 68, y + 21, width=229)
        value = self.form[key]
        caption = str(value)
        if values:
            width = 444 // len(values)
            for i, option in enumerate(values):
                text = self.tr(option) if option in LABELS else option + ("×" if key == "speed" else "")
                self.button(
                    (300 + i * width, y, width - 4, 42),
                    text,
                    lambda v=option: self.pick(key, v),
                    option == value,
                )
        else:
            rect = pygame.Rect(300, y, 440, 42)
            editing = self.focus == key
            self.box(rect, "#273540" if editing and self.selected else BG, BLUE if editing else EDGE)
            self.text(caption + ("│" if editing else ""), 316, y + 21, width=410)
            self.buttons.append((rect, lambda: self.edit(key)))

    def edit(self, key):
        self.focus, self.selected = key, True

    def choose(self, key, values):
        self.popup, self.offset = (key, list(values)), 0
        self.menu_y = (322 if self.page == "train" else 340) + 46 + (52 if key == "model" else 0)
        if key in ("run", "model"):
            selected = self.current_run() if key == "run" else self.source
            if selected in self.popup[1]:
                self.scroll(self.popup[1].index(selected) - 3)

    def pick(self, key, value):
        self.popup = None
        if self.page == "practice" and key in ("run", "model"):
            old = self.slots[self.slot_index]
            slot = roster.Slot(value, self.models[value][0]) if key == "run" else roster.Slot(old.run, value)
            self.change_slot(self.slot_index, slot)
        elif key == "model":
            self.source = value
        elif key == "log":
            return
        elif key == "run":
            self.source = self.models[value][0]
            self.sync_track()
        else:
            self.form[key] = value

    def current_run(self):
        return next((name for name, paths in self.models.items() if self.source in paths), None)

    def selector(self, y):
        t = self.tr
        if not self.models:
            self.text(t("empty"), 68, y + 26, color=DIM)
            return
        run = self.current_run()
        self.text(t("run"), 68, y + 21)
        self.selection("run", run or t("select"), y, self.models)
        if run:
            self.text(t("model"), 68, y + 73)
            self.selection("model", self.source.name, y + 52, self.models[run])
            track, stamp = self.metadata[run]
            self.text(t("trained"), 829, 601, 16, DIM)
            self.text(t(track) if track in TRACKS else "—", 1020, 601, 16, BLUE)
            self.text(t("updated"), 829, 630, 16, DIM)
            self.text(self.date_label(stamp), 1020, 630, 16)

    def switch(self, y, key="fullscreen", x=300):
        on = self.form[key]
        rect = pygame.Rect(x, y + 4, 64, 34)
        self.box(rect, RED if on else "#3b3d43", TEXT if rect.collidepoint(self.mouse) else None, 17)
        pygame.draw.circle(self.canvas, TEXT, (rect.left + (47 if on else 17), rect.centery), 12)
        self.buttons.append((rect, lambda: self.pick(key, not on)))

    def volume_slider(self, key, y):
        value = self.form[key]
        x = SLIDER_X + round(SLIDER_WIDTH * value / 100)
        hit = pygame.Rect(SLIDER_X - 12, y - 18, SLIDER_WIDTH + 24, 36)
        active = self.slider == key or hit.collidepoint(self.mouse)
        self.text(self.tr(key), 829, y, width=106)
        self.box((SLIDER_X, y - 3, SLIDER_WIDTH, 6), EDGE, None, 3)
        if value:
            self.box((SLIDER_X, y - 3, x - SLIDER_X, 6), RED, None, 3)
        if active:
            pygame.draw.circle(self.canvas, BLUE, (x, y), 12, 2)
        pygame.draw.circle(self.canvas, TEXT, (x, y), 8)
        self.text(f"{value}%", 1197, y, color=BLUE if active else TEXT, center=True)
        self.buttons.append((hit, lambda: self.start_drag(key)))

    def start_drag(self, key):
        self.slider = self.dragging = key
        self.drag_volume()

    def drag_volume(self):
        value = round((self.mouse[0] - SLIDER_X) * 100 / SLIDER_WIDTH)
        self.form[self.dragging] = max(0, min(100, value))

    def pad_status(self):
        from racing.render.devices import gamepad_connected

        now = pygame.time.get_ticks()
        if now >= self.pad_next:
            self.pad_online = gamepad_connected()
            self.pad_next = now + 500
        color = "#79deb1" if self.pad_online else DIM
        x, y = 392, 641
        pygame.draw.lines(
            self.canvas,
            color,
            True,
            [
                (x, y + 8),
                (x + 4, y - 8),
                (x + 9, y - 11),
                (x + 30, y - 11),
                (x + 35, y - 8),
                (x + 39, y + 8),
                (x + 35, y + 12),
                (x + 26, y + 5),
                (x + 13, y + 5),
                (x + 4, y + 12),
            ],
            2,
        )
        pygame.draw.line(self.canvas, color, (x + 6, y - 2), (x + 14, y - 2), 2)
        pygame.draw.line(self.canvas, color, (x + 10, y - 6), (x + 10, y + 2), 2)
        for dx, dy in ((27, 0), (31, -5)):
            pygame.draw.circle(self.canvas, color, (x + dx, y + dy), 2)
        pygame.draw.circle(self.canvas, color, (x + 60, y), 4)
        self.text(self.tr("connected" if self.pad_online else "disconnected"), x + 74, y, 18, color)

    def controls(self):
        en = self.form["language"] == "en"
        self.title(823, 281, self.tr("controls"))
        self.text(self.tr("keyboard"), 1040, 315, 15, DIM, center=True)
        self.text(self.tr("pad"), 1171, 315, 15, DIM, center=True)
        for i, (ru, eng, keys, pad) in enumerate(CONTROLS):
            y = 344 + i * 27
            if i % 2 == 0:
                self.box((811, y - 14, 426, 28), "#1e2024", None, 3)
            self.text(eng if en else ru, 824, y, 16, width=157)
            self.text(keys, 1040, y, 16, TEXT, True, 116, True)
            self.text(
                pad[en] if isinstance(pad, tuple) else pad,
                1171,
                y,
                16,
                BLUE if pad != "—" else DIM,
                width=124,
                center=True,
            )

    def date_label(self, stamp):
        return datetime.fromtimestamp(stamp).strftime(
            "%d.%m.%Y   %H:%M" if self.form["language"] == "ru" else "%Y-%m-%d   %H:%M"
        )

    def selection(self, key, value, y, options):
        rect = pygame.Rect(300, y, 440, 42)
        self.box(
            rect,
            BG,
            BLUE if rect.collidepoint(self.mouse) or self.popup and self.popup[0] == key else EDGE,
            6,
        )
        self.text(value, 316, y + 21, 17, width=380)
        pygame.draw.lines(self.canvas, DIM, False, [(710, y + 18), (716, y + 24), (722, y + 18)], 2)
        self.buttons.append((rect, lambda: self.choose(key, options)))

    def list_panel(self):
        key, values = self.popup
        log = key == "log"
        rows = 10 if log else 7
        top = 120 if log else self.menu_y
        x = 105 if log else 300
        width = 1070 if log else 760
        count = min(len(values), rows)
        height = 54 + count * 42 + (45 if len(values) > rows else 0)
        top = min(top, HEIGHT - height - 15)
        panel = pygame.Rect(x, top, width, height)
        self.box(panel.inflate(8, 8), "#090a0d", None, 10)
        self.box(panel, "#202227", "#535761", 8)
        self.text(self.tr(key), x + 18, top + 24, 16, DIM, True)
        if not log:
            if key == "run":
                self.text(self.tr("trained"), x + 391, top + 24, 15, DIM)
            self.text(self.tr("updated"), x + 547, top + 24, 15, DIM)
        self.button((panel.right - 40, top + 6, 32, 32), "×", lambda: setattr(self, "popup", None))
        for i, value in enumerate(values[self.offset : self.offset + rows]):
            r = pygame.Rect(x + 7, top + 46 + i * 42, width - 14, 40)
            selected = not log and (value == self.source or self.source in self.models.get(value, ()))
            if self.page == "practice" and not log:
                slot = self.slots[self.slot_index]
                selected = value in (slot.path, slot.run)
            if selected or r.collidepoint(self.mouse):
                self.box(r, "#34373d", None, 4)
            if selected:
                pygame.draw.rect(self.canvas, RED, (r.left, r.top + 5, 3, 30))
            self.text(
                value.name if isinstance(value, Path) else value,
                x + 18,
                r.centery,
                16,
                TEXT,
                selected,
                width=width - 40 if log else 355,
            )
            if not log:
                stamp = self.metadata[value]
                if key == "run":
                    track, stamp = stamp
                    self.text(self.tr(track) if track in TRACKS else "—", x + 391, r.centery, 16, DIM)
                self.text(self.date_label(stamp), x + 547, r.centery, 16, BLUE if selected else DIM)
                self.buttons.append((r, lambda v=value: self.pick(key, v)))
        if len(values) > rows:
            self.text(
                f"{self.offset + 1} – {self.offset + count}   /   {len(values)}",
                x + 19,
                panel.bottom - 24,
                15,
                DIM,
            )
            for i, delta in enumerate((-rows, rows)):
                self.button(
                    (panel.right - 119 + i * 56, panel.bottom - 40, 50, 31),
                    "‹" if i == 0 else "›",
                    lambda d=delta: self.scroll(d),
                )
        self.buttons.append((panel, lambda: None))
        self.buttons.append((self.canvas.get_rect(), lambda: setattr(self, "popup", None)))

    def header(self):
        t = self.tr
        if self.logo:
            self.canvas.blit(self.logo, (26, 10))
        self.text("ApexRL", 83, 34, 24, bold=True)
        for key, x, w in (
            ("train", 198, 122),
            ("demo", 325, 142),
            ("drive", 472, 192),
            ("practice", 669, 213),
            ("settings", 887, 133),
        ):
            self.text(t(key), x + w // 2, 34, 18, TEXT if key == self.page else DIM, True, w, True)
            if self.page == key:
                pygame.draw.line(self.canvas, RED, (x, 63), (x + w, 63), 4)
            self.buttons.append((pygame.Rect(x, 0, w, 64), lambda k=key: self.navigate(k)))
        self.text(f"v{__version__}", 1032, 34, 15, DIM, width=82)
        for x, code in ((1124, "ru"), (1188, "en")):
            self.button(
                (x, 16, 58, 36),
                code.upper(),
                lambda c=code: self.change_language(c),
                self.form["language"] == code,
            )
        self.box((30, 78, 1220, 146), "#101318")
        if self.banner:
            self.canvas.blit(self.banner, (389, 78))
        self.text(t("header" if self.page == "train" else self.page), 56, 106, 15, DIM)
        self.text(
            self.form["name"] if self.job else t("title" if self.page == "train" else self.page),
            56,
            144,
            31,
            bold=True,
            width=405,
        )
        if self.job:
            state = self.job.state
            step, goal = state["step"], int(self.form["steps"])
            phase = self.job.error or (
                "waiting" if self.job.stopping and not self.job.done else state["phase"]
            )
            self.text(t(phase), 56, 181, 16, "#ff9292" if self.job.error else "#79deb1", width=200)
            self.text(f"{step:,} / {goal:,}   {min(100, step * 100 / goal):.0f}%", 260, 181, 15, width=260)
            self.box((56, 202, 430, 5), EDGE, None)
            self.box((56, 202, int(430 * min(1, step / goal)), 5), RED, None)
        else:
            subtitle = (
                "PPO    /    ApexRL"
                if self.page == "train"
                else self.tr(self.form["track"])
                if self.page == "drive"
                else "ApexRL"
            )
            self.text(t("loading") if self.loading else subtitle, 56, 191, 16, DIM)

    def slot_menu(self, i, key):
        self.slot_index = i
        slot = self.slots[i]
        self.choose(key, self.models if key == "run" else self.models.get(slot.run, ()))
        self.menu_y = 320 + i * 54
        selected = slot.run if key == "run" else slot.path
        self.offset = 0
        if selected in self.popup[1]:
            self.scroll(self.popup[1].index(selected) - 3)

    def practice_form(self):
        from racing.render.draw import PRACTICE_COLORS

        t = self.tr
        self.title(829, 282, t("grid_setup"))
        self.button((829, 607, 172, 39), t("refresh"), self.refresh)
        self.text(t("trust"), 829, 678, 16, DIM, width=395)
        if not self.rl:
            self.title(65, 305, t("rl"))
            self.text('python -m pip install -e ".[rl]"', 65, 372, 22, BLUE)
            self.button((65, 440, 285, 46), t("drive"), lambda: self.navigate("drive"))
            return
        if not self.models:
            self.text(t("empty"), 65, 311, color=BLUE)
            self.button((65, 370, 285, 46), t("train"), lambda: self.navigate("train"))
            return
        for i, slot in enumerate(self.slots):
            y = 269 + 54 * i
            self.text(str(i+1), 66, y+20, 20, PRACTICE_COLORS[i], True)
            if slot is None:
                self.text(t("driver"), 112, y+20)
            else:
                self.button((100, y, 315, 41), slot.run, lambda j=i: self.slot_menu(j, "run"))
                self.button((425, y, 253, 41), slot.path.name, lambda j=i: self.slot_menu(j, "model"))
            self.button((692, y, 47, 41), "×", lambda j=i: self.change_slot(j, "remove"))
        n = len(self.slots)
        if n < 4:
            y = 269 + n * 54
            self.button((100, y, 180, 41), t("add_agent"), lambda: self.change_slot(n, self.default_agent()))
            if None not in self.slots:
                self.button((290, y, 180, 41), t("add_driver"), lambda: self.change_slot(n, None))
        self.field(493, "practice_track", TRACKS, label="track")
        self.field(547, "time_of_day", preferences.TIMES)
        self.text(t("size"), 68, 619, color=DIM)
        self.text(self.form["size"], 300, 619)
        self.text(t("grid_help"), 68, 709, 16, DIM)
        self.button((66, 646, 280, 50), t("grid_start"), self.launch if self.setups else None, primary=True)
        self.button((358, 646, 380, 50), t("practice_gl") + ("  [x]" if self.practice_gl else "  [ ]"),
                    lambda: setattr(self, "practice_gl", not self.practice_gl), selected=self.practice_gl)
        if self.grid_error and not self.error:
            self.text(self.grid_error, 65, 747, 17, "#ff9999", width=1170)
        diff = roster.differences(self.setups, self.form["practice_track"])
        if diff:
            self.text(t("grid_diff"), 829, 322, 17, "#ffb976", True)
        for i, setup in enumerate(self.setups):
            if setup:
                y = 362 + 59 * i
                self.text(f"{i+1}   {t(setup.track)}   ·   brake_gain {setup.cfg.brake_gain:g}",
                          829, y, 17, PRACTICE_COLORS[i], True, 395)
                extra = "  ".join(f"{key} {getattr(setup.cfg, key):g}" for key in diff
                                 if key not in ("track", "brake_gain"))
                self.text(extra, 829, y+23, 15, DIM, width=395)

    def forms(self):
        t = self.tr
        self.box((30, 246, 750, 476))
        self.box((798, 246, 452, 476))
        if self.page == "practice":
            self.practice_form()
            return
        if self.page == "drive":
            self.controls()
        else:
            self.title(829, 285, t("details"))
            self.text(t("runs"), 829, 336, color=DIM)
            self.text(str(self.root), 829, 367, width=395)
            self.text(f"{t('models')}   ·   {len(self.paths())}", 829, 414, 20, bold=True)
            self.button((829, 450, 170, 40), t("refresh"), self.refresh)
            if self.broken:
                self.text(t("broken"), 829, 533, color="#ff9d88", width=395)
                self.text(", ".join(self.broken), 829, 565, width=395)
        if self.page in ("train", "demo"):
            self.text(t("trust"), 829, 672, 16, DIM, width=395)
            if not self.models:
                self.text(t("empty"), 829, 615, 16, BLUE, width=395)
            if not self.rl:
                self.title(65, 305, t("rl"))
                self.text('python -m pip install -e ".[rl]"', 65, 372, 22, BLUE)
                self.button((65, 440, 285, 46), t("drive"), lambda: self.navigate("drive"))
                return
        if self.page == "train":
            for i, key in enumerate(("new", "resume")):
                self.button(
                    (64 + i * 260, 267, 245, 42),
                    t(key),
                    lambda v=i: setattr(self, "resume", bool(v)),
                    self.resume == i,
                )
            if self.resume:
                self.selector(322)
            self.field(
                426 if self.resume else 363,
                "resume_track" if self.resume else "new_track",
                TRACKS,
                label="track",
            )
            y = 478 if self.resume else 427
            self.field(y, "name")
            self.field(y + 52, "steps", label="extra" if self.resume else "steps")
            self.field(y + 104, "device", ("auto", "cpu", "cuda"))
            self.button(
                (66, 636, 300, 52),
                t("start"),
                self.launch if not self.resume or self.source else None,
                primary=True,
            )
        elif self.page == "demo":
            self.title(68, 291, t("demo"))
            self.text(t("demo_keys"), 68, 614, 16, DIM, width=680)
            self.selector(340)
            self.field(448, "demo_track", TRACKS, label="track")
            self.field(505, "speed", ("0.25", "0.5", "1", "2", "4", "8"))
            self.field(557, "time_of_day", preferences.TIMES)
            self.button((66, 640, 280, 52), t("watch"), self.launch if self.source else None, primary=True)
        else:
            self.title(68, 291, t(self.page))
            if self.page == "drive":
                self.field(344, "track", TRACKS)
                self.field(524, "time_of_day", preferences.TIMES)
                self.pad_status()
            else:
                self.field(344, "language", ("ru", "en"))
                self.field(524, "runs")
                if not getattr(pygame, "mixer", None):
                    self.text(t("no_audio"), 829, 626, color=DIM, width=395)
                else:
                    self.text(t("engine_enabled"), 829, 603, bold=True)
                    self.switch(582, "engine_enabled", 1150)
                    for key, y in zip(VOLUMES, (647, 689)):
                        self.volume_slider(key, y)
            if self.page == "settings":
                self.field(404, "size", preferences.SIZES)
            else:
                self.text(t("size"), 68, 425, color=DIM)
                self.text(self.form["size"], 300, 425)
            self.text(t("fullscreen"), 68, 485)
            self.switch(464)
            if self.page == "drive":
                self.button((68, 614, 280, 52), t("go"), self.launch, primary=True)
            else:
                self.button((68, 614, 240, 52), t("save"), self.save, primary=True)
                self.button((324, 614, 190, 52), t("cancel"), lambda: self.navigate("train"))

    def history_lines(self):
        return [
            f"{self.tr(phase)}   /   {self.tr('steps')}   {step:,}"
            for phase, step in reversed(self.job.history)
        ]

    def monitor(self):
        job, t = self.job, self.tr
        for i, key in enumerate(METRICS):
            rect = pygame.Rect(30 + 308 * i, 242, 296, 88)
            self.box(rect, "#25191c" if i == self.metric else PANEL, RED if i == self.metric else EDGE)
            self.text(t(key), rect.x + 16, 265, 16, DIM)
            data = job.metrics[i]
            value = "—" if not data else (f"{data[-1][1]:.1%}" if i >= 2 else f"{data[-1][1]:.2f}")
            self.text(value, rect.x + 16, 300, 23, bold=True, width=143)
            self.chart(data[-70:], (rect.x + 167, 283, 108, 32))
            self.buttons.append((rect, lambda j=i: setattr(self, "metric", j)))
        self.box((30, 346, 861, 285))
        self.title(55, 377, t(METRICS[self.metric]))
        self.text(TAGS[self.metric], 55, 404, 14, DIM)
        for i, key in enumerate(("all", "recent")):
            self.button(
                (526 + 174 * i, 362, 163, 36),
                t(key),
                lambda v=i: setattr(self, "recent", bool(v)),
                self.recent == i,
            )
        data = job.metrics[self.metric]
        if self.recent:
            data = [(x, y) for x, y in data if x >= job.state["step"] - 160000]
        if data:
            self.chart(data, (121, 444, 703, 143), True)
        else:
            self.text(t("data"), 453, 510, 19, DIM, center=True)
        self.box((907, 346, 343, 285))
        self.title(928, 377, t("details"))
        for i, (k, v) in enumerate(
            (
                ("algo", "PPO"),
                ("device", job.state.get("device", self.form["device"]).upper()),
                ("track", t(self.form.get("train_track", "technical"))),
                ("steps", job.state["step"]),
            )
        ):
            self.text(t(k), 928, 422 + 34 * i, 16, DIM)
            self.text(v, 1070, 422 + 34 * i, 16, width=163)
        self.text(t("source") if self.resume else t("new"), 928, 571, 16, DIM)
        if self.resume:
            self.text(self.form["origin"], 928, 601, 15, width=300)
        self.box((30, 646, 1220, 136))
        self.title(55, 675, t("log"))
        if job.history:
            self.button((430, 659, 160, 36), t("all"), lambda: self.choose("log", self.history_lines()))
        for i, (phase, step) in enumerate(list(job.history)[-2:]):
            self.text(f"{t(phase)}   /   {t('steps')}   {step:,}", 55, 707 + i * 23, 15, DIM)
        if job.done:
            if job.result:
                self.text(str(job.result), 55, 757, 16, BLUE, width=865)
            self.button((955, 668, 263, 40), t("back"), lambda: self.navigate("train"))
            if job.result:
                self.button((955, 722, 263, 40), t("open"), lambda: os.startfile(job.run))
            elif job.log:
                self.button(
                    (955, 722, 263, 40), t("diagnostics"), lambda: self.choose("log", list(job.log)[::-1])
                )
        else:
            self.button(
                (955, 694, 263, 48),
                t("waiting" if job.stopping else "stop"),
                None if job.stopping else self.stop,
                primary=True,
            )

    def draw(self):
        self.canvas.fill(BG)
        self.buttons.clear()
        self.header()
        if self.job:
            self.monitor()
        else:
            self.forms()
        if self.error:
            self.text(self.tr(self.error) + "   " + self.detail, 42, 747, 17, "#ff9999", width=1188)
        if self.loading:
            self.buttons.clear()
        if self.job and self.job.done and self.job.error:
            self.text(self.tr(self.job.error), 55, 758, 16, "#ff9999", width=865)
        if self.confirm or self.popup:
            self.buttons.clear()
            if self.confirm or self.popup[0] == "log":
                shade = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                shade.fill((0, 0, 0, 164))
                self.canvas.blit(shade, (0, 0))
            if self.confirm:
                self.box((320, 292, 640, 210))
                self.title(355, 345, self.tr("confirm"))
                self.button((355, 408, 300, 52), self.tr("stop"), self.stop, primary=True)
                self.button((685, 408, 240, 52), self.tr("cancel"), lambda: setattr(self, "confirm", False))
            else:
                self.list_panel()

    def scroll(self, delta):
        if self.popup:
            rows = 10 if self.popup[0] == "log" else 7
            self.offset = min(max(0, len(self.popup[1]) - rows), max(0, self.offset + delta))

    def event(self, event):
        if event.type == pygame.QUIT:
            self.close()
        elif event.type == pygame.WINDOWFOCUSLOST:
            self.slider = self.dragging = None
        elif self.dragging and event.type == pygame.MOUSEMOTION:
            self.drag_volume()
        elif self.dragging and event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.drag_volume()
            self.dragging = None
        elif event.type == pygame.MOUSEWHEEL:
            self.scroll(-event.y)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.slider = self.dragging = None
            self.focus = None
            self.error = self.detail = ""
            for rect, action in self.buttons:
                if rect.collidepoint(self.mouse):
                    action()
                    self.buttons.clear()
                    break
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                self.popup = self.focus = None
                self.slider = self.dragging = None
                self.confirm = False
            elif (event.key == pygame.K_TAB and self.page == "settings" and not self.popup
                  and getattr(pygame, "mixer", None)):
                self.focus = self.dragging = None
                self.slider = VOLUMES[1] if self.slider == VOLUMES[0] else VOLUMES[0]
            elif self.slider and event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                step = 1 if event.key == pygame.K_RIGHT else -1
                self.form[self.slider] = max(0, min(100, self.form[self.slider] + step))
            elif self.focus and event.key == pygame.K_a and event.mod & pygame.KMOD_CTRL:
                self.selected = True
            elif self.focus and event.key == pygame.K_BACKSPACE:
                self.form[self.focus] = "" if self.selected else self.form[self.focus][:-1]
                self.selected = False
            elif event.key == pygame.K_RETURN:
                self.focus = None
        elif event.type == pygame.TEXTINPUT and self.focus:
            value = "" if self.selected else self.form[self.focus]
            self.form[self.focus] = (value + event.text)[:512]
            self.selected = False

    def loop(self):
        clock = pygame.time.Clock()
        pygame.key.set_repeat(350, 40)
        try:
            while self.active:
                self.tick()
                screen = pygame.display.get_surface()
                w, h = screen.get_size()
                for event in pygame.event.get():
                    if hasattr(event, "pos"):
                        self.mouse = (event.pos[0] * WIDTH // max(1, w), event.pos[1] * HEIGHT // max(1, h))
                    try:
                        self.event(event)
                    except (OSError, ValueError, RuntimeError):
                        self.error = "folder_error"
                self.draw()
                pygame.transform.smoothscale(self.canvas, screen.get_size(), screen)
                pygame.display.flip()
                clock.tick(30)
        finally:
            self.executor.shutdown(wait=False, cancel_futures=True)


def main():
    dpi.enable_dpi_awareness()
    pygame.display.init()
    pygame.font.init()
    try:
        set_app_icon()
        w, h = pygame.display.get_desktop_sizes()[0]
        scale = min(1.0, w * 0.95 / WIDTH, h * 0.88 / HEIGHT)
        pygame.display.set_mode((int(WIDTH * scale), int(HEIGHT * scale)), pygame.RESIZABLE)
        pygame.display.set_caption("ApexRL")
        Launcher().loop()
    finally:
        face.cache_clear()
        pygame.quit()

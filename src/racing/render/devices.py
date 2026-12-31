"""Input devices: pygame events -> continuous command and one-shot actions (design D8 of add-render).

The gamepad is read through SDL GameController (``pygame._sdl2.controller``): triggers are
0..32767 with 0 at rest, so a pad that has never moved gives no throttle. All access to
that semi-private API is concentrated here; without it the app runs keyboard-only and
warns. Pad state is built from events only, so the class is tested with synthetic events.
"""

from __future__ import annotations

import enum
import warnings
from dataclasses import dataclass

import pygame

from .config import DriveConfig
from .controls import kb_steer, pedal_ramp, stick_curve


class Action(enum.Enum):
    GEAR = "gear"
    RECOVER = "recover"
    RESTART = "restart"
    PAUSE = "pause"            # toggle
    PAUSE_ON = "pause_on"      # set (the active pad was disconnected)
    ZOOM_IN = "zoom_in"
    ZOOM_OUT = "zoom_out"
    LIGHTS = "lights"
    VIEW = "view"
    CAMERA = "camera"
    ASSIST = "assist"
    FULLSCREEN = "fullscreen"
    QUIT = "quit"


@dataclass(frozen=True)
class Command:
    """Continuous command of one frame: pedals in [0, 1], steering target x* in [-1, 1] (> 0 = left)."""

    throttle: float
    brake: float
    x_target: float


KEY_ACTIONS = {
    pygame.K_r: Action.GEAR,
    pygame.K_BACKSPACE: Action.RECOVER,
    pygame.K_RETURN: Action.RESTART,
    pygame.K_KP_ENTER: Action.RESTART,
    pygame.K_ESCAPE: Action.PAUSE,
    pygame.K_p: Action.PAUSE,
    pygame.K_PLUS: Action.ZOOM_IN,
    pygame.K_EQUALS: Action.ZOOM_IN,          # "+" without Shift on most layouts
    pygame.K_KP_PLUS: Action.ZOOM_IN,
    pygame.K_MINUS: Action.ZOOM_OUT,
    pygame.K_KP_MINUS: Action.ZOOM_OUT,
    pygame.K_F11: Action.FULLSCREEN,
    pygame.K_h: Action.LIGHTS,
    pygame.K_v: Action.VIEW,
    pygame.K_c: Action.CAMERA,
    pygame.K_TAB: Action.ASSIST,
}

BUTTON_ACTIONS = {
    pygame.CONTROLLER_BUTTON_Y: Action.GEAR,
    pygame.CONTROLLER_BUTTON_B: Action.RECOVER,
    pygame.CONTROLLER_BUTTON_BACK: Action.RESTART,
    pygame.CONTROLLER_BUTTON_START: Action.PAUSE,
    pygame.CONTROLLER_BUTTON_DPAD_UP: Action.ZOOM_IN,
    pygame.CONTROLLER_BUTTON_DPAD_DOWN: Action.ZOOM_OUT,
    pygame.CONTROLLER_BUTTON_LEFTSHOULDER: Action.CAMERA,
    pygame.CONTROLLER_BUTTON_RIGHTSHOULDER: Action.CAMERA,
    pygame.CONTROLLER_BUTTON_LEFTSTICK: Action.ASSIST,
}

THROTTLE_KEYS = (pygame.K_UP, pygame.K_w)
BRAKE_KEYS = (pygame.K_DOWN, pygame.K_s)
LEFT_KEYS = (pygame.K_LEFT, pygame.K_a)
RIGHT_KEYS = (pygame.K_RIGHT, pygame.K_d)

_AUTO = object()


def _load_controller_module():
    try:
        from importlib import import_module
        controller = import_module("pygame._sdl2.controller")
    except ImportError as exc:
        warnings.warn(
            f"pygame._sdl2.controller is unavailable ({exc}); gamepad disabled, keyboard only",
            RuntimeWarning, stacklevel=3,
        )
        return None
    return controller


def gamepad_connected():
    """Probe mapped controllers without opening or taking ownership of a device."""
    module = _load_controller_module()
    if module is None:
        return False
    try:
        if not module.get_init():
            module.init()
        return any(module.is_controller(i) for i in range(module.get_count()))
    except (pygame.error, AttributeError, OSError):
        return False


def _instance_id(ctrl) -> int:
    try:
        return int(ctrl.as_joystick().get_instance_id())
    except Exception:            # older pygame: the controller's own id
        return int(ctrl.id)


class InputDevices:
    """Gamepad (GameController, hotplug) and keyboard merged into one :class:`Command`.

    ``handle(events)`` updates the device state and returns the one-shot actions (from
    KEYDOWN / CONTROLLERBUTTONDOWN only, so holding never repeats). ``command(dt)``
    advances the keyboard ramps by dt (simulation time of the frame) and merges: pedals as
    the maximum of pad and keyboard, steering from the pad when its stick is outside the
    dead zone, otherwise from the keyboard.
    """

    def __init__(self, cfg: DriveConfig | None = None, use_pad: bool = True, controller=_AUTO) -> None:
        self.cfg = cfg if cfg is not None else DriveConfig()
        self.module = None
        if use_pad:
            self.module = _load_controller_module() if controller is _AUTO else controller
            if self.module is not None:
                try:
                    self.module.init()
                except Exception as exc:      # SDL without the game controller subsystem
                    warnings.warn(f"gamepad init failed ({exc}); keyboard only", RuntimeWarning, stacklevel=2)
                    self.module = None
        self.pads: dict[int, object] = {}
        self.axes: dict[int, dict[int, int]] = {}
        self.active: int | None = None
        self.keys: set[int] = set()
        self.assist_held: set[int] = set()
        self.kb_throttle = 0.0
        self.kb_brake = 0.0
        self.kb_x = 0.0

    # --- events ---
    def poll(self) -> list[Action]:
        return self.handle(pygame.event.get())

    def handle(self, events) -> list[Action]:
        actions: list[Action] = []
        for ev in events:
            t = ev.type
            if t == pygame.QUIT:
                actions.append(Action.QUIT)
            elif t == pygame.KEYDOWN:
                if ev.key in (pygame.K_h, pygame.K_TAB) and ev.key in self.keys:
                    continue
                self.keys.add(ev.key)
                if ev.key == pygame.K_q and getattr(ev, "mod", 0) & pygame.KMOD_CTRL:
                    actions.append(Action.QUIT)
                elif ev.key in KEY_ACTIONS:
                    actions.append(KEY_ACTIONS[ev.key])
            elif t == pygame.KEYUP:
                self.keys.discard(ev.key)
            elif t == pygame.WINDOWFOCUSLOST:
                self.assist_held.clear()
                self.keys.clear()                      # KEYUP of keys released outside the window never comes
            elif self.module is None:
                continue
            elif t == pygame.CONTROLLERDEVICEADDED:
                self._open(ev.device_index)
            elif t == pygame.CONTROLLERDEVICEREMOVED:
                if self._close(ev.instance_id):
                    actions.append(Action.PAUSE_ON)
            elif t == pygame.CONTROLLERAXISMOTION:
                if ev.instance_id in self.axes:
                    self.axes[ev.instance_id][ev.axis] = ev.value
            elif t == pygame.CONTROLLERBUTTONDOWN:
                if ev.instance_id in self.pads and ev.button in BUTTON_ACTIONS:
                    if BUTTON_ACTIONS[ev.button] == Action.ASSIST:
                        if ev.instance_id in self.assist_held:
                            continue
                        self.assist_held.add(ev.instance_id)
                    actions.append(BUTTON_ACTIONS[ev.button])
            elif t == pygame.CONTROLLERBUTTONUP and ev.button == pygame.CONTROLLER_BUTTON_LEFTSTICK:
                self.assist_held.discard(ev.instance_id)
        return actions

    def _open(self, device_index: int) -> None:
        try:
            ctrl = self.module.Controller(device_index)
        except Exception as exc:
            warnings.warn(f"cannot open gamepad {device_index}: {exc}", RuntimeWarning, stacklevel=3)
            return
        iid = _instance_id(ctrl)
        if iid not in self.pads:
            self.pads[iid] = ctrl
            self.axes[iid] = {}
        self.active = iid                              # the newest pad drives

    def _close(self, iid: int) -> bool:
        """Forget a pad; True if it was the active one (the session must pause)."""
        self.assist_held.discard(iid)
        ctrl = self.pads.pop(iid, None)
        self.axes.pop(iid, None)
        if ctrl is None:
            return False
        try:
            ctrl.quit()
        except Exception:
            pass
        if self.active != iid:
            return False
        self.active = next(reversed(self.pads), None)
        return True

    # --- command ---
    def _held(self, keys) -> bool:
        return any(k in self.keys for k in keys)

    def command(self, dt: float) -> Command:
        c = self.cfg
        self.kb_throttle = pedal_ramp(self.kb_throttle, self._held(THROTTLE_KEYS), dt, c)
        self.kb_brake = pedal_ramp(self.kb_brake, self._held(BRAKE_KEYS), dt, c)
        self.kb_x = kb_steer(self.kb_x, self._held(LEFT_KEYS), self._held(RIGHT_KEYS), dt, c)

        ax = self.axes.get(self.active, {}) if self.active is not None else {}
        pad_t = min(max(ax.get(pygame.CONTROLLER_AXIS_TRIGGERRIGHT, 0) / c.trigger_max, 0.0), 1.0)
        pad_b = min(max(ax.get(pygame.CONTROLLER_AXIS_TRIGGERLEFT, 0) / c.trigger_max, 0.0), 1.0)
        x = min(max(-ax.get(pygame.CONTROLLER_AXIS_LEFTX, 0) / c.stick_max, -1.0), 1.0)   # SDL: left < 0
        x_target = stick_curve(x, c) if abs(x) > c.deadzone else self.kb_x
        return Command(max(pad_t, self.kb_throttle), max(pad_b, self.kb_brake), x_target)

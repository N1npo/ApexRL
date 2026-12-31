"""pygame events -> command and one-shot actions, on synthetic events (spec manual-driving, design D8)."""

import sys

import pygame
import pytest

from racing.render.config import DriveConfig
from racing.render.devices import BUTTON_ACTIONS, KEY_ACTIONS, Action, InputDevices

CFG = DriveConfig()
E = pygame.event.Event


class FakeJoystick:
    def __init__(self, iid):
        self.iid = iid

    def get_instance_id(self):
        return self.iid


class FakeController:
    def __init__(self, index):
        self.index = index

    def as_joystick(self):
        return FakeJoystick(100 + self.index)

    def quit(self):
        pass


class FakeModule:
    Controller = FakeController

    @staticmethod
    def init():
        pass


def added(index=0):
    return E(pygame.CONTROLLERDEVICEADDED, device_index=index)


def removed(iid=100):
    return E(pygame.CONTROLLERDEVICEREMOVED, instance_id=iid)


def axis(a, value, iid=100):
    return E(pygame.CONTROLLERAXISMOTION, instance_id=iid, axis=a, value=value)


def key(k, down=True, mod=0):
    return E(pygame.KEYDOWN if down else pygame.KEYUP, key=k, mod=mod)


def button(b, iid=100):
    return E(pygame.CONTROLLERBUTTONDOWN, instance_id=iid, button=b)


@pytest.fixture
def dev():
    return InputDevices(CFG, use_pad=True, controller=FakeModule)


def test_assist_once_per_press(dev):
    tab = key(pygame.K_TAB)
    assert dev.handle([tab, tab]) == [Action.ASSIST]
    assert dev.handle([key(pygame.K_TAB, False), tab]) == [Action.ASSIST]
    stick = pygame.CONTROLLER_BUTTON_LEFTSTICK
    up = E(pygame.CONTROLLERBUTTONUP, instance_id=100, button=stick)
    assert dev.handle([added(), button(stick), button(stick)]) == [Action.ASSIST]
    assert dev.handle([up, button(stick)]) == [Action.ASSIST]


def test_pad_at_rest(dev):
    assert dev.handle([added()]) == []
    assert dev.active == 100
    c = dev.command(1 / 60)
    assert (c.throttle, c.brake, c.x_target) == (0.0, 0.0, 0.0)


def test_full_trigger(dev):
    dev.handle([added(), axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT, 32767)])
    c = dev.command(1 / 60)
    assert c.throttle == pytest.approx(1.0, abs=1e-3) and c.brake == 0.0
    dev.handle([axis(pygame.CONTROLLER_AXIS_TRIGGERLEFT, 16384)])
    assert dev.command(1 / 60).brake == pytest.approx(0.5, abs=1e-3)


def test_stick_left_is_positive(dev):
    dev.handle([added(), axis(pygame.CONTROLLER_AXIS_LEFTX, -32768)])
    assert dev.command(1 / 60).x_target == pytest.approx(1.0)
    dev.handle([axis(pygame.CONTROLLER_AXIS_LEFTX, 16000)])
    assert dev.command(1 / 60).x_target < 0.0


def test_pad_and_keyboard_combined(dev):
    dev.handle([added(), axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT, 9830), key(pygame.K_UP)])   # pad 0.3
    assert dev.command(0.03).throttle == pytest.approx(0.3, abs=1e-3)       # keyboard ramp 0.2 < 0.3
    assert dev.command(0.1).throttle == pytest.approx(0.8667, abs=1e-3)     # keyboard 0.8667 > 0.3
    # steering: stick inside the dead zone -> keyboard, outside -> pad
    dev.handle([axis(pygame.CONTROLLER_AXIS_LEFTX, -1000), key(pygame.K_LEFT)])
    assert dev.command(0.2).x_target == pytest.approx(0.5, abs=1e-9)
    dev.handle([axis(pygame.CONTROLLER_AXIS_LEFTX, 32767)])
    assert dev.command(0.0).x_target == pytest.approx(-1.0, abs=1e-4)


def test_unplug_active_pad_pauses(dev):
    dev.handle([added(), axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT, 32767)])
    assert dev.handle([removed(100)]) == [Action.PAUSE_ON]
    assert dev.active is None
    assert dev.command(1 / 60).throttle == 0.0
    assert dev.handle([removed(555)]) == []                                  # unknown pad: nothing


def test_hotplug_makes_pad_active(dev):
    dev.handle([key(pygame.K_LEFT)])
    assert dev.command(0.4).x_target == 1.0                                  # keyboard driving
    dev.handle([key(pygame.K_LEFT, down=False), added(1), axis(pygame.CONTROLLER_AXIS_LEFTX, 32767, iid=101)])
    assert dev.active == 101
    assert dev.command(0.0).x_target == pytest.approx(-1.0, abs=1e-4)


@pytest.mark.parametrize("k, action", sorted(KEY_ACTIONS.items()))
def test_key_actions_once(dev, k, action):
    assert dev.handle([key(k)]) == [action]
    for _ in range(5):                                                      # held: no new events
        assert dev.handle([]) == []
        dev.command(1 / 60)
    assert dev.handle([key(k, down=False)]) == []


@pytest.mark.parametrize("b, action", sorted(BUTTON_ACTIONS.items()))
def test_button_actions_once(dev, b, action):
    dev.handle([added()])
    assert dev.handle([button(b)]) == [action]
    assert dev.handle([]) == []
    assert dev.handle([E(pygame.CONTROLLERBUTTONUP, instance_id=100, button=b)]) == []


def test_layout():
    assert KEY_ACTIONS[pygame.K_v] == Action.VIEW
    assert KEY_ACTIONS[pygame.K_r] == Action.GEAR
    assert KEY_ACTIONS[pygame.K_BACKSPACE] == Action.RECOVER
    assert KEY_ACTIONS[pygame.K_RETURN] == Action.RESTART
    assert KEY_ACTIONS[pygame.K_ESCAPE] == KEY_ACTIONS[pygame.K_p] == Action.PAUSE
    assert KEY_ACTIONS[pygame.K_c] == Action.CAMERA and KEY_ACTIONS[pygame.K_TAB] == Action.ASSIST
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_Y] == Action.GEAR
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_B] == Action.RECOVER
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_BACK] == Action.RESTART
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_START] == Action.PAUSE
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_DPAD_UP] == Action.ZOOM_IN
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_DPAD_DOWN] == Action.ZOOM_OUT
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_LEFTSHOULDER] == Action.CAMERA
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_RIGHTSHOULDER] == Action.CAMERA
    assert BUTTON_ACTIONS[pygame.CONTROLLER_BUTTON_LEFTSTICK] == Action.ASSIST


def test_quit(dev):
    assert dev.handle([E(pygame.QUIT)]) == [Action.QUIT]
    assert dev.handle([key(pygame.K_q, mod=pygame.KMOD_LCTRL)]) == [Action.QUIT]
    assert dev.handle([key(pygame.K_q)]) == []


def test_no_pad_ignores_controllers():
    dev = InputDevices(CFG, use_pad=False, controller=FakeModule)
    dev.handle([added(), axis(pygame.CONTROLLER_AXIS_TRIGGERRIGHT, 32767)])
    assert dev.active is None and dev.command(1 / 60).throttle == 0.0


def test_controller_module_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "pygame._sdl2.controller", None)
    with pytest.warns(RuntimeWarning, match="keyboard only"):
        dev = InputDevices(CFG, use_pad=True)
    dev.handle([added(), key(pygame.K_UP)])
    assert dev.active is None
    assert dev.command(0.15).throttle == pytest.approx(1.0)

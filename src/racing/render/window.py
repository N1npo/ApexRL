"""Display mode changes shared by the two interactive clients."""

import sys
import warnings
from pathlib import Path

import pygame


def set_app_icon():
    """Set the SDL icon before the first window is created."""
    if sys.platform == "win32":
        # Separate the SDL window from the Python taskbar group.
        import ctypes
        result = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ApexRL.Desktop")
        if result:
            warnings.warn(f"Could not set ApexRL taskbar identity: {result}", RuntimeWarning)
    try:
        image = pygame.image.load(Path(__file__).with_name("assets") / "apexrl.png")
        pygame.display.set_icon(pygame.transform.smoothscale(image, (64, 64)))
    except (OSError, pygame.error) as exc:
        warnings.warn(f"Could not load ApexRL icon: {exc}", RuntimeWarning)


def enter_fullscreen(client):
    client.surface = client.window.toggle(client.surface)
    if client.window.windowed_size is None:
        raise pygame.error("fullscreen")


class Window:
    def __init__(self):
        self.windowed_size = None

    def toggle(self, surface):
        if surface is not pygame.display.get_surface():
            return surface
        # SDL may resize the same surface object in place. Save the dimensions first.
        size = surface.get_size()
        try:
            if self.windowed_size is None:
                screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                self.windowed_size = size
            else:
                screen = pygame.display.set_mode(self.windowed_size, pygame.RESIZABLE)
                self.windowed_size = None
            return screen
        except pygame.error as exc:
            warnings.warn(f"Cannot switch display mode: {exc}", RuntimeWarning, stacklevel=2)
            return pygame.display.get_surface() or surface

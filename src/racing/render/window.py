"""Display mode changes shared by the two interactive clients."""

import warnings

import pygame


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

"""One-way switch to a software display. Never owns the race or its clock."""

import logging

import pygame

from . import language
from .practice import Software

SIZE = (1600, 900)


def explain(viewer, reason):
    if reason == "mode":
        detail = "режим окна или вида" if language.russian else "unsupported display or view"
    elif isinstance(reason, ImportError):
        detail = "нет зависимости" if language.russian else "missing dependency"
    else:
        detail = "ошибка OpenGL" if language.russian else "OpenGL unavailable"
    viewer.notice = f"CPU · {detail}"
    logging.getLogger(__name__).warning("Practice CPU fallback: %s", reason)


def recover(viewer, reason, size=None):
    explain(viewer, reason)
    try:
        size = size or (pygame.display.get_window_size() if pygame.display.get_surface() else SIZE)
        viewer.bind(pygame.display.set_mode(size, pygame.RESIZABLE))
    except pygame.error:
        logging.getLogger(__name__).exception("Cannot restore Practice display")
        raise


def open_output(viewer, fullscreen, mode):
    layout = viewer.dashboard.layout
    if (
        fullscreen
        or viewer.dashboard.track_name != "TECHNICAL"
        or not viewer.art.forest
        or not viewer.gt3
        or viewer.surface.get_size() != SIZE
        or not layout
        or layout.world != pygame.Rect(0, 39, 1224, 629)
        or not 2 <= len(viewer.names) <= 4
    ):
        explain(viewer, "mode")
        return Software()

    output = None
    try:
        from .practice_gl import Hardware

        output = Hardware()
        mode(SIZE, pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
        viewer.bind(pygame.Surface(SIZE, pygame.SRCALPHA))
        viewer.notice = "OpenGL"
        output.prepare(viewer)
        return output
    except (ImportError, OSError, pygame.error, RuntimeError, ValueError, MemoryError) as error:
        if output is None:
            explain(viewer, error)
        else:
            output.close()
            recover(viewer, error)
        return Software()

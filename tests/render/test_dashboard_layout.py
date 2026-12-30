from dataclasses import replace
from itertools import combinations

import pygame
import pytest

from racing.render.dashboard_layout import GREEN, INK, RED, WHITE, DashboardChrome, layout
from racing.render.hud import NO_TIME, HudModel
from racing.render.dashboard_layout import _slash_image

HUD = HudModel("107 km/h", "D", 0, 0, 0, "LAP 1", "OUT LAP", NO_TIME, False,
               NO_TIME, None, None, (), "ASSIST ON", "FPS 60", "RT x1.00")


@pytest.mark.parametrize("height,width", [(15, 3), (19, 4), (74, 3), (92, 4)])
def test_slash_edges_and_weight(height, width):
    alpha = pygame.surfarray.array_alpha(_slash_image(height, width, RED))
    assert ((alpha > 0) & (alpha < 255)).any()
    assert (alpha.sum(axis=0) == 255 * (width + 1)).all()


@pytest.mark.parametrize("size", [(320, 240), (400, 300), (999, 600), (1000, 599)])
def test_compact(size):
    assert layout(size, 1) is None


@pytest.mark.parametrize("size", [(1000, 600), (1280, 720), (1600, 900)])
@pytest.mark.parametrize("scale", [1, 1.25, 1.5])
def test_bounds_and_chrome(size, scale):
    bounds = layout(size, scale)
    w, h = size
    world = bounds.world
    strip = bounds.telemetry
    assert world.bottom == strip.top == bounds.force.top - bounds.heading
    assert world.left == strip.left == 0 and world.w == strip.w
    assert world.union(strip) == pygame.Rect(0, round(h * .043), w - round(w * .235), h - round(h * .043))
    panels = (bounds.track, bounds.tyres, bounds.inputs, bounds.force)
    screen = pygame.Surface(size)
    for a, b in combinations((world, strip, *panels), 2):
        assert not a.colliderect(b)
    y = world.top
    for rect, fraction in zip(panels, (.19, .25, .29, None)):
        assert screen.get_rect().contains(rect) and rect.w * rect.h > 0
        assert rect.top == y + bounds.heading
        assert rect.bottom == (y + round((h - world.top) * fraction) if fraction else h)
        y = rect.bottom

    screen.fill("purple")
    chrome = DashboardChrome(bounds, scale)
    assert chrome.scale == min(scale, w / 1000, h / 600)
    chrome.draw(screen, replace(HUD, flags=("INVALID", "OFF TRACK", "PAUSED")), "",
                run_name="run" * 300, checkpoint="model.zip", reference="00:52.525", message="FINISHED")
    assert screen.get_at(world.center) == pygame.Color("purple")
    assert pygame.mask.from_threshold(screen.subsurface(strip), pygame.Color("purple"),
                                      (1, 1, 1, 255)).count() == strip.w * strip.h
    screen.fill("purple", world)
    chrome.draw(screen, HUD, "")
    before = pygame.surfarray.array3d(screen.subsurface(world))
    chrome.draw(screen, replace(HUD, speed="222 km/h", gear="R"), "", message="PAUSED")
    changed = (pygame.surfarray.array3d(screen.subsurface(world)) != before).any(axis=2)
    assert changed[:, :world.h // 2].any()
    badge = round(92 * world.w / 1224)
    assert changed[:badge, -badge:].any()
    assert changed[round(1.8 * badge):round(2.4 * badge), -badge:].any()
    for rect in panels:
        assert pygame.mask.from_threshold(screen.subsurface(rect), INK, (1, 1, 1, 255)).count() == rect.w * rect.h
        assert screen.get_at((rect.left + bounds.heading // 2 + bounds.heading // 8,
                              rect.top - bounds.heading // 2))[:3] == RED


@pytest.mark.parametrize("size", [(1000, 600), (1280, 720), (1600, 900), (1920, 1080)])
@pytest.mark.parametrize("russian", [False, True])
def test_headlights_beside_gear(size, russian, monkeypatch):
    from racing.render import language
    from racing.render.dashboard import Dashboard

    monkeypatch.setattr(language, "russian", russian)
    screen = pygame.Surface(size)
    panel = Dashboard(screen, 1.5, "technical")
    chrome = panel.chrome
    chrome.draw(screen, HUD, "technical")
    before = pygame.surfarray.array3d(screen)
    panel.draw_headlights(False)
    off = pygame.surfarray.array3d(screen)
    pygame.surfarray.blit_array(screen, before)
    panel.draw_headlights(True)
    on = pygame.surfarray.array3d(screen)
    world = panel.layout.world
    h = chrome.badge_height
    x, y = ((on != off).any(axis=2)).nonzero()
    assert x.min() > 2.32 * h and x.max() < 3.1 * h
    assert y.min() > world.bottom - .55 * h and y.max() < world.bottom
    end = round(3.35 * h)
    assert (on[end:] == before[end:]).all()
    assert (on[:round(2.32 * h)] == before[:round(2.32 * h)]).all()


@pytest.mark.parametrize("delta,color", [(None, WHITE), (0, WHITE), (-.342, GREEN), (.342, RED)])
def test_timing_and_gear(delta, color):
    screen = pygame.Surface((1600, 900))
    bounds = layout(screen.get_size(), 1)
    chrome = DashboardChrome(bounds, 1)
    hud = replace(HUD, delta=None if delta is None else f"{delta:+.3f}", delta_value=delta)
    chrome.draw(screen, hud, "Technical")
    value = screen.subsurface((1330, 0, 270, 38))
    assert pygame.mask.from_threshold(value, color, (4, 4, 4, 255)).count() > 0
    gear = screen.subsurface((165, bounds.world.bottom - 75, 48, 45))
    drive = pygame.image.tostring(gear, "RGB")
    chrome.draw(screen, replace(hud, gear="R"), "Technical")
    assert pygame.image.tostring(gear, "RGB") != drive

def test_status_stays_fixed_when_counter_width_changes():
    screen = pygame.Surface((1280, 720))
    bounds = layout(screen.get_size(), 1)
    chrome = DashboardChrome(bounds, 1)
    def render(fps, rt):
        screen.fill("purple")
        chrome.draw(screen, replace(HUD, fps=fps, rt=rt), "Technical")
        region = screen.subsurface((bounds.world.right - 530, bounds.world.bottom - 30, 530, 30))
        return pygame.image.tobytes(region.subsurface((0, 0, 360, 30)), "RGB")

    assert render("FPS 9", "RT x0.90") == render("FPS 120", "RT x10.01")


def test_viewer_labels_and_status(monkeypatch):
    surface = pygame.Surface((1000, 600))
    bounds = layout(surface.get_size(), 1.5)
    chrome = DashboardChrome(bounds, 1.5)
    rendered = []
    get = chrome.cache.get

    def record(text, size, color):
        rendered.append(text)
        return get(text, size, color)

    monkeypatch.setattr(chrome.cache, "get", record)
    hud = replace(HUD, flags=("INVALID", "OFF TRACK", "PAUSED"), last_invalid=True)
    chrome.draw(surface, hud, "Technical", run_name="prefix" + "W" * 500 + "suffix",
                checkpoint="model.zip", reference="00:52.525", laps="L1 0:54.001  L2 0:52.525", message="FINISHED")
    assert any(line.startswith("prefix") for line in rendered)
    assert any("..." in line and line.endswith("suffix") for line in rendered)
    for field in (*hud.flags, "LAST", hud.assist, hud.fps, hud.rt, "model.zip", "00:52.525",
                  "L1 0:54.001", "L2 0:52.525", "FINISHED"):
        assert any(field in line for line in rendered)

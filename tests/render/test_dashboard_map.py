import numpy as np
import pygame
import pytest

from racing.physics import CarParams
from racing.physics import state as st
from racing.render.camera import Camera
from racing.render.draw import TrackArt, draw_dashboard_map, draw_frame, draw_minimap, frame_array
from racing.sim import make_session
from racing.track import circle, stadium, technical


@pytest.mark.parametrize("build", [technical, stadium, circle])
def test_dashboard_projection_and_redraw(build):
    track = build()
    art = TrackArt(track)
    state = make_session(track, CarParams(), 0.0, 0.0, 0.0, 0.0).state
    screen = pygame.Surface((500, 220))
    screen.fill("blue")
    rect = pygame.Rect(90, 60, 376, 132)
    draw_dashboard_map(screen, rect, art, state)
    assert screen.get_at((100, 59)) == pygame.Color("blue")
    assert screen.get_at(rect.topleft) == pygame.Color("#0e0e10")
    mm = art.dashboard_map(*rect.size)
    k = min((rect.w - 18) / np.ptp(track.x), (rect.h - 18) / np.ptp(track.y))
    x = rect.centerx + (track.x - (track.x.min() + track.x.max()) / 2) * k
    y = rect.centery - (track.y - (track.y.min() + track.y.max()) / 2) * k
    pixels = frame_array(screen)
    red = (pixels[:, :, 0] > 200) & (pixels[:, :, 1] < 60)
    cy, cx = np.argwhere(red).mean(axis=0)
    assert np.hypot(cx - x[0], cy - y[0]) <= 2
    assert pixels[np.rint(y).astype(int), np.rint(x).astype(int), 0].min() > 14

    cars = np.repeat(state, 2, axis=0)
    j = track.M // 2
    cars[0, [st.X, st.Y]] = track.x[j], track.y[j]
    draw_dashboard_map(screen, rect, art, cars)
    assert art.dashboard_map(*rect.size) is mm
    assert screen.get_at((round(x[0]), round(y[0]))) == pygame.Color("#38caff")
    assert screen.get_at((round(x[j]), round(y[j]))) == pygame.Color("#ff1008")


def test_default_frame_adds_only_legacy_minimap():
    track = stadium()
    art = TrackArt(track)
    session = make_session(track, CarParams(), 0.0, 0.0, 0.0, 0.0)
    cam = Camera(cx=20, cy=0, phi=0, scale=5, W=400, H=300)
    world = pygame.Surface((400, 300))
    default = world.copy()
    draw_frame(world, art, session, cam, minimap=False)
    draw_frame(default, art, session, cam)
    assert not np.array_equal(frame_array(world), frame_array(default))
    draw_minimap(world, art, session.state)
    np.testing.assert_array_equal(frame_array(world), frame_array(default))

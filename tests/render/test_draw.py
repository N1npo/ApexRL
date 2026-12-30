"""Track, car and minimap drawing on an in-memory surface (spec race-rendering, design D3-D5, D7)."""

import math
from dataclasses import replace

import numpy as np
import pygame
import pytest

from racing.physics import CarParams, make_controls, make_state, step_n
from racing.physics import state as st
from racing.render.camera import HEADING_UP, NORTH_UP, Camera, follow, world_to_screen
from racing.render.config import RenderConfig
from racing.render.draw import TrackArt, car_polygons, draw_frame, frame_array
from racing.sim import make_session
from racing.track import circle, pose_at, stadium, technical

CFG = RenderConfig()
P = CarParams()


@pytest.fixture(scope="module")
def tech():
    tr = technical()
    return tr, TrackArt(tr, CFG)


@pytest.fixture(scope="module")
def ring():
    tr = circle()                                       # R = 50 around the origin: the centre is grass
    return tr, TrackArt(tr, CFG)


def _session(track, state=None):
    sess = make_session(track, P, 0.0, 0.0, 0.0, 0.0)
    return sess if state is None else replace(sess, state=state)


def _rgb(surface, x, y):
    return tuple(surface.get_at((int(x), int(y))))[:3]


def _mask(arr, color):
    return np.all(arr == np.array(color, dtype=np.uint8), axis=2)


def test_asphalt_under_camera():
    tr = stadium()
    art = TrackArt(tr, CFG)
    surf = pygame.Surface((400, 300))
    cam = Camera(cx=20.0, cy=0.0, phi=0.0, scale=5.0, W=400, H=300)   # 20 m past the start line
    sess = _session(tr, make_state(1, x=0.0, y=-100.0))      # car out of view
    draw_frame(surf, art, sess, cam, params=P)
    assert _rgb(surf, 200, 150) == CFG.asphalt
    sx, sy = world_to_screen(cam, 20.0, -(6.0 + 10.0))       # 10 m beyond the right edge
    assert _rgb(surf, sx, sy) == CFG.background


def test_clipping_does_not_change_picture(tech):
    tr, art = tech
    sess = _session(tr, make_state(1, x=1e4, y=1e4))          # car far away
    rng = np.random.default_rng(1)
    for i in range(20):
        s = i * tr.L / 20 + rng.uniform(0, 30)
        x, y, psi = pose_at(tr, s, rng.uniform(-8, 8), 0.0)
        mode = HEADING_UP if i % 2 else NORTH_UP
        phi = float(psi) - math.pi / 2 if mode == HEADING_UP else 0.0
        cam = Camera(cx=float(x), cy=float(y), phi=phi, scale=float(rng.uniform(1.0, 20.0)), W=400, H=300, mode=mode)
        a, b = pygame.Surface((400, 300)), pygame.Surface((400, 300))
        draw_frame(a, art, sess, cam, params=P, clip=True)
        draw_frame(b, art, sess, cam, params=P, clip=False)
        np.testing.assert_array_equal(frame_array(a), frame_array(b), err_msg=f"camera {i}")


def _car_frame(art, track, state, cam, steer=None, size=(400, 400)):
    surf = pygame.Surface(size)
    draw_frame(surf, art, _session(track, state), cam, steer=steer, params=P)
    return surf


def test_car_position_and_orientation(ring):
    tr, art = ring
    cam = Camera(cx=0.0, cy=0.0, phi=0.0, scale=20.0, W=400, H=400)
    surf = _car_frame(art, tr, make_state(1, psi=math.pi / 2), cam)
    assert _rgb(surf, 200, 200) == CFG.car_colors[0]
    arr = frame_array(surf)[120:280, 120:280]                  # away from the minimap corner
    ys, xs = np.nonzero(~_mask(arr, CFG.background))
    assert (ys.max() - ys.min()) > 1.5 * (xs.max() - xs.min())
    assert abs((ys.max() + ys.min()) / 2 + 120 - 200) < 0.1 * CFG.body_length * 20


def test_wheel_slip_colour(ring):
    tr, art = ring
    cam = Camera(cx=0.0, cy=0.0, phi=0.0, scale=20.0, W=400, H=400)
    state = make_state(1, psi=math.pi / 2)
    state[0, st.KAPPA_IDX[2]] = 2.0 * P.kappa_peak            # rear left
    surf = _car_frame(art, tr, state, cam)
    for w in range(4):
        x, y = P.wheel_x[w], P.wheel_y[w]                       # body frame; psi = pi/2 -> world (-y, x)
        sx, sy = world_to_screen(cam, -y, x)
        expected = CFG.wheel_stall if w == 2 else CFG.wheel_neutral
        assert _rgb(surf, sx, sy) == expected, f"wheel {w}"


def _dist(a, b):
    return math.dist(a, b)


def test_wheel_warning_colours():
    from racing.render.draw import wheel_color

    assert wheel_color(0.49, CFG) == CFG.wheel_neutral
    low = wheel_color(0.5, CFG)
    assert low == CFG.wheel_warn
    assert _dist(low, CFG.wheel_neutral) >= 200                    # clearly visible at the lower edge
    mid = wheel_color(0.75, CFG)
    for k in range(3):
        assert min(CFG.wheel_warn[k], CFG.wheel_limit[k]) <= mid[k] <= max(CFG.wheel_warn[k], CFG.wheel_limit[k])
    assert mid not in (CFG.wheel_warn, CFG.wheel_limit)
    assert wheel_color(1.0, CFG) == CFG.wheel_limit != CFG.wheel_stall
    assert wheel_color(1.01, CFG) == CFG.wheel_stall


def test_warning_wheel_in_frame(ring):
    tr, art = ring
    cam = Camera(cx=0.0, cy=0.0, phi=0.0, scale=20.0, W=400, H=400)
    state = make_state(1, psi=math.pi / 2)
    state[0, st.KAPPA_IDX[0]] = 0.6 * P.kappa_peak                 # front left
    surf = _car_frame(art, tr, state, cam)
    sx, sy = world_to_screen(cam, -P.wheel_y[0], P.wheel_x[0])
    assert _dist(_rgb(surf, sx, sy), CFG.wheel_neutral) >= 200


def test_front_wheels_steered(ring):
    tr, art = ring
    state = make_state(1, psi=0.4)
    _, wheels = car_polygons(state, P, CFG, np.array([0.3]))
    angle = lambda q: math.atan2(q[1, 1] - q[0, 1], q[1, 0] - q[0, 0])
    for front, rear in ((0, 2), (1, 3)):
        d = math.remainder(angle(wheels[0, front]) - angle(wheels[0, rear]), 2 * math.pi)
        assert d == pytest.approx(0.3, abs=1e-12)
    cam = Camera(cx=0.0, cy=0.0, phi=0.0, scale=20.0, W=400, H=400)
    st0 = make_state(1)                                         # heading east: front wheels at sx > 200
    a = frame_array(_car_frame(art, tr, st0, cam, steer=np.array([0.0])))
    b = frame_array(_car_frame(art, tr, st0, cam, steer=np.array([0.3])))
    diff = np.any(a != b, axis=2)
    ys, xs = np.nonzero(diff)
    assert xs.size > 0 and xs.min() > 200


def test_left_steer_turns_counter_clockwise_on_screen(ring):
    tr, art = ring
    cam = Camera(cx=5.0, cy=0.0, phi=0.0, scale=10.0, W=400, H=400)
    s0 = make_state(1, vx=10.0, params=P)
    s1 = step_n(s0, make_controls(1, steer=0.1), P, 1e-3, 1000)
    c = []
    for state in (s0, s1):
        arr = frame_array(_car_frame(art, tr, state, cam))
        ys, xs = np.nonzero(_mask(arr, CFG.car_colors[0]))
        c.append((xs.mean(), ys.mean()))
    assert c[1][0] > c[0][0] + 50                               # moved east (right) ...
    assert c[1][1] < c[0][1] - 5                                # ... and turned left: up the screen
    assert s1[0, st.PSI] > 0.0


def test_minimap_marker_on_line(tech):
    tr, art = tech
    W, H = 800, 600
    sess = make_session(tr, P, 0.0, 0.0, 0.0, 0.0)
    cam = follow(Camera(0.0, 0.0, 0.0, 5.0, W, H), sess.state[0], CFG, 100.0)
    surf = pygame.Surface((W, H))
    draw_frame(surf, art, sess, cam, params=P)
    mm = art.minimap(W, H)
    left, top = mm.rect[0], mm.rect[1]
    arr = frame_array(surf)[top:top + mm.rect[3], left:left + mm.rect[2]]
    ys, xs = np.nonzero(_mask(arr, CFG.car_colors[0]))
    assert xs.size > 0
    mx, my = xs.mean(), ys.mean()
    line = _mask(frame_array(mm.surface), CFG.minimap_line)
    ly, lx = np.nonzero(line)
    assert np.min(np.hypot(lx - mx, ly - my)) <= 2.0


def test_frame_array(tech):
    tr, art = tech
    sess = make_session(tr, P, 0.0, 0.0, 0.0, 0.0)
    cam = follow(Camera(0.0, 0.0, 0.0, 5.0, 320, 240), sess.state[0], CFG, 100.0)
    surf = pygame.Surface((320, 240))
    draw_frame(surf, art, sess, cam, params=P)
    a = frame_array(surf)
    assert a.shape == (240, 320, 3) and a.dtype == np.uint8 and a.flags.c_contiguous
    draw_frame(surf, art, sess, cam, params=P)
    np.testing.assert_array_equal(frame_array(surf), a)
    for x, y in ((0, 0), (319, 0), (0, 239), (160, 120), (300, 17)):
        assert tuple(a[y, x]) == tuple(surf.get_at((x, y)))[:3]


@pytest.mark.parametrize("heading,phi", [(0, 0), (math.pi / 2, 0), (0.7, 0.7)])
def test_gt3_orientation_and_pivot(heading, phi):
    from racing.render.gt3 import GT3

    cam = Camera(0, 0, phi, 20, 400, 400)
    surface = pygame.Surface((400, 400), pygame.SRCALPHA)
    state = make_state(1, psi=heading)
    sprite = GT3()
    assert sprite.draw(surface, cam, state, P, CFG.body_length * cam.scale, None)
    bounds = surface.get_bounding_rect()
    center = world_to_screen(cam, *car_polygons(state, P, CFG)[0][0].mean(axis=0))
    np.testing.assert_allclose(bounds.center, center, atol=1)
    assert abs(max(bounds.size) - 92) <= 2
    assert (bounds.width > bounds.height) == (phi == heading)
    expected = pygame.transform.rotate(sprite.scaled(92, False), -90 if phi == heading else 0)
    assert np.array_equal(frame_array(surface.subsurface(expected.get_rect(center=bounds.center))),
                          frame_array(expected))


def test_gt3_independent_brakes(ring):
    tr, art = ring
    state = make_state(2, psi=math.pi / 2)
    state[:, st.X] = [-4, 4]
    session = _session(tr, state)
    cam = Camera(0, 0, 0, 40, 800, 600)
    surface = pygame.Surface((800, 600))

    def render(brakes):
        draw_frame(surface, art, session, cam, gt3=True, brakes=brakes)
        return frame_array(surface).astype(int)

    baseline = render(None)
    delta = render([0.15, 0]) - baseline
    assert not delta[:, 400:].any()
    assert delta[:, :240, 0].max() > 50
    assert delta[:, 240:400, 0].max() > 50
    assert np.array_equal(render([0, 0]), baseline)


def test_gt3_cache_budget():
    from racing.render.gt3 import GT3, LIMIT

    sprite = GT3()
    assert sprite.load()
    for length in range(100, 1200, 20):
        sprite.scaled(length, length % 40 == 0)
    assert 0 < sprite.size == sum(img.get_pitch() * img.get_height()
                                  for img in sprite.cache.values()) <= LIMIT
    assert (100, False) not in sprite.cache


def test_gt3_missing_asset_warns_once_and_draws_scheme(monkeypatch):
    tr = circle()
    art = TrackArt(tr)
    sess = _session(tr)
    cam = Camera(0, 0, 0, 20, 800, 600)
    surf = pygame.Surface((800, 600))

    def missing(*args):
        raise FileNotFoundError("missing")

    monkeypatch.setattr(pygame.image, "load", missing)
    draw_frame(surf, art, sess, cam)
    expected = frame_array(surf)
    with pytest.warns(RuntimeWarning, match="GT3 unavailable") as warnings:
        for _ in range(2):
            draw_frame(surf, art, sess, cam, gt3=True)
            assert np.array_equal(frame_array(surf), expected)
    assert len(warnings) == 1


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("angle", [0., .8])
def test_marks_above_edges_and_timing_lines(index, angle):
    from racing.render.draw import draw_track
    from racing.render.tyre_marks import TyreMarks

    art = TrackArt(stadium(), CFG)
    a, b = art.marks[index]
    mid = (a + b) / 2
    cam = Camera(*mid, angle, 15, 400, 400)
    surface = pygame.Surface((400, 400))
    draw_track(surface, art, cam, smooth=True)
    before = frame_array(surface)
    marks = TyreMarks(P)
    marks.count = marks.head = 1
    marks.times[0] = 0
    marks.segments[:, 0] = 0
    normal = np.array([a[1]-b[1], b[0]-a[0]])
    offset = normal * .12
    marks.segments[0, 0] = [*(2*a-mid+offset), *(2*b-mid+offset), 1]
    marks.segments[1, 0] = [*(mid-normal), *(mid+normal), 1]
    draw_track(surface, art, cam, smooth=True, tyre_marks=marks)
    after = frame_array(surface)
    # Rubber darkens even the brightest pixel at the timing-line crossing.
    center = np.s_[199:201, 199:201, 0]
    assert before[center].max() >= (110 if index else 240)
    assert after[center].max() < before[center].max() * .65
    edge = _mask(before, CFG.edge)
    assert edge.any() and after[edge].min() < 140
    for end in (a, b):
        u, v = map(round, world_to_screen(cam, *(end + offset)))
        region = np.s_[v-4:v+4, u-4:u+4]
        assert (edge[region] & (after[region][:, :, 0] < 140)).any()
    x, y = world_to_screen(cam, *(mid + normal * .2))
    assert _rgb(surface, x, y)[0] < CFG.asphalt[0]

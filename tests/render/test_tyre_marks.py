import numpy as np
import pytest

from racing.physics import CarParams, make_state
from racing.physics import state as st
from racing.render.slip import slip_intensity

P = CarParams()


@pytest.mark.parametrize("direction", [1, -1])
def test_slip(direction):
    car = make_state(1)[0]
    car[st.KAPPA] = np.array([0, 0, .35, .35]) * direction
    assert not slip_intensity(car, P).any()
    car[st.VX] = .4 * direction
    np.testing.assert_array_equal(slip_intensity(car, P), [0, 0, 1, 1])
    car[st.VX] = 20 * direction
    car[st.KAPPA] = np.array([-1, 0, .04, .04]) * direction
    np.testing.assert_array_equal(slip_intensity(car, P), [1, 0, 0, 0])
    car[st.KAPPA] = 0
    car[st.ALPHA] = P.alpha_peak * np.array([.3, 1., 1.4, 2.5])
    values = slip_intensity(car, P)
    assert 0 == values[0] < values[1] < values[2] < values[3] == 1


def test_history():
    from racing.render.tyre_marks import TyreMarks, CAPACITY, opacity
    from racing.track import wheel_positions

    marks = TyreMarks(P)
    s = make_state(1)
    s[0, st.VX] = 10
    s[0, st.KAPPA] = 1
    s[0, st.PSI] = np.pi / 2
    marks.sample(s, 0)
    start = wheel_positions(s, P)[0]
    s[0, st.Y] += .2
    marks.sample(s, .02)
    marks.sample(s, .02)
    assert marks.count == 1
    np.testing.assert_allclose(marks.segments[:, 0, :2], start)
    np.testing.assert_allclose(marks.segments[:, 0, 2:4], wheel_positions(s, P)[0])
    s[0, st.KAPPA.start] = 0
    marks.sample(s, .04)
    s[0, st.KAPPA] = 1
    marks.sample(s, .06)
    assert not marks.segments[0, 1:3, 4].any()
    assert marks.segments[1:, 1:3, 4].all()
    np.testing.assert_allclose(opacity(np.array([90., 105., 120.])), [1, .5, 0])
    for i in range(7, 36001):
        s[0, st.Y] += .1
        marks.sample(s, i / 100)
    times = np.concatenate([t for _, t in marks.blocks()])
    assert marks.count == len(times) == CAPACITY
    assert np.all(np.diff(times) > 0) and times[0] > 240
    s[0, st.KAPPA] = 0
    marks.sample(s, 480)
    assert marks.count == 0


@pytest.mark.parametrize("zoom", [1, 4])
@pytest.mark.parametrize("fallback", [False, True, "cached", "sliding"])
@pytest.mark.parametrize("mode", ["pan", "rotation", "zoom"])
def test_camera_motion(zoom, fallback, mode):
    """Measure residual motion and coverage in the moving frame of a fixed line."""
    import pygame
    from racing.render.camera import Camera
    from racing.render.tyre_marks import TyreMarks

    marks = TyreMarks(P)
    if fallback:
        marks.cv = None
    marks.count = marks.head = 1
    marks.times[0] = 0
    marks.segments[:, 0] = 0
    marks.segments[0, 0] = [-50, 0, 50, 0, 1]
    ground = None
    if fallback in ("cached", "sliding"):
        from types import SimpleNamespace
        from racing.render.ground import Ground, ROAD
        marks.cv = pytest.importorskip("cv2")
        ground = Ground(SimpleNamespace(left=-64, top=64, width=128, height=128), 4, ROAD).pack()
        marks.count = marks.head = 256
        marks.times[:256] = np.arange(256)*.01
        marks.now = 2.55
        marks.segments[:, :256] = 0
        extent = 50 if fallback == "cached" else 100
        xs = np.linspace(-extent, extent, 257)
        marks.segments[0, :256, 0] = xs[:-1]
        marks.segments[0, :256, 2] = xs[1:]
        marks.segments[0, :256, 4] = 1
        marks.bounds[0, :256] = xs[:-1]
        marks.bounds[2, :256] = xs[1:]
    surface = pygame.Surface((96, 96))
    x, y = np.mgrid[:96, :96] + .5 - 48
    centers, widths = [], []
    for i in range(41):
        scale = zoom * (7.1 + .024*i if mode == "zoom" else 7.5)
        phi = {"pan": 0., "rotation": .74 + .002*i, "zoom": .39}[mode]
        cy = 0. if mode == "zoom" else (i-20)*.125/scale
        surface.fill("white")
        marks.draw(surface, Camera(0, cy, phi, scale, 96, 96), .30, ground)
        if ground is not None:
            assert bool(marks.cache.compact) == (fallback == "cached")
        weight = (255. - pygame.surfarray.array3d(surface)[:, :, 0]) / 185
        weight *= np.abs(np.cos(phi)*x + np.sin(phi)*y) < 32
        distance = cy*scale + np.sin(phi)*x - np.cos(phi)*y
        centers.append((distance*weight).sum()/weight.sum())
        widths.append(weight.sum()/64 - .30*scale)
    assert np.max(np.abs(centers)) < .12
    assert np.max(np.abs(np.diff(centers))) < .12
    assert np.max(np.abs(np.diff(widths))) < .2


def test_simplification_preserves_gaps_and_wrap():
    from racing.render.tyre_marks import TyreMarks, CAPACITY

    marks = TyreMarks(P)
    marks.head = CAPACITY - 8
    s = make_state(1)
    s[0, st.VX] = 20
    s[0, st.KAPPA] = 1
    for i in range(18):
        if i == 13:
            marks.disconnect()
            s[0, st.X] += 100
        s[0, st.X] += .2
        marks.sample(s, .01 * i)
    first, second = list(marks.blocks(simplify=True))
    assert first[0].shape[1] == 1
    assert second[0].shape[1] == 8
    assert np.abs(second[0][:, :, 0] - second[0][:, :, 2]).max() < .21


def test_cached_materials_pause_fade_and_recovery():
    import pygame
    from types import SimpleNamespace
    from racing.render.camera import Camera
    from racing.render.ground import Ground, ROAD, TURF, GRAVEL
    from racing.render.tyre_marks import TyreMarks

    pytest.importorskip("cv2")
    ground = Ground(SimpleNamespace(left=-10, top=5, width=20, height=10), 20, ROAD)
    ground.box(pygame.Rect(80, 0, 80, 200), TURF)
    ground.box(pygame.Rect(160, 0, 80, 200), GRAVEL)
    ground.box(pygame.Rect(240, 0, 40, 200))
    ground.pack()
    marks = TyreMarks(P)
    car = make_state(1)
    car[0, st.X] = 0
    from racing.track import wheel_positions
    dx, dy = wheel_positions(car, P)[0, 0]
    car[0, st.Y] = -dy
    for i, x in enumerate(np.linspace(-9, 5, 281)):
        car[0, st.X] = x-dx
        marks.sample(car, i*.01, np.array([1., 0, 0, 0]))
    surface = pygame.Surface((400, 200))

    def frame(cx=0, scale=20):
        surface.fill("white")
        marks.draw(surface, Camera(cx, 0, 0, scale, 400, 200), .30, ground)
        return pygame.surfarray.array3d(surface)[:, 100].astype(int)

    first = frame()
    assert marks.cache is not None
    np.testing.assert_array_equal(first, frame())
    assert first[40].max() < 90
    for pixel in first[[120, 200]]:
        assert pixel[0] > pixel[1] > pixel[2]
    assert not np.array_equal(first[120], first[200])
    assert (first[260] == 255).all()
    marks.disconnect()
    for i, x in enumerate([8, 9]):
        car[0, st.X] = x-dx
        marks.sample(car, 3+i*.02, np.array([1., 0, 0, 0]))
    assert frame()[370].max() < 90
    assert (frame()[330] == 255).all()
    assert (frame(500) == 255).all()
    assert frame(scale=10)[120].max() < 100
    assert marks.cache.compact
    marks.now = 90
    assert frame()[40].max() < 90
    marks.now = 105
    assert 135 < frame()[40, 0] < 190
    for t in range(106, 133):
        marks.now = t
        pixels = frame()
        if t >= 124:
            assert (pixels == 255).all()
    marks.clear()
    assert marks.cache is None


def test_prefetched_tile_survives_pan_and_slot_reuse():
    from types import SimpleNamespace
    import pygame
    from racing.render.camera import Camera
    from racing.render.ground import Ground, ROAD
    from racing.render.tyre_marks import TyreMarks

    pytest.importorskip("cv2")
    marks = TyreMarks(P)
    car = make_state(1)
    for i, x in enumerate(np.linspace(-150, 150, 3001)):
        car[0, st.X] = x
        marks.sample(car, i*.01, np.ones(4))
    surface = pygame.Surface((320, 160))
    ground = Ground(SimpleNamespace(left=-200, top=10, width=400, height=20), 4, ROAD).pack()

    def frame(cx):
        surface.fill("white")
        marks.draw(surface, Camera(cx, 0, .35, 18, 320, 160), .30, ground)
        return pygame.surfarray.array3d(surface)

    initial = frame(0)
    assert not marks.cache.compact and marks.cache.partial
    for cx in (12, 24, 126, 400, -125, -10):
        assert bool((frame(cx) != 255).any()) == (cx != 400)
    np.testing.assert_array_equal(initial, frame(0))

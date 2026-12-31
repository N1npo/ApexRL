from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from racing.physics import CarParams, state as st
from racing.render.ground import ROAD, TURF, GRAVEL, OBJECT
from racing.render.tyre_audio import contact, materials, Contact
from racing.track import circle, pose_at

P = CarParams()


def rolling(speed):
    return st.make_state(1, vx=speed, params=P)[0]


@pytest.mark.parametrize("speed", [10, -10])
def test_longitudinal(speed):
    row = rolling(speed)
    for ratio, mode in [(2, "spin"), (1, None), (0, "lock")]:
        row[st.OMEGA][2] = speed * ratio / P.wheel_radius[2]
        row[st.KAPPA][2] = np.sign(speed) * (ratio - 1)
        result = contact(row, P)
        assert (result.spin > 0) == (mode == "spin")
        assert (result.lock > 0) == (mode == "lock")
        assert result.slide == 0


def test_stale_slip_and_burnout():
    row = rolling(0)
    row[st.KAPPA] = 1
    row[st.ALPHA] = .4
    assert contact(row, P) == Contact()
    row[st.OMEGA][2:] = 70
    for slip in (0., 1.):
        row[st.KAPPA] = slip
        result = contact(row, P)
        assert result.spin > 0 and result.slide == result.road == result.lock == 0


@pytest.mark.parametrize("axle", [slice(2), slice(2, 4)])
def test_combined(axle):
    row = rolling(20)
    row[st.ALPHA][axle] = np.array([2, -2]) * P.alpha_peak
    assert contact(row, P).slide > 0
    row[st.KAPPA][2] = .32
    row[st.OMEGA][2] *= 1.32
    assert contact(row, P).slide > 0 and contact(row, P).spin > 0


def test_materials_without_pixels_or_marks():
    track = circle()
    row = rolling(15)
    row[:3] = pose_at(track, 0., 0., 0.)
    art = SimpleNamespace(track=track, circle=None, stadium=None, forest=None)
    assert np.all(materials(row, P, art, 0) == ROAD)
    ground = Mock()
    ground.sample.return_value = np.array([ROAD, OBJECT, TURF, GRAVEL])
    art.circle = SimpleNamespace(ground=ground)
    kinds = materials(row, P, art, 0)
    assert list(kinds) == [ROAD, ROAD, TURF, GRAVEL]
    result = contact(row, P, kinds=kinds)
    assert result.road > result.turf > 0 and result.gravel > 0
    row[0] += 500
    art.circle = None
    assert np.all(materials(row, P, art, 0) == TURF)


def test_balance_spectrum_and_continuity():
    from racing.render.audio import Mixer, Tone, RATE
    from racing.render.tyre_audio import TyreVoice

    def measure(target, engine=False):
        data = Mixer(.5 if engine else 0., 0. if engine else .5).render(
            Tone(4000, .5), target, 2 * RATE)[RATE:].astype(float)
        power = np.abs(np.fft.rfft(data * np.hanning(RATE)))**2
        return data.std(), np.average(np.arange(len(power)), weights=power)

    engine, _ = measure(Contact(), True)
    low, dark = measure(contact(rolling(10), P))
    high, bright = measure(contact(rolling(30), P))
    assert low < high and dark < bright
    row = rolling(20)
    roll, _ = measure(contact(row, P))
    row[st.ALPHA] = P.alpha_peak
    mild, center = measure(contact(row, P))
    row[st.ALPHA] *= 2
    target = contact(row, P)
    loud, upper = measure(target)
    assert mild < loud and center < upper
    assert roll < engine * 10**(-10/20) and roll * 10**(6/20) < loud < engine
    voice = TyreVoice()
    parts = np.concatenate([voice.render(target, n) for n in (256, 1024, 800)])
    np.testing.assert_allclose(parts, TyreVoice().render(target, len(parts)), atol=1e-10)
    assert not voice.render(target, 1024, silent=True)[480:].any()
    assert not voice.render(Contact(), 1024).any()


def test_lock_survives_release_and_mixer_headroom():
    from racing.render.audio import EngineAudio, Mixer, Tone, Voice
    row = rolling(20)
    audio = EngineAudio(P, .5, .5)
    audio.update(None, False, row, 0, 1, .02)
    assert not audio.contact.lock
    row[st.OMEGA] = 0
    row[st.KAPPA] = -1
    audio.update(None, False, row, 0, 1, .02)
    locked = audio.contact
    audio.update(None, False, row, 0, 0, .02)
    assert audio.contact == locked and locked.lock > 0
    tone = Tone(7000, 1., burst=1, strength=1.)
    np.testing.assert_array_equal(Mixer(1., 0.).render(tone, locked, 4096), Voice().render(tone, 4096))
    pcm = Mixer(1., 1.).render(tone, locked, 48000)
    assert np.abs(pcm.astype(float)).max() <= 32700

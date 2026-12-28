import numpy as np
import pytest

from racing.physics import CarParams, state as st
from racing.render.engine import Gearbox, Voice, Tone, RATE


def car(speed, direction=1):
    row = np.zeros(st.STATE_DIM)
    row[st.OMEGA] = speed / 1.242
    row[st.GEAR] = direction
    return row


@pytest.mark.parametrize("split, rpm", [(0, 5166.72), (1, 2583.36), (.4, 4133.376)])
def test_wheels(split, rpm):
    box = Gearbox(CarParams(drive_split_front=split))
    row = car(0)
    row[st.OMEGA] = [20, 20, -20, 100]
    saved = row.copy()
    tone = box.step(row, 1, .7, .02)
    assert tone.rpm == pytest.approx(rpm)
    assert tone.load == pytest.approx(.3)
    np.testing.assert_array_equal(row, saved)
    assert box.step(car(0), 0, 1, .02).rpm == 1000
    assert box.step(car(500, -1), 1, 0, .02).rpm == 8000
    assert box.gear == 1


def test_gears_and_blips():
    box = Gearbox(CarParams())
    changes = []
    for speed in [*range(251), *range(249, -1, -1)]:
        before = box.gear
        tone = box.step(car(speed), float(speed < 250), 0, .1)
        if box.gear != before:
            changes.append(speed)
            assert tone.shift == box.gear - before
    assert changes == pytest.approx([75,108,148,190,235,188,152,118,86,60], abs=1.1)
    for speed in [77, 73] * 10:
        box.step(car(speed), 1, 0, .1)
        assert box.gear == 2


def test_lift():
    box = Gearbox(CarParams())
    for speed, rapid in [(30, True), (58, False), (58, True)]:
        for i in range(50):
            box.step(car(speed), 1, 0, .02)
        if not rapid:
            for gas in np.linspace(1, .12, 45):
                box.step(car(speed), gas, 0, .02)
        previous = box.step(car(speed), .11 if not rapid else 1, 0, .02)
        tone = box.step(car(speed), 0, 0, .02)
        assert (tone.burst != previous.burst) == (rapid and speed == 58)
        assert box.step(car(speed), 0, 0, .5).burst == tone.burst


def test_repeated_exhaust_bursts():
    voice = Voice()
    # The original 0.5 s buffer overflowed on burst 11 with the default seed.
    for burst in range(1, 129):
        pcm = voice.render(Tone(6000, 0, burst=burst, strength=1), 1024)
        assert pcm.any() and len(voice.tail)
        voice.render(Tone(6000, 0, burst=burst, strength=1), 28800)
        assert not len(voice.tail)


def test_exhaust_preserves_last_sample_and_pending_tail():
    class LongestBurst:
        def integers(self, low, high):
            return high - 1

        def uniform(self, low, high):
            return low if low == 1 else high

    voice = Voice()
    voice.rng = LongestBurst()
    voice.pop = np.ones_like(voice.pop)
    voice.tail = np.array([.25])
    voice._exhaust(1.)
    end = round((.09 + 2 * .16) * RATE) + len(voice.pop)
    assert voice.tail[0] == .25
    assert voice.tail[end - 1] == pytest.approx(.78 * .68**2)


def test_spectrum():
    for rpm in (1000, 4000, 8000):
        levels, highs = [], []
        for gas in (1, .35, 0):
            signal = Voice().render(Tone(rpm, gas), RATE)[RATE//2:]
            assert np.max(np.abs(signal)) < .9*32767
            power = abs(np.fft.rfft(signal))**2
            assert np.argmax(power)*2 == pytest.approx(rpm/20, rel=.011)
            levels.append(np.std(signal))
            highs.append(power[501:].sum()/power.sum())
        if rpm == 4000:
            assert max(np.diff(20*np.log10(levels))) <= -3
            assert highs[0] > highs[1] > highs[2]


def test_continuity_and_transients():
    tone = Tone(5500, .8)
    voice = Voice()
    blocks = np.concatenate([voice.render(tone, 1024) for _ in range(10)])
    np.testing.assert_allclose(blocks, Voice().render(tone, len(blocks)), atol=1)
    assert np.std(voice.render(Tone(5000, 1, shift=1, change=1), 3000)[-500:]) < np.std(blocks[-500:]) / 2
    voice.render(Tone(5500, 0, shift=-1, change=2), 3000)
    assert voice.load > .5
    lift = Tone(5500, 0, burst=1, strength=1)
    plain = Voice().render(Tone(5500, 0), RATE)
    pops = Voice().render(lift, RATE)
    assert np.max(np.abs(plain[:21600].astype(float) - pops[:21600])) > 3000
    np.testing.assert_array_equal(plain[24000:], pops[24000:])
    voice.render(lift, 1024)
    assert len(voice.tail)
    assert not voice.render(lift, 1024, silent=True)[480:].any()
    assert not len(voice.tail)
    voice.render(lift, 1024)
    assert not len(voice.tail)


def test_recording_is_preloaded_and_loop_keeps_phase(monkeypatch):
    from racing.render import engine

    voice = Voice()
    monkeypatch.setattr(engine.wave, "open", lambda *a, **k: pytest.fail("disk access while playing"))
    tone = Tone(7000, .7)
    pcm = np.concatenate([voice.render(tone, 1024) for _ in range(90)])
    assert np.std(pcm) > 1000
    np.testing.assert_allclose(pcm, Voice().render(tone, len(pcm)), atol=1)


def test_seam_and_credit():
    from racing.render.engine import ASSETS, LOOP_SIZE

    layers = Voice().loops
    assert layers.shape == (4, LOOP_SIZE + 1)
    np.testing.assert_array_equal(layers[:, 0], layers[:, -1])
    for layer in layers:
        distances = np.abs(np.diff(layer))
        assert distances[-1] < np.percentile(distances, 99.9)
    credit = (ASSETS / "credits.txt").read_text(encoding="utf-8")
    assert "Supercars67" in credit and "creativecommons.org/licenses/by/3.0/" in credit

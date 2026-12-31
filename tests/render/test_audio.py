import multiprocessing as mp
import os
import signal
import time
from unittest.mock import Mock

import pygame
import pytest

from racing import preferences
from racing.physics import CarParams
from racing.render import audio
from racing.render.__main__ import main
from tests.render.test_engine import car


@pytest.mark.parametrize("enabled,volume", [(False, 50), (True, 0)])
def test_muted(monkeypatch, enabled, volume):
    monkeypatch.setattr(preferences, "read", lambda: dict(engine_enabled=enabled, engine_volume=volume,
                                                          language="en"))
    mixer = Mock()
    monkeypatch.setattr(pygame, "mixer", mixer)
    with audio.engine_output(CarParams()) as out:
        assert out is None
    assert main(["--track", "circle", "--size", "320x240", "--max-frames", "2", "--no-pad"]) == 0
    assert not mixer.mock_calls


def test_output_lifetime(monkeypatch):
    pygame.mixer.quit()
    monkeypatch.setattr(preferences, "read", lambda: dict(engine_enabled=True, engine_volume=30))
    for _ in range(2):
        with audio.engine_output(CarParams()) as out:
            assert out.volume == .3
            out.update(None, False, car(60), 1, 0, .1)
            for i in range(500):
                if out.output.blocks.value >= 4 or out.output.failed.value:
                    break
                time.sleep(.01)
            assert out.output.playing.value and not out.output.failed.value
            assert not pygame.mixer.get_init()
            out.update(None, True, car(60), 0, 0, 0)
            for i in range(500):
                time.sleep(.01)
                if not out.output.playing.value:
                    break
            assert not out.output.playing.value
        assert not out.worker.is_alive() and not pygame.mixer.get_init()


def test_failure(monkeypatch):
    from pygame._sdl2 import audio as sdl_audio

    monkeypatch.setattr(sdl_audio, "get_audio_device_names", lambda capture: [])
    pygame.font.init()
    out = audio.EngineAudio(CarParams(), .5)
    worker = audio._Output(mp.get_context("spawn"), .5)
    worker.run()
    assert worker.failed.value
    out.failed = True
    surface = pygame.Surface((320, 240))
    out.update(surface, False, car(0), 0, 0, 0)
    until = out.warning_until
    out.update(surface, False, car(0), 0, 0, 0)
    assert until == out.warning_until


def test_callback_uses_latest_state_and_silences_on_error(monkeypatch):
    out = audio.EngineAudio(CarParams(), .5)
    out.output = audio._Output(mp.get_context("spawn"), .5)
    playback = audio._Playback(out.output)
    block = bytearray(audio.BLOCK*2)
    playback.fill(None, block)
    assert not any(block)
    out.update(None, False, car(45), .2, 0, .1)
    out.update(None, False, car(60), .4, 0, .1)
    playback.fill(None, block)
    assert playback.tone.load == .4 and any(block)
    with out.output.lock:
        playback.fill(None, block)
        assert any(block)
    out.reset()
    out.update(None, False, car(0), 0, 0, .1)
    playback.fill(None, block)
    assert not any(block[960:])
    playback.fill(None, block)
    assert playback.tone.rpm == 1000 and any(block)
    monkeypatch.setattr(playback.voice, "render", Mock(side_effect=pygame.error("lost")))
    playback.fill(None, block)
    assert not any(block) and out.output.failed.value


def test_busy_mailbox_does_not_block_game():
    out = audio.EngineAudio(CarParams(), .5)
    out.output = audio._Output(mp.get_context("spawn"), .5)
    out.update(None, False, car(60), 1, 0, .2)
    last = out.output.read()
    with out.output.lock:
        out.update(None, False, car(60), 0, 0, .02)
    assert out.output.read() == last
    out.update(None, False, car(55), 0, 0, .02)
    assert out.output.read() == out.snapshot
    assert out.snapshot[1].burst == 1
    out.reset()
    out.update(None, True, car(0), 0, 0, 0)
    assert out.output.read() == (2, audio.Tone(), True, audio.Contact())


def test_worker_shutdown_on_exception(monkeypatch):
    monkeypatch.setattr(preferences, "read", lambda: dict(engine_enabled=True, engine_volume=50))
    with pytest.raises(ValueError, match="exit"):
        with audio.engine_output(CarParams()) as out:
            raise ValueError("exit")
    assert not out.worker.is_alive()
    out.close()


def _stuck_audio_worker(ready):
    # Model a POSIX SDL callback deadlock: cooperative stop and SIGTERM fail.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
    while True:
        time.sleep(1)


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGTERM may be ignored")
def test_worker_shutdown_when_terminate_does_not_stop_it():
    ctx = mp.get_context("spawn")
    out = audio.EngineAudio(CarParams(), .5)
    out.output = audio._Output(ctx, .5)
    out.worker = ctx.Process(target=_stuck_audio_worker, args=(out.output.ready,), daemon=True)
    out.worker.start()
    try:
        assert out.output.ready.wait(timeout=10.)
        out.close()
        assert not out.worker.is_alive()
        assert out.worker.exitcode == -signal.SIGKILL
        out.close()  # Closing a reaped worker is harmless.
    finally:
        # Even with a regression, pytest must not hang during process teardown.
        if out.worker.is_alive():
            out.worker.kill()
        out.worker.join(timeout=2.)


@pytest.mark.parametrize("engine,tyres", [(0, 50), (50, 0), (50, 50)])
def test_shared_output(monkeypatch, engine, tyres):
    monkeypatch.setattr(preferences, "read", lambda: dict(engine_enabled=True, engine_volume=engine,
                                                          tyre_volume=tyres))
    start = Mock()
    monkeypatch.setattr(audio.EngineAudio, "start", start)
    with audio.engine_output(CarParams()) as out:
        start.assert_called_once()
        mix = audio.Mixer(out.volume, out.tyre_volume)
        assert bool(mix.tyres) == bool(tyres)
        assert bool(mix.engine) == bool(engine)
        data = mix.render(audio.Tone(), audio.Contact(road=.7), 1024)
        assert data.any()
        assert not mix.render(audio.Tone(), audio.Contact(road=.7), 1024, True)[480:].any()

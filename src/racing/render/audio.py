"""Session-scoped pygame output. Only drive() and watch() open it."""
from contextlib import contextmanager
from dataclasses import fields
import multiprocessing as mp
from threading import Event
from time import monotonic
import wave

import numpy as np
import pygame

from racing import preferences
from . import language
from .tyre_audio import Contact, TyreVoice, contact, materials
from .engine import Gearbox, RATE, Tone, Voice

BLOCK = 1024  # 21.3 ms at 48 kHz


class EngineAudio:
    def __init__(self, params, volume, tyre_volume=0.):
        self.params = params
        self.volume = volume
        self.tyre_volume = tyre_volume
        self.generation = 0
        self.reset()
        self.snapshot = (0, Tone(), True, Contact())
        self.output = None
        self.worker = None
        self.warning_until = None
        self.failed = False

    def start(self):
        # Spawn only from explicit interactive entry points, never from env imports.
        ctx = mp.get_context("spawn")
        try:
            self.output = _Output(ctx, self.volume, self.tyre_volume)
            self.worker = ctx.Process(target=self.output.run, name="engine-output", daemon=True)
            self.worker.start()
        except (OSError, RuntimeError):
            self.worker = None
            self.failed = True

    def close(self):
        if self.worker is None or self.worker.pid is None or not self.worker.is_alive():
            return
        self.output.stop.set()
        self.worker.join(timeout=2.)
        if self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(timeout=1.)
        if self.worker.is_alive():
            # SDL may deadlock with its Python callback holding the audio lock.
            # SIGTERM alone need not stop it on POSIX; reap the isolated worker.
            self.worker.kill()
            self.worker.join(timeout=1.)

    @property
    def underruns(self):
        return self.output.misses.value if self.output else 0

    def reset(self):
        self.generation += 1
        self.box = Gearbox(self.params)
        self.contact = Contact()

    def update(self, surface, paused, car, gas, brake, dt, *, art=None, hint=None, steer=0.):
        if self.worker is not None and not self.failed:
            self.failed = self.output.failed.value or self.worker.exitcode is not None
        if self.failed:
            if self.warning_until is None:
                self.warning_until = monotonic() + 4
                message = "Звук недоступен" if language.russian else "Audio unavailable"
                self.warning = language.font(24).render(message, True, "white", "#602020")
            if monotonic() < self.warning_until:
                surface.blit(self.warning, (12, 12))
            return
        if paused:
            self.box.disarm()
        elif dt > 0:
            if self.volume:
                self.box.step(car, gas, brake, dt)
            if self.tyre_volume:
                kinds = materials(car, self.params, art, hint) if art is not None else None
                self.contact = contact(car, self.params, steer, kinds)
        self.snapshot = (self.generation, self.box.tone, paused, self.contact)

        if self.output is not None:
            self.output.publish(*self.snapshot)


class _Output:
    """Shared mailbox and worker. Nothing here references a window or simulation."""

    def __init__(self, ctx, volume, tyre_volume=0.):
        self.volume = volume
        self.tyre_volume = tyre_volume
        self.ready = ctx.Event()
        self.stop = ctx.Event()
        self.failed = ctx.RawValue("b", False)
        self.playing = ctx.RawValue("b", False)
        self.misses = ctx.RawValue("i", 0)
        self.blocks = ctx.RawValue("i", 0)
        self.lock = ctx.Lock()
        self.values = ctx.RawArray("d", 2 + len(fields(Tone)) + len(Contact._fields))
        self.publish(0, Tone(), True, Contact())

    def publish(self, generation, tone, paused, tyres):
        # If the reader owns the mailbox, retry with fresh data on the next frame.
        if self.lock.acquire(False):
            try:
                self.values[:] = (generation, paused, tone.rpm, tone.load, tone.attack,
                                  tone.shift, tone.change, tone.burst, tone.strength, tone.stopped, *tyres)
            finally:
                self.lock.release()

    def read(self):
        if not self.lock.acquire(False):
            return None
        try:
            generation, paused, *values = self.values[:]
        finally:
            self.lock.release()
        split = len(fields(Tone))
        return generation, Tone(*values[:split]), bool(paused), Contact(*values[split:])

    def run(self):
        device = None
        try:
            from pygame._sdl2 import INIT_AUDIO, init_subsystem
            from pygame._sdl2.audio import AUDIO_S16, AudioDevice, get_audio_device_names

            init_subsystem(INIT_AUDIO)
            names = get_audio_device_names(False)
            if not names:
                raise pygame.error("No audio output")
            playback = _Playback(self)
            device = AudioDevice(names[0], False, RATE, AUDIO_S16, 1, BLOCK, 0, playback.fill)
            playback.last_call = monotonic()
            device.pause(0)
            self.ready.set()
            parent = mp.parent_process()
            while not self.stop.wait(.05):
                if parent is not None and not parent.is_alive():
                    self.stop.set()
                    break
                if self.failed.value or monotonic() - playback.last_call > 1:
                    self.failed.value = True
                    break
            if not self.failed.value:
                playback.drained.wait(timeout=.15)
        except (ImportError, pygame.error, OSError, ValueError, RuntimeError, wave.Error, EOFError):
            self.failed.value = True
        finally:
            self.ready.set()
            if device is not None:
                device.pause(1)
                device.close()


class Mixer:
    """Mix both voices in float PCM units with a single soft knee before S16."""
    def __init__(self, volume, tyre_volume):
        self.volume = volume
        self.tyre_volume = tyre_volume
        self.engine = Voice() if volume else None
        self.tyres = TyreVoice() if tyre_volume else None

    def render(self, tone, tyres, n, silent=False):
        if self.tyres is None:
            return self.engine.render(tone, n, self.volume, silent)
        pcm = self.tyres.render(tyres, n, silent) * (32767 * self.tyre_volume)
        if self.engine is not None:
            pcm += self.engine.render(tone, n, self.volume, silent, floating=True)
        high = np.abs(pcm) > 29500
        if high.any():
            peak = np.abs(pcm[high])
            pcm[high] = np.sign(pcm[high]) * (29500 + 3200 * np.tanh((peak - 29500) / 3200))
        return pcm.astype(np.int16)


class _Playback:
    """SDL pulls PCM in the audio process. No window thread or channel queue involved."""

    def __init__(self, output):
        self.output = output
        self.voice = Mixer(self.output.volume, self.output.tyre_volume)
        self.generation, self.tone, self.paused, self.tyres = 0, Tone(), True, Contact()
        self.last_call = monotonic()
        self.drained = Event()
        self.quiet = True

    def fill(self, device, buffer):
        start = monotonic()
        samples = len(buffer) // 2
        duration = samples / RATE
        late = not self.quiet and start - self.last_call > 1.5 * duration
        self.last_call = start
        try:
            if self.output.stop.is_set() and self.quiet:
                buffer[:] = bytes(len(buffer))
                self.drained.set()
                return
            current = self.output.read()
            if current is not None:
                generation, tone, paused, tyres = current
                if generation == self.generation or self.quiet:
                    if generation != self.generation:
                        self.voice = Mixer(self.output.volume, self.output.tyre_volume)
                    self.generation, self.tone, self.paused, self.tyres = current
                else:
                    # Fade out the old session before reading from the new one.
                    self.paused = True
            mute = self.paused or self.output.stop.is_set()
            if self.quiet and mute:
                buffer[:] = bytes(len(buffer))
            else:
                pcm = self.voice.render(self.tone, self.tyres, samples, silent=mute)
                buffer[:] = pcm.tobytes()
                self.output.blocks.value += 1
            self.quiet = mute
            self.output.playing.value = not mute
            if late or monotonic() - start > duration:
                self.output.misses.value += 1
        except Exception:
            # Exceptions must never unwind through the native SDL callback.
            buffer[:] = bytes(len(buffer))
            self.output.failed.value = True


@contextmanager
def engine_output(params):
    settings = preferences.read()
    engine = settings["engine_volume"]
    tyres = settings.get("tyre_volume", engine)
    if not settings["engine_enabled"] or not (engine or tyres):
        yield None
        return
    audio = EngineAudio(params, engine/100, tyres/100)
    audio.start()
    try:
        if audio.worker is not None:
            audio.output.ready.wait(timeout=2.)
        yield audio
    finally:
        audio.close()

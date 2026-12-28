"""Prepare ApexRL's GT3 RS sample bank from the credited 48 kHz recording.

Pass a decoded PCM16 WAV of the original Commons file (not the edited demo).
All analysis, pitch correction and loop preparation runs offline.
"""
import argparse
from pathlib import Path
import wave

import numpy as np

RATE = 48000
CYCLES = 180  # firing pulses in 60 revolutions
PERIOD = 160  # samples per pulse at 6000 RPM
DEST = Path(__file__).resolve().parents[1] / "src" / "racing" / "render" / "assets" / "gt3rs"


def loop(source, start, frequency, slope, coast=False):
    # Demodulate the strongest engine order around a measured linear RPM sweep.
    # A tapered low-pass on the complex envelope tracks the residual drift.
    audio = source[round(start*RATE):round((start+1.05)*RATE)]
    t = np.arange(len(audio)) / RATE
    estimate = frequency*t + .5*slope*t*t
    bins = np.fft.fftfreq(len(audio), 1/RATE)
    env = np.fft.ifft(np.fft.fft(audio*np.exp(-2j*np.pi*estimate))*np.exp(-(bins/14)**2))
    phase = estimate + np.unwrap(np.angle(env))/(2*np.pi)
    # Pad the seam with another 30 pulses and crossfade on matching phases.
    phase = phase[2400:-2400]
    assert np.all(np.diff(phase) > 0) and phase[-1]-phase[0] > CYCLES+31
    positions = np.ceil(phase[0]) + np.arange((CYCLES+30)*PERIOD)/PERIOD
    samples = np.interp(positions, phase, audio[2400:-2400])
    n = 30*PERIOD
    fade = .5-.5*np.cos(np.linspace(0, np.pi, n))
    samples[:n] = samples[:n]*fade + samples[-n:]*(1-fade)
    samples = samples[:-n]
    # Remove subsonic wind and rumble, then equalise levels across microphones.
    f = np.fft.rfftfreq(len(samples), 1/RATE)
    eq = 1-np.exp(-(f/90)**4)
    if coast:
        eq /= 1 + (f/950)**4
    else:
        eq *= 1 + .65*np.minimum(1, (f/1500)**2)
    samples = np.fft.irfft(np.fft.rfft(samples)*eq)
    return samples * (.18 / np.std(samples))


def save(name, pcm):
    print(name, len(pcm), np.max(abs(pcm)))
    assert np.max(abs(pcm)) < 1
    with wave.open(str(DEST / (name+".wav")), "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        target.writeframes((pcm*32767).astype("<i2").tobytes())


def main(path):
    with wave.open(str(path)) as src:
        assert src.getframerate() == RATE and src.getsampwidth() == 2
        data = np.frombuffer(src.readframes(src.getnframes()), "<i2")
        source = data.reshape(-1, src.getnchannels()).mean(axis=1)/32768
    DEST.mkdir(parents=True, exist_ok=True)
    save("coast", loop(source, 20.34, 304, 31, coast=True))
    save("pull", loop(source, 31.86, 312, 0))
    save("mid", loop(source, 35.8, 345, 14))
    save("top", loop(source, 39.83, 408, 15))
    for name, start, length in (("cut", 41.07, .114), ("pop", 9.319, .166)):
        clip = source[round(start*RATE):round((start+length)*RATE)].copy()
        t = np.arange(len(clip))/RATE
        if name == "pop":
            clip[11:] -= .8*clip[:-11]
            clip *= np.exp(-t/.031)
        clip *= np.minimum(1, t/.002)*np.minimum(1, (length-t)/.018)
        save(name, .8*clip/np.max(abs(clip)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    main(parser.parse_args().source)

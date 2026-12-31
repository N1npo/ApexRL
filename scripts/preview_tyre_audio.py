"""Render aligned A/B previews with the production mixer, without opening SDL."""
from pathlib import Path
import wave

import numpy as np

from racing.physics import CarParams, make_state, state as st
from racing.render.audio import Mixer, RATE, BLOCK
from racing.render.engine import Gearbox
from racing.render.ground import ROAD, TURF, GRAVEL
from racing.render.tyre_audio import contact


def preview(folder):
    folder.mkdir(parents=True, exist_ok=True)
    params = CarParams()
    box = Gearbox(params)
    mixes = {"tyres": Mixer(0, .5), "engine": Mixer(.5, 0), "both": Mixer(.5, .5)}
    blocks = {name: [] for name in mixes}
    # Six two-second stages, identical states and gains for all three files.
    for offset in range(0, 12 * RATE, BLOCK):
        t = offset / RATE
        stage = int(t // 2)
        local = t % 2
        n = min(BLOCK, 12 * RATE - offset)
        amount = float(np.clip(min(local, 2 - local) * 3, 0, 1))
        speed = 18. if stage < 5 else max(0., 18 - 10 * local)
        car = make_state(1, vx=speed, params=params)[0]
        kind = (ROAD, TURF, GRAVEL)[stage] if stage < 3 else ROAD
        gas, brake = .32, 0.
        if stage == 3:
            car[st.KAPPA][2:] = .65 * amount
            car[st.OMEGA][2:] *= 1 + .65 * amount
            gas = .32 + .68 * amount
        elif stage == 4:
            car[st.ALPHA][2:] = .30 * amount
            car[st.VY] = -speed * np.tan(.30 * amount)
        elif stage == 5:
            gas, brake = 0., float(local < 1.4)
            car[st.KAPPA] = -amount
            car[st.OMEGA] *= 1 - amount
        tone = box.step(car, gas, brake, n / RATE)
        tyres = contact(car, params, kinds=np.full(4, kind))
        for name, mix in mixes.items():
            blocks[name].append(mix.render(tone, tyres, n))
    for name, mix in mixes.items():
        blocks[name].append(mix.render(tone, tyres, BLOCK, silent=True))
        pcm = np.concatenate(blocks[name])
        path = folder / (name + ".wav")
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, RATE, 0, "NONE", "NONE"))
            stream.writeframes(pcm.astype("<i2").tobytes())
        print(path, "peak", np.abs(pcm.astype(float)).max())


if __name__ == "__main__":
    preview(Path("build") / "tyre-audio")

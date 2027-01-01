import gc
import weakref
from types import SimpleNamespace

import pytest

from racing.launcher.roster import Slot, valid, load_grid, differences, inspect_slots
from racing.env.observe import obs_dim

a = Slot("run", "best.zip")
b = Slot("run", "final.zip")


@pytest.mark.parametrize("slots, ok", [
    ([a], False), ([None, None], False), ([None, a], True), ([a, b], True),
    ([a, a, a], True), ([a] * 4, True), ([None] + [a] * 3, True), ([a] * 5, False),
])
def test_slots(slots, ok):
    assert valid(slots) == ok


@pytest.fixture
def grid(tmp_path):
    pytest.importorskip("racing.train")
    from racing.train.config import TrainConfig, EnvConfig, CarParams, to_json

    def make(name, **kwargs):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        raw = to_json(TrainConfig(track=name), kwargs.get("cfg", EnvConfig()), kwargs.get("car", CarParams()))
        if name == "circle":
            raw = raw.replace('"brake_gain": 0.3,', '')
        (folder / "config.json").write_text(raw)
        path = folder / "best.zip"
        path.touch()
        return Slot(name, path)
    return make


def test_settings(grid, tmp_path):
    from racing.train.config import EnvConfig, CarParams
    slots = [grid("technical"), grid("circle")]
    setups = inspect_slots(tmp_path, slots)
    assert differences(setups, "technical") == ["track", "brake_gain"]
    assert setups[1].cfg.brake_gain == 1
    for reason, kwargs in [("dt", dict(cfg=EnvConfig(dt=.002))), ("k", dict(cfg=EnvConfig(k=25))),
                           ("CarParams", dict(car=CarParams(delta_max=.35)))]:
        grid("circle", **kwargs)
        with pytest.raises(ValueError, match=reason):
            inspect_slots(tmp_path, slots)


@pytest.mark.parametrize("error", ["action", "observation", "broken", "missing"])
def test_atomic(grid, tmp_path, monkeypatch, error):
    from racing.train import policy
    slots = [grid("technical"), grid("circle")]
    setups = inspect_slots(tmp_path, slots)
    refs = []

    class Model:
        action_space = SimpleNamespace(shape=(2,))
        observation_space = SimpleNamespace(shape=(obs_dim(20),))

    def load(path):
        assert path == slots[len(refs)].path
        model = Model()
        if refs:
            if error == "broken":
                raise RuntimeError(error)
            setattr(model, error + "_space", SimpleNamespace(shape=(3,)))
        refs.append(weakref.ref(model))
        return model

    monkeypatch.setattr(policy, "load_ppo", load)
    if error == "missing":
        slots[1].path.unlink()
        (slots[1].path.parent / "furthest.zip").touch()
    with pytest.raises(ValueError, match="#2 best.zip"):
        load_grid(tmp_path, slots, "circle", setups)
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert slots[1].path.name == "best.zip"

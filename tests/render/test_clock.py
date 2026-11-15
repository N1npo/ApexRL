"""Frame clock and real-time factor (spec manual-driving: real-time loop, pause; design D10)."""

from racing.render.clock import FrameClock, RtMeter

DT = 1e-3


def test_even_60_fps():
    clk = FrameClock(DT, k_max=50)
    ks = [clk.tick(1 / 60, paused=False) for _ in range(600)]
    assert abs(sum(ks) - 10_000) <= 1
    assert set(ks) <= {16, 17}


def test_hitch_is_dropped():
    clk = FrameClock(DT, k_max=50)
    rt = RtMeter(window=1.0)
    for _ in range(30):
        k = clk.tick(1 / 60, paused=False)
        rt.add(k * DT, 1 / 60)
    k = clk.tick(0.5, paused=False)
    assert k == 50
    rt.add(k * DT, 0.5)
    after = [clk.tick(1 / 60, paused=False) for _ in range(10)]
    assert all(a <= 17 for a in after)
    assert rt.ratio() < 1.0


def test_pause():
    clk = FrameClock(DT, k_max=50)
    for _ in range(10):
        clk.tick(1 / 60, paused=False)
    assert all(clk.tick(1 / 60, paused=True) == 0 for _ in range(180))     # 3 s
    assert clk.tick(1 / 60, paused=False) <= 17


def test_rt_meter_window():
    rt = RtMeter(window=1.0)
    assert rt.ratio() == 1.0                                                # nothing measured yet
    for _ in range(120):
        rt.add(1 / 60, 1 / 60)
    assert abs(rt.ratio() - 1.0) < 1e-9
    for _ in range(60):
        rt.add(0.5 / 60, 1 / 60)                                            # last second at half speed
    assert abs(rt.ratio() - 0.5) < 0.02

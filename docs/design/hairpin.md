# Technical hairpin · mirror-scratch-05 · step_12001280.zip

**Package version:** `0.1.0` (before the first release). **Report and implementation:** 2026-12-23, commit `6524136`; baseline `4953d93`.

Baseline 4953d93. Replay with `.venv/Scripts/python.exe scripts/compare_hairpin.py`. Add `--record` only to replace hairpin.json from the CPU policy (seed 0, watch at 60 Hz).

273 frames, 1944 to 2216. SHA-256 of concatenated 1600×900 RGB frames, verified over two passes per path.

- Legacy `65405c6eb7ebefed8475d46bca237c74c6cda914a641a6feae328fcba80d3b97`
- Smooth `5c874e5233fac825fa88c5353f69e39b04cf37dea8e9f4de037777495473f71b`

World crops at quarter intervals, legacy first, smooth below when available.

![Technical](hairpin-world.png)

GT3 alone on RGB 80. Static MAE and temporal E in RGB levels over each fixed crop. Reference uses the original GT3 layers with shadow and lamps, inverse rotation and 8×8 block averaging. Synthetic series rotate from 0° to 90° in 1° steps, brakes off.

| Series | Path | Static MAE | E |
|---|---|---:|---:|
| 20 (40×40) | Legacy | 4.07675 | 1.46057 |
| 20 (40×40) | Smooth | 0.99045 | 0.52922 |
| 160 (208×208) | Legacy | 5.32547 | 5.93659 |
| 160 (208×208) | Smooth | 1.27001 | 1.32376 |
| Hairpin (320×240) | Legacy | 0.33232 | 0.43105 |
| Hairpin (320×240) | Smooth | 0.14185 | 0.19162 |

Rows show legacy, smooth when available, then reference. Angles are 0°, 22°, 45°, 67°, 90°. The 20 px sheet is enlarged 4× without filtering.

![20 px](hairpin-20.png)

![160 px](hairpin-160.png)

![Hairpin](hairpin-car.png)

# Design

## Context

Мотивация — в proposal.md. Требования — в `specs/rl-training/spec.md` и `specs/agent-viewer/spec.md`.

Что уже есть:
- `racing.env.RaceEnvCore(track, params, n, cfg)` — батчевое ядро.
  - `reset(seed)`, `reset_cars(mask, s, e_lat, dpsi, vx)`.
  - `step(actions, autoreset=True)` возвращает `(obs, reward, terminated, truncated, info)`, где `info` содержит `final_obs`/`_final_obs`, `lap_time` (NaN без круга), `lap_valid`, `reason` (коды `REASONS`), `episode_time`.
  - Автосброс в том же такте.
- `racing.env.evaluate(core, policy) -> EvalResult(lap1, lap1_valid, lap2, lap2_valid, reason)`: детерминированный старт с места, два круга, лимит `eval_time_limit` = 300 с.
- `racing.env.safe_speed_profile(track, params, a_ref)` — профиль v_safe на сетке трассы (`technical`: 4332 точки).
- `racing.env.RaceVectorEnv` — `gymnasium.vector.VectorEnv` с `final_obs` как object-массивом. Для SB3 он неудобен, поэтому адаптер строится прямо на ядре (D3).
- `racing.render`:
  - `draw_frame(surface, art, session, camera, steer, params=)`, `TrackArt`, `Camera`/`follow`/`zoom`/`toggle_mode`;
  - `hud_model(track, session, car, steer_u, throttle, brake, assist, fps, rt, paused)` и `draw_hud`, `TextCache`;
  - `FrameClock`, `RtMeter`, `dpi`;
  - клавиши `devices.KEY_ACTIONS` (Enter — рестарт, P/Esc — пауза, +/− — зум, C — камера, Ctrl+Q и закрытие окна — выход).
- Сессия: `reset_cars` → `place` сохраняет последний и лучший круг; `Session` — неизменяемый dataclass.
- Замеры на ноутбуке (Ryzen 5 4600H) для `RaceEnvCore.step`:

  | N | мс/такт | машино-тактов/с |
  |---|---|---|
  | 256 | 23.6 | 10 855 |
  | 512 | 34.7 | 14 736 |
  | 1024 | 58.6 | 17 478 |
  | 2048 | 118.5 | 17 285 |

  Профиль такта при N = 256: физика 71 %, автосброс 11 %, наблюдение 11 %.
- Замер `scripts\bench_vecenv.py` на ноутбуке (задача 4.3; `technical`, случайные действия, без обновлений сети):

  | режим | M | N | машино-тактов/с |
  |---|---|---|---|
  | inproc | 1 | 512 | 16 105 |
  | inproc | 1 | 1024 | 18 461 |
  | workers | 2 | 512 | 29 416 |
  | workers | 3 | 512 | 43 067 |
  | workers | 4 | 512 | 53 532 |
  | workers | 5 | 512 | 61 335 |
  | workers | 6 | 512 | 63 984 |

  Цель Goals (≥ 40 тыс. при M = 5, N = 512) выполнена.
- Наблюдение D = 98, действие — 2 (руль, педаль; D14). `reward_scale = v_max·T` (v_max ≈ 79.9 м/с), так что награда ≲ 1 за такт.
- Обучение с раздельными газом и тормозом на ноутбуке (M = 4, N = 512): `circle-1` за 5 млн шагов — летящий круг 10.99 с при эталоне 14.19 с; `technical-2` за 30 млн — ни одного круга, 99 % вылетов, награда стоит на ≈ 100 с 4 млн шагов. Среднее действие тормоза по чекпойнтам: −0.61 (2 млн), −0.91 (10 млн), −0.99 (30 млн); детерминированная политика не тормозит вовсе и влетает в первый поворот на 54 м/с при безопасных ≈ 25 м/с. `probe-ent` (lr 1e-3, `ent_coef` 0.01, batch 8192, 3 млн): доля шагов с тормозом 50 % → 10 %, как у `technical-2`. Отсюда D14.
- Педаль одной осью (D14), ноутбук, M = 4, N = 512, остальное по умолчанию (задача 8.4). `tech-pedal-probe` (3 млн): `actions/brake_on` 50 % → 8.9 %. `technical-3` (30 млн): `brake_on` 2.5–5 %, ни одного круга, 99.7 % вылетов, награда ≈ 100–120, как у `technical-2`; `eval` — `off`, круги не закрыты. Детерминированная политика перед первым поворотом отпускает педаль до 0 (накат с 55 до 51 м/с), но не тормозит: одна ось педали схлопывание тормоза не устранила.
- Полный журнал запусков, включая пробы со стартами на безопасной скорости и lr 1e-3, и диагностика блокировки передних колёс (тормоз сильнее ≈ 0.5 лишает машину руля) — `docs/experiments.md`.
- Эталон по профилю a_ref = 1g на `technical` — 62.00 с (`reference_lap_time`, замер задачи 2.4: 61.998 с).
- Python 3.13 в `.venv`. torch, stable-baselines3 и tensorboard не установлены. `runs/` уже в `.gitignore`.

## Goals / Non-Goals

**Goals:**
- Скорость сбора опыта, близкая к сумме скоростей M ядер: при M = 5, N = 512 на ноутбуке — не ниже 40 тыс. машино-тактов/с, без учёта обновлений сети.
- Один код для ноутбука (CPU, отладка, просмотр) и десктопа (CUDA, долгие запуски). Различие только в конфиге и в установленной сборке torch.
- Тесты `tests/train/` укладываются в секунды на CPU и пропускаются без extras `rl`.

**Non-Goals:**
- SAC, нормировка наблюдений и наград (VecNormalize), подбор гиперпараметров, curriculum, буфер рестартов.
- Запуск оценки в отдельном процессе параллельно с обучением.
- Возобновление обучения с чекпойнта. Чекпойнт загружается для оценки и просмотра, продолжение обучения — отдельная задача.

## Decisions

### D1. Структура пакета

```
 src/racing/train/
   __init__.py   проверка torch/SB3: без них ImportError "pip install -e .[rl]"
   config.py     TrainConfig (frozen dataclass), реестр трасс по имени, валидация с именем поля,
                 resolve_device(), to_json()/from_json() вместе с EnvConfig и CarParams
   batch.py      BatchCore: обёртка ядра для одного батча (seed, step -> плоские массивы и
                 разреженные события конца); одна и та же для процесса и воркера
   vecenv.py     CoreVecEnv(stable_baselines3 VecEnv): M батчей, режимы inproc | workers
   worker.py     цикл процесса-воркера (spawn), протокол команд по Pipe
   reference.py  reference_lap_time(track, params, cfg), is_success(result, t_ref)
   callbacks.py  MetricsCallback (причины, круги), EvalCallback (оценка, best.zip)
   run.py        train(cfg) -> RunDir; создание папки, PPO, learn, сохранение
   policy.py     load_run(path, checkpoint, device) -> (model, track, params, env_cfg);
                 as_policy(model) -> Callable[(1,D)] -> (1,3)
   __main__.py   python -m racing.train            обучение
   eval.py       python -m racing.train.eval RUN   оценка и вердикт, код выхода
   watch.py      python -m racing.train.watch RUN  просмотр (D10)
```

Зависимости направлены в одну сторону: `racing.train` → `racing.env`, `racing.track`, `racing.physics`, `racing.sim`, а `watch.py` ещё → `racing.render`. Никто из ядра не импортирует `racing.train`. `racing.render` остаётся без torch: политика живёт в `watch.py`, а не в рендере.

**Альтернатива:** флаг `--policy` в `python -m racing.render`. Отклонена: рендер начал бы зависеть от torch и SB3.

### D2. Трасса в конфиге по имени

`TrainConfig.track: str` ∈ {`technical`, `stadium`, `circle`} с реестром в `config.py`. Конфиг сериализуем, воркеры получают по Pipe только конфиги (TrainConfig, EnvConfig, CarParams) и строят трассу сами. Это быстро, а трасса не пересылается pickle.

**Альтернатива:** передавать объект `Track`. Отклонена: тяжёлые таблицы при каждом spawn и привязка `config.json` к pickle.

### D3. CoreVecEnv — свой VecEnv для SB3 поверх ядра

`CoreVecEnv(VecEnv)` с `num_envs = M·N`. Пространства берутся из `racing.env.vector.single_spaces(obs_dim)`.

`step_async(actions)` режет массив (M·N, 3) на M кусков:
- в режиме `inproc` запоминает их;
- в режиме `workers` сразу шлёт каждый кусок своему воркеру.

`step_wait()`:
- в режиме `inproc` по очереди шагает M объектов `BatchCore`;
- в режиме `workers` собирает M ответов. Воркеры шагают параллельно, пока главный процесс ждёт.

`BatchCore.step` возвращает плоские массивы `obs (N,D) f32, reward (N,) f32, done (N,) bool, truncated (N,) bool` и разреженные данные: индексы закончивших машин с их `final_obs`, `reason`, а также индексы закрытых кругов с `lap_time`, `lap_valid`. По сети ходят только массивы. Список из M·N info-словарей собирается в главном процессе:
- у всех машин — пустой dict;
- у закончивших — `terminal_observation`, `TimeLimit.truncated` и `reason`;
- у закрывших круг — `lap_time` и `lap_valid`.

Семантика автосброса ядра (SAME_STEP) совпадает с ожиданиями SB3: возвращается первое наблюдение нового эпизода, последнее — в `terminal_observation`. PPO SB3 при `TimeLimit.truncated` делает bootstrap по `terminal_observation`.

Эквивалентность режимов достигается построением: воркер исполняет тот же `BatchCore`, что и режим `inproc`.

Служебные методы VecEnv (`get_attr`, `set_attr`, `env_method`, `env_is_wrapped`) реализуются минимально: `env_is_wrapped` → все False, остальные — `NotImplementedError` с понятным текстом. `seed(seed)` запоминает seed до следующего `reset()` (D5).

**Альтернатива:** `SubprocVecEnv` SB3 над одиночными `RaceEnv`. Отклонена: одна машина на процесс — это около 100 тактов/с на ядро.

**Альтернатива:** обёртка над `RaceVectorEnv` через `gymnasium`→SB3 адаптер. Отклонена: object-массив `final_obs` и лишний слой словарей на каждом такте.

### D4. Воркеры: spawn, протокол, потоки

- Контекст `multiprocessing.get_context("spawn")` на всех ОС. Это единое поведение для тестов и Windows.
- Процессы запускаются с `daemon=True`.
- Протокол по `Pipe`: `("reset", seed)`, `("step", actions)`, `("close",)`; ответы — кортежи массивов. Исключение в воркере пересылается как `("error", traceback_str)` и поднимается в главном процессе как `RuntimeError` с текстом трассировки.
- `close()`: послать `close`, затем `join(timeout)`, затем `terminate()` у оставшихся. `CoreVecEnv` поддерживает контекстный менеджер. `train()` закрывает среду в `finally`, так что воркеры гаснут и при исключении, и при Ctrl+C.
- Потоки: перед стартом воркеров главный процесс выставляет `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS` = 1 на время `Process.start()`, и spawn-воркер наследует окружение. В главном процессе вызывается `torch.set_num_threads(cfg.torch_threads)`, по умолчанию `max(1, os.cpu_count() // 2 - M)`, минимум 1.
- Весь запуск — внутри `if __name__ == "__main__":` в `__main__.py`. Код, создающий процессы, на уровне модулей не исполняется.

### D5. Seeds

`np.random.SeedSequence(cfg.seed).spawn(M)` → по одному целому seed на батч (`generate_state(1)[0]`). При первом `reset()` каждый батч вызывает `core.reset(seed=seed_i)`. Последующие эпизоды берут старты из генератора ядра (автосброс), что детерминировано. SB3 сеет torch и своё через `PPO(seed=cfg.seed)`.

Побитной воспроизводимости весов не обещаем: cuDNN, атомарные операции и порядок редукций на GPU. Среда же воспроизводима (`rl-environment`).

### D6. PPO и значения по умолчанию

| параметр | значение | почему |
|---|---|---|
| M × N | 5 × 512 | 6 физических ядер: 5 воркеров и главный процесс; N = 512 близко к насыщению ядра (D-контекст) |
| n_steps | 64 | 2560 машин × 64 = 163 840 сэмплов на итерацию; 3.2 с езды на отрезок, длинный горизонт даёт bootstrap |
| batch_size | 16 384 | 10 минибатчей на эпоху; на GPU и на CPU эффективно |
| n_epochs | 5 | — |
| learning_rate | 3e-4 | стандарт PPO |
| gamma | 0.995 | горизонт ≈ 200 тактов = 10 с, хватает на торможение перед шпилькой после прямой |
| gae_lambda | 0.95 | — |
| clip_range | 0.2 | — |
| ent_coef | 0.0 | исследование даёт гауссов шум; держит разброс, но не среднее действия (D14) |
| vf_coef, max_grad_norm | 0.5, 0.5 | — |
| сеть | раздельные pi/vf [256, 256], Tanh | вход 98, выход 2; маленькая сеть |
| log_std_init | −0.5 | σ ≈ 0.6 вместо 1.0, меньше хаоса педалей на старте |
| total_steps | 30 млн | ≈ 10 мин сбора на десктопе (~55–70 тыс./с), с запасом до 50 млн |
| checkpoint_every | 2 млн | — |
| eval_every | 3 млн | одна оценка — до ≈ 25 с; ≈ 10 оценок за 30 млн |

Все значения лежат в `TrainConfig`. Флаги CLI: `--steps`, `--procs`, `--cars`, `--seed` и гиперпараметры PPO `--lr`, `--ent-coef`, `--epochs`, `--batch-size`. Без `--batch-size` размер по умолчанию уменьшается до одного отрезка сбора, если не помещается в него. Алгоритм задаётся полем `algo`: `ppo` строит `PPO("MlpPolicy", ...)`, а `sac` проходит валидацию конфига, но `train()` поднимает `NotImplementedError` до создания папки и процессов (спека «Выбор алгоритма»).

**Альтернатива:** VecNormalize для наград и наблюдений. Отклонена: масштабы среды постоянные, награда уже ≲ 1, а скользящая статистика осложнила бы перенос чекпойнтов между машинами.

### D7. Устройство

`resolve_device("auto")` → `"cuda"`, если `torch.cuda.is_available()`, иначе `"cpu"`. Явный `"cuda"` без CUDA — ошибка до создания папки запуска. Фактическое устройство пишется в `config.json`.

У SB3 есть предупреждение, что PPO с MlpPolicy лучше гонять на CPU. При батче 16 384 на GPU это не так, поэтому предупреждение глушим. Проверим замером на десктопе (задача бенчмарка).

### D8. Папка запуска, метрики, оценка, лучший чекпойнт

```
 runs\<name>\                        name = --name или ГГГГММДД-ЧЧММСС-<track>
   config.json      {"train": ..., "env": ..., "car": ..., "device": "cuda",
                     "reference_lap": 61.9, "versions": {"python", "torch", "sb3", "numpy"}}
   checkpoints\step_<n>.zip, final.zip, interrupted.zip
   best.zip         + best.json {"step", "lap1", "lap2", "valid", "reason"}
   tb\              журналы tensorboard
```

- Папка создаётся через `mkdir(exist_ok=False)`. Если имя занято — ошибка, папка не трогается.
- `MetricsCallback` копит события из `infos` (`reason`, `lap_time`, `lap_valid`) между `_on_rollout_end` и пишет в журнал:
  - `episodes/reason_{off,spin,stop,time}` — доли, в сумме 1;
  - `laps/valid_time_mean`, `laps/valid_time_min`, `laps/count`;
  - `actions/throttle_on`, `actions/brake_on` — доли сэмплированных (до обрезки) действий с педалью > 0 и < 0. Падение `brake_on` к нулю — признак того, что агент перестал пробовать тормоз (D14).

  Средние награда и длина эпизода — от `VecMonitor` (стандартные `rollout/ep_rew_mean` и `ep_len_mean`).
- `EvalCallback` каждые `eval_every` шагов строит в главном процессе свой `RaceEnvCore(n=1)` (один раз), вызывает `evaluate(core, as_policy(model))` и пишет `eval/lap1`, `eval/lap2`, `eval/valid`, `eval/reason`, `eval/success`. Если результат лучше прежнего — `model.save(best.zip)` и `best.json`.

  Порядок сравнения (спека «Лучший чекпойнт»): ключ `(0, lap2)` при действительном lap2; `(1, lap1)` при действительном lap1 без lap2; иначе `(2, ∞)`. Лучше меньший ключ.
- Чекпойнты: `CheckpointCallback`-подобный по `checkpoint_every`, плюс `final.zip` в конце. Ctrl+C ловится вокруг `learn()` (`KeyboardInterrupt`) → `interrupted.zip`, закрытие воркеров, затем исключение пробрасывается дальше.

### D9. Эталон и критерий

`reference_lap_time(track, params, cfg)`:
- профиль `v = safe_speed_profile(track, params, a_ref=g)` на сетке трассы;
- время = Σ ds_i / v̄_i по отрезкам сетки, где v̄ — гармоническое среднее концов отрезка (для постоянной скорости это точно);
- профиль замкнут (летящий круг), поэтому последний отрезок соединяет конец с началом.

`is_success(result, t_ref)` ⇔ `result.lap2_valid and result.lap2 < t_ref`.

Команда `python -m racing.train.eval RUN [--checkpoint best|final|<file>] [--device cpu]` печатает lap1, lap2, эталон, причину и вердикт. Код выхода — 0 при успехе, 1 иначе, 2 при ошибке аргументов или отсутствии папки.

Критерий завершения этапа (не часть спеки, проверяется задачей): `technical`, seeds 0, 1, 2, настройки по умолчанию; все три запуска успешны. Таблица результатов идёт в README.

### D10. Просмотр агента

`python -m racing.train.watch RUN [--checkpoint best] [--speed 1.0] [--size 1600x900] [--fps 60] [--max-frames N]`.

```
 кадр:  события -> acc += wall_dt * speed (если не пауза)
        пока acc >= T:  prev = session; obs -> policy -> core.step(a, autoreset=False); acc -= T
                        если reason != none: показать причину, через end_pause (2 c) reset_cars(линия)
        alpha = acc / T
        рисуем сессию с состоянием машины, интерполированным prev -> текущий по alpha
        (x, y линейно, psi через wrap_angle), HUD, оверлей
```

- Машиной управляет тот же `RaceEnvCore(n=1)` с конфигом среды из `config.json`. Поэтому правила действий и времена кругов совпадают с `evaluate`: такой же старт `reset_cars(линия, vx=0)` и тот же детерминированный такт. Интерполяция только для рисования: экран отстаёт на один такт (50 мс), зато машина движется плавно на любой частоте кадров.
- Рисование: `draw_frame` на копии `Session` (`dataclasses.replace` с интерполированным массивом `state`), камера через `follow`.
- HUD: `hud_model(..., steer_u=core.u[0], throttle, brake=core.pedals[0], assist=False, ...)` плюс оверлей `TextCache`: имя запуска и чекпойнта, эталон, причина конца.
- Клавиши: пары клавиша→`Action` из `render.devices.KEY_ACTIONS`, а применяются только RESTART, PAUSE, ZOOM_IN/OUT, CAMERA; QUIT — Ctrl+Q и закрытие окна. Руль, педали, передача, восстановление и ассист игнорируются. Геймпад не подключаем.
- Множитель скорости только меняет темп накопления `acc`. Потолок — не больше 20 тактов агента за кадр, чтобы просмотр не завис на медленной машине.
- Загрузка политики всегда на `cpu`, если явно не указано иное (D11).

### D11. Загрузка политики

`load_run(path, checkpoint="best", device="cpu")`:
- читает `config.json` → трасса по имени, `CarParams(**car)`, `EnvConfig(**env)` (кортеж `render_size` восстанавливается);
- вызывает `PPO.load(file, device=device)`;
- сверяет `model.action_space.shape` с `(ACTION_DIM,)`. При несовпадении — `ValueError` «checkpoint has N actions, the environment expects 2 (steer, pedal); retrain the run». `eval` и `watch` печатают её и выходят с кодом 2.

`as_policy(model)` возвращает `lambda obs: model.predict(obs, deterministic=True)[0]`. Действие обрезается до [−1, 1] средой, но SB3 и так клипует по `action_space`.

Если `best.zip` нет (оценки ещё не было), `checkpoint="best"` падает на `final.zip`, а если нет и его — на последний `step_*.zip`, с предупреждением.

### D12. Зависимости и установка

`pyproject.toml`:

```toml
[project.optional-dependencies]
dev = ["pytest"]
rl  = ["torch>=2.6", "stable-baselines3>=2.4,<3", "tensorboard"]
```

Порядок установки в README (PowerShell) важен. Если сначала выполнить `pip install -e .[rl]`, поставится CPU-сборка torch.

```powershell
# десктоп с NVIDIA: сначала CUDA-сборка torch
python -m pip install torch --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e ".[rl,dev]"
# ноутбук: просто
python -m pip install -e ".[rl,dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`racing/train/__init__.py` импортирует torch и stable_baselines3 в `try`. При `ImportError` выдаётся сообщение: «нужны extras rl: python -m pip install -e ".[rl]"». Тесты `tests/train/` начинаются с `pytest.importorskip("torch")` и `pytest.importorskip("stable_baselines3")`. Отдельный тест `tests/env/test_imports.py`, уже существующий, следит, что ядро не тянет torch. Его нужно дополнить проверкой рендера.

### D13. Тесты

- Конфиг: значения по умолчанию, ошибки с именем поля, `sac` → `NotImplementedError` без папки, round-trip JSON.
- `CoreVecEnv inproc`: формы; done/`TimeLimit.truncated`/`terminal_observation` на подстроенных случаях. Для выезда — машина ставится к краю и подаётся полный руль. Для лимита — конфиг с маленьким `time_limit`. Плюс seeds батчей.
- `workers` против `inproc`: M = 2, N = 4, 200 тактов — побитное равенство. После `close()` воркеры мертвы. Исключение в воркере доходит до главного процесса. Тест медленный (spawn ≈ 1–2 с), но не `slow`.
- Эталон: `circle` с известным R — формула 2πR/√(gR) с точностью 1e-3 (если v_safe < v_max). `is_success` на синтетических `EvalResult`.
- Лучший чекпойнт: порядок ключей на синтетических результатах.
- Smoke: `train()` с `inproc`, M = 1, N = 8, `total_steps` ≈ 2048, `n_steps` = 64, `batch_size` = 256, eval и чекпойнт на малых шагах, `device=cpu`. Проверяем состав папки, загрузку `load_run` на cpu и детерминизм `as_policy`.
- Оценка запуска: код выхода 1 для smoke-политики, которая почти наверняка не проходит круг, и 2 для несуществующей папки.
- Просмотр: тест без окна (`SDL_VIDEODRIVER=dummy`) — `--max-frames 30` → код 0. Отдельно — логика кадра с подменёнными часами: при множителе 2 время симуляции = 2 × время стены ± T; интерполяция даёт разные позиции внутри такта; пауза.

### D14. Педаль одной осью

Действие — `[руль, педаль]`, `ACTION_DIM = 2`. `apply_actions`: газ = max(p, 0), тормоз = max(−p, 0). Память в наблюдении по-прежнему хранит газ и тормоз, поданные в физику, поэтому D = 98 и `observe` не меняются.

Механизм провала раздельных педалей (Context, `technical-2`):
- В начале обучения до 36–74 % эпизодов кончаются остановкой. Случайный тормоз при малой скорости ведёт к ней, и PPO быстро сдвигает среднее тормоза вниз.
- Тормоз — отдельное измерение: «никогда не тормозить» стоит политике только этого измерения. Когда среднее ушло к −1, при σ ≈ 0.5 тормоз срабатывает в единицах процентов шагов, и выгоду торможения перед поворотом агент почти не видит.
- Награда за энтропию держит σ, но не среднее (`probe-ent`).

На одной оси «никогда не тормозить» значит «всегда газ», а с полным газом поворот не пройти, поэтому градиент сам тянет среднее педали вниз перед поворотами. Заодно исчезает одновременное нажатие газа и тормоза, которое гонщику не нужно.

**Альтернативы:**
- `ent_coef` > 0 — проверено, не держит среднее.
- Начальный сдвиг среднего тормоза — средство на старте, механизм схлопывания остаётся.
- Смягчить условие остановки — меняет конец эпизода и награду за стояние сильнее, чем пространство действий.

## Risks / Trade-offs

- [Эталон по 1g может оказаться слишком лёгким или слишком трудным, ведь машина с прижимной силой держит больше 1g, а мощности на разгон с 1g на высокой скорости может не хватить] → эталон — консервативная планка уровня 1. Если PPO стабильно далеко ниже или упирается выше, это сигнал для обсуждения, а не повод менять формулу молча. Фактическое значение эталона для `technical` фиксируется в README.
- [PPO не достигнет критерия за 30 млн шагов] → **сработал** на `technical`: агент не учится тормозить. Причина — блокировка передних колёс при тормозе сильнее ≈ 0.5 (`docs/experiments.md`). Решение (масштаб тормоза в среде или ABS в физике) и критерий на `technical` перенесены в следующее изменение; критерий этого изменения — `circle`.
- [Тормоз снова схлопнется и при одной оси] → **сработал** (`technical-3`). `actions/brake_on` показал это за первые 3 млн шагов. Причина и следующий шаг — в пункте выше.
- [Оценка в главном процессе тормозит обучение: ≈ 25 с на оценку, ~20–30 % времени при сборе 55–70 тыс./с] → `eval_every` в конфиге. Вынос оценки в отдельный процесс отложен (Non-Goals).
- [Накладные расходы на передачу данных между CPU и GPU на каждом такте при 2560 наблюдениях] → массивы небольшие (≈ 1 МБ). Замер на десктопе. Если GPU окажется медленнее, конфиг `device=cpu`.
- [Окружение spawn на Windows: забытый `if __name__ == "__main__"` или тяжёлый импорт в воркере] → вся инициализация воркера в `worker.py`, тест режима `workers` гоняется на Windows.
- [Зависшие воркеры после аварийного завершения] → `daemon=True`, `finally: close()`, `terminate()` по таймауту.
- [Агент свешивает колёса за край — так и задумано правилом «4 колеса»] → это не баг. Упомянуть в README в разделе про просмотр.
- [Просмотр отстаёт на один такт из-за интерполяции] → 50 мс незаметно, а времена кругов считает ядро без интерполяции.

## Migration Plan

Новый пакет и extras, плюс изменение действий среды (D14). Запуски, обученные с тремя действиями, не загружаются (`load_run` выдаёт ошибку) и переобучаются. Ручная езда (`racing.render`) не затронута: она подаёт команды физике напрямую. Откат — удалить `src/racing/train`, `tests/train`, extras `rl` и вернуть `apply_actions` и `ACTION_DIM = 3`.

## Open Questions

- Окончательные дефолты `eval_every` и `torch_threads` уточнятся по замеру на десктопе в следующем изменении. Это значения конфига, спеки от них не зависят.

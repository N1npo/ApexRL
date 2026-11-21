# Tasks

Все команды — для PowerShell из корня репозитория с активированным venv (`.\.venv\Scripts\Activate.ps1`).

Порядок работы: каждая задача реализации идёт после своего теста. Сначала тест падает (красный), потом становится зелёным.

Где что лежит: требования — `specs/rl-training/spec.md` и `specs/agent-viewer/spec.md`, решения — `design.md`.

Особенности пакета:
- `tests/train/` начинается с `pytest.importorskip("torch")` и `pytest.importorskip("stable_baselines3")`.
- Код, создающий процессы, запускается только из `if __name__ == "__main__":`.

## 1. Зависимости и каркас

- [ ] 1.1 Добавить в `pyproject.toml` extras `rl = ["torch>=2.6", "stable-baselines3>=2.4,<3", "tensorboard"]` и выполнить `python -m pip install -e ".[rl,dev]"` на ноутбуке (design D12). Проверка: `python -c "import torch, stable_baselines3, tensorboard; print(torch.__version__, stable_baselines3.__version__, torch.cuda.is_available())"` выводит версии и `False`.
- [ ] 1.2 Создать пакет `src/racing/train/`. В `__init__.py` — описание направления зависимостей и проверка импорта torch/SB3 с `ImportError`, где сказано «python -m pip install -e ".[rl]"» (design D1, D12). Создать `tests/train/` с `__init__.py` и `conftest.py`: importorskip, `SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`. Проверка: `python -c "import racing.train"` выполняется; `pytest tests/train` собирается.
- [ ] 1.3 Тест в `tests/env/test_imports.py`, в отдельном процессе: импорт `racing.physics`, `racing.track`, `racing.sim`, `racing.env`, `racing.render` не загружает `torch` и `stable_baselines3` (`sys.modules`). Тест в `tests/train/`: при подменённом отсутствии torch (`sys.modules["torch"] = None` в подпроцессе) импорт `racing.train` даёт `ImportError` с текстом про extras `rl` (spec «Независимость ядра от библиотек обучения»). Проверка: `pytest tests/env/test_imports.py tests/train` зелёный.

## 2. Конфиг обучения, устройство, эталон

- [ ] 2.1 Тест `tests/train/test_config.py`:
  - значения по умолчанию (`technical`, `ppo`, `auto`, M = 5, N = 512, γ = 0.995 и остальное из таблицы design D6);
  - ошибки с именем поля: N = 0, M = 0, `algo="dqn"`, `track="moon"`, γ вне (0, 1), `batch_size` > M·N·n_steps;
  - round-trip `to_json`/`from_json` вместе с `EnvConfig` и `CarParams`, включая кортеж `render_size`;
  - `resolve_device("auto")` на машине без CUDA → `cpu`; `resolve_device("cuda")` без CUDA → ошибка (подмена `torch.cuda.is_available`).

  Проверка: тест красный.
- [ ] 2.2 Реализовать `TrainConfig`, реестр трасс, валидацию, JSON и `resolve_device` в `racing/train/config.py` (design D2, D6, D7). Проверка: `pytest tests/train/test_config.py` зелёный.
- [ ] 2.3 Тест `tests/train/test_reference.py`:
  - на `circle()` эталон = 2πR/√(g·R) с относительной точностью 1e-3; тест сам проверяет, что √(g·R) < v_max;
  - на `technical()` эталон конечен и лежит в [50, 80] с;
  - `is_success` на синтетических `EvalResult`: действительный lap2 на 2 с быстрее → True; быстрее, но недействительный → False; lap2 = None → False; равен эталону → False.

  Проверка: тест красный.
- [ ] 2.4 Реализовать `reference_lap_time` и `is_success` в `racing/train/reference.py` (design D9). Проверка: `pytest tests/train/test_reference.py` зелёный; значение для `technical` напечатать и записать в design (Context).

## 3. Векторная среда для SB3 в процессе

- [ ] 3.1 Тест `tests/train/test_vecenv.py` для режима `inproc`:
  - M = 2, N = 8 → `num_envs == 16`, `reset()` даёт (16, 98) float32, `step` даёт награды (16,), done (16,), список из 16 info;
  - выезд: машина у края с полным рулём → done, `TimeLimit.truncated` False, `terminal_observation` формы (98,) равно последнему наблюдению эпизода, а возвращённое наблюдение — новое;
  - лимит: `EnvConfig(time_limit=0.5)` → done и `TimeLimit.truncated` True на 10-м такте;
  - закрытый круг → `lap_time` и `lap_valid` в info;
  - seed: батчи стартуют по-разному, повторный `seed(7); reset()` воспроизводит старты;
  - `env_is_wrapped` → все False.

  Проверка: тест красный.
- [ ] 3.2 Реализовать `BatchCore` (`batch.py`) и `CoreVecEnv` в режиме `inproc` (`vecenv.py`), seeds через `SeedSequence` (design D3, D5). Проверка: `pytest tests/train/test_vecenv.py` зелёный; `stable_baselines3.common.env_checker` не применим к VecEnv, поэтому дополнительно короткий `PPO("MlpPolicy", env, n_steps=8, batch_size=64).learn(256)` в тесте проходит без ошибок.

## 4. Воркеры

- [ ] 4.1 Тест `tests/train/test_workers.py`:
  - M = 2, N = 4, seed 3, 200 тактов одинаковых случайных действий в режимах `inproc` и `workers` — побитное равенство наблюдений, наград, done, `TimeLimit.truncated` и `terminal_observation`;
  - после `close()` все процессы-воркеры не живы за 5 с;
  - исключение в воркере (неверная форма действий, отправленная в обход проверки) доходит до главного процесса как `RuntimeError` с трассировкой, и воркеры закрываются;
  - контекстный менеджер закрывает воркеры.

  Проверка: тест красный.
- [ ] 4.2 Реализовать `worker.py` и режим `workers` в `CoreVecEnv`: spawn, протокол по Pipe, `daemon=True`, однопоточные BLAS-переменные при старте, `close`/`join`/`terminate` (design D4). Проверка: `pytest tests/train/test_workers.py` зелёный на Windows.
- [ ] 4.3 Скрипт `scripts\bench_vecenv.py`: случайные действия, режимы `inproc` (M = 1, N = 512/1024) и `workers` (M = 2…6, N = 512), таблица машино-тактов/с. Цель — ≥ 40 тыс. при M = 5, N = 512 на ноутбуке (design Goals). Проверка: `python scripts\bench_vecenv.py` печатает таблицу и вердикт; результат ноутбука записать в design (Context).

## 5. Запуск обучения

- [ ] 5.1 Тест `tests/train/test_best.py` на чистой функции ключа лучшего результата: действительный lap2 лучше любого без него; меньший lap2 лучше; без lap2 — действительный lap1; выезд хуже всего и не заменяет прежний лучший (spec «Лучший чекпойнт», design D8). Проверка: тест красный, затем реализовать ключ в `callbacks.py` — зелёный.
- [ ] 5.2 Тест `tests/train/test_run.py`, smoke (`inproc`, M = 1, N = 8, `total_steps` = 2048, `n_steps` = 64, `batch_size` = 256, `checkpoint_every` = 1024, `eval_every` = 1024, `device` = `cpu`, `eval_time_limit` уменьшен, папка во `tmp_path`):
  - папка содержит `config.json` (с фактическим устройством, эталоном, версиями), `checkpoints\step_*.zip`, `final.zip`, `best.zip` и `best.json`, журнал в `tb\`;
  - журнал содержит `episodes/reason_*` в сумме 1 и `eval/lap2`;
  - повторный запуск с тем же именем → ошибка, файлы не изменились (сравнение mtime и размеров);
  - `algo="sac"` → `NotImplementedError`, папка не создана;
  - имитация `KeyboardInterrupt` из колбэка → `interrupted.zip` сохранён, исключение проброшено.

  Проверка: тест красный.
- [ ] 5.3 Реализовать `run.py` (`train(cfg)`, создание папки, PPO с параметрами D6, `VecMonitor`, `finally: env.close()`, Ctrl+C → `interrupted.zip`) и `callbacks.py` (`MetricsCallback`, `EvalCallback`, периодические чекпойнты) (design D6–D8). Проверка: `pytest tests/train/test_run.py` зелёный за < 60 с.
- [ ] 5.4 CLI `python -m racing.train` (`__main__.py`): флаги `--name`, `--track`, `--device`, `--steps`, `--procs`, `--cars`, `--seed`, `--mode inproc|workers`, `--runs-dir`. Вся работа внутри `if __name__ == "__main__":`. Тест `tests/train/test_main.py`: разбор аргументов в `TrainConfig` и ошибка с именем поля при `--cars 0`. Проверка: тест зелёный; `python -m racing.train --name smoke --steps 20000 --procs 2 --cars 64 --mode workers --device cpu` завершается и создаёт `runs\smoke\`.
- [ ] 5.5 README: раздел «Обучение» — установка extras `rl` (ноутбук и десктоп с `--index-url` CUDA-сборки и проверкой `torch.cuda.is_available()`), команда обучения, состав папки запуска, `tensorboard --logdir runs`, ключевые метрики. Проверка: команды раздела выполняются как написано на ноутбуке.

## 6. Загрузка политики и оценка запуска

- [ ] 6.1 Тест `tests/train/test_policy.py` на папке smoke-запуска (фикстура уровня модуля):
  - `load_run(path, "best", device="cpu")` восстанавливает трассу, `CarParams` и `EnvConfig`, равные исходным;
  - `as_policy` даёт действие (1, 3) в [−1, 1], и одинаковое наблюдение даёт одинаковое действие;
  - без `best.zip` загружается `final.zip` с предупреждением.

  Перенос CUDA → CPU проверяется в задаче 8.2. Проверка: тест красный.
- [ ] 6.2 Реализовать `policy.py` (design D11). Проверка: `pytest tests/train/test_policy.py` зелёный.
- [ ] 6.3 Тест `tests/train/test_eval_cmd.py`: оценка smoke-запуска печатает lap1/lap2/эталон/причину/вердикт и возвращает 1 (политика не успешна); несуществующая папка → код 2 и сообщение. Затем реализовать `eval.py` (design D9). Проверка: тест зелёный; `python -m racing.train.eval runs\smoke` печатает результат. Дописать команду в README.

## 7. Просмотр агента

- [ ] 7.1 Тест `tests/train/test_watch.py` на логике кадра с подменёнными часами, поверхностью и без окна:
  - множитель 2, 100 кадров по 50 мс стены → время симуляции 10 с ± T;
  - внутри одного такта интерполированные позиции соседних кадров различаются при скорости > 0;
  - пауза останавливает время и такты, после снятия — без рывка;
  - выезд (подставная политика «полный руль») показывает причину «выезд» и через `end_pause` ставит машину на линию старта, лучший круг сохраняется;
  - клавиши руля и педалей ничего не меняют, а Enter перезапускает;
  - времена кругов подставной политики совпадают с `evaluate` той же политики.

  Проверка: тест красный.
- [ ] 7.2 Реализовать `watch.py`: цикл D10, интерполяция состояния для рисования, `draw_frame`, `hud_model` + оверлей (запуск, чекпойнт, эталон, причина), клавиши из `KEY_ACTIONS` с фильтром, потолок 20 тактов на кадр, загрузка на `cpu` (design D10). Проверка: `pytest tests/train/test_watch.py` зелёный.
- [ ] 7.3 Тест CLI: `python -m racing.train.watch <smoke-run> --max-frames 30` при `SDL_VIDEODRIVER=dummy` завершается с кодом 0; несуществующая папка → ненулевой код и сообщение. Проверка: тест зелёный; вручную на ноутбуке `python -m racing.train.watch runs\smoke` открывает окно, машина едет. Дописать в README раздел «Просмотр агента»: команда, клавиши, примечание, что свешивание колёс за край — ожидаемое поведение по правилу «4 колеса».

## 8. Десктоп: установка, замеры, обучение до критерия

- [ ] 8.1 На десктопе (i5-12400F, RTX 4070 Ti SUPER): установить CUDA-сборку torch и пакет по README. Проверка: `torch.cuda.is_available()` → True; `pytest` зелёный целиком.
- [ ] 8.2 Замеры на десктопе: `python scripts\bench_env.py`, `python scripts\bench_vecenv.py`; короткое обучение 2 млн шагов на `cuda` и на `cpu` — сравнить шаги/с. По результату уточнить дефолты `torch_threads` и `eval_every` (design Open Questions). Чекпойнт с десктопа (`cuda`) скопировать на ноутбук и проверить `python -m racing.train.eval` и `watch` на CPU. Проверка: таблица замеров и выбранные дефолты записаны в design и README; оценка на ноутбуке даёт те же времена кругов, что на десктопе.
- [ ] 8.3 Обучение на `technical` с настройками по умолчанию, seeds 0, 1, 2: `python -m racing.train --name tech-s<seed> --seed <seed>`. Проверка: `python -m racing.train.eval runs\tech-s<seed>` для всех трёх возвращает код 0 (летящий круг действителен и быстрее эталона). Если критерий не достигнут — поднять бюджет по плану из design (Risks) и записать, что пришлось менять.
- [ ] 8.4 README: таблица результатов (seed, время круга с места, летящий круг, эталон, шаги, время обучения, железо). Проверка: таблица есть, значения совпадают с выводом `racing.train.eval`; `pytest` зелёный на ноутбуке.

## Workflow follow-up

- Архивировать изменение после выполнения критерия (задача 8.3) и ревью.
- После архивации проверить, что `openspec/specs/rl-training` и `openspec/specs/agent-viewer` созданы и `openspec validate --specs` проходит.

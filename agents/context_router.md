# Context Router

Цель: выбрать минимальный контекст, одну основную роль и не более одного
специализированного reviewer. Полные правила находятся в `AGENTS.md`.

## Inputs

Всегда читать:

- запрос пользователя;
- `AGENTS.md`;
- только строки маршрута ниже, относящиеся к задаче.

Не читать старый проект, внешний каталог данных, `artifacts/` или исторические
файлы без прямой необходимости и отдельного разрешения. Ролевые файлы не дают
разрешение на subagent или вычисления.

## Task Modes

- `inspect`: понять файлы и контракты без изменений;
- `plan`: определить scope, gates и acceptance criteria;
- `patch`: сделать разрешённые изменения в текущем репозитории;
- `validation`: проверить claim по фактическому evidence;
- `release`: только для отдельно разрешённого кандидата.

## Routing

| Триггер | Primary context | Primary agent | Reviewer | Проверка |
|---|---|---|---|---|
| Обзор проекта, план, обычная реализация или документация | `README.md`, затем только затронутые code/docs/config | `agents/experiment_manager.md` | обычно нет | статическая или узкие unit-тесты |
| Split, folds, признаки, scaler, metric, causal state, scale classifier, Meta predictions, training/scoring | `docs/data_contract.md`, затронутые source/tests, затем experiment plan/config | `agents/experiment_manager.md` | `agents/leakage_reproducibility_reviewer.md` | контрактные тесты; без fit до gate |
| Freeze split/рецепта/бюджета или подготовка запуска | working plan, `configs/experiment_v1.toml`, `configs/splits_v1.json` | `agents/experiment_manager.md` | `agents/leakage_reproducibility_reviewer.md` | полнота freeze и явное разрешение |
| Заявление о результате, прохождении тестов, L0–L5 или готовности | изменённые файлы и реальный вывод команд | `agents/validation_reviewer.md` | нет | проверка достаточности evidence |
| ZIP/runtime/platform после отбора кандидата | `docs/submission.md`, `src/alpha_connectome/submission.py`, связанные scripts/tests | `agents/experiment_manager.md` | reviewer по затронутому риску | callback, затем отдельно разрешённый runtime/score |
| Bug, regression, crash, stack trace, failing/flaky test | минимальные связанные code/tests/logs | workflow `bug-reproducer` | по найденному риску | read-only до двух отдельных одобрений |

## Правила выбора контекста

- `README.md` — обзор, а не доказательство.
- Для данных и метрики приоритетен `docs/data_contract.md`.
- Для конкретного первого эксперимента читать
  `docs/working_plans/global_scale_specialists_residual_20261027.md`,
  `configs/experiment_v1.toml` и `configs/splits_v1.json`.
- `docs/submission.md` не нужен до появления отобранного кандидата.
- Исходники и tests открывать по затронутому модулю, не весь репозиторий.

## Output

Перед нетривиальной работой зафиксировать:

- режим: inspect, plan, patch, validation или release;
- цель и non-goals;
- файлы для чтения, изменения и исключения;
- основную роль и reviewer trigger;
- статус gate split/recipe/budget/explicit run permission;
- допустимые команды и `target validation level`;
- ближайшее действие и его цель.

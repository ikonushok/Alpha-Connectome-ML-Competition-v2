# Временная заморозка проекта — 10.11.2026

Статус: **research snapshot / HOLD для новых запусков**.

## Зафиксированное состояние

- Каноническая таблица исследований: `docs/model_results_v2.md`.
- Лучший exact U512: T01-R r3, WP `0,44697448002899903`.
- Лучший platform SCORE: MG14-R standalone, `0,65211`.
- Последний завершённый опыт: F03-FIXED-HALF, exact U512 WP
  `0,4316348816333315`, шестое место среди реальных кандидатов таблицы.
- Общий comparison membership: exact ordered U512, SHA
  `f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`.
- A16 остаётся неизменяемым контролем отчёта v2; смена контроля требует новой
  версии отчёта.

## Локальное состояние

- `artifacts/` сохранён локально и исключён из Git; размер на момент аудита —
  около 153,4 GiB. Это evidence, weights, predictions и submission-артефакты,
  а не кэш для автоматической очистки.
- `.venv/` сохранён локально; Python `3.12.10`. Точный `pip freeze` записан в
  `requirements-freeze-20261110.txt`.
- `.a12l_frozen_r1_runtime/scripts` и `src` — исторический runtime snapshot.
  Машинные junction-каталоги `artifacts/configs/docs` исключены из Git.
- Внешние Parquet и старый проект не читались и не изменялись при заморозке.

## Валидация snapshot

Команда:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

Результат: **678 passed, 12 skipped, 28 failed, 3 errors** за 358,99 с.
Snapshot не является release-green. Основные классы отказов:

1. устаревшие SHA/freeze bindings после развития кода и документов;
2. T02 publication verifier всё ещё требует историческую строку «T04 закрыт
   без fit», тогда как T04 позднее был явно запущен и записан в таблицу;
3. GPU/Docker тесты не пропускаются при недоступном CUDA/Docker runtime;
4. часть исторических проверок ожидает прежнее содержимое канонических docs.

Эти отказы не исправлялись в рамках заморозки: для production-кода нужен
отдельный воспроизводящий тест и отдельное разрешение на исправление.

Узкая проверка затронутых F03/resource-admission контрактов прошла:
**42 passed** (`test_f03_fixed_half`, `test_f03_u512`,
`test_research_parallel`, `test_research_stage_requests`).

## Gates на момент паузы

- Исходный `configs/splits_v1.json`: `not frozen`, run permission false.
- Исходный `configs/experiment_v1.toml`: recipe specified, implementation freeze
  и review не завершены, run permission false.
- Новое обучение, scoring, Screen/Confirm, ZIP и submission не разрешены.
- U512 остаётся development/reused и не является независимым holdout.

## Возобновление

1. Проверить checkout и локальное наличие `artifacts/` по ссылкам из
   `docs/model_results_v2.md`.
2. Создать окружение Python 3.12 из `requirements-freeze-20261110.txt`; на
   Windows загружать LightGBM и Torch до PyArrow.
3. Устранить drift тестов/freeze bindings без перезаписи исторического evidence
   и получить зелёный CPU-only контрактный набор.
4. Отдельно вернуть CUDA/Docker runtime и повторить GPU-only тесты.
5. Новый эксперимент начинать с task spec, comparison binding, recipe/split
   freeze, resource preflight и отдельного разрешения запуска.

## Что очищено

Удалены только воспроизводимые локальные каталоги: `catboost_info/`, пустой
`build/`, корневые Python `__pycache__/`, `.pytest_cache/` и `.venv/test-tmp`.
Научные evidence, weights, predictions, configs и frozen snapshots сохранены.

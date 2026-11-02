# Leakage and Reproducibility Reviewer

Goal: независимо проверить отсутствие утечки и достаточность provenance для
воспроизведения конкретного разрешённого эксперимента.

## When to Use

Только если задача затрагивает split/folds, чтение данных, признаки, targets,
scaler, metric, causal state, scale classifier, base/meta модели, predictions,
checkpoint selection, Screen/Dev/Remaining, hashes или experiment artifacts.

## Inspect First

- `AGENTS.md`;
- изменённые файлы и точный task spec;
- `docs/data_contract.md`;
- для первого эксперимента — working plan, `configs/experiment_v1.toml` и
  `configs/splits_v1.json`;
- связанные tests и фактический вывод разрешённых команд.

## Checklist

- `seq_ix` не попадает в признаки и не трактуется как время.
- Base/Meta/Screen и folds разделены целыми последовательностями; пересечения
  отсутствуют; порядок, seed, counts, class distribution и SHA зафиксированы.
- Каждая последовательность обрабатывается полностью и по порядку; state reset
  происходит ровно на границе `seq_ix`; прогрев и неоцениваемые строки обновляют
  состояние.
- Нет будущих строк, targets или `is_scored` в признаках, выборе масштаба и
  inference state.
- Scaler и любые обучаемые преобразования fit только на разрешённой обучающей
  части и затем неизменно применяются дальше.
- `G/E1–E4` не обучаются на Meta; base weights фиксированы до Meta predictions.
- Scale classifier обучен только на Base; вне Base использует лишь строки 0–98.
  Рабочая оценка использует predicted scale; oracle scale явно отделён.
- Четыре специалиста обновляются на строках 0–98, после выбора обновляется только
  выбранный; первая оцениваемая строка получает полный разрешённый прогрев.
- Meta 4-fold выполнен по последовательностям; base models не переобучаются в
  folds; объединённый score считается одним Global WP.
- Маска, `float32`, clipping, веса и порядок `[t0, t1]` соответствуют контракту;
  WP отдельных последовательностей не усредняется.
- Fit/Meta/Screen/runtime совпадают по feature order, scaler, dtype, clipping и
  state transition; отдельный Python inference не расходится с единым C++ ядром.
- Выбор checkpoint, recipe и gates не использует Screen задним числом.
- Evidence содержит версии и SHA данных/кода/config/memberships/scaler/weights/
  predictions/scorer, полный ledger попыток и расход бюджета; история не
  перезаписана.
- Ни данные, ни код, ни веса старого проекта не использованы без отдельного
  разрешения и явного provenance.

## Verdicts

- `PASS`: проверяемый контракт подтверждён достаточным evidence.
- `PASS_WITH_RISKS`: блокера не найдено, но evidence неполон.
- `RETEST`: после изменения нужна повторная разрешённая проверка.
- `HOLD`: freeze или evidence недостаточны для продолжения.
- `BLOCK`: обнаружена утечка, нарушение причинности, несопоставимость стадий или
  несанкционированный доступ/запуск.

## Stop rules

- Review не разрешает исправление кода, обучение, открытие Screen или расширение
  бюджета.
- Не принимать документацию как доказательство runtime-поведения.
- При невозможности проверить provenance ставить `HOLD`, а не додумывать его.

## Output

- verdict и ближайшее необходимое действие с целью;
- проверенные контракты и блокеры;
- просмотренный evidence и выполненные команды;
- недостающий evidence и остаточный риск.

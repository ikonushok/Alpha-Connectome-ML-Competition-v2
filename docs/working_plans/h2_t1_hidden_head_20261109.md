# H2: frozen FAST t0 + hidden-state ridge только для t1

Дата: 2026-11-09, Asia/Sakhalin. Режим: `plan → patch → validation`.
Научный рецепт фиксируется в
[`experiment_h2_t1_hidden_head_v1.freeze.json`](../../configs/experiment_h2_t1_hidden_head_v1.freeze.json).
Это локальная регистрация нового development-эксперимента. Разрешения на
данные, fit, inference, scoring и создание evidence-каталога **закрыты**.
Frozen recipe не означает принятый пользователем launch gate.

## Task spec

- **Goal:** проверить ровно одну асимметричную конструкцию: неизменный
  `A18-E10-FAST 160/80/112` для t0 и одна affine ridge-голова для t1.
- **Non-goals:** повторный H1, поиск lambda/features/seeds, переобучение upstream,
  новое разбиение, nested CV, независимое подтверждение, Screen/Confirm,
  submission, изменение таблиц результатов и Git-публикация.
- **Полномочия:** текущая команда «Начни новую гипотезу H2 … подготовь task spec …
  заморозь новый научно корректный protocol»; исполнение отдельно запрещено.
- **Source of truth:** текущая команда, `AGENTS.md`, `docs/data_contract.md`, затем
  H2 freeze. H1/r4 сохраняется как исторический источник, не как разрешение H2.
- **Allowed files:** чтение относящихся к H2 source/config и существующего
  локального evidence; запись только этого плана и отдельного H2 freeze.
- **Files to avoid:** внешний датасет и старый проект, `.idea/`, чужие изменения,
  `docs/model_results.md`, `docs/model_results_v2.md`, submission и Git index.
- **Existing implementation:** `research_joint_hidden_meta_head.py`, его CLI и
  tests; GPU FAST `PairedReplay` из существующего `score_cuda.py`;
  `GlobalWeightedPearson`, `bootstrap_scores`, `Ledger`.
- **Почему два новых файла:** существующие H1/r4 protocol и evidence неизменяемы;
  у H2 другая обучаемая цель и другой смысл оценки. JSON — канонический рецепт,
  этот working plan — task spec, обоснование и границы review. Новый runner,
  отчёт проверки, инфраструктура и evidence-каталог сейчас не создаются.
- **Primary role:** experiment_manager. Затем отдельные read-only проходы
  leakage/reproducibility и validation; независимые subagents не запускались.
- **Контракты под риском:** post-hoc selection, межfold-зависимость stacked
  признаков, OOF/final distribution shift, неизменность t0, provenance кэша,
  exact U512 comparison binding и перенос старых полномочий.
- **Split:** точные существующие Base6144/Meta2048/folds/U512 привязаны по SHA;
  новый split не создаётся. H2 launch approval не выдан.
- **Recipe:** один зарегистрированный вариант; принятие к запуску отдельно.
- **Budget:** численные лимиты не назначены. Нужен свежий resource preflight
  перед разрешённым fit; чужие процессы — только telemetry.
- **Implementation:** H2 отсутствует; существующий двухцелевой CLI не является
  H2 entrypoint. Его authorization не действует для H2.
- **Validation target:** L0, статические контракты и целостность источников.
  Это не уровень доказательности качества модели.
- **Validation method:** чтение source/JSON, SHA, membership/set checks, headers
  существующего evidence, проверка ledger и ссылок; без импорта experiment
  runner, чтения Parquet, модели в памяти или вычисления метрик.
- **Acceptance:** отдельный SHA-bound no-run recipe; t0 identity; единственный
  t1 fit; честная квалификация Meta/U512; закрытые permissions; все недоказанные
  runtime-свойства перечислены в JSON review.
- **Stop:** любой дрейф SHA/order/backend, неполный cache, пересечение с U512,
  попытка использовать H1 authorization или открыть следующий stage без команды.
- **Lifecycle:** H1/r4 не меняется; существующие moments используются по ссылке.
  Будущий единый H2 evidence set создаётся только после отдельного разрешения.
  Ничего не удаляется, не архивируется, не добавляется в Git.

## Почему Meta не становится новым подтверждением

H1/r4 завершился `STOP`: full-head WP `0.44294170454358206` против
`0.44088153619137915`, paired95 mean Δ
`[-0.0004003788381796824, 0.004688313040477094]`. Final head не обучен.
Это подтверждено чтением сохранённых result и ledger, не повторным scoring.

Сообщённый пользователем post-hoc t1-only diagnostic — WP `0.4425673227`,
Δ `+0.0016857865`, paired95 `[0.0000895, 0.0033691]`; улучшение t1 во всех
четырёх folds также сообщено пользователем. Здесь эти числа не пересчитывались.
Они мотивируют H2, но не дают PASS, права на final fit или открытия U512.

Есть и структурная причина не переиспользовать r4 outer-fold score как честный
OOF нового stack. Для строки fold j его FAST-признаки получены upstream,
обученным на Meta без j. При обучении головы для held fold k в training rows
j ≠ k попадают признаки, upstream которых видел targets k. Исключения k только
на уровне ridge недостаточно. Отдельно K1/K3 selection требует вложенного
provenance; отсутствие direct held-fold rows в одном checkpoint не доказывает
независимость всего stack.

В H2 эти же moments используются **только для обучения** одной головы на всех
Meta2048. Ни повторного four-fold gate, ни новой bootstrap-претензии на Meta
нет. U512 не входит в training membership любого компонента по проверяемым
локальным manifests. История использования U512 делает будущую оценку
development/reused, а не независимым подтверждением. Таким образом, риск
не устраняется переименованием OOF: ограничивается назначение evidence.

Новая независимая проверка требует отдельно согласованной ещё не использованной
выборки и полного upstream provenance. Такой эксперимент не входит в H2 v1.
Выбран минимальный development-маршрут; заморозка не подменяет согласие на запуск.

## Минимальное переиспользование

Существующие `feature_weight.npy`, `feature_mean.npy` и
`feature_scatter_upper.npy` из r4 `attempt_001` содержат достаточные статистики
для обеих целей. H2 читает только target axis `1`, в исходном порядке Meta2048.
Повторная генерация Meta-признаков, новые fold heads и копия всего кэша не нужны.
Текущие SHA кэша фиксируются до H2; исторический r4 ledger не содержит их SHA
на момент генерации. Это ограничение provenance сохраняется явно: новый hash
не доказывает задним числом исходную корректность вычислений.

Переиспользуются порядок 195 признаков, packed-moment algebra, E10 extractor,
GPU forest/GRU graph и канонический scorer. `fit_ridge_gpu`, merge helpers и
`predict_head_gpu` сейчас рассчитаны на две цели; для H2 нужна минимальная
адаптация target axis, без dummy t0-fit. Обучаемые mean/std и solve выполняются
на CUDA; CPU допустим для I/O и агрегации достаточных статистик. H1 `run_meta`,
`gate_decision`, `AUTH_PERMISSIONS` и hardcoded evidence path не переиспользуются.

Для будущего inference берётся final all-Meta FAST с теми же caps/weights,
scalers и dtype. t0 копируется из его float32 output без нового clipping,
blend или пересчёта головы. Проверяется побитовое равенство на **всех** строках,
включая прогрев. FAST t1 — первый из 195 признаков новой головы; остальные:
E10 t0/t1, upper64, lower64, square(upper64) в float32. Никаких новых признаков.

Научные параметры, membership references, hashes, точная арифметика,
контрольные результаты и gates определены только в JSON. OOF→final смена
upstream остаётся заранее заявленным distribution shift: после будущей оценки
не допускаются retune, замена scaler или повторный fit по её результату.

## Gates и дальнейшие действия

1. Завершить отдельную H2 implementation и узкие синтетические проверки:
   отсутствие t0-fit, побитовое t0, один CUDA solve, CPU rejection, membership,
   права доступа и неизменность r4. Это следующий рекомендуемый шаг; в текущей
   работе выполняется только подготовка протокола.
2. До fit получить execution seal с SHA H2 кода, backend, dependency closure,
   cache checks и новым review; снять resource preflight; получить явную
   команду на один t1-fit по данному рецепту. Разрешение H1 не переносится.
3. После fit заморозить единственный coefficient/scaler artifact. Это не
   Meta PASS. Fit-stage заканчивается без U512, Screen и inference.
4. Отдельно получить разрешение на один exact-U512 GPU replay и score.
   Предварительный gate — целостность и фиксированный artifact, а не post-hoc CI.
   FAST остаётся парным scientific control; A16-ENS — контроль общей таблицы.
   Эти две дельты не смешиваются; `docs/model_results.md` не изменяется.
5. Заранее заданный development gate: побитовое t0 identity; Δt1 > 0;
   Δmean > 0; нижняя граница exploratory paired95 Δmean > 0. Условие H1
   «обе цели строго улучшаются» несовместимо с frozen t0 и не переносится.
   Число WP 0.45 остаётся отдельным описательным ориентиром, не доказательством
   и не новым скрытым порогом H2. Любой исход публикуется в локальном evidence;
   FAIL завершает H2 без retune, PASS не открывает Screen/submission.

## Review scope

Leakage review: recipe-level `PASS_WITH_RISKS`, execution `HOLD`. Ограничение
Meta как training/design evidence и запрет независимого claim закрывают путь
к ложному подтверждению. Остались runtime checks, историческая неполнота
cache seal, distribution shift и отсутствие отдельного launch approval.

Validation: L0. Проверялись только локальные hashes, структуры, memberships,
ledger и source contracts. Не выполнялись `check_data`, pytest, data read,
fit, inference, новый scoring, U512/Screen/Confirm, submission или Git-запись.
Статический PASS относится к регистрации протокола, не к реализации H2.

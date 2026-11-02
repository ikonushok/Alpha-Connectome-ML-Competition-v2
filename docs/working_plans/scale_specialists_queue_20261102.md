# Очередь продолжения 5+2, 2026-11-02

## Статус после фиксации U512

Команда пользователя от 02.11.2026 зафиксировала единственную базу сводной
таблицы: exact ordered **U512**, 512 последовательностей, 10 189 312 scored rows,
membership SHA `f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`.
Единственный контроль — saved **LightGBM + GRU17, 50/50**:
`t0=0.4051609883`, `t1=0.4213181150`, `mean=0.4132395517`.

Исходный Base/Meta/Screen 5+2 не пересекается с U512: A03 и A10L могут продолжать
ранее разрешённые рецепты и завершить U512 scoring. P3-rebased split A06/A07
пересекается с U512 на 178 `seq_ix`; его fits сохраняются только как несовместимая
история и не используются для U512. Конфиг A06/A07 возвращён к исходному split
с membership SHA `e1d32a7b8c87ec6ec4f7afb78ec0ec63c862a40edd2639df669ef5996081c7f8`.
Повторная проверка 02.11.2026 подтвердила нулевое пересечение Base/Meta/Screen
с U512 и SHA всех 8 residual checkpoints A01 и 4 specialist-head A06;
их train IDs точно соответствуют исходным fold-частям Meta и масштабам Base.
Эти чистые fits допускают reuse после актуального freeze/review; повторять их
из-за временного `split_p3` не требуется. Допуск продолжения фиксируется в
`configs/experiment_shared_v1*.json` и evidence ветви; эта очередь сама fit
не разрешает. Незаполненные стадии A06/A07 остаются обязательной работой.
Ни одна ветвь больше не выполняет P3 или полный C768-D scoring для общей таблицы.

## Полномочия и task spec

Пользователь ранее поручил подготовить очередь экспериментов из плана и запускать
их по мере освобождения ресурсов. U512 не расширяет разрешённые training recipes:
он разрешает их общий scoring. Перечень ниже сохраняет прежний scope. Источник —
[основной план](scale_specialists_followup_20261102.md), §2–5 и §12.
Этот файл задаёт только порядок исполнения. Основной план, текущие frozen
configs и source inventories не редактируются ради обновления очереди.

Режим plan/patch; primary experiment_manager. Reviewer — leakage/reproducibility
перед научным freeze и validation перед claims. Split/рецепты приняты по ссылке
на исходный план; source/implementation freeze каждой новой ветви ещё предстоит.
Новые training recipes по-прежнему требуют прежнего отдельного разрешения;
U512 inference/scoring явно разрешён текущей командой.

Не менять данные, seed, число эпох/деревьев, gate, dtype, initialization или
семейство ради загрузки устройства. Screen, новый независимый Confirm,
seed19/F19, submission/ZIP этой очередью не открываются.

## Приоритеты

A03 и A10L доводятся по ранее разрешённому чистому split до U512. A01/A06/A07
на P3-rebased split не продолжаются и не переиспользуются; для них нужен refit
на исходном чистом split. Остальная очередь не открывается только фактом U512.

| Приоритет | Рецепт | Условие / reuse | Основной ресурс |
|---|---|---|---|
| 1 | A03 ZERO, full + no-E | G0/E0/scaler/gate и Meta predictions A00 по SHA; 16 OOF R-fit + 4 final | Дополнительный GPU slot |
| 2 | A02 E←G fine-tune + G+ control | Immutable G0, четыре E и G+ по рецепту §4; свои LIN/R/no-E | GPU |
| 3 | A00R-B | Final R-STD без повтора готового OOF A00; контроль A01 по SHA после готовности | GPU, затем CPU replay |
| 4 | A04 HALF и A05F FALLBACK | Raw corrections/fold и final R-STD из A00/A00R-B и A01; без нового OOF fit | CPU replay |
| 5 | A10C, full + no-E | A00 G/E reuse; fixed CatBoost C, training-only quantization | CPU, bounded loader |
| 6 | A05P PROB, full + no-E | Frozen gate probabilities вместо one-hot, не подбор confidence | GPU |
| 7 | A09 X1/full | Пять новых GRU, свой LIN/R/no-E | GPU |
| 8 | A09S X1/S4 | Matched family-control для boosting; все строки обновляют state | GPU |
| 9 | A11L | После A09S: GX1-S4 + четыре LGB E, свои LIN/R | CPU + GPU по стадиям |
| 10 | A11C | После A09S и реализации CB loader: четыре CB E | CPU + GPU по стадиям |
| 11 | A12L | После A11L: LGB G, E reuse, свой no-E | CPU + GPU по стадиям |
| 12 | A12C | После A11C: CB G, E reuse, свой no-E | CPU + GPU по стадиям |
| 13 | A08 H96/raw112 | Отдельный backbone-size контроль, свои LIN/R/no-E | GPU |
| 14 | A13 | Анализ OOF; P3 scoring только после полного rebind/refit | CPU |

C1/C2/C3/MIX/C4/T1 — условная следующая часть очереди. До их запуска
необходимо проверить ровно заданные сигналы §5 основного плана:
delta mean≥0.0005, обе target deltas≥−0.001; правила tie-break прежние.
C4 требует положительного сигнала A08 и A09; T1 — допустимых пары и Q*.
Невыполненный gate помечается skipped_by_prespecified_gate, без подмены
порогов/вариантов. Эффекты не складываются арифметически.

## Дополнительный A03 slot и общий admission

Снимок перед решением: за 3.0554 с Python израсходовал 34.5 CPU-с на 20
логических CPU — 56.5%; GPU 16%, свободно 33.58 GiB RAM. WMI LoadPercentage
одновременно показывал 100%, поэтому один этот показатель не используется
как доказательство полной загрузки. Это наблюдение, не прогноз скорости A03.

Сначала допускается только **один** дополнительный CUDA worker: 4 CPU threads,
до 6 GiB process-tree RAM, до 4 GiB VRAM, до 12 GiB own disk. Совокупно максимум
три обучающих worker и 16 CPU threads; реальная суммарная RAM workers до 40 GiB,
device-used VRAM до 12 GiB, минимум 8 GiB available RAM, 2 GiB free VRAM и
32 GiB free disk; новые и ещё живые owned outputs совместно до 96 GiB.
Это делегированное уточнение допуска, не изменение recipe текущих запусков.
CPU/GPU/wall длительность учитывается без автоматических timeouts.

Действующий parallel_workers_v1.json, его registry/journal и загруженные
workers не переписываются. Расширение допуска выполняется в отдельных новых
файлах с собственными synthetic checks и freeze. Оно обязано учитывать живые
v1 reservations/retained artifacts и единственность владельцев lane; запуск
нескольких независимых pools, каждый считающий себя единственным, запрещён.
Проверяется поведение рядом с живыми v1 workers, а не только пустой реестр.
Если совместимое расширение ещё не готово, новый fit ждёт; подготовка кода
продолжается без изменения frozen source других ветвей. Чужие Python — telemetry.

До первого дополнительного fit нужны реальные preflight и доказанная связка
admission нового worker с текущими reservations. Не выдавать свободную VRAM
или низкий график 3D за гарантию ускорения. Сравнивать длительность одинаковых
этапов, CPU/GPU utilization, RSS/commit и disk; добавлять четвёртый fit сейчас
не разрешено. При недостатке ёмкости ждёт новый job; чужие процессы не завершают.

## Хранение, сравнение и продолжение

Один immutable evidence root на эксперимент, stage/fit commit с SHA до перехода
к следующей стадии. Готовые weights, OOF predictions и moments/metrics не
удаляются при сбое final/native/benchmark. Resume сохраняет успешные SHA и
не повторяет завершённый fit. Проверка failure-injection до дорогого запуска.
Нет полного Meta z120 cache в RAM, общие данные читаются readonly по SHA;
ни данные, ни веса старого проекта не импортируются.

Старое правило о полном C768-D отменено. Каждый самостоятельный рецепт должен
иметь нулевое пересечение Fit/Meta/Tune с exact U512. В `docs/model_results.md`
публикуются только U512 WP t0/t1/mean и delta к единственному U512-контролю;
C768-D membership
`921bb02ac431fb88f04a73e0516b30cead6cb5a7b340b96eeb3033ea4618a420`
сохраняется лишь как историческая диагностика без общей delta.

Продолжение событийное: по завершении worker отправляет результат и сведения
об освобождении ресурсов в координирующий чат
01a19959-9aa9-74e3-8ead-b1a3c4c77451 (local). Пользователь прямо поручил такие
итоговые сообщения. Координатор проверяет таблицу, но не запускает следующую
READY-задачу до нового freeze и отдельной команды. Регулярный десятиминутный
мониторинг остаётся отключённым.

Владение: A03 и его новые resource bridge/runner/config/tests — отдельная новая
сессия; действующие SHARED/LGB файлы и процессы она не меняет. Новый task не
создаёт свою копию существующего pipeline, а переиспользует immutable trainers,
метрику, folds, epoch-order и единое native GRU-ядро. Новые файлы оправданы
отсутствием ZERO/full/no-E orchestrator и совместимого дополнительного slot.
До такого implementation/evidence очередь имеет уровень L0; перечисление
не доказывает реализацию или результат. Временные файлы только внутри собственных
каталогов, cleanup лишь после проверки владельца и закрытия всех consumers.

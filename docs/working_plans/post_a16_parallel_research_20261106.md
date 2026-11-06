# Post-A16: ускоренное параллельное исследование

Дата плана: **2026-11-06, Asia/Sakhalin**. Статус: **plan / L0**.

Этот документ объединяет три источника следующих гипотез:

1. ошибки и тупиковые ветви текущего исследования;
2. направления, которые ещё не были проверены;
3. переносимые приёмы из похожих Kaggle-соревнований.

Документ задаёт приоритет, зависимости, оценку затрат и правила параллельного
исполнения. Он **не разрешает** чтение данных, доступ к старому проекту, fit,
Meta/U512/Confirm scoring, platform submission или изменение действующих
workers. Для каждого вычислительного опыта по-прежнему нужны отдельные freeze,
review, resource preflight и разрешение запуска.

## 1. Task spec и текущие gates

- **Goal:** получить первые проверяемые сигналы по наиболее перспективным
  направлениям как можно раньше, не оставляя свободные CPU/GPU/RAM/I/O
  без работы из-за долгих reservations другого эксперимента.
- **Non-goals:** продолжение широкого 5+2-перебора, новая архитектурная «зоология»,
  platform tuning, новый submission, изменение научных результатов прошлых
  опытов или запуск из этого документа.
- **Source of truth:** `AGENTS.md`, `docs/data_contract.md`, текущая U512-таблица
  `docs/model_results.md`, затем этот план для порядка продолжения. Исторические
  планы сохраняют provenance, но не определяют новый приоритет.
- **Existing implementation:** переиспользуются data reader, causal state,
  scorer, `research_scale.py`, prediction/moment combiners и stage leases из
  `research_parallel.py`. Новый dated plan нужен, потому что существующие
  `global_scale_specialists_*` и `scale_specialists_queue_*` организованы вокруг
  5+2 и статических worker reservations и не покрывают post-A16 направления.
- **Knowledge destination:** этот документ — канонический план; численные
  результаты новых ветвей заполняются в `docs/research_report_v2.md`; текущая
  U512-таблица `docs/model_results.md` остаётся источником контрольного A16;
  будущий execution evidence — в одном evidence set на эксперимент.
- **Prepared planning artifacts:** specs `configs/research_v2_t00_t06.spec.json`,
  отключённая очередь `configs/research_v2_work_conserving_queue_v3.json` и
  чистый planner `src/alpha_connectome/research_queue_v3.py`. Они не являются
  freeze, preflight или разрешением вычислений.
- **Files to avoid:** старый проект, внешний dataset, `artifacts/`, `.idea/` и
  пользовательские незатронутые файлы без отдельной команды.
- **Primary role:** experiment manager.
- **Reviewer trigger:** leakage/reproducibility для split, q, features, OOF,
  retrieval, target transforms и comparison binding; validation перед claims.
- **Split:** `draft` для новых опытов; существующие Base6144/Meta2048/U512 не
  становятся автоматически split нового рецепта.
- **Recipe:** `draft`; ниже зафиксированы гипотезы и минимальные контроли, но не
  численные training recipes.
- **Budget:** открыт; приведённые сроки и ресурсы — оценки планирования, не caps.
- **Run/data/U512/Confirm/submission permission:** не предоставлены этим планом.
- **Implementation:** not started.
- **Validation target:** L0 статической согласованности плана.

## 2. Исходное положение и решение о смене приоритета

На пользовательском снимке leaderboard лидер имеет `0,67586`, строка `ilyai` —
`0,67166`; разница `0,00420`. Текущий кандидат v2 A16 имеет platform SCORE
`0,64829`, exact U512 `0,429949`. Если `ilyai` — текущая команда, v2 прежде
всего должен восстановить и объяснить собственный разрыв `0,02337`, а не
продолжать улучшать слабую изолированную базу.

Главные наблюдения из завершённых опытов:

- максимальный прирост последней волны дал ансамбль: A14 `0,421983` и
  A11L-LIN `0,421492` вместе дали A16 `0,429949`; platform A14→A16 вырос на
  `0,00452`;
- специалисты по q, shared heads/adapters и H96 обычно уступили matched LIN;
- все ненулевые targets лежат на одной из четырёх q-решёток, но q применялся
  главным образом для hard routing, а не для канонизации цели;
- X1 содержит только raw, diff1, EMA16 и EMA128; явная relational и
  multi-horizon feature engineering почти отсутствует;
- U512 многократно использован и остаётся development/reused, поэтому новые
  варианты нельзя неограниченно подбирать по нему;
- старый лучший submission не включён в общий prediction-level анализ.

Отсюда решение:

1. **закрыть как низкоприоритетные** дальнейшие scale-specialist micro-variants,
   H96/H128 и широкий перебор Mamba/Transformer/SSM без нового сигнала;
2. **сначала** проверить дешёвые prediction-level и target-structure гипотезы;
3. **параллельно** открыть независимые feature-first и retrieval tracks;
4. эскалировать вычисления только внутри ветви, прошедшей свой gate; отрицательный
   или незавершённый gate одной ветви не блокирует подготовку и screening других.

### 2.1. Что именно переносится из опыта Kaggle

Kaggle-решения ниже не доказывают качество на текущих данных и не разрешают
копировать competition-specific leakage. Они используются только как prior для
порядка проверок:

| Соревнование и первичный разбор | Наблюдение | Перенос в этот план | Что не переносится |
|---|---|---|---|
| [Ubiquant, 1-е место](https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy) | Feature engineering и 5-fold LGBM/TabNet дали основной прирост | T05 feature-first и T07 fold ensemble | Их time/group semantics без проверки |
| [G-Research Crypto, 2-е место](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/nathaniel-maddux-2nd-place-solution) и [3-е место](https://www.kaggle.com/competitions/g-research-crypto-forecasting/writeups/gaba-3rd-place-solution) | Простой boosting, быстрый feature loop, полный data use и относительные признаки между сущностями | T05 relational features и быстрый LightGBM pilot | Доступ к чужому текущему test state |
| [Optiver RV, 1-е место](https://www.kaggle.com/competitions/optiver-realized-volatility-prediction/discussion/274970) | Nearest-neighbour aggregates дали больше, чем усложнение learner | T06 prefix retrieval по Fit prototypes | Восстановленный future/time order и target leakage |
| [Jane Street, 1-е место](https://www.kaggle.com/c/jane-street-market-prediction/discussion/224348) | Purged/group CV, fold-safe representation, несколько seeds и blend разных learners | Leakage-safe OOF и T07 diversity selection | Автоматический перенос temporal split: `seq_ix` здесь не время |
| [Ventilator, 1-е место](https://www.kaggle.com/competitions/ventilator-pressure-prediction/discussion/285256) | Дискретная структура target и предметное post-processing дали скачок | T02/T04: q-lattice как первичная гипотеза | Bidirectional/future features и их PID-формулы |

Общий вывод: до дорогого architecture search сначала проверяются структура
target, причинные признаки, retrieval, использование всех разрешённых данных и
diverse OOF ensemble.

## 3. Оценка направлений по скорости и ценности

`Первый сигнал` — время после наличия разрешений, входов и работающего runner.
Это оценка, а не deadline. `Трудозатраты` включают protocol, implementation,
synthetic checks и review, но не ожидание пользовательского разрешения.

| ID | Направление | Источник | Первый сигнал | Трудозатраты | Основной ресурс | Потенциал | Решение |
|---|---|---|---|---|---|---|---|
| T00 | Reconciliation: lineage результата `0,67166`, ledger прошлых submissions, согласование текущих docs | ошибка текущего процесса | 2–6 ч | низкие | CPU-light | очень высокий как основание | P0 |
| T01 | Aligned legacy-best + A16 predictions и заранее замороженный convex blend | ошибка + опыт ансамблей Kaggle | 0,5–2 дня после доступа | средние | CPU/I/O-light | очень высокий | P0 |
| T02 | q-lattice post-processing существующих predictions | забытое направление + дискретные targets | 2–8 ч | низкие | CPU-light | высокий, дешёвая проверка | P0 |
| T03 | Улучшенный causal q-gate на всех разрешённых Fit sequences | ошибка hard routing | 0,5–1,5 дня | средние | CPU/RAM preparation + GPU training | высокий как enabler | P0 |
| T04 | Общая модель нормализованной/ordinal цели `z=y/q` с predicted/soft q | забытое направление | 1–3 дня для tree pilot; 2–5 для neural | средние–высокие | GPU training | очень высокий | P1 |
| T05 | Relational + multi-horizon causal features и LightGBM/CatBoost | Kaggle feature-first | 2–4 дня | средние–высокие | CPU/RAM/I/O preparation + GPU training | высокий | P1 |
| T06 | Prefix retrieval / prototypes / nearest neighbours | Kaggle NN features | 2–5 дней | средние–высокие | CPU/RAM/I/O index + GPU training | высокий, неопределённый | P1 |
| T07 | OOF diversity selection и constrained blend сильных источников | лучший текущий результат + Kaggle | 1–3 дня после готовности sources | средние | CPU/I/O | очень высокий | P1 |
| T08 | Metric-aware fine-tune и auxiliary/multi-task heads | недопокрытая A1–A7 | 2–4 дня | средние–высокие | GPU | средний | P2 |
| T09 | Causal self-supervised pretraining и short+long memory | A4/A5 | 5–10 дней | высокие | GPU + I/O | средний, неопределённый | P2 после gates |
| T10 | Новые scale-specialist residual/adapter/H96 варианты | прежняя ветвь | дни–недели | высокие | mixed | низкий по текущему evidence | STOP |
| T11 | Широкий Mamba/Transformer/SSM architecture search | model-first | дни–недели | высокие | GPU | низкий без новых features/target formulation | DEFER |

Историческая калибровка, не ресурсные caps: A10L занял 1,87 wall-ч и 8,56 GiB
peak RAM; A10C — 0,49 wall-ч и 32,62 GiB; A14→A16 prediction-level blend дал
platform-прирост без нового base fit. Поэтому T00–T03 должны предшествовать
новым тяжёлым моделям.

## 4. Минимальные эксперименты и gates

### T00 — reconciliation и настоящий контроль

**Цель:** определить точный artifact/recipe/platform ID результата `0,67166`,
его данные, scaler, feature order, seeds, runtime и доступность predictions.

**Минимальный результат:** append-only ledger `submission → local cohort/score →
platform score → artifact SHA`; устранён конфликт статусов между
`research_report.md` и `model_results.md`.

**Gate:** T01 открывается только при воспроизводимом artifact binding. Одно
публичное число без predictions не является контролем.

### T01 — legacy-best + A16

**Гипотеза:** сильный старый источник и A16 имеют достаточно разные ошибки,
чтобы prediction-level blend закрывал часть platform gap.

**Контроли:** каждый источник отдельно; веса отдельно для t0/t1; только
неотрицательные веса с суммой 1. Selection выполняется на заранее названном
cohort, evaluation — на другом exact cohort. U512 не используется и для выбора,
и для доказательства одного и того же blend.

**Gate:** positive mean delta, обе target deltas неотрицательны; обязательны
paired whole-sequence intervals и error-correlation report. Нулевой или
отрицательный результат закрывает этот blend, но не T02–T06.

### T02 — q-lattice post-processing

Проверяются только заранее замороженные варианты:

1. raw prediction;
2. hard snap `clip(q_hat * round(p / q_hat), -2, 2)`;
3. один ограниченный shrink-to-grid family
   `(1-alpha)*p + alpha*snapped`, с `alpha` выбранным только на selection cohort.

`q_hat` получается causal gate по строкам 0–98. Oracle q публикуется только как
диагностика ceiling. Отдельно измеряются misroute sequences и clipping edges.

**Gate:** переход к T04 при положительном matched delta либо при большом
oracle/predicted gap, локализованном в качестве gate.

### T03 — causal q-gate v2

Gate v2 использует только prefix 0–98 и cross-fitted preprocessing. Candidate
features: mean/std, robust quantiles, min/max/range, first/last/delta, RMS и
групповые `i0/i1/a` statistics. Сравнение — с текущим linear gate на одинаковых
whole-sequence folds.

**Gate:** улучшение balanced accuracy и уменьшение downstream loss from
misrouting; accuracy сама по себе не считается улучшением final WP.

### T04 — каноническая q-нормализованная цель

Основная гипотеза:

```text
z = y / q_true                 # training label transform
p = clip(q_hat * z_hat, -2, 2) # рабочий causal inference
```

Проверяются два минимальных learner:

- LightGBM на causal features как быстрый основной pilot;
- один shared GRU только после положительного tree/linear signal.

Ordinal/classification head допускается после census целых lattice indices.
Soft-q inference сравнивается с hard q только отдельной абляцией. Training loss
сохраняет официальные weights от clipped `y`; q не поступает из targets на
inference.

**Контроли:** тот же learner на raw y, predicted-q рабочий результат,
oracle-q diagnostic. Основной gate — Global WP, не loss.

### T05 — causal feature-first boosting

Минимальный feature bank строится без будущего:

- matched `i0+i1` и `i0-i1` для p/v/dp/dv;
- нормы, произведения и устойчивые отношения с epsilon;
- lags `1/2/4/8/16/32/64/128/256` для заранее выбранного малого набора каналов;
- causal rolling/EW mean, std, range и slope на нескольких горизонтах;
- взаимодействия состояния с `a0..7`;
- prefix-regime features, фиксированные после строки 98.

Сначала выполняются cheap ablations блоками, а не полный Cartesian product.
Feature selection обучается только на Fit. Первый learner — LightGBM; CatBoost
допускается только если даёт diversity или LightGBM-specific limitation.

**Gate:** matched gain на Meta/OOF и приемлемая стоимость streaming inference.
Standalone gain не обязателен для T07, если ошибки доказанно комплементарны.

### T06 — prefix retrieval / prototypes

Index строится только по Fit sequences. Query использует prefix 0–98 и затем
только разрешённый causal state текущей последовательности. Никакие test targets,
чужие test states или будущие строки не используются.

Первый pilot — retrieval feature для boosting, а не отдельный дорогой neural
memory: расстояния до кластеров, q posterior, агрегаты ближайших Fit prototypes.
Целевые templates допускаются только из fold-train и cross-fit для training rows.

**Gate:** gain к тому же feature learner и bounded memory/runtime. Optiver-style
future/time-order reconstruction не переносится.

### T07 — OOF diversity ensemble

Кандидаты: legacy-best, A16, лучший T04, лучший T05 и при положительном gate T06
или T08. Для каждого нужны aligned OOF/evaluation predictions. Selection
использует constrained ridge/NNLS и error correlation; простой average остаётся
контролем.

Максимум три заранее выбранных finalist blends проходят одну U512-транзакцию.
После просмотра U512 веса и компоненты не меняются. Победитель требует отдельного
Confirm; U512 остаётся development/reused.

### T08–T09 — только после дешёвых gates

T08 проверяет один factor за опыт: correlation-aware fine-tune, auxiliary
prediction of target lattice index/delta либо multi-task representation. T09
сравнивает causal next-input pretraining и short+long memory с тем же backbone
с нуля. Эти ветви не задерживают T01–T07 и получают GPU только когда READY и
когда более быстрый P0/P1 GPU-stage не может его использовать.

## 5. DAG и параллельные волны

```mermaid
flowchart LR
    T00[T00 lineage/ledger] --> T01[T01 legacy + A16]
    T02[T02 lattice postprocess] --> T04[T04 y/q model]
    T03[T03 q-gate v2] --> T04
    T06[T06 prefix retrieval]
    T03 -. optional representation .-> T06
    T05[T05 causal feature boosting] --> T07[T07 OOF ensemble]
    T01 --> T07
    T04 --> T07
    T06 --> T07
    T08[T08 metric/multitask] -. positive only .-> T07
    T07 --> U512[one U512 transaction]
    U512 --> CONFIRM[one independent Confirm]
    T09[T09 SSL/multiresolution] -. later track .-> T07
```

| Волна | Одновременно READY | Ожидаемый первый выход |
|---|---|---|
| W0 — foundation | T00; protocol/implementation specs T02, T03, T05, T06; resource-policy successor | lineage, frozen минимальные контрасты, synthetic-ready designs |
| W1 — quick signals | T01 после доступа; T02; T03; малый T04-tree; T05-LightGBM; T06 retrieval-feature | несколько независимых сигналов без ожидания завершения одной ветви |
| W2 — escalation | full T04; лучший T05; bounded T06; подготовка aligned OOF; T08 на свободном GPU | 2–4 сильных и разнообразных sources |
| W3 — selection | T07, одна transaction максимум трёх finalists | frozen U512 winner |
| W4 — confirmation/release | один Confirm, затем отдельно разрешённый full refit/runtime/platform | независимое решение, не очередной development tune |

Зависимость означает только реальную потребность в artifact. Например, T04 не
ждёт T01; T05 не ждёт T02; отрицательный T03 не блокирует T05/T06. U512 и
Confirm являются общими gates только после готовности finalists.

## 6. Work-conserving resource policy

### 6.1. Главный принцип

Ресурс принадлежит **текущей стадии**, а не эксперименту целиком. Admission
будущей стадии не резервирует CPU, GPU, RAM, VRAM, disk или worker slot.
После durable checkpoint стадия обязана:

1. закрыть writers и освободить временную память;
2. отдать GPU через `yield_gpu` либо закрыть lease;
3. уменьшить RAM/CPU lease, если остаётся sealing/analysis;
4. вернуть задачу в очередь с новым состоянием, а не удерживать процесс в
   ожидании следующей стадии.

Если тяжёлый job не может стартовать, он не занимает slot «в ожидании».
Coordinator запускает любую другую READY-стадию, помещающуюся в фактически
свободный resource vector.

### 6.2. GPU-only training

Все обучаемые стадии используют GPU. CPU-fit и fallback обучения на CPU
запрещены. CPU используется для feature/index preparation, I/O, orchestration,
scoring, тестов и sealing. Research inference также выполняется на GPU; CPU
inference запускается только для финального submission timing/parity и не
участвует в tuning или выборе кандидата.

Если GPU занят, training-stage не удерживает CPU/RAM в ожидании: она возвращается
в READY, а coordinator запускает совместимый non-training backfill. После fit GPU
освобождается до следующей GPU-стадии.

### 6.3. Resource classes

| Класс | Примеры | Совместимость |
|---|---|---|
| CPU-light | T00, T02 transforms, moments/CI, scoring, sealing | backfill почти при любом активном fit, если сохранён host reserve; model fit запрещён |
| GPU-training | T03 gate, T04, T05 boosting, T06 matched learner, T08, T09 | единственный класс model fit; может идти с CPU preparation при фактическом запасе RAM/VRAM/I/O |
| CPU/RAM-heavy preparation | T03 features, T05 feature spool, T06 index | допускается рядом с GPU fit только по preflight; не обучает модель и не получает GPU reservation |
| I/O-heavy | feature spool, retrieval index, large prediction pass | writer token сериализует конфликтующие writes; это не блокирует CPU-light и не обязано блокировать GPU compute |
| Evaluation | GPU inference + aligned scoring | отдельный stage; не удерживает training lease; CPU inference только submission timing/parity |

Запрещены фиксированные правила вида «эксперимент X владеет GPU до полного
завершения» или «max workers исчерпан», если активные leases не используют
ресурс, необходимый READY-задаче. Ограничения выводятся из host telemetry и
stage request, а не из имени ветви.

### 6.4. READY queue и приоритет

Состояния: `BLOCKED_PERMISSION`, `BLOCKED_DEPENDENCY`, `READY`,
`RUNNING_STAGE`, `SEALING`, `COMPLETE`, `STOPPED_BY_GATE`, `FAILED_TECHNICAL`.

Среди READY сначала выбирается задача с:

1. меньшим time-to-first-signal;
2. большей decision value;
3. меньшим дефицитным ресурсом;
4. большим временем ожидания как anti-starvation tie-break.

P0 не означает монополию: если P0 ждёт data/access/GPU, P1 на свободном CPU или
I/O запускается. P2 использует простаивающий GPU только при отсутствии READY
P0/P1 GPU-stage и не резервирует следующий GPU-stage заранее.

### 6.5. Переиспользование текущего admission кода

Существующий `WorkerPool` уже даёт stage lease, heartbeat, append-only accounting,
`resize` вниз и `yield_gpu`; это следует сохранить. Недостающие свойства
work-conserving successor:

- READY registry и автоматический backfill;
- stage-specific minimum/preferred resource vectors вместо полного постоянного
  worker reservation;
- отсутствие глобального slot-blocking при доступной ёмкости;
- атомарный close/reacquire для расширения следующей стадии;
- единый I/O writer token и ownership shared caches;
- явное событие `durable_checkpoint → resources_released`.

Статические specs и чистый admission planner подготовлены; execution остаётся
выключенным. До synthetic проверки и отдельного freeze/preflight/разрешения
новые параллельные runs не считаются безопасно допущенными. Действующие workers
и registries не переписываются и не прерываются; чужие процессы — telemetry,
не veto.

### 6.6. Ownership и отсутствие конфликтов

- T00/T01 владеют только lineage/blend files;
- T02–T04 — q/lattice source, configs и evidence;
- T05 — causal feature bank и boosting evidence;
- T06 — retrieval index/feature evidence;
- T07 — только aligned predictions, moments и ensemble selection;
- coordinator один обновляет общую U512-таблицу после validated transaction.

Shared caches immutable, content-addressed и readonly; один producer, несколько
consumers. Scratch удаляется только владельцем после закрытия всех consumers.
Изменение общего source требует нового SHA-bound source-transfer review, но не
даёт одной ветви права удерживать ресурсы других.

## 7. Comparison, leakage и validation contracts

1. Все splits/folds состоят из целых `seq_ix`; `seq_ix` не является признаком.
2. Все causal transforms обновляются на каждой строке; state reset только между
   последовательностями.
3. q label и lattice index — training targets/metadata. За пределами Fit q
   получается только из prefix 0–98; training inputs используют cross-fitted
   gate outputs там, где это требуется для parity с inference.
4. Scaler, feature selection, retrieval index, cluster/prototype statistics,
   stacking weights и calibration fit только на своей training-part.
5. T01/T02 quick selection и evaluation используют разные exact cohorts. Нельзя
   выбрать blend/snap на U512 и объявить тот же U512 подтверждением.
6. Текущий U512 control — A16, но каждый будущий experiment до scoring обязан
   заморозить exact control artifact, metric, scorer, mask, inference protocol и
   SHA. Если контроль сменился, таблица пересчитывается атомарно.
7. U512 scoring выполняется одной транзакцией максимум для трёх frozen
   finalists. Результат помечается development/reused.
8. Confirm открывается один раз после выбора; отрицательный Confirm не открывает
   tuning на нём.
9. Public leaderboard не используется как objective или per-stage gate.
10. Legacy artifact допускается только после отдельного разрешения, provenance
    и проверки совместимости; одно platform число не смешивается с U512.

Leakage/reproducibility verdict текущего документа: **HOLD для запуска** —
направления и контроли определены, но exact memberships, recipes, source SHA,
resource policy и permissions ещё не заморожены.

## 8. Оценка общего объёма работ

Оценки предполагают независимых owners и параллельные сессии. Это не обещание
wall time и не численный budget.

| Пакет | Состав | Инженерные трудозатраты | Календарно при 4 независимых lanes |
|---|---|---:|---:|
| Foundation | T00, specs T02/T03/T05/T06, successor resource policy | 3–6 человеко-дней | 1–2 дня |
| Quick signals | T01, T02, T03, T04-tree pilot, T05 pilot, T06 pilot | 8–14 человеко-дней + compute | 2–5 дней |
| Escalation/finalists | full T04/T05/T06 по gates, aligned OOF, T07 | 8–16 человеко-дней + compute | 3–7 дней |
| Advanced optional | T08–T09 | 10–20 человеко-дней + GPU | только после P0/P1 gates |

Основной маршрут до finalists: ориентировочно 19–36 человеко-дней, но
work-conserving параллелизм должен дать первые результаты в первый день после
разрешения и сократить календарный путь примерно до 6–14 дней. Главный риск
сроков — не fit как таковой, а доступность legacy artifact, подготовка больших
causal features и общий I/O/RAM pressure.

## 9. Deliverables и stop rules

Для каждой запущенной ветви будущий evidence set обязан содержать protocol,
memberships/folds, source/config/data SHA, ledger попыток, resource telemetry,
predictions/moments, matched controls, metrics/CI и reviewer verdict.

Ветка останавливает дорогое продолжение, если:

- quick signal отрицателен против matched control;
- выигрыш существует только с oracle q или future/leaky feature;
- source не даёт standalone gain и не добавляет измеримой error diversity;
- runtime/memory не имеет bounded streaming path;
- comparison binding не позволяет честную общую оценку.

Остановка одной ветви не блокирует другие READY-задачи и не освобождает им новые
научные полномочия автоматически. Техническая ошибка не открывает новый seed,
epochs, model family, split или data. Scale-specialist и architecture-zoo ветви
остаются закрытыми до нового независимого сигнала от T03–T06.

## 10. Ближайший шаг

Текущей командой разрешены и подготовлены только статические T00–T06 specs,
successor-policy, planner и пустой журнал результатов. Ближайший рекомендуемый
шаг после их принятия:

1. измерить live CPU/GPU/VRAM/RAM/disk и заморозить численные resource vectors,
   host reserve и minimum-free-disk floor;
2. заморозить split, рецепты, control artifacts/SHA и comparison binding только
   для выбранных первых стадий;
3. получить отдельные разрешения на legacy access, data read, quick screening и
   каждый fit;
4. лишь затем включить queue execution и создать READY registry.

Цель следующего шага — безопасно открыть параллельный запуск без будущих
reservations и монопольного владения ресурсами. Это рекомендация: текущая
команда не разрешает preflight с внешними данными или вычислительное исполнение.

# Post-A16: ускоренное параллельное исследование

Дата основания: **2026-11-06, Asia/Sakhalin**. Ревизия: **2026-11-08, T06 Compare256 v19 и подготовка источников T07**.
Статус: **активный план параллельного завершения; статическая сверка L0**.

Этот документ объединяет три источника следующих гипотез:

1. ошибки и тупиковые ветви текущего исследования;
2. направления, которые ещё не были проверены;
3. переносимые приёмы из похожих Kaggle-соревнований.

Документ задаёт текущие статусы, приоритеты, владельцев и блокеры запуска.
Пользователь 2026-11-08 поручил обновить план и создать/запустить задачи для его
срочного завершения: «монополия процесса на ресурсы запрещена! запуски
производятся парллельно, обучение и инференс на gpu».
Это разрешает запуск рабочих задач и продолжение согласованных исследований.
Каждая численная стадия сохраняет exact split/recipe/comparison binding,
review, live preflight и привязку действующего разрешения к конкретному freeze.
Новый незаданный рецепт, повтор закрытого опыта, Confirm, submission и Git-
публикация не открываются автоматически.

**Обучение всех компонентов и исследовательский inference — только GPU,
без CPU fallback. Монопольное владение ресурсами экспериментом запрещено.
Независимые готовые стадии выполняются параллельно; ожидание одной ветви
не блокирует остальные.**

## 1. Task spec и текущие gates

- **Goal:** довести T06 и T01 до результата, проверить добавочную пользу T05,
  подготовить T07 и закрыть каждую ветвь результатом либо точным stop verdict;
  не оставлять доступные CPU/GPU/RAM/I/O без совместимой READY-работы.
- **Non-goals:** продолжение широкого 5+2-перебора, новая архитектурная «зоология»,
  platform tuning, новый submission, изменение научных результатов прошлых
  опытов, автоматическое переоткрытие T02/T04/T10/T11.
- **Source of truth:** `AGENTS.md`, `docs/data_contract.md`, текущая U512-таблица
  `docs/model_results.md`, затем этот план для порядка продолжения. Исторические
  планы сохраняют provenance, но не определяют новый приоритет.
- **Existing implementation:** переиспользуются data reader, causal state,
  scorer, T01/T05/T06 runners, prediction/moment combiners, stage leases из
  `research_parallel.py` и planner `research_queue_v3.py`. Обновляется этот
  канонический документ; новый plan/report и альтернативный scheduler не нужны.
- **Knowledge destination:** этот документ — канонический план; численные
  результаты новых ветвей заполняются в `docs/model_results_v2.md`; текущая
  U512-таблица `docs/model_results.md` остаётся источником контрольного A16;
  execution evidence — в одном evidence set на эксперимент. Старые frozen
  ссылки на `docs/research_report_v2.md` сохраняют provenance, но для продолжения
  требуют reviewed revision с актуальным путём; старые freeze не переписываются.
- **Prepared planning artifacts:** specs `configs/research_v2_t00_t06.spec.json`,
  отключённая очередь `configs/research_v2_work_conserving_queue_v3.json` и
  чистый planner `src/alpha_connectome/research_queue_v3.py`. Они не являются
  freeze, preflight или разрешением вычислений.
- **Allowed files:** этот plan; у исполнителей — только файлы своей ветви и
  её разрешённый evidence. Общие source/config меняет один согласованный owner.
- **Files to avoid:** чужие scratch/evidence, `.idea/`, несвязанные файлы;
  legacy/data access — только в пределах подтверждённого scope конкретной ветви.
- **Primary role:** experiment manager.
- **Reviewer trigger:** leakage/reproducibility для split, q, features, OOF,
  retrieval, target transforms и comparison binding; validation перед claims.
- **Split/recipe:** T01-R r2 и T06 имеют concrete freeze; актуальность SHA и
  admission проверяются до продолжения. У T05-next есть candidate freeze
  для Selection122/Evaluation146. T07 требует конкретизации.
  Новый GPU-fit T03 отложен до проверяемой downstream-гипотезы.
- **Budget:** открыт; приведённые сроки и ресурсы — оценки планирования, не caps.
- **Run permission:** запуск задач поручен 2026-11-08. Исполнители сохраняют
  ранее выданные полномочия и не запрашивают их повторно; новая authorization
  должна честно указывать исходную команду и exact scope, без расширения рецепта.
- **Implementation:** T00 закрыт с provenance-оговорками; исторический T03,
  T02/T04 и T05 pilot завершены. T06 GPU Fit/Tune и Compare256 запечатаны.
  Primary gate T06 не пройден.
  T01-R не завершён. У T07 есть проверенный metadata-контракт и draft рецепта,
  но нет численного результата.
- **Validation target/method:** L0 для этой ревизии: статическое чтение docs,
  configs/reviews и статусов чатов; `git diff --check`, ссылки и контракты.
  Метрики не пересчитывались; пустая строка отчёта не доказывает отсутствие работы.
- **Acceptance:** все T00–T11 имеют статус, приоритет и следующий gate; новые
  чаты запущены, ownership не дублирует действующий T06; реальные fit/inference
  не объявляются начавшимися по одному факту создания чата.
- **Model policy:** модель и effort не переопределяются; права не следуют из роли.
- **Artifact lifecycle:** старые freeze/evidence неизменяемы; cleanup только
  отдельно разрешённого scratch по точному manifest после проверки consumers.

## 2. Исходное положение и решение о смене приоритета

Следующие исходные наблюдения относятся к основанию плана 2026-11-06.
Текущий статус и порядок работ задаёт раздел 3; он имеет приоритет над
историческими оценками и прежней очередью T00–T06.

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

## 3. Статусы, оставшиеся исследования и блокеры на 2026-11-08

Числа и ограничения результатов хранятся в
[model_results_v2.md](../model_results_v2.md#зарегистрированные-направления-и-результаты).
Здесь фиксируется решение по очереди, без второй таблицы научных метрик.

### 3.1. Завершённые и закрытые ветви

| Ветка | Статус | Решение и условие переоткрытия |
|---|---|---|
| T00: control/lineage/ledger | COMPLETE / PASS_WITH_RISKS | A16 остаётся контролем; MG14 №22 уже согласован. Неподтверждённый 0,67166 и platform receipt A18 остаются provenance-оговорками, но не блокируют clean T01-R. [Closure](../../artifacts/runs/research_v2/T00/closure_review_20261108.json). |
| T03: causal q-gate r2 | COMPLETE исторический CPU-опыт; GPU successor DEFER | Meta downstream gate пройден на прежних G/E; T04 уже использовал этот gate и проиграл raw-контролю. Новый fit требует доказуемой гипотезы о пользе действующему ансамблю. [Closure](../../artifacts/runs/research_v2/T03/closure_review_20261108.json). |
| T02: snap/shrink и T02-v2-NZ | COMPLETE / STOPPED_BY_GATE | Оба опубликованных варианта хуже A16; повтор и новые alpha не входят в очередь. Нужна новая независимо обоснованная гипотеза. |
| T04: q-normalized CatBoost, predicted-q hard | COMPLETE / STOPPED_BY_GATE | Проигрыш собственному raw-контролю и A16. Soft-q проверен на U512 как диагностическая абляция и уступил hard-q. Ordinal остаётся отдельной непроверенной гипотезой. |
| T05: десять feature layouts, GPU pilot | COMPLETE; продолжение отдельно | Выбран ROLLING-EW, matched Compare-gate положителен; одиночный U512 ниже A16. Следующий вопрос — добавочная польза ансамблю, а не повтор pilot. |
| A17/A18 post-A16 blends | COMPLETE для development U512 | Не заменяют T07 с новыми sources. A18 не прошёл 60-минутный platform limit по сообщению пользователя; platform receipt не проверен. Контролем остаётся A16. |
| A12C / A12C-NOE | COMPLETE | Результаты записаны в обеих предусмотренных таблицах; новый fit не нужен. |
| T10: specialist/residual/adapter/H96 micro-variants | STOP | Закрыты до нового независимого сигнала от анализа данных/ошибок; простой перебор ёмкости не основание. |
| T11: широкий Mamba/Transformer/SSM search | DEFER | Не запускается для заполнения GPU; требуется конкретная проверяемая гипотеза и matched control. |

### 3.2. Активный остаток и точные gates

| Приоритет / ID | Что завершить | Что блокирует следующую численную стадию | Что делать параллельно сейчас |
|---|---|---|---|
| T06 — Compare256 COMPLETE / primary STOPPED_BY_GATE | GPU Fit, Tune128 и Compare256 v19 завершены. В [seal Compare256](../../artifacts/runs/research_v2/T06/t06_prefix_retrieval_catboost_gpu_v1_20261106/compare256_primary_gate_seal.json) зафиксированы Δ mean +0,000073, t0 +0,002604 и t1 −0,002458 к X1 | t1 ниже порога −0,001. Diversity-only не оценён, U512 закрыт | Сохранить seal и результаты. T06 исключён из активного DAG и текущего состава T07 |
| P0 — T01-R | GPU-контроль A16-GPU-R1 откалиброван. [Fix1](../../artifacts/runs/research_v2/T01/refit_v2_20261108.fix1_review.json) подтвердил арифметику MG14 и GPU-подбор blend синтетическими тестами. Следующая численная стадия — clean GPU refit MG14 r2, затем Selection122 и Evaluation146 | [Разрешение r2](../../configs/research_v2_t01_refit_v2.authorization.json) уже покрывает fit/Selection/Evaluation. Общая policy прошла ресурсный review. Остаются проверка точной привязки T01 и актуального source, полномочия стадий, фиксация determinism, SHA кэша, оценка памяти и живой preflight. Веса Selection фиксируются до Evaluation, парная диагностика использует точный scorer | T01 owner закрывает технические gates существующего r2. U512 вынесен в отдельную транзакцию |
| P1 — T05-next | Pilot завершён. [Candidate freeze](../../configs/research_v2_t05_next_v1.freeze.candidate.json) фиксирует matched contrast A16+X1 против A16+ROLLING-EW и 268 последовательностей. Следующая численная стадия — GPU-инференс A16 на Selection122, затем X1/ROLLING-EW и seal весов до Evaluation146 | Candidate привязан к shared admission PASS. Нужны CUDA-проверка selection/replay с каноническим scorer, окончательный freeze с execution reviews, отдельное разрешение на его точный SHA и живой допуск. GPU-результат ожидается | T05-next готовит научный допуск неизменных моделей |
| P1 — T07 | Три условных источника в [черновике](../../configs/research_v2_t07_blend_v1.draft.json): A16-GPU-R1, чистый T01-MG14-R и замороженный T05-ROLLING-EW. Один constrained GPU-blend с average control | Нужны clean refit seal T01, шесть GPU-массивов и привязки к модели, когорте и инференсу. Состав и рецепт ещё предстоит зафиксировать, допуск T07 ожидается. U512 закрыт | После sealing сверить артефакты по § 4 T07 и зафиксировать состав до подбора весов |
| P2 условный — T03 | GPU-successor DEFER; прежний r2 завершён | Нет matched downstream-гипотезы для A16. Повтор исторического CPU-опыта запрещён; новый fit требует GPU recipe, comparison binding и отдельного допуска | Сохранить завершённый результат и его ограничения; не занимать GPU ради accuracy |
| P2 резерв — T08 | Один metric-aware или auxiliary factor против того же backbone | Нет выбранного фактора, matched recipe, split/freeze и запуска; сначала обосновать сигнал и проверить отсутствие более приоритетного READY GPU-stage | Только конкретизация одной гипотезы после быстрых результатов; не расходовать GPU на широкий поиск |
| P3 резерв — T09 | Causal SSL или short/long memory против того же learner с нуля | Нет положительного основания для дорогой стадии, exact recipe/freeze и разрешения; не задерживает T01/T05/T06/T07 | Сохранять как резерв, без численного запуска |
| После T07 — Confirm/runtime | Один замороженный победитель и контроль на отдельном Confirm; затем практическая проверка кандидата | Победитель ещё не выбран; нужны clean membership/provenance, отдельный exact freeze и разрешение. U512 reused не является независимым подтверждением; submission требует собственного scope | Заранее описать gate и проверить доступность memberships без вскрытия targets/score |

P0 задаёт срочность решения, **не исключительное владение GPU или всей машиной**.
Наличие task/config/review не означает RUNNING или COMPLETE. Статус должен
указывать наблюдённую стадию, evidence и конкретный незакрытый gate.

### 3.3. Привязки для продолжения

- T01: `configs/research_v2_t01_refit_v2.freeze.json`,
  `configs/research_v2_t01_refit_v2.source_20261108.amendment.json` и fix1 review,
  `configs/research_v2_t01_refit_v2.leakage_review.json` и validation review.
- T06: [freeze Compare256 v19](../../configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v19.freeze.json)
  и [seal primary gate](../../artifacts/runs/research_v2/T06/t06_prefix_retrieval_catboost_gpu_v1_20261106/compare256_primary_gate_seal.json).
- T03 (исторический CPU-прогон): `configs/research_v2_t03_q_gate_v2_r2.freeze.json` и reviews.
- T05: `configs/experiment_t05_relational_boosting_gpu_v2.toml` и r7 freeze;
  для следующего опыта используется `configs/research_v2_t05_next_v1.freeze.candidate.json`.
- Старые specs/queue остаются planning inputs, а не актуальным run registry.
- T00/T03: closure JSON от 2026-11-08 в существующих branch roots;
  численная история не пересчитана. T06: v16 freeze/review/authorization и
  `tune_diagnostic.json` + `fit_seal.json` существующего CatBoost GPU evidence.
- T07: `configs/research_v2_t07_blend_v1.draft.json`,
  `src/alpha_connectome/research_t07.py`, `scripts/prepare_t07.py`. CLI только
  проверяет metadata; execution и все численные permissions выключены.
  Их статусы draft не отменяют завершённые результаты и не разрешают новые runs.

## 4. Минимальные эксперименты и gates

Ниже сохранены научные контрасты первоначального плана. Это описание гипотез,
не новая очередь запуска: текущие COMPLETE/STOP/DEFER и блокеры заданы в §3.
T02/T04 не запускаются повторно; у T01 теперь требуется clean refit T01-R,
а у T05 уже завершён первый GPU pilot.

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

### T07 — aligned diversity ensemble

Три условно допустимых источника в порядке из [черновика T07](../../configs/research_v2_t07_blend_v1.draft.json).
Состав фиксируется после проверки артефактов и до подбора весов на Selection122.

| Источник | Недостающие GPU-артефакты для freeze |
|---|---|
| A16-GPU-R1 | Два массива прогнозов с манифестами GPU-инференса, привязанными к уже откалиброванной версии A16. Планируемый producer — T05-next. |
| T01-MG14-R | Seal чистого GPU-refit с точными Fit membership и SHA пары деревьев T168, фиксированных признаков, нейросетевых checkpoints, scaler и DAG MG14. Два массива исходного MG14-R до обучаемого бленда T01. |
| T05-ROLLING-EW | Два массива из T05-next с привязкой к существующей 300-деревной паре CatBoost, её fit seal и CUDA-протоколу. |

Всего нужны шесть GPU-массивов: по одному на Selection122 и Evaluation146 для
каждого источника. Для каждой когорты манифесты фиксируют порядок `seq_ix`,
SHA прогнозов, targets, маски `need_prediction`, модели, инференса и scorer.
Freeze также фиксирует GPU-стек, dtype и детерминизм. Evaluation146 используется
для оценки после фиксации состава и весов. Для будущего сравнения на U512
уже есть привязка к GPU-контролю A16.

T06-RETRIEVAL исключён после провала primary gate на Compare256. Возможный
diversity-only PASS потребует отдельного решения по составу T07 и GPU-массивов
на обеих когортах. T04 закрыт. Исторический MG14 пересекается с U512 по Fit,
а обучаемый T01-blend уже использует Selection122 для своих весов.

Exact Selection122/Evaluation146 взяты из T01 manifest без перестановки;
пересечения с declared source Fit/Meta/Tune/Compare и U512 равны нулю.
Они уже использовались и остаются development; честный OOF или независимый
holdout не заявляется. A16 full-Meta и T05 Compare256 не подходят для нового
ensemble selection. Старые CPU arrays заменяются новым GPU-inference.

Один конкретный constrained ridge-simplex proposal, average-контроль, два
предложенных финалиста и правила gate находятся в T07 draft; это ещё не freeze
и не разрешение fit. Сначала seal exact source set, artifacts/arrays и
comparison binding, затем review/authorization. Fit и inference — GPU;
корреляции, streaming moments и scorer могут работать на CPU. Подготовленный
metadata-контракт прошёл 19 синтетических тестов; SHA 39 model/source artifacts
совпали. Это доказательство подготовки, не качества ансамбля.

Максимум три заранее выбранных finalist blends проходят одну U512-транзакцию.
После просмотра U512 веса и компоненты не меняются. Победитель требует отдельного
Confirm; U512 остаётся development/reused.

### T08–T09 — только после дешёвых gates

T08 проверяет один factor за опыт: correlation-aware fine-tune, auxiliary
prediction of target lattice index/delta либо multi-task representation. T09
сравнивает causal next-input pretraining и short+long memory с тем же backbone
с нуля. Эти ветви не задерживают T01–T07 и получают GPU только когда READY и
когда более быстрый P0/P1 GPU-stage не может его использовать.

## 5. DAG оставшейся работы и параллельные волны

```mermaid
flowchart LR
    T00[T00 binding verified] --> T01[T01 clean refit]
    T05[T05-next aligned GPU predictions] --> T07[T07 source freeze and GPU blend]
    T01 --> T07
    T07 --> U512[one U512 transaction]
    U512 --> CONFIRM[separately frozen Confirm]
    CONFIRM --> RUNTIME[separately authorized runtime and platform]
```

| Волна | Независимые работы, допускаемые по своим gates | Ожидаемый первый выход |
|---|---|---|
| W0 — немедленно | T01 binding/admission, T05 diversity preparation, T07 alignment contract | Проверенные blockers и доступные READY-stages без ожидания чужой ветви |
| W1 — завершение быстрых ветвей | T01 GPU fits/inference, разрешённая T05 evaluation, CPU preparation/review рядом | Branch results и пригодные ensemble sources |
| W2 — selection | T07 GPU learned blend; при положительных gates T05 escalation либо один T08 factor | До трёх frozen finalists, одна разрешённая U512 transaction |
| W3 — confirmation/release | Один отдельно разрешённый Confirm; затем runtime/parity/platform | Подтверждённое решение и измеренная практическая пригодность |

Зависимость означает реальную потребность в artifact. T01 и T05-next стартуют
свои READY-stages независимо; T07 заранее готовит контракт и принимает sources
по мере появления. Новый GPU-fit T03 отложен. Нельзя
считать все стадии таблицы READY, пока конкретные gates не закрыты.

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

**Запрет монополии действует на каждый процесс и на совокупность его workers.**
Нельзя резервировать всю RAM/VRAM, все CPU threads, I/O или GPU на весь опыт,
держать их во время review/ожидания, либо резервировать будущие стадии через
дочерние процессы. Число процессов само по себе не доказывает параллельность.
Admission фиксирует потребность текущей стадии и фактический остаток для других.

GPU-стадии могут исполняться одновременно, если суммарные измеренные
RAM/VRAM/compute requests помещаются и сохраняют frozen backend/dtype/recipe.
Если совместное выполнение не помещается, выполняется одна GPU-стадия плюс
совместимая CPU/I/O preparation; следующая GPU-стадия заново участвует в admission.
Неделимый fit завершается до собственного checkpoint без чужого kill/preemption,
но не удерживает остальные ресурсы и следующую GPU-стадию заранее.
Чужие процессы не останавливаются и не являются veto; учитывается их реальное
потребление. Новые time/resource caps без команды пользователя не вводятся.

### 6.2. GPU-only обучение и исследовательский inference

Все обучаемые стадии используют GPU. CPU-fit и fallback обучения на CPU
запрещены. CPU используется для feature/index preparation, I/O, orchestration,
scoring, тестов и sealing. Research inference также выполняется на GPU; CPU
inference не запускается текущей программой. Финальная CPU submission
timing/parity допускается только отдельной явной командой на эту проверку.
Правило GPU относится также к q-gate, classifier/regressor и learned blend;
CPU preparation не должна скрывать model.fit или исследовательский model.predict.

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

Ожидание READY фиксируется timestamp; один owner не получает несколько следующих
стадий подряд только по своему имени. При одинаковой срочности сначала допускают
дольше ожидающую совместимую стадию. BLOCKED_PERMISSION/DEPENDENCY/REVIEW/RESOURCE
не удерживают lease; допускается только краткая telemetry/review работа.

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

В `research_v2_work_conserving_queue_v3.json` execution пока выключен; это
статический planner, не доказательство работающего общего dispatcher. Исполнители
переиспользуют действующие stage leases и admission. Самовольное переключение
execution_enabled не заменяет проверку runner, freeze и разрешений.
Общий stage admission для T01-R и T05-next проверен на синтетике. Точные
SHA [policy](../../configs/research_v2_stage_admission_v1.json) и
[review PASS](../../configs/research_v2_stage_admission_v1.review.json) —
`23ade23665cf0e53e270ddd81383c41171b159b83fdd79a717f496adf4be607d` и
`217598a8329dc0c59911c3563ae8176c15d6faa2e8b22034b32e85a5afc95c0b`.
Policy покрывает только ресурсный допуск текущих стадий. Владельцы сверяют
привязки, научные разрешения и живой preflight отдельно. T07 требует своего
профиля стадий перед численным запуском.

### 6.6. Ownership и отсутствие конфликтов

- T00 владеет проверкой lineage; T01 — собственными refit/blend files;
- T02–T04 — q/lattice source, configs и evidence;
- T05 — causal feature bank и boosting evidence;
- T06 — retrieval index/feature evidence;
- T07 — только aligned predictions, moments и ensemble selection;
- T07/координация — единственный новый publisher общей таблицы и статусов после
  проверки evidence; завершённый Compare256 остаётся у владельца T06;
- эта ревизия workplan имеет одного writer — задачу «Определить оставшиеся
  исследования»; после её завершения план ведёт новый T07/координатор.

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
6. Текущий U512 control — A16; T01-R использует отдельно откалиброванный
   A16-GPU-R1. Каждый experiment до scoring замораживает exact control artifact,
   metric, scorer, mask, inference protocol и SHA. В `model_results.md` смена
   принятого контроля требует атомарного пересчёта. Версия `model_results_v2.md`
   сохраняет свой зафиксированный A16; иной контроль требует новой версии отчёта.
7. U512 scoring выполняется одной транзакцией максимум для трёх frozen
   finalists. Результат помечается development/reused.
8. Confirm открывается один раз после выбора; отрицательный Confirm не открывает
   tuning на нём.
9. Public leaderboard не используется как objective или per-stage gate.
10. Legacy artifact допускается только после отдельного разрешения, provenance
    и проверки совместимости; одно platform число не смешивается с U512.

Общий plan не выдаёт универсальный PASS для вычислений. Для каждого запуска
действуют его verdict и блокеры из §3. Ни создание чата, ни отдельный PASS
синтетических тестов не доказывают научный результат или platform readiness.

**Изменение policy SHA.** Эта ревизия заменяет plan с SHA
`a26c8ef457d5debf0df0a8a578d49eb3498b4564e05b7127240d9d9ccf0be7bd`.
Если freeze связывает прежний plan/spec/report SHA, до следующего запуска нужна
новая immutable reviewed policy/source amendment с явным перечнем изменений.
Старый freeze не перезаписывается; mismatch нельзя игнорировать. Принятые
checkpoints переиспользуются только после проверки их provenance и совместимости;
изменение docs не является причиной полного refit или новых seed/epochs.

## 8. Критический путь и контроль продвижения

Прежняя оценка 19–36 человеко-дней включала уже выполненные T02/T04/T05 и больше
не оценивает остаток. Новые сроки не обещаются без telemetry конкретных stages.
Для freeze T07 нужны seal чистого GPU-refit T01 и согласованные GPU-прогнозы
трёх источников. T01 и T05-next закрывают свои gates параллельно.

Каждый owner сообщает стадию, фактически запущенную команду/PID, текущий lease,
durable checkpoint, результат gate и следующий блокер. Ожидание ресурса
отделяется от выполнения; «задача запущена» не равно «GPU-fit запущен».
Публикуются meaningful changes: начало/завершение стадии, снятие/возникновение
blocker, научный verdict. Отрицательный результат является завершением ветви.
Общий dispatcher не ждёт одного долгого owner, если есть другая READY-работа.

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

## 10. Запуск задач и распределение ownership

Командой пользователя 2026-11-08 поручено создать и немедленно запустить новые
рабочие чаты в текущем checkout. Стартуют независимые подготовка, reviews,
admission и уже разрешённые численные stages; задача не должна завершаться
одним планом, если может продолжать разрешённую работу.

| Рабочий чат | Scope и ближайший результат | Граница ownership |
|---|---|---|
| «T01-R — завершить GPU refit и blend» | Проверить exact r2 scope, bind текущую команду там, где она разрешает неизменный рецепт; закрыть preflight/review и провести допустимые стадии до итогового verdict | Только T01 code/config/evidence; общие документы передаются publisher |
| «T05 — проверить пользу ROLLING-EW для ансамбля» | Проверить пригодность existing predictions, подготовить один честный matched/diversity contrast и выполнить разрешённую оценку; scaling только после gate и exact recipe | T05-next файлы; завершённый pilot неизменяем; общие T05/T06 helpers без согласованного ownership не редактировать |
| «T07 — ансамбль и параллельная координация» | Подготовить source registry и GPU blend protocol, проверить общие leases, принимать результаты и вести workplan после передачи; не ждать sources для независимой подготовки | T07-specific код/config; один publisher docs; не второй T06 runner |
| «T00/T03 — закрыть evidence и GPU-блокеры» | Сверка завершена. T00 закрыт с оговорками, исторический T03 завершён, новый GPU-fit отложен | Closure-записи T00/T03 и статусы в § 3.1 |
| «U512 — single finalist transaction» | T06 Compare256 v19 завершён, primary gate закрыт с отрицательным результатом. U512 закрыт. [Seal](../../artifacts/runs/research_v2/T06/t06_prefix_retrieval_catboost_gpu_v1_20261106/compare256_primary_gate_seal.json) | T06 configs и evidence у owner `01a1af19-1ad4-7580-b67b-3ea6d726ce7f` |

До записи общих документов publisher повторно читает текущую версию и учитывает
других действующих writers. Прямые сообщения между чатами требуют полномочий
пользователя; чтение статуса и evidence не является разрешением писать от его имени.
Новым чатам не передаётся право менять чужой runtime, удалять файлы, коммитить,
пушить или публиковать submission. Подготовка T08/T09 не означает их fit.

Сверка после первого параллельного прохода: рабочие чаты T01/T05/T07 запущены,
T00/T03 завершил evidence closure. Фактический GPU-inference подтверждён у
T06 Tune128; запуск чатов T01/T05/T07 не означает старт их fit/inference.
После GPU Compare256 v19 primary ветка T06 остановлена по gate.
Текущие зависимости T07 перечислены в DAG и таблице артефактов.

Критерий завершения программы: каждый активный обязательный track имеет sealed
результат либо обоснованный STOP, T07 имеет frozen решение по sources, а каждый
оставшийся BLOCKED пункт содержит конкретный отсутствующий artifact/permission
и ближайшее действие. Незавершённый вычислительный track не помечается COMPLETE
лишь потому, что закончилась подготовка или создан чат.

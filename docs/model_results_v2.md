# Model results v2

Дата основания: **2026-11-06, Asia/Sakhalin**. Статус: **development / reused U512**.

Этот файл — единственное место записи результатов всех текущих исследований.
Исключение: результаты A12C и A12C-NOE записываются одновременно сюда и в
`docs/model_results.md`. Сейчас здесь зафиксированы контроль A16 и завершённые exact U512-результаты
A17-ENS, A18-ENS, E10_s17, A18-E10-50/50, T02, T02-v2-NZ, T04, T05, A12C, A12C-NOE и D01-LIN-v1.
Строка D01-FRESHNESS отдельно помечена как диагностический потолок на exact U512.
Для незавершённых направлений числовые поля заполняются после заморозки протокола,
проверки на утечки и воспроизводимость и сравнения на exact U512.
Символ `—` означает отсутствие результата. Ссылки на `artifacts/runs/` ведут к локальным артефактам.

## Неизменяемый контроль отчёта

- **Control:** `A16-ENS: A14 + A11L-LIN`.
- **Evaluation:** exact ordered U512, 512 полных последовательностей,
  10 240 000 processed rows, 10 189 312 scored rows.
- **Membership SHA:**
  `f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`.
- **Scorer:** один Global Weighted Pearson; `need_prediction`, `float32`, clip
  `[-2,2]`, weight `abs(clipped target)`, отдельно t0/t1, затем mean.
- **Control metric:** t0 `0,421929`, t1 `0,437969`, mean `0,429949`;
  exact mean `0,429949358224216`.
- **Platform reference:** SCORE `0,64829`, 45 мин 12 с, 644 MB,
  submission ID `OUT2AJYB`.

Для модельных строк delta всегда равна
`candidate exact U512 mean − 0,429949358224216`. Смена контроля требует новой
версии отчёта; строки v2 задним числом к другому контролю не пересчитываются.
U512 уже использован и остаётся development/reused, а не независимым holdout.

Для GPU-only протокола T01-R отдельно откалиброван тот же алгоритм контроля как
`A16-GPU-R1`: t0 `0,4219284464613096`, t1 `0,4379702360373076`, mean
`0,4299493412493086`, predictions SHA
`8272e1d74a9087091da78066b0169361a18b246803882e4d28d4318cd22148d7`.
Это comparison binding T01-R, а не новая кандидатная строка и не замена контроля
остальных уже опубликованных строк v2. Отличие от прежнего CPU-control mean:
`−0,0000000169749074`; membership, mask и scorer совпадают.

## Зарегистрированные направления и результаты

| ID | Направление | Selection / внутренний gate | U512 t0 | U512 t1 | U512 mean | Δ к A16 | Platform | Статус / вывод |
|---|---|---|---:|---:|---:|---:|---|---|
| A18-E10-50/50 | [A18-ENS + E10_s17](../artifacts/runs/research_v2/a18_e10_50_50_20261109/result.json) | Вес 0,5/0,5 зафиксирован до скоринга. Смешивание сохранённых прогнозов на CUDA | 0,436789 | 0,446962 | **0,441875** | **+0,011926** | — | Лучший измеренный WP на exact U512. **PASS** по порогу +0,005 к A18. Фактический Δ **+0,011579**, парный 95% ДИ `[+0,006608; +0,017812]`. Линейный потолок пары `0,442061`. До `0,45` осталось `0,008125`. Development/reused |
| D01-FRESHNESS | [A16 + наблюдаемая свежесть i0/i1, 3 режима](#freshness-u512) · **диагностический потолок** | Блок заморожен до Meta256; отдельный exact U512 no-fit diagnostic; малый потенциальный шаг сохранён для дальнейшего исследования | 0,423329† | 0,438579† | **0,430954†** | **+0,001005†** | — | **ORACLE / NO-FIT**, не обученный кандидат; paired 95% CI Δ mean `[+0,0009991224; +0,0055067188]`. Прежний STOP относится только к прорыву +0,0200506418 за один шаг. Превосходство над сдвиговым контролем не подтверждено |
| A18-ENS | [post-A16 joint K3 + A12L](../artifacts/runs/post_a16_joint_20261106/u512/A18-ENS/metrics.json) | Meta-frozen before U512; weights `[[0,42;0,36;0,22],[0,49;0,31;0,20]]` | 0,422360 | 0,438232 | **0,430296** | **+0,000347** | **FAIL: >60 мин** (сообщено пользователем) | Победитель frozen exact-U512 транзакции; development/reused; не independent holdout; promotion в контроль не зафиксирован |
| A17-ENS | [post-A16 joint K2](../artifacts/runs/post_a16_joint_20261106/u512/A17-ENS/metrics.json) | Meta-frozen before U512; weights `[[0,46;0,54;0],[0,53;0,47;0]]` | 0,421929 | 0,438349 | **0,430139** | **+0,000190** | — | Сопоставимый frozen exact-U512 finalist; development/reused; не independent holdout |
| CONTROL | A16-ENS: A14 + A11L-LIN | frozen Meta weights | **0,421929** | **0,437969** | **0,429949** | **0,000000** | **0,64829** | Единственный контроль v2; development/reused |
| T02-v2-NZ | q-route selective shrink, forced nonzero | post-hoc forced-nonzero: Meta2048 выбрал `alpha[q1..q4]=[0,25;0;0;0]`; Meta Δ `−0,00000558` | 0,421929 | 0,437964 | 0,429946 | −0,000003 | — | 4 CPU exact U512; paired 95% CI mean `[−0,00000587; −0,00000065]`; на `0,00000307` хуже A16; development/reused, не новый лидер |
| E10_s17 | [Отдельный GRU из смеси A18-E10](../artifacts/runs/research_v2/T01/e10_s17_base6144/u512/metrics.json) | Base6144, checkpoint `epoch-010.pt`, GPU. Пересечение Fit с U512 равно 0 | 0,423682 | 0,434359 | **0,429021** | **−0,000929** | — | Exact U512, development/reused. Парный 95% ДИ Δ к A16 `[−0,009531; +0,009570]` |
| D01-LIN-v1 | [A16 + обученные линейные головы свежести i0/i1](#d01-trained-u512) | GPU FP64 МНК; Meta256, 4-fold только для новых голов: Δ −0,002608; финальный fit на 256, SHA коэффициентов до U512 | 0,421511 | 0,436522 | **0,429017** | **−0,000933** | — | **Реальный fit, прироста нет**. Парный 95% ДИ Δ mean `[−0,003168; +0,001613]`; хуже A16 по обеим targets. Exact U512, development/reused |
| T02 | q-lattice snap / shrink-to-grid | Meta2048 выбрал `alpha=0,25`; exact U512 gate fail | 0,420706 | 0,436487 | **0,428596** | **−0,001353** | — | Лучший working-вариант `predicted_shrink_025`; paired 95% CI mean `[−0,001771; −0,000938]`; hard snap `0,412476`; max oracle-gap `0,000118`; `escalate_to_t04=false` |
| A12C | G CatBoost + E из A11C | frozen A12C recipe; exact U512 | 0,394316 | 0,408328 | **0,401322** | **−0,028627** | — | Сопоставимый development/reused-результат; Δ к A16 по exact mean; paired CI к A16 не рассчитывался; записан также в `docs/model_results.md` |
| A12C-NOE | G CatBoost без специалистов | frozen A12C noE ablation; exact U512 | 0,389820 | 0,409120 | **0,399470** | **−0,030479** | — | Сопоставимый development/reused-результат; Δ к A16 по exact mean; paired CI к A16 не рассчитывался; записан также в `docs/model_results.md` |
| T05 | [Relational + multi-horizon causal boosting (`X1+ROLLING-EW`)](../artifacts/runs/research_v2/T05/t05_relational_catboost_gpu_v2r5_20261106/u512/X1+ROLLING-EW/metrics.json) | Compare256 primary gate pass: mean `0,394468` против X1 `0,391751`, Δ `+0,002717`; обе target-дельты выше порога | 0,374945 | 0,387733 | **0,381339** | **−0,048610** | — | Frozen exact U512 finalist; GPU fit/inference, без CPU fallback; development/reused, не independent holdout; хуже A16 по обеим targets |
| T04 | [q-normalized CatBoost](../artifacts/runs/research_v2/T04/q_normalized_catboost_gpu_v2_20261106_u512/result.json) | Explicit override отрицательного T02; Meta2048 gate fail: `predicted_q_hard` 0,365266 против raw 0,370608, Δ `−0,005342` | 0,334335 | 0,365368 | **0,349852** | **−0,080098** | — | Exact U512 `predicted_q_hard`; GPU research inference, без CPU fallback; хуже собственного raw-контроля на `−0,005582`; paired 95% CI mean к A16 `[−0,087576; −0,072667]`; development/reused, не independent holdout. Soft-q проверен на U512 как диагностическая абляция и уступил hard-q. Ordinal не проверен. |
| T00 | Reconciliation: leaderboard lineage, submission ledger и current-control binding | [Local closure](../artifacts/runs/research_v2/T00/closure_review_20261108.json), PASS_WITH_RISKS | — | — | — | — | — | COMPLETE: A16 control подтверждён; MG14 №22 уже согласован. Неподтверждённый 0,67166, platform receipt A18 и часть provenance A17/A18 остаются оговорками |
| T01 | Aligned legacy-best + A16 constrained blend | Clean r2 split и A16-GPU-R1 binding проверены; исправление runner и stage admission у T01 owner | — | — | — | — | — | Clean refit/Selection/Evaluation не завершены; старые MG14 diagnostic числа вне таблицы из-за Fit/U512 overlap. U512 — отдельный gate |
| T03 | Causal q-gate v2 | [Historical Meta gate PASS](../artifacts/runs/research_v2/T03/closure_review_20261108.json); CPU-опыт r2 завершён | — | — | — | — | — | COMPLETE исторический downstream-опыт G/E; T04 уже использовал gate и проиграл raw-контролю. Новый GPU-fit DEFER до matched гипотезы для A16 |
| T06 | Prefix retrieval / Fit prototypes | [Compare256 v19, GPU](../artifacts/runs/research_v2/T06/t06_prefix_retrieval_catboost_gpu_v1_20261106/compare256_summary.json). Primary gate FAIL: Δ t1 −0,002458 при пороге −0,001 | — | — | — | — | — | [Diversity-only v24, GPU](../artifacts/runs/research_v2/T06/t06_prefix_retrieval_catboost_gpu_v1_20261106/compare256_gate_seal.json) FAIL. Средняя взвешенная корреляция ошибок 0,997228 при пороге < 0,98. U512 закрыт |
| T07 | Aligned diversity ensemble A16 + clean MG14-R / ROLLING-EW / admitted RETRIEVAL | [Draft и source contract](../configs/research_v2_t07_blend_v1.draft.json); Selection122/Evaluation146 structurally clean, development/reused | — | — | — | — | — | PREPARATION VERIFIED: нет sealed GPU arrays/final source set; общий admission и numerical freeze ещё блокируют fit. 19 synthetic tests, без научных вычислений |
| T08 | Metric-aware / auxiliary multi-task model | — | — | — | — | — | — | — |
| T09 | Causal self-supervised + short/long memory | — | — | — | — | — | — | — |

† Числа D01-FRESHNESS — ковариационный потолок фиксированного линейного блока;
его Δ — потолок добавки к A16, а не измеренный прирост новых predictions.
Строка сохраняет потенциальный малый шаг и не участвует в ранжировании обученных
кандидатов или смене контроля. Последовательные улучшения могут быть меньше
разрыва к цели; каждый новый шаг требует проверки относительно уже принятого
контроля. Диагностические потолки нельзя просто суммировать: полезность и
совместимость нескольких шагов проверяются отдельно.

Для A18 platform runtime зафиксирован только по сообщению пользователя от
2026-11-06: сабмит не уложился в лимит 60 минут. Platform receipt с точной
длительностью в текущем репозитории не найден. Это не меняет сопоставимость
локальной exact-U512 метрики, но исключает заявление о практической готовности
A18 к отправке.

Reconciliation 2026-11-08 подтвердил текущие SHA A16/A17/A18 и порядок U512;
исходные post-A16 freeze/authorization не восстановлены полностью. Это
provenance-ограничение сохранённой истории, а не новый fit или смена контроля.
T00/T03 closure не пересчитывал метрики; численные U512-колонки не менялись.

Правила заполнения:

1. T00, T01 и T03 могут получить текстовый статус без U512-метрики. Числа иной
   выборки в эту таблицу не переносятся.
2. Числа U512 появляются только после exact binding к тому же membership,
   scorer, mask, dtype, clipping, causal state и A16 artifact.
3. Fit/Meta/Tune кандидата не пересекаются с U512. Несопоставимый результат
   сохраняется в своём evidence, но не заполняет числовые поля этой таблицы.
4. Selection cohort не используется как подтверждающий evaluation cohort.
5. Oracle q, public leaderboard и platform score не открывают строку U512 и не
   заменяют matched internal gate.
6. Максимум три заранее замороженных finalists заполняются одной U512-
   транзакцией; после просмотра результата состав и веса не меняются.
7. Все новые результаты текущих исследований записываются только в этот файл;
   исключение — A12C и A12C-NOE, которые тем же результатом обновляют также
   `docs/model_results.md`.
8. Frozen-конфиги со старым путём `docs/research_report_v2.md` сохраняются как
   provenance, но не разрешают публикацию результата. Перед продолжением такой
   ветви нужна новая reviewed freeze-ревизия с `docs/model_results_v2.md`.

Машиночитаемые specs T00–T06 и отключённая очередь ресурсов задаются в
`configs/research_v2_t00_t06.spec.json` и
`configs/research_v2_work_conserving_queue_v3.json`. Их наличие не разрешает
вычисления.

<a id="freshness-u512"></a>

## Диагностика остатка A16: свежесть i0/i1, 2026-11-09

**Результат сохранён в таблице как потенциальный малый шаг.** Прежний
пререгистрированный **STOP** относится только к гипотезе закрыть разрыв
**+0,0200506418** за счёт одного разбиения; он не исключает путь из нескольких
последовательных улучшений. По отдельной команде пользователя прежний замороженный
блок проверен на exact ordered U512 после Meta256 STOP. Строка D01-FRESHNESS
показывает ковариационный oracle-потолок фиксированного линейного пространства.
Достигнутый прирост обученного кандидата и накопление эффекта нескольких шагов
пока не проверены. Обучения, подбора коэффициентов, нового inference и новых
predictions не было.

Использованы сохранённые прогнозы A16: mean **0,429949358224216**. Восемь признаков
хранят последние медианы однострочных p/v-изменений каждого потока при его
наблюдаемом обновлении. Три режима определяются тем, какой поток обновлялся позже,
либо равенством индексов обновлений. До доступности обоих потоков блок и индикаторы
нулевые; общий и раздельный варианты сохраняют одни и те же строки и доступность.

- Общий блок: потолок mean **0,4303424663**, прирост к A16 **+0,0003931081**.
- Весь раздельный блок: потолок t0 **0,4233287147**, t1 **0,4385792826**,
  mean **0,4309539987**. Прирост к A16: t0 **+0,0013993647**,
  t1 **+0,0006099162**, mean **+0,0010046404**;
  paired 95% CI mean **[+0,0009991224; +0,0055067188]**.
- Главный эффект — разбиение сверх общего блока: **+0,0006115324**,
  paired 95% CI **[+0,0005227636; +0,0048486205]**. Верхняя граница ниже
  заранее фиксированного разрыва к 0,45: **+0,0200506418**.
- Вклад индикаторов сверх общего блока: **+0,0003024954**; дополнительный вклад
  взаимодействий блока с индикаторами: **+0,0003090370**.
- Контроль со сдвигом только режима на 10 000 строк внутри последовательности:
  **+0,0006754361** сверх общего блока. Превосходство реального разбиения:
  **−0,0000639037**, paired 95% CI **[−0,0008236477; +0,0013785552]**;
  преимущество не подтверждено.

Обработаны 512 полных последовательностей: 10 240 000 строк, 10 189 312 scored.
Интервалы — 1 000 парных бутстрэп-повторов целых U512-последовательностей,
seed `20261109`; Meta-folds к U512 не приписываются. U512 остаётся
development/reused, интервалы описательные, независимое подтверждение не заявлено.
Проверены SHA, порядок и маска, все 512 наборов моментов A16
(максимальное абсолютное расхождение `1,3221e-8`), причинность через изменение
будущего, prefix equivalence и reset; 12 синтетических тестов прошли.
Повторное восстановление ковариаций и интервалов из сохранённых statistics прошло.
Вывод относится к этому фиксированному линейному блоку и не опровергает всю идею 5+2.

Локальное evidence: `artifacts/runs/research_v2/freshness_regimes_20261109/u512/`
(`protocol.freeze.json`, `result.json`, `moments.npz`, `bootstrap.npz`, `ledger.jsonl`
и логи команд); эти generated artifacts в данный Git-коммит не входят.
Protocol SHA: `7c2b913b86d6a7bbe218dc997c948da3cd2621ba81ed9aed913731a57d80ebfc`.

<a id="d01-trained-u512"></a>

## Обученный D01-LIN-v1: exact U512, 2026-11-09

По команде пользователя обучены две аффинные головы поверх замороженного A16:
по 37 параметров (intercept, множитель A16 и 35 признаков B8/R3/B×R).
Взвешенный МНК решён на GPU в FP64 без перебора, ridge и новых seeds.
Использованы прежние Meta256 и четыре fold 192/64; затем один финальный fit
на всех 256. OOF относится только к новым головам: A16 уже выбирался на Meta2048.
Истинный масштаб и сдвиговый контроль в признаки не входят.

Meta head-only OOF: mean **0,4504827208** против A16 **0,4530906870**,
Δ **−0,0026079662**. Коэффициенты зафиксированы до открытия U512;
проверка U512 выполнена сразу, без порога по размеру улучшения.

Фактический exact U512: t0 **0,4215114060**, t1 **0,4365222569**,
mean **0,4290168314**. Δ к A16: t0 **−0,0004179440**,
t1 **−0,0014471096**, mean **−0,0009325268**.
Парный bootstrap по 512 целым последовательностям, 1000 draws, seed 20261109:
95% ДИ Δ mean **[−0,0031675734; +0,0016132564]**.

**Прирост не подтверждён.** Обученный кандидат уступил A16; диагностический
потолок D01-FRESHNESS `+0,001005†` не является его результатом и не заменяется
числом обученной модели. U512 остаётся development/reused.

Выполнены 9 synthetic tests, 5 GPU fits (4 fold + final), проверка SHA/order/mask,
причинности и сброса на всех Meta256 и U512. Обработаны 10 240 000 U512-строк,
оценены 10 189 312. CPU/GPU arithmetic parity новых голов на четырёх заранее
выбранных полных Meta-последовательностях: max abs **0**. Это ещё не проверка
полного submission runtime и не platform CHECK.

Evidence: [protocol](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/protocol.freeze.json),
[Meta](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/meta_result.json),
[коэффициенты до U512](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/final_coefficients.freeze.json),
[U512 result](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/result.json),
[ledger](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/ledger.jsonl).
SHA протокола `1614e821e96a1a576aff4a0bc4d381e4c4692766603902412192a4a1eda82913`;
SHA коэффициентов `c4cee59460e6e291f1a31de2a66c12c072c4983fb673d90f825dda44714e30f4`;
SHA U512 predictions `467e07b8a58ce89b3b6cf3e4315b8a3bc1a53bdecbf88b07c6d44db5645273c6`.

Локальная подготовка сабмита — **HOLD**: native package собран из разрешённого
шаблона A14 и замороженных компонентов A16/D01, но полная CPU/GPU parity на тех же
четырёх Meta-последовательностях не прошла: **31 из 159 208** значений превысили
допуск `0,0001`, max abs **0,0068076253**. Прогрев/None, форма, finite/clipping и
повтор после сброса прошли. Причина на этом этапе ещё не была изолирована; новая голова
отдельно показала max abs 0 на фиксированных входах A16, а проверка полного стека
использовала заново рассчитанный GPU-контроль финальных компонентов.
Финальный ZIP и platform CHECK отсутствуют; `scripts/build_submission.py` до
устранения блокера не запускался. Проверка не меняет сохранённую U512-метрику.
Evidence: [submission parity](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/submission_parity.json),
[план упаковки](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/submission_plan.freeze.json).

Диагностика после отдельного разрешения пользователя воспроизвела ошибку на
полной сохранённой последовательности `993993910`. Тестовая CPU-копия и GPU-trace
побитово повторили прежние результаты; SHA основного пакета, весов и U512 outputs
не изменились. Raw/scaled входы, predicted route, X1 и признаки свежести совпали.
Первое отличие — выходы GRU в A14: max abs `0,0003028810` на этой последовательности.

На шаге `16681` признак `specialist_t1` равен `−0,3120107055` на CPU и
`−0,3120112419` на GPU. Разница `−0,0000005364` пересекает порог дерева
`−0,3120112270`: семь деревьев t1 выбирают другие листья, суммарная поправка
меняется на `−0,0201041452`. После A14/A16/D01 это даёт максимальную разницу
`0,0068076253`. Это разница отдельных predictions, не дельта метрики.

На одинаковых промежуточных входах LightGBM и линейные головы совпадают побитово.
Также совпадают итоговые A14/A11L после подачи одних и тех же выходов GRU и новая
D01-голова при одинаковом A16. У одного промежуточного CatBoost-значения отличие
`1,86e−9`, не меняющее выход A14. Следовательно, в проверенном случае расхождение
приходит от разных FP32 GRU-реализаций native CPU и torch/CUDA и усиливается
порогами деревьев; дефект новой головы не подтверждён. Полная проверка заново
считала GPU-A16, тогда как обучение/оценка D01 использовали замороженные сохранённые
A16 predictions. Конкретная операция внутри GRU, создающая численное отличие,
не локализована; остальные три последовательности подробно не трассировались.

**HOLD сохраняется:** допуск не расширен, runtime/веса не исправлялись,
ZIP/platform CHECK отсутствуют. Диагностика не является разрешением менять
comparison binding или считать полную parity пройденной. Evidence:
[trace review](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/trace_review.json),
[trace protocol](../artifacts/runs/research_v2/freshness_regimes_20261109/trained_d01_lin_v1/trace.freeze.json).
В `trace_review.json` исправлена только форма одного диагностического сравнения
CatBoost `[N,1]`/`[N]`; исходный summary и массивы сохранены, inference не повторялся.

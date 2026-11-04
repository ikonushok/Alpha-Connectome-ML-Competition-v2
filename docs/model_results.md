# Сопоставимые результаты моделей

В документе одна таблица и одна база сравнения — exact ordered **U512** из
[`configs/universal_compare_u512.json`](../configs/universal_compare_u512.json):
512 полных последовательностей, 10 240 000 processed rows, 10 189 312 scored
rows, membership SHA
`f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`.

Текущий контроль — **A14-ENS: BLEND-RAW** на U512: `t0=0,416254`,
`t1=0,427713`, `mean=0,421983` (точное значение `0,42198327234613653`). Все
строки используют одинаковые ordered `seq_ix`, `need_prediction`, causal
warmup/state, float32, clip `[-2,2]`, `abs(clipped target)` и один Global WP
scorer. Заполненные строки отсортированы по убыванию `Средний WP`; Δ считается
к A14-ENS по отображаемым шестизначным значениям `Средний WP`.

Meta/OOF, P3 Confirm768, полный wave2 Confirm768, C768-D и Compare256/128 здесь
не публикуются. По команде от 2026-11-02 запланированные варианты заранее
зарегистрированы пустыми строками. `—` означает, что exact U512 evidence ещё нет,
а не нулевой или отрицательный результат. U512 является reused development
benchmark, не независимым holdout.

## A10C: CatBoost residual на U512

Обе ветви прошли внутренние Meta OOF gates. На exact U512 A10C получил
`0,419256` (Δ к новому контролю A14-ENS `−0,002727`), A10C-NOE —
`0,407441` (Δ `−0,014542`). Сохранённый парный 95% CI
`[-0,000200; +0,012219]` относится к прежнему LightGBM+GRU17-контролю, а не к
A14-ENS. Это reused development-сравнение; независимое подтверждение и отбор
для submission не проводились.

## A13: итог ветвей на момент A13

Главный сопоставимый development-результат — таблица U512 ниже. Meta OOF
используется только для диагностики и внутренних gates, а не заменяет
U512-ранжирование.

- **A10L** — лучший point-result на момент A13: `0,418959`; **5+2 LIN** — второй:
  `0,417813`; **L08** — третий: `0,416879`. Парные 95% CI средней
  дельты к прежнему LightGBM+GRU17-контролю у всех трёх пересекают ноль.
  Эти исторические CI не являются CI дельты к новому контролю A14-ENS.
- Прямая дельта A10L−5+2 LIN: mean `+0,001146`, t0 `+0,004296`, t1
  `-0,002003`; CI mean `[-0,003867; +0,005652]`. Это не доказывает
  превосходство A10L над LIN.
- Meta объясняет разницу, но не меняет рейтинг: A10L−LIN `+0,005340`
  с CI `[+0,002120; +0,008644]`; L08−LIN `+0,002138` с CI
  `[+0,000851; +0,003377]`. Оба выигрыша ослабевают на U512. Старый
  A00 R-STD хуже LIN на Meta на `-0,005959`, CI
  `[-0,009782; -0,002358]`; A03 также не прошёл point-gate.
- Слабое место L08 — t1: на U512 он хуже LIN на `-0,003283`,
  CI `[-0,006058; -0,000358]`. Meta-диагностика локализует риск в
  high-weight/route0 участках: prediction variance растёт быстрее
  covariance. У A10L t1 также ниже LIN, но его CI включает ноль.
- Измеренные стадии A10L заняли 13,43 CPU-ч, 1,87 wall-ч, peak RAM
  8,56 GiB и 1,40 GiB owned artifacts. A03 занял 11,77 CPU-ч и
  4,05 wall-ч, но дал худший результат. У L08 полная стоимость
  исходного OOF не сохранена, поэтому cost tie-break с A10L некорректен.

Вывод по ветвям, завершённым на момент A13: сохранить **A10L** и **5+2 LIN** как
два development-лидера; отложить L08, A03 и A00 R-STD. Это не открывает
seed19, новое обучение или independent confirmation. A13 завершён с
двумя evidence gaps: нет per-sequence Meta moments A03 и полной стоимости
исходного L08 OOF. Эти пробелы не меняют рейтинг U512.

Снимок стадий: **2026-11-04, Asia/Sakhalin**. A11L завершён на exact U512:
512 последовательностей, 10 240 000 processed rows и 10 189 312 scored rows.
Основной A11L получил WP **0,406031** (Δ к A14-ENS **−0,015952**),
A11L-NOE — **0,395067** (Δ **−0,026916**). Matched linear diagnostic
A11L-LIN получил **0,421492** (Δ **−0,000491**; paired 95% CI
[−0,006212; 0,005103]), поэтому усложнение A11L не превзошло контроль,
а почти весь конкурентный результат этой ветви даёт линейная диагностика.
Результат development/reused, не независимый holdout.

Устаревшие плановые строки A06/A07 удалены: их U512-метрики уже стоят
в таблице. Общий no-E контроль A06/A07 — A01 (WP **0,398312**),
для matched LIN — A01-LIN (**0,404677**); повторные публикации A01 убраны.
A09S и A09S-NOE завершены: WP **0,405878** и **0,395067**.
A02-NOE снят после отказа G+ по native parity и больше не числится в очереди.
Строки A11L-NOE/A11C-NOE оставлены для штатной публикации парных
результатов: они используют готовый A09S-NOE, отдельного обучения не ждут.

| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Δ к A14-ENS | Submissions | Итог |
|---|---|---:|---:|---:|---:|---|---|
| [A16-ENS: A14 + A11L-LIN](../artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/metrics.json) | U512 | 0,421929 | 0,437969 | **0,429949** | **0,007966** |  | Сопоставимый development/reused pair-blend; Meta-frozen weights `{"A11L-LIN":[0.5400000214576721,0.47999998927116394]}` |
| [A14-ENS: BLEND-RAW](../artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/metrics.json) | U512 | 0,416254 | 0,427713 | **0,421983** | **0,000000** | **0,64377** · 23 мин 1 с · 625 MB · ID `OGTM06C1` | Новый U512-контроль; development/reused; coefficients `{"weights":[[0.0,0.699999988079071,0.30000001192092896],[0.10000000149011612,0.6000000238418579,0.30000001192092896]]}` |
| [A11L-LIN: matched LIN](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-LIN/metrics.json) | U512 | 0,412247 | 0,430737 | **0,421492** | **−0,000491** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [A14-CAL: CAL-L](../artifacts/runs/residual_ensemble_a14r11_20261104/u512/CAL-L/metrics.json) | U512 | 0,414979 | 0,424408 | **0,419693** | **−0,002290** |  | Сопоставимый development-результат; coefficients `{"alpha":[0.949999988079071,0.8999999761581421]}` |
| [A10C: CatBoost только в R](../artifacts/runs/residual_catboost_a10c_20261102/benchmark/attempt_001/result.json) | U512 | 0,414409 | 0,424103 | **0,419256** | **−0,002727** | **0,64203** · 16 мин 52 с · 620 MB · ID `2LGWYF9K` | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,000200; +0,012219] |
| [A10L: LightGBM только в R](../artifacts/runs/residual_lgb_a10l_20261102_r2/benchmark/attempt_001/result.json) | U512 | 0,414775 | 0,423144 | **0,418959** | **−0,003024** |  | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,001120; +0,011925] |
| [5+2 LIN](../artifacts/runs/universal_compare_u512_20261102/result.json) | U512 | 0,410479 | 0,425147 | **0,417813** | **−0,004170** |  | Сопоставимый результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,001113; +0,010341] |
| [L08: LIN + residual-GRU8](../artifacts/runs/universal_compare_u512_20261102/result.json) | U512 | 0,411894 | 0,421864 | **0,416879** | **−0,005104** |  | Сопоставимый результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,001807; +0,009092] |
| [A09-LIN: matched LIN](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09-LIN/metrics.json) | U512 | 0,405709 | 0,425056 | **0,415382** | **−0,006601** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [A09S-LIN: matched LIN](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S-LIN/metrics.json) | U512 | 0,403438 | 0,424015 | **0,413727** | **−0,008256** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [LightGBM + GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/result.json) | U512 | 0,405161 | 0,421318 | **0,413240** | **−0,008743** |  | Прежний U512-контроль; legacy baseline |
| [A04: HALF, beta=0,5](../artifacts/runs/half_residual_a04_20261102/u512/result.json) | U512 | 0,403444 | 0,419737 | **0,411591** | **−0,010392** |  | Сопоставимый development-результат; beta=0,5 fixed |
| [A10L-NOE: LightGBM-R без E](../artifacts/runs/residual_lgb_a10l_20261102_r2/benchmark/attempt_001/result.json) | U512 | 0,404298 | 0,412021 | **0,408160** | **−0,013823** |  | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,011865; +0,001529] |
| [A08-V2-LIN: matched LIN](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08-LIN/metrics.json) | U512 | 0,400335 | 0,414733 | **0,407534** | **−0,014449** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [A10C-NOE: CatBoost-R без E](../artifacts/runs/residual_catboost_a10c_20261102/benchmark/attempt_001/result.json) | U512 | 0,403379 | 0,411504 | **0,407441** | **−0,014542** |  | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,011639; +0,000013] |
| [A11L: GX1-S4 + E LightGBM](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L/metrics.json) | U512 | 0,395841 | 0,416221 | **0,406031** | **−0,015952** |  | Сопоставимый development-результат; Δ к A14-ENS по отображаемому mean; paired 95% CI Δ к A14-ENS [−0,024674; −0,007917] |
| [A09S: A09 с S4-mask](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S/metrics.json) | U512 | 0,397242 | 0,414514 | **0,405878** | **−0,016105** |  | Сопоставимый development-результат; Δ к A14-ENS по отображаемому mean; paired CI к A14-ENS не рассчитывался |
| [A00R-B: final R-STD benchmark](../artifacts/runs/a00r_b_20261102/result.json) | U512 | 0,396476 | 0,414819 | **0,405648** | **−0,016335** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,015120; −0,000214] |
| [LightGBM + GRU19, 50/50](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,394415 | 0,416751 | **0,405583** | **−0,016400** |  | Сопоставимый результат |
| [A04-NOE: HALF без специалистов](../artifacts/runs/half_residual_a04_20261102/u512/result.json) | U512 | 0,397386 | 0,413212 | **0,405299** | **−0,016684** |  | Сопоставимый development-результат; beta=0,5 fixed |
| [A07-LIN: Общее ядро + адаптеры + matched LIN](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,398091 | 0,412335 | **0,405213** | **−0,016770** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,014123; −0,001519] |
| [A06-LIN: Общее ядро + четыре головы + matched LIN](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,397670 | 0,412081 | **0,404876** | **−0,017107** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,014656; −0,001892] |
| [A05F: FALLBACK](../artifacts/runs/fallback_a05f_20261103_r8/u512/result.json) | U512 | 0,395954 | 0,413433 | **0,404693** | **−0,017290** |  | Сопоставимый development-результат; a=clip((max(p)−0,70)/0,20,0,1) fixed |
| [A01-LIN: G0 + matched LIN без специалистов](../artifacts/runs/shared_a06_a07_20261102/A01/u512/result.json) | U512 | 0,397927 | 0,411427 | **0,404677** | **−0,017306** |  | Сопоставимый development-результат; Meta-gate pass; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,014867; −0,002156] |
| [Ridge X1 + GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,399631 | 0,409446 | **0,404538** | **−0,017445** |  | Сопоставимый результат |
| [A05P: PROB](../artifacts/runs/prob_residual_a05p_20261102/benchmark/result.json) | U512 | 0,398497 | 0,409135 | **0,403816** | **−0,018167** |  | Сопоставимый результат; Meta-gate fail; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,015804; -0,001885] |
| [A09-NOE-LIN: matched LIN без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09-NOE-LIN/metrics.json) | U512 | 0,392986 | 0,413838 | **0,403412** | **−0,018571** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [A03: Нулевой старт R](../artifacts/runs/zero_residual_a03_20261102/benchmark/result.json) | U512 | 0,397660 | 0,408544 | **0,403102** | **−0,018881** |  | Сопоставимый результат; Meta-gate fail; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,017153; -0,002521] |
| [A02-FT-only: G0 + fine-tune специалистов + R](../artifacts/runs/finetune_a02_20261102/u512/A02-FT/metrics.json) | U512 | 0,397834 | 0,407376 | **0,402605** | **−0,019378** |  | Сопоставимый development-результат |
| [A09S-NOE-LIN: matched LIN без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S-NOE-LIN/metrics.json) | U512 | 0,391617 | 0,412397 | **0,402007** | **−0,019976** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [A11L-NOE-LIN: matched LIN без специалистов](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-NOE-LIN/metrics.json) | U512 | 0,391617 | 0,412397 | **0,402007** | **−0,019976** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [A06: Общее ядро + четыре головы](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,396476 | 0,406735 | **0,401605** | **−0,020378** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,017570; −0,005034] |
| [A03-NOE: Нулевой старт R без E](../artifacts/runs/zero_residual_a03_20261102/benchmark/result.json) | U512 | 0,395457 | 0,404590 | **0,400023** | **−0,021960** |  | Сопоставимый результат; Meta-gate fail; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,019691; -0,006372] |
| [A08-V2: G/E GRU(112,96,2)](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08/metrics.json) | U512 | 0,387230 | 0,409718 | **0,398474** | **−0,023509** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,021107; -0,008089] |
| [A01: G0 без специалистов + R-STD](../artifacts/runs/shared_a06_a07_20261102/A01/u512/result.json) | U512 | 0,389416 | 0,407208 | **0,398312** | **−0,023671** |  | Сопоставимый development-результат; Meta-gate pass; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,021889; −0,007375] |
| [P4: MSE-GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,394395 | 0,402216 | **0,398305** | **−0,023678** |  | Сопоставимый результат |
| [GRU17](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,388220 | 0,408008 | **0,398114** | **−0,023869** |  | Сопоставимый результат |
| [A05F-NOE: FALLBACK без специалистов](../artifacts/runs/fallback_a05f_20261103_r8/u512/result.json) | U512 | 0,388762 | 0,406174 | **0,397468** | **−0,024515** |  | Сопоставимый development-результат; a=clip((max(p)−0,70)/0,20,0,1) fixed |
| [A09: G/E GRU(448,64,2), X1](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09/metrics.json) | U512 | 0,390339 | 0,404499 | **0,397419** | **−0,024564** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,022620; −0,010030] |
| [P2: LightGBM + GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,387893 | 0,406180 | **0,397036** | **−0,024947** |  | Эксперимент P2, не контроль |
| [P2 C1-LGB: target-wise blend](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,387690 | 0,406099 | **0,396895** | **−0,025088** |  | Сопоставимый результат |
| [Ridge X1 + GRU19, 50/50](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,388780 | 0,403051 | **0,395916** | **−0,026067** |  | Сопоставимый результат |
| [P4: separate-target GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,385439 | 0,405120 | **0,395279** | **−0,026704** |  | Сопоставимый результат |
| [A09-NOE: GX1 без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09-NOE/metrics.json) | U512 | 0,387069 | 0,403378 | **0,395224** | **−0,026759** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,024302; −0,012250] |
| [A09S-NOE: GX1-S4 без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S-NOE/metrics.json) | U512 | 0,387292 | 0,402841 | **0,395067** | **−0,026916** |  | Сопоставимый development-результат; Δ к A14-ENS по отображаемому mean; paired CI к A14-ENS не рассчитывался |
| [A11L-NOE: GX1-S4 + R-STD, без E (A11L)](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-NOE/metrics.json) | U512 | 0,387292 | 0,402841 | **0,395067** | **−0,026916** |  | Сопоставимый development-результат; Δ к A14-ENS по отображаемому mean; paired 95% CI Δ к A14-ENS [−0,035007; −0,019008] |
| [A07: Общее ядро + адаптеры](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,387842 | 0,402091 | **0,394967** | **−0,027016** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,025161; −0,010991] |
| [LightGBM](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,386929 | 0,402451 | **0,394690** | **−0,027293** |  | Сопоставимый результат |
| [A05P-NOE: PROB без специалистов](../artifacts/runs/prob_residual_a05p_20261102/benchmark/result.json) | U512 | 0,388647 | 0,400556 | **0,394602** | **−0,027381** |  | Сопоставимый результат; Meta-gate pass; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,025967; -0,011024] |
| [R4: flat encoder + GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,386412 | 0,402569 | **0,394490** | **−0,027493** |  | Сопоставимый результат |
| [R4: grouped encoder + GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,387433 | 0,400631 | **0,394032** | **−0,027951** |  | Сопоставимый результат |
| [A08-V2-NOE: G96 без специалистов](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08-NOE/metrics.json) | U512 | 0,384742 | 0,401612 | **0,393177** | **−0,028806** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,026792; -0,012816] |
| [P2 C1-R1: target-wise blend](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,382825 | 0,395783 | **0,389304** | **−0,032679** |  | Сопоставимый результат |
| [R4: LightGBM X0 + P2 GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,378210 | 0,400268 | **0,389239** | **−0,032744** |  | Сопоставимый результат |
| [P2 C2-STACK](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,383266 | 0,394823 | **0,389045** | **−0,032938** |  | Сопоставимый результат |
| [P2 C0-R1: Ridge X1 + GRU17, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,382783 | 0,395270 | **0,389026** | **−0,032957** |  | Сопоставимый результат |
| [R4: S4D-Lin + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,383900 | 0,393802 | **0,388851** | **−0,033132** |  | Сопоставимый результат |
| [P2 C3-RESIDUAL](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,380722 | 0,395581 | **0,388152** | **−0,033831** |  | Сопоставимый результат |
| [R4: minGRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,375406 | 0,400788 | **0,388097** | **−0,033886** |  | Сопоставимый результат |
| [R4: MLP X1 + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,380397 | 0,395095 | **0,387746** | **−0,034237** |  | Сопоставимый результат |
| [GRU19](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,374208 | 0,390505 | **0,382357** | **−0,039626** |  | Сопоставимый результат |
| [P2: LightGBM](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,372125 | 0,384001 | **0,378063** | **−0,043920** |  | Сопоставимый результат |
| [P4: attention W1024 + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,370347 | 0,384768 | **0,377558** | **−0,044425** |  | Сопоставимый результат |
| [P2: GRU17](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,364666 | 0,389150 | **0,376908** | **−0,045075** |  | Сопоставимый результат |
| [P4: attention W256 + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,369620 | 0,383466 | **0,376543** | **−0,045440** |  | Сопоставимый результат |
| [Ridge X1](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,371631 | 0,376090 | **0,373861** | **−0,048122** |  | Сопоставимый результат |
| [P4: separate-target GRU](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,352950 | 0,389597 | **0,371274** | **−0,050709** |  | Сопоставимый результат |
| [A08-V2-NOE-LIN: matched LIN без специалистов](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08-NOE-LIN/metrics.json) | U512 | 0,363590 | 0,377744 | **0,370667** | **−0,051316** |  | Завершён; matched LIN; development/reused; Δ к A14-ENS по отображаемому mean |
| [R4: grouped encoder + GRU](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,361440 | 0,376102 | **0,368771** | **−0,053212** |  | Сопоставимый результат |
| [R4: flat encoder + GRU](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,356856 | 0,379309 | **0,368083** | **−0,053900** |  | Сопоставимый результат |
| [P4: MSE-GRU](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,361761 | 0,370360 | **0,366060** | **−0,055923** |  | Сопоставимый результат |
| [P2: Ridge X1](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,363533 | 0,362805 | **0,363169** | **−0,058814** |  | Сопоставимый результат |
| [P2: TCN](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,359726 | 0,363264 | **0,361495** | **−0,060488** |  | Сопоставимый результат |
| [R4: minGRU 2×128](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,340034 | 0,380621 | **0,360328** | **−0,061655** |  | Сопоставимый результат |
| [R4: MLP X1](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,351669 | 0,366041 | **0,358855** | **−0,063128** |  | Сопоставимый результат |
| [R4: LightGBM X0](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,343932 | 0,361793 | **0,352863** | **−0,069120** |  | Сопоставимый результат |
| [P1: LightGBM + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,347661 | 0,357119 | **0,352390** | **−0,069593** |  | Сопоставимый результат |
| [R4: S4D-Lin](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,349108 | 0,355140 | **0,352124** | **−0,069859** |  | Сопоставимый результат |
| [P1 C1: target-wise Ridge X1 + GRU blend](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,349226 | 0,352422 | **0,350824** | **−0,071159** |  | Сопоставимый результат |
| [P1 C0: Ridge X1 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,349233 | 0,352073 | **0,350653** | **−0,071330** |  | Сопоставимый результат |
| [P1: Ridge X1 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,349233 | 0,352073 | **0,350653** | **−0,071330** |  | Сопоставимый результат |
| [P2: Q-PREFIX4](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,340577 | 0,351772 | **0,346175** | **−0,075808** |  | Сопоставимый результат |
| [P2: MLP X0](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,328885 | 0,353827 | **0,341356** | **−0,080627** |  | Сопоставимый результат |
| [P1: linear reservoir + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,339715 | 0,341918 | **0,340817** | **−0,081166** |  | Сопоставимый результат |
| [P2: grouped MLP](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,333669 | 0,347042 | **0,340355** | **−0,081628** |  | Сопоставимый результат |
| [P2: diagonal SSM](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,331091 | 0,347491 | **0,339291** | **−0,082692** |  | Сопоставимый результат |
| [P1: ESN128 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,335408 | 0,340800 | **0,338104** | **−0,083879** |  | Сопоставимый результат |
| [P1: Ridge X1](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,335679 | 0,338581 | **0,337130** | **−0,084853** |  | Сопоставимый результат |
| [P1: RFF256 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,333451 | 0,337762 | **0,335607** | **−0,086376** |  | Сопоставимый результат |
| [P1: Kalman32 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,333298 | 0,337719 | **0,335508** | **−0,086475** |  | Сопоставимый результат |
| [P1: Ridge X0 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,332110 | 0,337093 | **0,334601** | **−0,087382** |  | Сопоставимый результат |
| [P1: LightGBM](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327884 | 0,340869 | **0,334377** | **−0,087606** |  | Сопоставимый результат |
| [P1: TCN + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,328755 | 0,336236 | **0,332496** | **−0,089487** |  | Сопоставимый результат |
| [P1: grouped MLP + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327612 | 0,337056 | **0,332334** | **−0,089649** |  | Сопоставимый результат |
| [P4: attention W1024](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,328489 | 0,335150 | **0,331819** | **−0,090164** |  | Сопоставимый результат |
| [P1: MLP + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327700 | 0,333481 | **0,330591** | **−0,091392** |  | Сопоставимый результат |
| [P2: attention W256](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,326384 | 0,330803 | **0,328594** | **−0,093389** |  | Сопоставимый результат |
| [P4: attention W256](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,326384 | 0,330803 | **0,328594** | **−0,093389** |  | Сопоставимый результат |
| [P1: diagonal SSM + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,328567 | 0,327525 | **0,328046** | **−0,093937** |  | Сопоставимый результат |
| [P1: GRU](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327209 | 0,325751 | **0,326480** | **−0,095503** |  | Сопоставимый результат |
| [P2: Ridge X0](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,318069 | 0,331929 | **0,324999** | **−0,096984** |  | Сопоставимый результат |
| [P1: linear reservoir](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,321441 | 0,325883 | **0,323662** | **−0,098321** |  | Сопоставимый результат |
| [P1: attention W256 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,313505 | 0,330183 | **0,321844** | **−0,100139** |  | Сопоставимый результат |
| [P1: ESN128](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,310103 | 0,321596 | **0,315849** | **−0,106134** |  | Сопоставимый результат |
| [P1: RFF256](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,303804 | 0,311903 | **0,307854** | **−0,114129** |  | Сопоставимый результат |
| [P1: Kalman32](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,303094 | 0,311630 | **0,307362** | **−0,114621** |  | Сопоставимый результат |
| [P1: TCN](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,297740 | 0,316453 | **0,307097** | **−0,114886** |  | Сопоставимый результат |
| [P1: Ridge X0](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,298864 | 0,308873 | **0,303869** | **−0,118114** |  | Сопоставимый результат |
| [P1: MLP](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,295470 | 0,310811 | **0,303141** | **−0,118842** |  | Сопоставимый результат |
| [P1: grouped MLP](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,291992 | 0,314133 | **0,303062** | **−0,118921** |  | Сопоставимый результат |
| [P1: diagonal SSM](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,297795 | 0,305814 | **0,301804** | **−0,120179** |  | Сопоставимый результат |
| [P1: attention W256](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,257920 | 0,276488 | **0,267204** | **−0,154779** |  | Сопоставимый результат |
| A11C: GX1-S4 + E CatBoost | U512 · план | — | — | — | — |  | Выполняется Base: PID 33996, старт 2026-11-04 22:02 Asia/Sakhalin; 8 CPU-потоков |
| A11C-NOE: GX1-S4 + R-STD, без E (A11C) | U512 · план | — | — | — | — |  | Отдельно не выполняется: общий контроль A09S-NOE готов (WP 0,395067); ожидает ветвь A11C |
| A12L: G LightGBM + E из A11L | U512 · план | — | — | — | — |  | Не запущен: процесса и артефактов A12L нет; очередь после U512 A11L |
| A12L-NOE: G LightGBM без специалистов | U512 · план | — | — | — | — |  | Не запущен: собственный парный контроль A12L, модели ещё не обучены |
| A12C: G CatBoost + E из A11C | U512 · план | — | — | — | — |  | Не запущен: очередь того же драйвера после A11C; артефактов A12C нет |
| A12C-NOE: G CatBoost без специалистов | U512 · план | — | — | — | — |  | Не запущен: собственный парный контроль A12C, модели ещё не обучены |
| C1: A02 fine-tune + R* | U512 · план | — | — | — | — |  | Не запущен; условная комбинация, отдельного результата U512 нет |
| C2: лучший A06/A07 + R* | U512 · план | — | — | — | — |  | Не запущен; закрыт исходным Meta-gate A06/A07 (A13) |
| C3: лучший A11L/A11C + R* | U512 · план | — | — | — | — |  | Не запущен; ожидает результаты A11L/A11C |
| C4: G/E GRU(448,96,2), X1/full + R-STD | U512 · план | — | — | — | — |  | Не запущен; условная комбинация, отдельного результата U512 нет |
| MIX: лучший residual отдельно для t0/t1 | U512 · план | — | — | — | — |  | Не запущен; исходный MIX пропущен по gate A13; ансамбль A14-ENS уже опубликован отдельно |
| T1: лучшая комбинация C + Q* | U512 · план | — | — | — | — |  | Не запущен; закрыт исходным gate: нет допустимого Q* (A13) |
| B17score: финалист 1, seed17 | U512 · план | — | — | — | — |  | Не запущен; финалист и отдельный запуск этой стадии ещё не зафиксированы |
| B17score: финалист 2, seed17 | U512 · план | — | — | — | — |  | Не запущен; финалист и отдельный запуск этой стадии ещё не зафиксированы |
| B19score: финалист 1, seed19 | U512 · план | — | — | — | — |  | Не запущен; финалист и отдельный запуск этой стадии ещё не зафиксированы |
| B19score: финалист 2, seed19 | U512 · план | — | — | — | — |  | Не запущен; финалист и отдельный запуск этой стадии ещё не зафиксированы |

5+2, L08 и прежний LightGBM+GRU17 baseline получены из сохранённых full-wave2
predictions посредством exact U512 selection. Остальные заполненные строки
пересчитаны прямым inference замороженных моделей на U512. Predictions прежнего
P3 baseline побитно совпали с сохранённым эталоном; P1/P1-extensions/P2/P4/R4
pipelines до расчёта побитно воспроизвели сохранённый Compare на одной полной
последовательности. Проверены SHA исходных predictions/moments, exact membership,
число строк и повторное восстановление Global WP. Плановые ID и порядок взяты из
[`scale_specialists_followup_20261102.md`](working_plans/scale_specialists_followup_20261102.md).
Числа и Δ в плановой строке появляются только после такой же U512-валидации;
до этого строка не участвует в ранжировании.

<!-- parallel-analysis-a13-20261103 -->
A13 завершён: [анализ сохранённых результатов, стоимости и условий комбинаций](working_plans/scale_specialists_analysis_20261103.md). Это аналитическая задача, не отдельная модель; WP и Δ ей не присваиваются.

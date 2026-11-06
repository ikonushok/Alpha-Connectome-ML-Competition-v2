# Сопоставимые результаты моделей

В документе одна таблица и одна база сравнения — exact ordered **U512** из
[`configs/universal_compare_u512.json`](../configs/universal_compare_u512.json):
512 полных последовательностей, 10 240 000 processed rows, 10 189 312 scored
rows, membership SHA
`f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`.

Текущий контроль — **A16-ENS: A14 + A11L-LIN** на U512: `t0=0,421929`,
`t1=0,437969`, `mean=0,429949` (точное значение `0,429949358224216`). Все
строки используют одинаковые ordered `seq_ix`, `need_prediction`, causal
warmup/state, float32, clip `[-2,2]`, `abs(clipped target)` и один Global WP
scorer. Заполненные строки отсортированы по убыванию `Средний WP`; Δ считается
к A16-ENS по отображаемым шестизначным значениям `Средний WP`.

Meta/OOF, P3 Confirm768, полный wave2 Confirm768, C768-D и Compare256/128 здесь
не публикуются. По команде от 2026-11-02 запланированные варианты заранее
зарегистрированы пустыми строками. `—` означает, что exact U512 evidence ещё нет,
а не нулевой или отрицательный результат. U512 является reused development
benchmark, не независимым holdout.

## A10C: CatBoost residual на U512

Обе ветви прошли внутренние Meta OOF gates. На exact U512 A10C получил
`0,419256` (Δ к новому контролю A16-ENS `−0,010693`), A10C-NOE —
`0,407441` (Δ `−0,022508`). Сохранённый парный 95% CI
`[-0,000200; +0,012219]` относится к прежнему LightGBM+GRU17-контролю, а не к
A16-ENS. Это reused development-сравнение; независимое подтверждение и отбор
для submission не проводились.

## A13: итог ветвей на момент A13

Главный сопоставимый development-результат — таблица U512 ниже. Meta OOF
используется только для диагностики и внутренних gates, а не заменяет
U512-ранжирование.

- **A10L** — лучший point-result на момент A13: `0,418959`; **5+2 LIN** — второй:
  `0,417813`; **L08** — третий: `0,416879`. Парные 95% CI средней
  дельты к прежнему LightGBM+GRU17-контролю у всех трёх пересекают ноль.
  Эти исторические CI не являются CI дельты к новому контролю A16-ENS.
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
Основной A11L получил WP **0,406031** (Δ к A16-ENS **−0,023918**),
A11L-NOE — **0,395067** (Δ **−0,034882**). Matched linear diagnostic
A11L-LIN получил **0,421492** (Δ **−0,008457**; исторический paired 95% CI
к A14-ENS [−0,006212; 0,005103]), поэтому усложнение A11L не превзошло контроль,
а почти весь конкурентный результат этой ветви даёт линейная диагностика.
Результат development/reused, не независимый holdout.

Устаревшие плановые строки A06/A07 удалены: их U512-метрики уже стоят
в таблице. Общий no-E контроль A06/A07 — A01 (WP **0,398312**),
для matched LIN — A01-LIN (**0,404677**); повторные публикации A01 убраны.
A09S и A09S-NOE завершены: WP **0,405878** и **0,395067**.
A02-NOE снят после отказа G+ по native parity и больше не числится в очереди.
Строки A11L-NOE/A11C-NOE оставлены для штатной публикации парных
результатов: они используют готовый A09S-NOE, отдельного обучения не ждут.

| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Δ к A16-ENS | Submissions | Итог |
|---|---|---:|---:|---:|---:|---|---|
| [A18-ENS: post-A16 joint](../artifacts/runs/post_a16_joint_20261106/u512/A18-ENS/metrics.json) | U512 | 0,422360 | 0,438232 | **0,430296** | **0,000347** |  | K3; source `A12L`; Meta-frozen weights `[[0.42,0.36,0.22],[0.49,0.31,0.2]]`; development/reused |
| [A17-ENS: post-A16 joint](../artifacts/runs/post_a16_joint_20261106/u512/A17-ENS/metrics.json) | U512 | 0,421929 | 0,438349 | **0,430139** | **0,000190** |  | K2; Meta-frozen weights `[[0.45999999999999996,0.54,0.0],[0.53,0.47,0.0]]`; development/reused |
| [A16-ENS: A14 + A11L-LIN](../artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/metrics.json) | U512 | 0,421929 | 0,437969 | **0,429949** | **0,000000** | **0,64829** · 45 мин 12 с · 644 MB · ID `OUT2AJYB` | Текущий фиксированный U512-контроль; development/reused pair-blend; Meta-frozen weights `{"A11L-LIN":[0.5400000214576721,0.47999998927116394]}`; platform SCORE 2026-11-05 |
| [A16-ENS-FAST 288/160: A14 + A11L-LIN](../artifacts/runs/a16_fast_288_160_u512_20261105/metrics.json) | U512 | 0,420127 | 0,436664 | **0,428396** | **−0,001553** | **0,64711** · 38 мин 7 с · 653 MB · ID `2HL3GPJ5` | Сопоставимый development/reused; platform SCORE 2026-11-05; относительно A16-ENS: быстрее на 7 мин 5 с (−15,7%), score ниже на 0,00118, RAM выше на 9 MB |
| [K1: conditional A14 r7](../artifacts/runs/a14_scale_blend_20261104/posthoc_u512/result.json) | U512 | 0,416254 | 0,428602 | **0,422428** | **−0,007521** |  | Сопоставимый development/reused результат; post-hoc после frozen Meta-gate fail; продолжение разрешено пользователем; exploratory paired 95% CI Δ к A14-ENS `[+0,000074; +0,000828]` |
| [A14-ENS: BLEND-RAW](../artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/metrics.json) | U512 | 0,416254 | 0,427713 | **0,421983** | **−0,007966** | **0,64377** · 23 мин 1 с · 625 MB · ID `OGTM06C1` | Прежний U512-контроль; development/reused; coefficients `{"weights":[[0.0,0.699999988079071,0.30000001192092896],[0.10000000149011612,0.6000000238418579,0.30000001192092896]]}` |
| [A11L-LIN: matched LIN](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-LIN/metrics.json) | U512 | 0,412247 | 0,430737 | **0,421492** | **−0,008457** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [A14-CAL: CAL-L](../artifacts/runs/residual_ensemble_a14r11_20261104/u512/CAL-L/metrics.json) | U512 | 0,414979 | 0,424408 | **0,419693** | **−0,010256** |  | Сопоставимый development-результат; coefficients `{"alpha":[0.949999988079071,0.8999999761581421]}` |
| [A10C: CatBoost только в R](../artifacts/runs/residual_catboost_a10c_20261102/benchmark/attempt_001/result.json) | U512 | 0,414409 | 0,424103 | **0,419256** | **−0,010693** | **0,64203** · 16 мин 52 с · 620 MB · ID `2LGWYF9K` | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,000200; +0,012219] |
| [A10L: LightGBM только в R](../artifacts/runs/residual_lgb_a10l_20261102_r2/benchmark/attempt_001/result.json) | U512 | 0,414775 | 0,423144 | **0,418959** | **−0,010990** |  | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,001120; +0,011925] |
| [5+2 LIN](../artifacts/runs/universal_compare_u512_20261102/result.json) | U512 | 0,410479 | 0,425147 | **0,417813** | **−0,012136** |  | Сопоставимый результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,001113; +0,010341] |
| [L08: LIN + residual-GRU8](../artifacts/runs/universal_compare_u512_20261102/result.json) | U512 | 0,411894 | 0,421864 | **0,416879** | **−0,013070** |  | Сопоставимый результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,001807; +0,009092] |
| [A09-LIN: matched LIN](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09-LIN/metrics.json) | U512 | 0,405709 | 0,425056 | **0,415382** | **−0,014567** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [A09S-LIN: matched LIN](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S-LIN/metrics.json) | U512 | 0,403438 | 0,424015 | **0,413727** | **−0,016222** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [LightGBM + GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/result.json) | U512 | 0,405161 | 0,421318 | **0,413240** | **−0,016709** |  | Прежний U512-контроль; legacy baseline |
| [A04: HALF, beta=0,5](../artifacts/runs/half_residual_a04_20261102/u512/result.json) | U512 | 0,403444 | 0,419737 | **0,411591** | **−0,018358** |  | Сопоставимый development-результат; beta=0,5 fixed |
| [A15: H96 selected specialists + residual R](../artifacts/runs/h96_a15_r4_20261104/benchmark/result.json) | U512 | 0,403205 | 0,414382 | **0,408794** | **−0,021155** |  | Сопоставимый development/reused результат; Meta-gate fail; Δ к A16-ENS по отображаемому mean; paired 95% CI Δ к frozen LightGBM+GRU17 [−0,010828; +0,003022] |
| [A10L-NOE: LightGBM-R без E](../artifacts/runs/residual_lgb_a10l_20261102_r2/benchmark/attempt_001/result.json) | U512 | 0,404298 | 0,412021 | **0,408160** | **−0,021789** |  | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,011865; +0,001529] |
| [A08-V2-LIN: matched LIN](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08-LIN/metrics.json) | U512 | 0,400335 | 0,414733 | **0,407534** | **−0,022415** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [A10C-NOE: CatBoost-R без E](../artifacts/runs/residual_catboost_a10c_20261102/benchmark/attempt_001/result.json) | U512 | 0,403379 | 0,411504 | **0,407441** | **−0,022508** |  | Сопоставимый результат; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,011639; +0,000013] |
| [A11L: GX1-S4 + E LightGBM](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L/metrics.json) | U512 | 0,395841 | 0,416221 | **0,406031** | **−0,023918** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired 95% CI Δ к A14-ENS [−0,024674; −0,007917] |
| [A09S: A09 с S4-mask](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S/metrics.json) | U512 | 0,397242 | 0,414514 | **0,405878** | **−0,024071** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired CI к A14-ENS не рассчитывался |
| [A00R-B: final R-STD benchmark](../artifacts/runs/a00r_b_20261102/result.json) | U512 | 0,396476 | 0,414819 | **0,405648** | **−0,024301** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,015120; −0,000214] |
| [LightGBM + GRU19, 50/50](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,394415 | 0,416751 | **0,405583** | **−0,024366** |  | Сопоставимый результат |
| [A04-NOE: HALF без специалистов](../artifacts/runs/half_residual_a04_20261102/u512/result.json) | U512 | 0,397386 | 0,413212 | **0,405299** | **−0,024650** |  | Сопоставимый development-результат; beta=0,5 fixed |
| [A07-LIN: Общее ядро + адаптеры + matched LIN](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,398091 | 0,412335 | **0,405213** | **−0,024736** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,014123; −0,001519] |
| [A12L: G LightGBM + E из A11L](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A12L/benchmark/variants/A12L/metrics.json) | U512 | 0,399344 | 0,410828 | **0,405086** | **−0,024863** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired 95% CI Δ к frozen A14-ENS [−0,022738; −0,011140] |
| [A06-LIN: Общее ядро + четыре головы + matched LIN](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,397670 | 0,412081 | **0,404876** | **−0,025073** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,014656; −0,001892] |
| [A05F: FALLBACK](../artifacts/runs/fallback_a05f_20261103_r8/u512/result.json) | U512 | 0,395954 | 0,413433 | **0,404693** | **−0,025256** |  | Сопоставимый development-результат; a=clip((max(p)−0,70)/0,20,0,1) fixed |
| [A01-LIN: G0 + matched LIN без специалистов](../artifacts/runs/shared_a06_a07_20261102/A01/u512/result.json) | U512 | 0,397927 | 0,411427 | **0,404677** | **−0,025272** |  | Сопоставимый development-результат; Meta-gate pass; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,014867; −0,002156] |
| [Ridge X1 + GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,399631 | 0,409446 | **0,404538** | **−0,025411** |  | Сопоставимый результат |
| [A05P: PROB](../artifacts/runs/prob_residual_a05p_20261102/benchmark/result.json) | U512 | 0,398497 | 0,409135 | **0,403816** | **−0,026133** |  | Сопоставимый результат; Meta-gate fail; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,015804; -0,001885] |
| [A09-NOE-LIN: matched LIN без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09-NOE-LIN/metrics.json) | U512 | 0,392986 | 0,413838 | **0,403412** | **−0,026537** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [A03: Нулевой старт R](../artifacts/runs/zero_residual_a03_20261102/benchmark/result.json) | U512 | 0,397660 | 0,408544 | **0,403102** | **−0,026847** |  | Сопоставимый результат; Meta-gate fail; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,017153; -0,002521] |
| [A02-FT-only: G0 + fine-tune специалистов + R](../artifacts/runs/finetune_a02_20261102/u512/A02-FT/metrics.json) | U512 | 0,397834 | 0,407376 | **0,402605** | **−0,027344** |  | Сопоставимый development-результат |
| [A09S-NOE-LIN: matched LIN без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S-NOE-LIN/metrics.json) | U512 | 0,391617 | 0,412397 | **0,402007** | **−0,027942** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [A11L-NOE-LIN: matched LIN без специалистов](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-NOE-LIN/metrics.json) | U512 | 0,391617 | 0,412397 | **0,402007** | **−0,027942** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [A06: Общее ядро + четыре головы](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,396476 | 0,406735 | **0,401605** | **−0,028344** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,017570; −0,005034] |
| [A03-NOE: Нулевой старт R без E](../artifacts/runs/zero_residual_a03_20261102/benchmark/result.json) | U512 | 0,395457 | 0,404590 | **0,400023** | **−0,029926** |  | Сопоставимый результат; Meta-gate fail; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,019691; -0,006372] |
| [A12L-NOE: G LightGBM без специалистов](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A12L/benchmark/variants/A12L-NOE/metrics.json) | U512 | 0,390744 | 0,408219 | **0,399482** | **−0,030467** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired 95% CI Δ к frozen A14-ENS [−0,028680; −0,015963] |
| [A11C: GX1-S4 + E CatBoost](../artifacts/runs/catboost_specialists_a11c_a12c_20261103/A11C/benchmark/variants/A11C/metrics.json) | U512 | 0,390772 | 0,407938 | **0,399355** | **−0,030594** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired CI к A14-ENS: BLEND-RAW не рассчитывался |
| [A08-V2: G/E GRU(112,96,2)](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08/metrics.json) | U512 | 0,387230 | 0,409718 | **0,398474** | **−0,031475** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,021107; -0,008089] |
| [A01: G0 без специалистов + R-STD](../artifacts/runs/shared_a06_a07_20261102/A01/u512/result.json) | U512 | 0,389416 | 0,407208 | **0,398312** | **−0,031637** |  | Сопоставимый development-результат; Meta-gate pass; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,021889; −0,007375] |
| [P4: MSE-GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,394395 | 0,402216 | **0,398305** | **−0,031644** |  | Сопоставимый результат |
| [GRU17](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,388220 | 0,408008 | **0,398114** | **−0,031835** |  | Сопоставимый результат |
| [A05F-NOE: FALLBACK без специалистов](../artifacts/runs/fallback_a05f_20261103_r8/u512/result.json) | U512 | 0,388762 | 0,406174 | **0,397468** | **−0,032481** |  | Сопоставимый development-результат; a=clip((max(p)−0,70)/0,20,0,1) fixed |
| [A09: G/E GRU(448,64,2), X1](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09/metrics.json) | U512 | 0,390339 | 0,404499 | **0,397419** | **−0,032530** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,022620; −0,010030] |
| [P2: LightGBM + GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,387893 | 0,406180 | **0,397036** | **−0,032913** |  | Эксперимент P2, не контроль |
| [P2 C1-LGB: target-wise blend](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,387690 | 0,406099 | **0,396895** | **−0,033054** |  | Сопоставимый результат |
| [Ridge X1 + GRU19, 50/50](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,388780 | 0,403051 | **0,395916** | **−0,034033** |  | Сопоставимый результат |
| [A15-NOE: H96 selected global + residual R](../artifacts/runs/h96_a15_r4_20261104/benchmark/result.json) | U512 | 0,387386 | 0,404444 | **0,395915** | **−0,034034** |  | Сопоставимый development/reused результат; Meta-gate pass; Δ к A16-ENS по отображаемому mean; paired 95% CI Δ к frozen LightGBM+GRU17 [−0,023329; −0,010506] |
| [P4: separate-target GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,385439 | 0,405120 | **0,395279** | **−0,034670** |  | Сопоставимый результат |
| [A09-NOE: GX1 без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09/benchmark/variants/A09-NOE/metrics.json) | U512 | 0,387069 | 0,403378 | **0,395224** | **−0,034725** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [−0,024302; −0,012250] |
| [A09S-NOE: GX1-S4 без специалистов](../artifacts/runs/x1_a09_a09s_20261103/A09S/benchmark/variants/A09S-NOE/metrics.json) | U512 | 0,387292 | 0,402841 | **0,395067** | **−0,034882** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired CI к A14-ENS не рассчитывался |
| [A11L-NOE: GX1-S4 + R-STD, без E (A11L)](../artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-NOE/metrics.json) | U512 | 0,387292 | 0,402841 | **0,395067** | **−0,034882** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired 95% CI Δ к A14-ENS [−0,035007; −0,019008] |
| [A11C-NOE: GX1-S4 + R-STD, без E (A11C)](../artifacts/runs/catboost_specialists_a11c_a12c_20261103/A11C/benchmark/variants/A11C-NOE/metrics.json) | U512 | 0,387292 | 0,402841 | **0,395067** | **−0,034882** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired CI к A14-ENS: BLEND-RAW не рассчитывался |
| [A07: Общее ядро + адаптеры](../artifacts/runs/shared_a06_a07_20261102/result.json) | U512 | 0,387842 | 0,402091 | **0,394967** | **−0,034982** |  | Завершён; development/reused; Meta-gate fail; CI95 Δ к прежнему LightGBM+GRU17 [−0,025161; −0,010991] |
| [LightGBM](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,386929 | 0,402451 | **0,394690** | **−0,035259** |  | Сопоставимый результат |
| [A05P-NOE: PROB без специалистов](../artifacts/runs/prob_residual_a05p_20261102/benchmark/result.json) | U512 | 0,388647 | 0,400556 | **0,394602** | **−0,035347** |  | Сопоставимый результат; Meta-gate pass; paired 95% CI Δ к LightGBM+GRU17 50/50 [-0,025967; -0,011024] |
| [R4: flat encoder + GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,386412 | 0,402569 | **0,394490** | **−0,035459** |  | Сопоставимый результат |
| [R4: grouped encoder + GRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,387433 | 0,400631 | **0,394032** | **−0,035917** |  | Сопоставимый результат |
| [A08-V2-NOE: G96 без специалистов](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08-NOE/metrics.json) | U512 | 0,384742 | 0,401612 | **0,393177** | **−0,036772** |  | Сопоставимый development-результат; paired 95% CI Δ к прежнему LightGBM+GRU17 [-0,026792; -0,012816] |
| [P2 C1-R1: target-wise blend](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,382825 | 0,395783 | **0,389304** | **−0,040645** |  | Сопоставимый результат |
| [R4: LightGBM X0 + P2 GRU17, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,378210 | 0,400268 | **0,389239** | **−0,040710** |  | Сопоставимый результат |
| [P2 C2-STACK](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,383266 | 0,394823 | **0,389045** | **−0,040904** |  | Сопоставимый результат |
| [P2 C0-R1: Ridge X1 + GRU17, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,382783 | 0,395270 | **0,389026** | **−0,040923** |  | Сопоставимый результат |
| [R4: S4D-Lin + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,383900 | 0,393802 | **0,388851** | **−0,041098** |  | Сопоставимый результат |
| [P2 C3-RESIDUAL](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,380722 | 0,395581 | **0,388152** | **−0,041797** |  | Сопоставимый результат |
| [R4: minGRU + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,375406 | 0,400788 | **0,388097** | **−0,041852** |  | Сопоставимый результат |
| [R4: MLP X1 + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,380397 | 0,395095 | **0,387746** | **−0,042203** |  | Сопоставимый результат |
| [GRU19](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,374208 | 0,390505 | **0,382357** | **−0,047592** |  | Сопоставимый результат |
| [P2: LightGBM](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,372125 | 0,384001 | **0,378063** | **−0,051886** |  | Сопоставимый результат |
| [P4: attention W1024 + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,370347 | 0,384768 | **0,377558** | **−0,052391** |  | Сопоставимый результат |
| [P2: GRU17](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,364666 | 0,389150 | **0,376908** | **−0,053041** |  | Сопоставимый результат |
| [P4: attention W256 + P2 LightGBM, 50/50](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,369620 | 0,383466 | **0,376543** | **−0,053406** |  | Сопоставимый результат |
| [Ridge X1](../artifacts/runs/universal_compare_u512_20261102/p3/result.json) | U512 | 0,371631 | 0,376090 | **0,373861** | **−0,056088** |  | Сопоставимый результат |
| [P4: separate-target GRU](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,352950 | 0,389597 | **0,371274** | **−0,058675** |  | Сопоставимый результат |
| [A08-V2-NOE-LIN: matched LIN без специалистов](../artifacts/runs/h96_a08_v2_20261103/benchmark/variants/A08-NOE-LIN/metrics.json) | U512 | 0,363590 | 0,377744 | **0,370667** | **−0,059282** |  | Завершён; matched LIN; development/reused; Δ к A16-ENS по отображаемому mean |
| [R4: grouped encoder + GRU](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,361440 | 0,376102 | **0,368771** | **−0,061178** |  | Сопоставимый результат |
| [R4: flat encoder + GRU](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,356856 | 0,379309 | **0,368083** | **−0,061866** |  | Сопоставимый результат |
| [P4: MSE-GRU](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,361761 | 0,370360 | **0,366060** | **−0,063889** |  | Сопоставимый результат |
| [P2: Ridge X1](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,363533 | 0,362805 | **0,363169** | **−0,066780** |  | Сопоставимый результат |
| [P2: TCN](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,359726 | 0,363264 | **0,361495** | **−0,068454** |  | Сопоставимый результат |
| [R4: minGRU 2×128](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,340034 | 0,380621 | **0,360328** | **−0,069621** |  | Сопоставимый результат |
| [R4: MLP X1](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,351669 | 0,366041 | **0,358855** | **−0,071094** |  | Сопоставимый результат |
| [R4: LightGBM X0](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,343932 | 0,361793 | **0,352863** | **−0,077086** |  | Сопоставимый результат |
| [P1: LightGBM + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,347661 | 0,357119 | **0,352390** | **−0,077559** |  | Сопоставимый результат |
| [R4: S4D-Lin](../artifacts/runs/universal_compare_u512_20261102/r4/result.json) | U512 | 0,349108 | 0,355140 | **0,352124** | **−0,077825** |  | Сопоставимый результат |
| [P1 C1: target-wise Ridge X1 + GRU blend](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,349226 | 0,352422 | **0,350824** | **−0,079125** |  | Сопоставимый результат |
| [P1 C0: Ridge X1 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,349233 | 0,352073 | **0,350653** | **−0,079296** |  | Сопоставимый результат |
| [P1: Ridge X1 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,349233 | 0,352073 | **0,350653** | **−0,079296** |  | Сопоставимый результат |
| [P2: Q-PREFIX4](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,340577 | 0,351772 | **0,346175** | **−0,083774** |  | Сопоставимый результат |
| [P2: MLP X0](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,328885 | 0,353827 | **0,341356** | **−0,088593** |  | Сопоставимый результат |
| [P1: linear reservoir + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,339715 | 0,341918 | **0,340817** | **−0,089132** |  | Сопоставимый результат |
| [P2: grouped MLP](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,333669 | 0,347042 | **0,340355** | **−0,089594** |  | Сопоставимый результат |
| [P2: diagonal SSM](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,331091 | 0,347491 | **0,339291** | **−0,090658** |  | Сопоставимый результат |
| [P1: ESN128 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,335408 | 0,340800 | **0,338104** | **−0,091845** |  | Сопоставимый результат |
| [P1: Ridge X1](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,335679 | 0,338581 | **0,337130** | **−0,092819** |  | Сопоставимый результат |
| [P1: RFF256 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,333451 | 0,337762 | **0,335607** | **−0,094342** |  | Сопоставимый результат |
| [P1: Kalman32 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,333298 | 0,337719 | **0,335508** | **−0,094441** |  | Сопоставимый результат |
| [P1: Ridge X0 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,332110 | 0,337093 | **0,334601** | **−0,095348** |  | Сопоставимый результат |
| [P1: LightGBM](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327884 | 0,340869 | **0,334377** | **−0,095572** |  | Сопоставимый результат |
| [P1: TCN + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,328755 | 0,336236 | **0,332496** | **−0,097453** |  | Сопоставимый результат |
| [P1: grouped MLP + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327612 | 0,337056 | **0,332334** | **−0,097615** |  | Сопоставимый результат |
| [P4: attention W1024](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,328489 | 0,335150 | **0,331819** | **−0,098130** |  | Сопоставимый результат |
| [P1: MLP + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327700 | 0,333481 | **0,330591** | **−0,099358** |  | Сопоставимый результат |
| [P2: attention W256](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,326384 | 0,330803 | **0,328594** | **−0,101355** |  | Сопоставимый результат |
| [P4: attention W256](../artifacts/runs/universal_compare_u512_20261102/p4/result.json) | U512 | 0,326384 | 0,330803 | **0,328594** | **−0,101355** |  | Сопоставимый результат |
| [P1: diagonal SSM + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,328567 | 0,327525 | **0,328046** | **−0,101903** |  | Сопоставимый результат |
| [P1: GRU](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,327209 | 0,325751 | **0,326480** | **−0,103469** |  | Сопоставимый результат |
| [P2: Ridge X0](../artifacts/runs/universal_compare_u512_history_20261102/p2/result.json) | U512 | 0,318069 | 0,331929 | **0,324999** | **−0,104950** |  | Сопоставимый результат |
| [P1: linear reservoir](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,321441 | 0,325883 | **0,323662** | **−0,106287** |  | Сопоставимый результат |
| [P1: attention W256 + GRU, 50/50](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,313505 | 0,330183 | **0,321844** | **−0,108105** |  | Сопоставимый результат |
| [P1: ESN128](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,310103 | 0,321596 | **0,315849** | **−0,114100** |  | Сопоставимый результат |
| [P1: RFF256](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,303804 | 0,311903 | **0,307854** | **−0,122095** |  | Сопоставимый результат |
| [P1: Kalman32](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,303094 | 0,311630 | **0,307362** | **−0,122587** |  | Сопоставимый результат |
| [P1: TCN](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,297740 | 0,316453 | **0,307097** | **−0,122852** |  | Сопоставимый результат |
| [P1: Ridge X0](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,298864 | 0,308873 | **0,303869** | **−0,126080** |  | Сопоставимый результат |
| [P1: MLP](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,295470 | 0,310811 | **0,303141** | **−0,126808** |  | Сопоставимый результат |
| [P1: grouped MLP](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,291992 | 0,314133 | **0,303062** | **−0,126887** |  | Сопоставимый результат |
| [P1: diagonal SSM](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,297795 | 0,305814 | **0,301804** | **−0,128145** |  | Сопоставимый результат |
| [P1: attention W256](../artifacts/runs/universal_compare_u512_history_20261102/p1/result.json) | U512 | 0,257920 | 0,276488 | **0,267204** | **−0,162745** |  | Сопоставимый результат |
| [A12C: G CatBoost + E из A11C](../artifacts/runs/catboost_specialists_a11c_a12c_20261103/A12C/benchmark/variants/A12C/metrics.json) | U512 | 0,394316 | 0,408328 | **0,401322** | **−0,028627** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired CI к A16-ENS не рассчитывался |
| [A12C-NOE: G CatBoost без специалистов](../artifacts/runs/catboost_specialists_a11c_a12c_20261103/A12C/benchmark/variants/A12C-NOE/metrics.json) | U512 | 0,389820 | 0,409120 | **0,399470** | **−0,030479** |  | Сопоставимый development-результат; Δ к A16-ENS по отображаемому mean; paired CI к A16-ENS не рассчитывался |
| C1: A02 fine-tune + R* | U512 · план | — | — | — | — |  | Не запущен; условная комбинация, отдельного результата U512 нет |
| C3: лучший A11L/A11C + R* | U512 · план | — | — | — | — |  | Не запущен; ожидает результаты A11L/A11C |
| C4: G/E GRU(448,96,2), X1/full + R-STD | U512 · план | — | — | — | — |  | Не запущен; условная комбинация, отдельного результата U512 нет |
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

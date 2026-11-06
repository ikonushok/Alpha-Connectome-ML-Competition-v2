# A13: анализ ветвей scale specialists

Дата среза: **2026-11-03**. Статус: **artifact analysis v1**.

Это аналитический документ, а не новая модель и не разрешение на fit, Screen,
Confirm, seed19 или submission. Числа общей таблицы остаются только в
[`docs/model_results.md`](../model_results.md).

## 1. Task spec и границы вывода

- **Цель:** по сохранённым Meta OOF/U512 moments, metrics и resource ledgers
  определить перспективность A00–A12 и готовность C1/C2/C3/C4/MIX/T1 строго по
  правилам §§5 и 7 [замороженного плана](scale_specialists_followup_20261102.md).
- **Non-goals:** raw dataset, новый fit/inference/scoring, tuning весов,
  beta/temperature, новые hypotheses, изменение `model_results.md`.
- **Основная роль:** experiment manager; leakage/reproducibility и validation
  проверяются отдельно в §9.
- **Источник истины:** exact Meta2048 исходного split 5+2 для gates; exact ordered
  U512 только для общей development-сопоставимости. U512 не используется для
  выбора `R*`, `Q*` или открытия комбинаций.
- **Бюджет A13:** CPU-only artifact analysis, не более 4 threads и 4 GiB; GPU не
  использовался.
- **Acceptance:** явно назвать control/cohort каждого gate, не складывать дельты,
  различать `fail` и `unknown`, показать ancestors и выбрать один следующий шаг.

## 2. Проверенный comparison binding

Meta-gates используют исходные Base6144/Meta2048 и 4 folds:

- split membership SHA:
  `e1d32a7b8c87ec6ec4f7afb78ec0ec63c862a40edd2639df669ef5996081c7f8`;
- folds SHA:
  `30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c`;
- Meta: 2048 полных последовательностей, 40 757 248 scored rows;
- mask/scorer: `need_prediction`, Global WP, `float32`, clip `[-2,2]`,
  `abs(clipped target)`, отдельно t0/t1, затем mean.

U512 binding:

- 512 полных последовательностей, 10 240 000 processed и 10 189 312 scored rows;
- membership SHA:
  `f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`;
- единственный контроль: LightGBM + GRU17, 50/50,
  t0 `0,4051609883`, t1 `0,4213181150`, mean `0,4132395517`;
- тот же scorer/mask/dtype/clipping и causal state: все 20 000 строк, warmup
  0–98 обновляет state, reset по `seq_ix`, predicted route.

Прямой пересчёт списков из frozen JSON дал `Base ∩ U512 = 0`,
`Meta ∩ U512 = 0`, `Screen ∩ U512 = 0`. Отдельной Tune-membership в исходном
5+2 split нет. Следовательно, ancestor Fit/Meta и зарезервированный Screen не
пересекаются с U512. Временный `split_p3.json` в анализ не входил.

U512 уже reused development benchmark: численная сопоставимость есть,
независимого holdout claim нет.

## 3. Правило решения

Компонент допускается к комбинации только на exact ordered Meta OOF, если к
заранее заданному matched control одновременно:

- delta mean `>= 0,0005`;
- delta t0 `>= -0,001`;
- delta t1 `>= -0,001`.

Категория «развивать» дополнительно требует lower 95% bootstrap `> 0`;
«уточнить» сохраняет положительный point-gate при CI, пересекающем ноль.
Отрицательный U512 не отменяет уже выполненный обязательный benchmark, но одна
строка U512 не открывает комбинацию. Дельты компонентов не складываются.

## 4. Главные выводы

1. **`R* = A10L` (LightGBM residual).** На одинаковом Meta2048 A10L улучшает
   A00 R-STD на t0 `+0,010586`, t1 `+0,012013`, mean `+0,011299`. A10C также
   проходит gate, но его Meta mean ниже A10L на `0,001603`; tie-break не нужен.
2. **`Q*` отсутствует.** A05P/PROB недобрал до mean-gate `0,0000848`
   (`+0,000415 < +0,000500`), A05F/FALLBACK ухудшил matched alpha=1. Порог не
   пересматривается постфактум.
3. **MIX пропускается:** A10L лучший residual и для t0, и для t1 на одном Meta
   cohort. Правило MIX требует разные target-wise winners; при совпадении — skip.
4. **C2 закрыт:** A06 и A07 имеют Meta-gate `fail`. Небольшое снижение train
   loss адаптеров A07 не превратилось в выигрыш routed pipeline.
5. **C1 и C3 ещё unknown, не отрицательные.** C1 ждёт полный A02; C3 ждёт
   A09S и A11L/A11C. C4 ждёт положительный сигнал и A08, и A09.
6. **T1 закрыт текущим фиксированным протоколом:** допустимого `Q*` нет; даже
   будущий положительный C1/C3 сам по себе не открывает тройную комбинацию.
7. На U512 point-лидер среди рассмотренных residual — A10C (`0,419256`), затем
   A10L (`0,418959`), но их прямая разница `+0,000297` в пользу A10C имеет
   paired CI mean `[-0,001763; +0,002511]`. Это не основание заменить Meta-выбор
   `R* = A10L`.

## 5. Качество, разброс и ошибки

### 5.1. Завершённые Meta-gates

| ID | Meta matched control | delta t0 / t1 / mean | Gate | Смысл |
|---|---|---:|---|---|
| A00 R-STD | исходные G/AVG/LIN gates | к LIN: `-0,005795 / -0,006124 / -0,005959` | fail | R лучше G, но хуже AVG и LIN; старый Screen не открыт |
| A01 R(no-E) | G0 | `+0,007332 / +0,000625 / +0,003979` | pass | диагностический no-E pipeline; не кандидат на сочетание специалистов |
| A03 ZERO | A00 R-STD | `-0,000448 / -0,004692 / -0,002570` | fail | нулевая head-init особенно ухудшила t1 |
| A04 HALF | A00 R-STD (beta=1) | `-0,000320 / +0,002383 / +0,001031` | pass | residual был переусилен; beta=0,5 лечит t1, не требует fit |
| A05P PROB | A00 R-STD one-hot | `+0,000964 / -0,000134 / +0,000415` | fail | target-gate проходит, mean не достигает 0,0005 |
| A05F FALLBACK | matched alpha=1 | `-0,001431 / -0,000027 / -0,000729` | fail | нарушен и mean, и t0 gate |
| A06 SHARED-HEAD | A00/A01 и собственный LIN gate | artifact gate `fail` | fail | R не достигает LIN; A06 R хуже A01 R на mean `-0,001247` |
| A07 SHARED-ADAPTER | A06/A00/A01 и собственный LIN gate | artifact gate `fail` | fail | A07 R почти равен A06 на Meta (`-0,000013`), но не лучше |
| A10L | A00 R-STD | `+0,010586 / +0,012013 / +0,011299` | pass | лучший допустимый Meta residual, выбран `R*` |
| A10C | A00 R-STD | `+0,008220 / +0,011173 / +0,009697` | pass | второй Meta residual; не выигрывает правило выбора R* |

Все указанные gates посчитаны на одном Meta membership и scorer. A02, A08,
A09/A09S, A11 и A12 в таблицу gates не включены: их полный evidence отсутствует.

### 5.2. U512: устойчивость и target asymmetry

| ID | t0 / t1 / mean | delta mean к общему контролю | Paired 95% CI mean | Вывод |
|---|---:|---:|---:|---|
| A00R-B | `0,396476 / 0,414819 / 0,405648` | `-0,007592` | `[-0,015120; -0,000214]` | R-STD устойчиво хуже контроля |
| A03 | `0,397660 / 0,408544 / 0,403102` | `-0,010138` | `[-0,017153; -0,002521]` | ухудшение сосредоточено в t1 |
| A04 HALF | `0,403444 / 0,419737 / 0,411591` | `-0,001649` | `[-0,007571; +0,004400]` | лучше A00R-B на mean `+0,005943`, но не лучше контроля |
| A05P PROB | `0,398497 / 0,409135 / 0,403816` | `-0,009423` | `[-0,015804; -0,001885]` | Meta near-miss не перенёсся; t1 снова слабее |
| A05F FALLBACK | `0,395954 / 0,413433 / 0,404693` | `-0,008546` | `[-0,016227; -0,001106]` | confidence attenuation ухудшил alpha=1 |
| A06 | `0,396476 / 0,406735 / 0,401605` | `-0,011634` | `[-0,017570; -0,005034]` | specialist heads не дали переносимого выигрыша |
| A07 | `0,387842 / 0,402091 / 0,394967` | `-0,018273` | `[-0,025161; -0,010991]` | адаптеры хуже A06 на U512 mean `-0,006639` |
| A10L | `0,414775 / 0,423144 / 0,418959` | `+0,005720` | `[-0,001120; +0,011925]` | point gain в основном t0; независимость не доказана |
| A10C | `0,414409 / 0,424103 / 0,419256` | `+0,006017` | `[-0,000200; +0,012219]` | лучший point mean, CI всё ещё включает 0 |

Сравнение с 5+2 LIN показывает общий остаточный риск t1:

- A10L−LIN: t0 `+0,004296`, t1 `-0,002003`, mean `+0,001146`,
  CI mean `[-0,003867; +0,005652]`;
- A10C−LIN: t0 `+0,003930`, t1 `-0,001044`, mean `+0,001443`,
  CI mean `[-0,002735; +0,005294]`.

Поэтому U512 не подтверждает устойчивое превосходство ни A10L, ни A10C над LIN.
Выбирать CatBoost вместо LightGBM по этому reused benchmark запрещено правилом
Meta-выбора и прямым CI A10C−A10L, пересекающим ноль.

### 5.3. Head/scale evidence

Последний train weighted MSE для A06/A07 (сравнение допустимо только внутри
одного q; абсолютные значения разных q не ранжируются):

| Scale/head | A06 head | A07 adapter | A07−A06 | Относительно A06 |
|---|---:|---:|---:|---:|
| q1 | 0,809359 | 0,806036 | -0,003323 | -0,41% |
| q2 | 0,975979 | 0,973310 | -0,002670 | -0,27% |
| q3 | 1,405492 | 1,399311 | -0,006181 | -0,44% |
| q4 | 1,694778 | 1,687430 | -0,007348 | -0,43% |

Локальное снижение train loss во всех четырёх heads слишком мало и не
согласуется с routed result: на Meta A07 R−A06 R mean `-0,000013`, на U512
`-0,006639`. Matched LIN у A07 выше A06 лишь на `+0,000338` U512 mean. Это
указывает на отсутствие переносимого эффекта адаптера, но не локализует ошибку
в конкретном q.

Дополнительно выполнена явно **oracle-only** диагностика: U512 sequence moments
сгруппированы по frozen `scale_labels.json` SHA
`78b88cd9b3cd3888ff28f6fc0a2d4649aa1d8984ee5866ab63ba93051ef34d73`.
Raw rows и inference не открывались. Это не официальный scorer, не routing input
и не gate; pooled WP внутри q нельзя усреднять для восстановления Global WP.

| True scale | Seq | A10L−LIN t0 / t1 / mean | CI95 mean | A10C−LIN t0 / t1 / mean | CI95 mean |
|---|---:|---:|---:|---:|---:|
| q1 | 63 | `+0,000160 / +0,011773 / +0,005966` | `[+0,000047; +0,013520]` | `-0,000522 / +0,007925 / +0,003702` | `[-0,001706; +0,010625]` |
| q2 | 45 | `+0,002658 / -0,002628 / +0,000015` | `[-0,003301; +0,003121]` | `+0,000930 / -0,003585 / -0,001328` | `[-0,004064; +0,001268]` |
| q3 | 192 | `+0,001921 / +0,009345 / +0,005633` | `[-0,004264; +0,016082]` | `+0,001434 / +0,003098 / +0,002266` | `[-0,005813; +0,010760]` |
| q4 | 212 | `+0,008556 / -0,021168 / -0,006306` | `[-0,020472; +0,006519]` | `+0,008977 / -0,010058 / -0,000541` | `[-0,012601; +0,009928]` |

Главная локализация t1-риска — q4: A10L выигрывает t0, но теряет t1
`-0,021168` к LIN; у A10C тот же знак, но меньшая величина `-0,010058`.
Q1, напротив, поддерживает A10L. Кроме q1/A10L, интервалы per-q mean включают
ноль; диагностика описательная и не разрешает новый target/scale-specific mix.

A02 на момент среза имеет sealed E1/E2/E3 checkpoints и native parity, но не
имеет `base/E4/complete.json`, полного G+, Meta OOF и U512. Train loss E1/E2/E3
уменьшился соответственно на 3,99%, 2,92% и 1,56%. Максимальные pre-clip
gradient norms (`1,92e12`, `6,96e8`, `5,47e28`) конечны и были обработаны общим
max-norm=1, но E3 — сильный диагностический warning, а не доказательство
качества. По handoff E4 находится на диагностике; научный статус A02 —
**unknown/incomplete**, не fail.

## 6. Стоимость и практическая перспективность

Wall time ниже не является строгим benchmark при совместной нагрузке. Для
решений используются quality gates; cost — только вторичный tie-break.

| Ветка | Измеренная стоимость | Peak RAM / owned artifacts | Оценка |
|---|---|---|---|
| A03 | 11,77 CPU-ч; 4,05 wall-ч | полный peak не сводился | дорогой отрицательный результат |
| A04 | 0,049 CPU-ч; 0,051 wall-ч | 2,08 GiB peak; без новых fits | полезная дешёвая калибровочная абляция |
| A05P | 9,54 CPU-ч; 2,97 wall-ч | benchmark peak 2,08 GiB | дорогой near-miss Meta, отрицательный U512 |
| A05F | 0,046 CPU-ч; 0,048 wall-ч | 2,09 GiB peak; без новых fits | дешёвый, но отрицательный Q-кандидат |
| A06 stage | 5,39 CPU-ч; 1,87 GPU/wall-ч proxy | shared overhead отдельно | отрицательный gate |
| A07 stage | 5,10 CPU-ч; 1,58 GPU/wall-ч proxy | shared overhead отдельно | отрицательный gate, хуже A06 на U512 |
| A10L full | 13,43 CPU-ч; 1,87 wall-ч | 8,56 GiB; 1,40 GiB | выбран R*: лучший Meta и сильный U512 point |
| A10C full | 3,26 CPU-ч; 0,49 wall-ч | 32,62 GiB; 1,39 GiB | лучший U512 point, но хуже A10L на Meta и RAM-heavy |

A10C выглядит эффективнее по CPU/wall и чуть лучше по U512 point, но требует
примерно 3,8× peak RAM A10L. Эти наблюдения не меняют `R*`: правило сначала
фиксирует Meta quality, а cost применяется только при разнице mean `<=1e-6`.

## 7. Readiness комбинаций

| Объект | Ancestors/gate | Статус A13 | Что должно произойти |
|---|---|---|---|
| R* | ZERO, HALF, L, C на exact Meta | **ready: A10L** | ничего; не переотбирать по U512 |
| Q* | PROB, FALLBACK на exact Meta | **closed: no admissible candidate** | новый порог/гипотеза требует отдельного протокола |
| C1 | A02 FT + R* | **waiting / unknown** | завершить frozen A02 и пройти его matched Meta gate |
| C2 | лучший A06/A07 + R* | **closed** | оба допустимых ancestors имеют Meta fail |
| C3 | лучший A11L/A11C + R* | **waiting / unknown** | A09S, затем A11L/A11C и их matched gates |
| C4 | положительный A08 и A09 к A00 | **waiting / unknown** | нужны оба полных point-сигнала; A09S его не заменяет |
| MIX | target-wise R-STD/L/C | **skip** | A10L лучший на обоих targets |
| T1 | admissible C1/C2/C3 + Q* | **closed** | Q* отсутствует; дельты пары и Q не складывать |

A08, A09/A09S, A11L/A11C и A12L/A12C не получили отрицательной оценки:
их обязательные fits/native/U512 evidence ещё отсутствуют. A12 не является
ancestor C3, но остаётся самостоятельной незавершённой ветвью матрицы.

## 8. Единственный следующий приоритет

**Рекомендация:** завершить уже начатую frozen A02 ветвь, начиная с технического
диагноза E4, затем G+ и exact Meta OOF, не меняя LR/seed/epochs/data. Цель —
получить matched A02 point-gate для C1 при уже готовом `R* = A10L`.

Обоснование: это ближайший незакрытый ancestor комбинации; E1–E3 уже sealed,
поэтому завершение A02 даёт больше decision value, чем запуск нового C/A family.
Если A02 не проходит заданный Meta gate, C1 закрывается без нового поиска.
Эта рекомендация не является новым разрешением запуска со стороны A13.

## 9. Review и ограничения evidence

### Leakage/reproducibility verdict: PASS_WITH_RISKS

Подтверждены exact membership/folds SHA, нулевое пересечение Base/Meta/Screen с
U512, одинаковый scorer/mask/dtype/clipping, целые последовательности и
development-only статус U512. Raw data не открывался. Остаточные риски:

- per-scale выводы построены как oracle-only recombination sequence moments;
  малые q1/q2 counts и reused benchmark ограничивают устойчивость, а сами
  выводы не могут менять routing, weights или gates;
- A02 incomplete; E4 diagnostic не даёт scientific result;
- A08/A09/A11/A12 не имеют полного evidence;
- reused U512 не является независимым подтверждением.

### Validation verdict: PASS_WITH_RISKS

Числа трассированы до сохранённых result/moments/ledgers; прямые A10C/A10L/LIN
CI воспроизведены существующей `paired_comparison` с 1000 resamples whole
`seq_ix`, seed17. Ни fit, ни новый scoring не запускались. Документ подтверждает
только анализ сохранённого evidence, не runtime readiness и не release quality.

Ключевые SHA файлов evidence:

- U512 config: `dcfb030a19372917637826f01e790ef4b708b943ae4496b62d19ee2c0f440874`;
- split/folds files: `5d550b49549e93be3da330a109217d9e39884186feddefc5bea51c978c2ce9da` /
  `337f23bc490f91a9cd554177a266fff0f71a738426b3a046b235f20f10368e78`;
- A00 OOF: `ab93ac41b9b75c95a208a8a5c53ccdd67a29753cdef58f8311f0035f18c2f802`;
- scale labels:
  `78b88cd9b3cd3888ff28f6fc0a2d4649aa1d8984ee5866ab63ba93051ef34d73`;
- shared A01/A06/A07 result:
  `c161270fc0be429ae9144814172819f9e07a4855f6207ebeded4b5f251d9fab5`;
- A10L OOF/U512:
  `566cf655c7bb3c64dc1d74581123b8e44d02d068dad6fac2d795d5d90983c928` /
  `f0358bf8eb1aa7c8ec8ecfcb91611167a501c058f9414df1da6cf3ac6f1a28dc`;
- A10C OOF/U512:
  `ecc01be34479823d9ae93b3e2bb9ee12ea276ff9875ae2fc91a6860576e26605` /
  `f65e0024952eb8e1e0458f527f0bdb5c0822f76787a104c5daef2345957fd68c`.

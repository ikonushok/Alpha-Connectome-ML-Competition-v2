# A15 — H96 с выбором эпохи на Base-only validation

Статус: протокол подготовлен; data access, fit, Meta predictions и U512 scoring не разрешены.

## Цель и единственное изменение

A15 повторяет A08-v2 с теми же архитектурами, seed17, Base/Meta folds, scale gate,
residual-моделями, causal inference и exact U512 binding. Единственное научное
изменение — число эпох G96/E1–E4 выбирается по заранее зафиксированному правилу,
а не равно 3.

Это эксперимент выбора checkpoint в конечном множестве `E={1,…,14}`. Он не
доказывает глобально оптимальную эпоху за пределами этого множества.

## Объекты и memberships

Пусть `B` — ordered Base6144, `q(s)∈{0,1,2,3}` — замороженный класс масштаба.
Для каждого класса последовательности ранжируются по
`SHA256("A15-epoch-validation-v1:" + seq_ix)`. Первые
`max(1,floor(|B_q|/5))` входят в EpochVal; остальные — в EpochFit. После отбора
оба списка сохраняют исходный порядок Base.

- EpochFit: 4917, q-counts `[617,576,1607,2117]`, SHA
  `58b502d0e909c114a0477856e5182b1dc01432b678c98fbe4384601d90cdaf6e`.
- EpochVal: 1227, q-counts `[154,143,401,529]`, SHA
  `5a35d6970be174b095e269fabff6ef23514af514452a9edd6d25d90efb70a3b4`.
- Совместный SHA: `c81883824dea2692eb6cb3a761c325a0e734ec1b9f41c03c8221d82fd5528a17`.

G96 использует все соответствующие части. E1–E4 используют только свой q.
Meta2048 и U512 не участвуют в выборе эпохи. Все memberships состоят из полных
последовательностей.

## Preprocessing без утечки

Для selection-fit scaler X0 и `mean(abs(clipped target))` подгоняются заново
только на EpochFit. EpochVal лишь преобразуется этими параметрами. После выбора
эпохи выполняется свежий refit на полном Base с замороженным full-Base
preprocessing. Веса selection-fit, optimizer state и его scaler в refit не
переносятся.

## Правило выбора

Для каждой роли независимо обучаются последовательные checkpoint 1…14 на
EpochFit. Каждый checkpoint сначала обязан пройти exact native H96 parity.
Parity-failed checkpoint не допускается к ранжированию.

На EpochVal для каждого допустимого checkpoint считается один pooled Global WP
по всем scored rows, отдельно `t0`, `t1` и их среднее; sequence-WP не
усредняется. Сохраняются достаточные моменты каждой целой последовательности.

1. Raw-best — максимальный mean WP; при равенстве берётся ранняя эпоха.
2. Одни и те же 1000 bootstrap-выборок целых последовательностей с seed17
   применяются ко всем эпохам.
3. Для эпохи `e` оценивается paired standard error разности `raw_best − e`
   отдельно для mean, t0 и t1.
4. Эпоха допустима, если её наблюдаемый gap не превышает соответствующий paired
   SE одновременно для mean, t0 и t1.
5. Выбирается самая ранняя допустимая эпоха.

Raw-best всегда допустим. Если ни один checkpoint не прошёл native parity,
эксперимент блокируется до full-Base refit и Meta. Техническая ошибка не
разрешает новый seed, эпоху 15, Python inference или изменение membership.

## Итоговый refit и downstream

Для каждой роли создаётся новая seed17-модель и новый AdamW, затем выполняется
ровно выбранное число эпох на полном ordered Base (или полном Base-q для
специалиста). После native parity downstream полностью повторяет A08-v2:
predicted-scale routing, Meta OOF residual R/LIN, unconditional final Meta fit и
exact U512 development comparison.

U512 уже использовался и остаётся development benchmark, не независимым
holdout. Screen, Confirm, full valid и submission не входят в разрешение A15.

## Предпосылки и проверяемые риски

- Предполагается, что epoch, выбранный на 80% Base, переносим на fresh refit по
  100% Base. Это проверяемая эвристика, не теорема.
- 14 checkpoint создают selection multiplicity; paired one-SE правило снижает,
  но не устраняет selection bias.
- Одна validation partition даёт больше данных для fit, но менее устойчивую
  оценку, чем nested CV. Новый split, seed или nested CV — отдельный эксперимент.
- Сопоставимость с A08-v2 сохраняется только при неизменных Meta/U512/scorer,
  causal state, scale gate и полном повторе residual downstream.

## Gates до запуска

Нужны: статические/синтетические тесты, активная resource policy после
фактического preflight, scientific freeze с exact ordered EpochFit/EpochVal,
независимые leakage и validation reviews, затем отдельная команда пользователя
на запуск именно frozen A15. До этого `[execution]` остаётся false.

## Техническая ревизия A15-r4

A15-r3 сохраняется как прерванная попытка: G96 был завершён на frozen source,
но во время E1 внешний edit изменил `research_gru.py`. E1 записал parity receipt
с двумя разными wrapper SHA и потому не допускается к downstream. Его weights,
selection и метрики не переиспользуются в r4.

A15-r4 меняет только provenance-защиту и изоляцию попытки:

- новый experiment/worker/evidence namespace `h96_a15_r4`;
- новый seed17 synthetic parity receipt, привязанный к текущему wrapper;
- runtime guard сверяет frozen wrapper SHA до и после parity, при resume и перед
  принятием complete marker;
- любое изменение wrapper во время стадии останавливает её без допустимого
  complete marker.

Split, EpochFit/EpochVal, архитектуры, seed17, optimizer, epochs 1–14, paired
one-SE rule, Meta folds, causal inference, residual downstream и exact U512
binding не изменяются. Подготовка r4 не разрешает data access, fit или scoring;
для запуска требуются новый freeze, независимые reviews и отдельная команда.

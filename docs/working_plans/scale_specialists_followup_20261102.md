# Программа развития схемы 5+2: рецепты и ресурсные ориентиры

Дата: **2026-11-02**. Редакция: **recipe proposal v6; execution ceilings removed**.
Статус: узкий LIN + residual-GRU8 заморожен и отдельно разрешён для Meta OOF и
условного final Meta fit. CPU/GPU/wall/RAM/disk значения остаются оценочными и
не используются как runtime-stop; сохраняются preflight, telemetry и ownership.
Чужие процессы видимы в telemetry, но не блокируют параллельные исследования.
Screen/Confirm остаются закрыты.

Этот файл — каноническая спецификация программы продолжения. Общие правила —
в [методологии](../methodology.md), научные контракты — в
[контракте данных](../data_contract.md). Первый опыт сохраняет
[исходный план](global_scale_specialists_residual_20261027.md) и
[config](../../configs/experiment_v1.toml); его параметры и gates не переписываются.
Наблюдаемые результаты после разрешённых запусков заносятся в существующий
[отчёт](../model_results.md), evidence — в один набор данной программы.

## 0. Единая база сравнения — U512

По прямой команде пользователя от 02.11.2026 единственная evaluation membership
для всех сопоставимых результатов — exact ordered **U512** из
`configs/universal_compare_u512.json`:

- 512 последовательностей, 10 240 000 processed rows и 10 189 312 scored rows;
- membership SHA
  `f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`;
- неизменные `need_prediction`, Global WP, float32, clip `[-2,2]` и
  `abs(clipped target)`;
- единственный контроль — exact saved **LightGBM + GRU17, 50/50**:
  `t0=0.4051609883`, `t1=0.4213181150`, `mean=0.4132395517`.

Этот binding заменяет P3 Confirm768 и полный C768-D как базу сводной таблицы.
Все последующие упоминания C768-D в датированном плане описывают прежний
исторический протокол и не разрешают новую строку или scoring. Результаты на
Meta2048, полный wave2 Confirm768, P3 Confirm768 и Compare256/128 не являются
строками общей таблицы.

Жёсткий leakage-gate: U512 полностью исключается из Fit/Meta/Tune каждого
кандидата. Исходные 5+2/L08 и старые P1–P4/R4 splits имеют нулевое пересечение и
могут быть rescoring без refit. Временный P3-rebased split A06/A07 пересекается
с U512 на 178 `seq_ix`; его fits требуют возврата к чистому split и полного refit.
Текущая команда разрешает U512 inference/scoring, но не новое обучение вне уже
отдельно разрешённых рецептов.

## 1. Scope, статусы и основание

Цель: проверить каждое направление одним фиксированным рецептом, разделить
вклад специалистов и поправок, затем проверить до четырёх пар и одной тройной
комбинации, собрать один вариант R по целям и подтвердить два финалиста.
Перспективность ниже — гипотеза до измерений. Один рецепт не представляет
всё семейство моделей.

Основная роль — experiment manager. Отдельные этапы review:
leakage/reproducibility для split/features/state/folds и validation для claims.
Ролевые файлы не разрешают subagents и не меняют runtime-модель/полномочия.

**Текущее основание:** A00 уже выполнен в другой сессии, R уступила AVG/LIN
по Meta-gate. Затем LIN и сохранённый P3-контроль сравнили на общем wave2
Confirm768. Этот набор теперь обозначается C768-D и используется как повторный
development benchmark (§12), а не независимый holdout. Результаты A00 не
переписываются и его fit не повторяются. Указанные факты взяты из текущего
отчёта; независимый review этих evidence этой правкой не выполнен.

| Объект | Статус на эту редакцию |
|---|---|
| Scope всех перечисленных направлений | Запрошен пользователем; конкретные рецепты ниже предложены для review |
| Split | Historical Base/Meta использованы A00; binding для продолжения требует отдельного принятия |
| Recipe | Specified proposal; без поиска по результатам Meta |
| Budget | Численный proposal, accepted=false |
| Implementation | A00 и отдельный парный benchmark выполнены; L08 описан в §11; общий runner всей матрицы не готов |
| Data/run/Screen/Confirm/valid/submission permission | Не открыты этой командой; обучение прямо запрещено |
| Validation | L0 для этой правки; опубликованные ранее результаты не пересчитывались |

Не входят: повтор minGRU/MSE/attention без новой гипотезы, дополнительные seeds
кроме явно описанного 19, новые memberships, HPO-grid, k-fold G/E, совместное
дообучение общего ядра, мягкий ансамбль четырёх E, официальный valid, ZIP и
отправка. Технические ошибки исправляются, после чего продолжается тот же
разрешённый рецепт до полного результата в прежнем суммарном бюджете.
Они не открывают другие гиперпараметры, дополнительные научные эпохи/seeds
или уменьшение данных. Успешные этапы не повторяются ради метрики.

### 1.1. Источники и наблюдаемое окружение

Для переиспользования просмотрены
[neural trainer](../../src/alpha_connectome/research_neural.py),
[GRU](../../src/alpha_connectome/research_gru.py),
[residual](../../src/alpha_connectome/research_residual.py),
[scale engine](../../src/alpha_connectome/research_scale_experiment.py),
[features/scaler](../../src/alpha_connectome/research.py),
[LightGBM loader](../../src/alpha_connectome/research_lgb.py) и
[resource guard](../../src/alpha_connectome/research_scale_resources.py).
Для выбранного узкого продолжения добавлен отдельный config и расширен
существующий residual-модуль. В этой редакции отдельно добавлен разрешённый CatBoost.

Metadata текущего .venv прочитаны без импорта torch/LightGBM и без CUDA:
Python 3.12.10, torch 2.11.0+cu128, numpy 2.5.4, scipy 1.18.1,
LightGBM 4.7.0, pyarrow 18.1.0. По разрешению пользователя установлен
**CatBoost 1.2.10**, его Python dependencies и pandas 3.1.0. Импорт и pip check
прошли; NumPy/SciPy/Torch/LightGBM/pyarrow сохранили версии. Pin добавлен в
research-extra pyproject.toml. Pip cache не сохранялся, system Graphviz и
компиляторы не устанавливались. Fit/quantize/predict не запускались.
Import не доказывает bounded RAM или пригодность loader. Перед новым fit нужно
проверить dependency bindings ранее подготовленного L08 и остальных freeze.
Для каждой реализации сохраняются фактические версии и DLL/SHA.

SHA256 прочитанных файлов-оснований:

| Файл | SHA256 |
|---|---|
| configs/experiment_v1.toml | a6a3e5544c71e7f1890b63fcc9844fe828a4936a904564b97861c887abae6c20 |
| configs/splits_v1.json | a261b9e84c286d8fa0806537f041fa0bcdfc6e59fd8af254d2c3f84679a6e003 |
| configs/research_wave2_split.json | 20ba61747365f63594498f6a6e015538307a939f29b9ad96892b8f70070703e4 |

Это привязка прочитанных документов, не freeze исполняемого протокола.
Artifacts и внешний dataset не читались, их SHA этой правкой не проверены.

## 2. Данные, маски и общие правила

### 2.1. Memberships и причинность

Основной split-кандидат — [splits_v1.json](../../configs/splits_v1.json):
Base6144 / Meta2048 / Screen256. В нём записаны membership SHA256
e1d32a7b8c87ec6ec4f7afb78ec0ec63c862a40edd2639df669ef5996081c7f8 и
folds SHA256 30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c.
Точные ordered ID ссылаются на materialized manifests; здесь не копируются.
Новый протокол связывает их с выполненным A00 и проверяет SHA/непересечения;
флаг config-прокси не заменяет исторический freeze или новый admission.

- G/E и любые обучаемые base-преобразования fit только на Base.
- Meta: четыре folds по 512, train=1536, holdout=512, без переобучения G/E.
- seq_ix — ключ, не признак и не хронология. Последовательности целые.
- Все 20 000 строк идут по порядку; warmup 0–98 и неоцениваемые строки
  обновляют causal state. Reset только на новой последовательности.
- Gate масштаба берётся неизменным из config исходного опыта: 384 Base,
  96/q, raw112 prefix 0–98, 224 статистики, balanced linear softmax.
  Его normalization, веса и SHA проверяются при freeze, новый fit не нужен.
- Вне Base используется только predicted route, фиксируемый после строки 98.
  Истинный q разрешён лишь для Base-группировки и oracle-диагностики на Meta.
- У независимых E все четыре состояния проходят warmup, далее обновляется
  только выбранное. Переключений на stale state нет.

Основная оценочная маска на train-частях — need_prediction. Она одинакова
для всех кандидатов, контролей и всех итоговых Global WP. Ниже S4 меняет
только supervised loss G/E, но не оценочную маску и не обновление истории.

### 2.2. X0, X1, scaler и S4

X0: исходные raw112 в каноническом порядке. X1: блоки raw112, diff112,
EMA16 и EMA128, всего 448. На строке 0 diff=0, обе EMA=raw[0];
alpha=float32(2/(period+1)), beta=float32(1)-alpha. Причинная float32-рекурсия
и её начальные состояния согласуются с research.expanded_features.
Не следует сначала масштабировать raw, а затем заново определять X1.

Scaler каждого представления fit на всех входных строках Base, включая warmup:
population mean/std, ddof=0, float64 moments, mean/std хранятся float32,
нулевой std после cast заменяется на 1; transform float32, без clipping.
Он общий для всех G/E данного представления, без refit на q/Meta/Confirm.
R всегда получает raw112 через замороженный X0 scaler Base.
При необходимости двух scaler X0/X1 они сохраняются отдельно.

**Уточнение ограниченного по ресурсам рецепта бустинга G/E — S4.**
Фиксируется sampling_seed=17, одинаковый для training seeds 17 и 19.
Для каждой последовательности phase — первый байт SHA256 от ASCII-строки
"5plus2-followup/s4\n17\n{seq_ix}\n", modulo 4.
Loss-mask: need_prediction AND ((step_in_seq-99) modulo 4 == phase).
Одинаковая маска у обеих целей, всех семейств, G и соответствующего E.
seq_ix используется только как ключ детерминированного отбора строк.

Состояние GRU и X1 обновляется на всех строках, даже исключённых из loss.
Все Base-последовательности сохраняются. A09S — обязательный GRU-X1-S4
контроль для LightGBM/CatBoost G/E; A09 с полным loss также сохраняется.
Таким образом эффект семейства сравнивается при одинаковых обучающих
строках; S4 не добавляется молча после OOM. Для R и оценки S4 не применяется.

### 2.3. Targets, loss и итог

Targets и base predictions приводятся к float32 и clipping [-2,2]:
обозначения ybar, g, e. R target для k: ybar_k-g_k, без дополнительного
clipping остатка; вес — abs(ybar_k), никогда abs(residual).

G/E neural loss на непустой supervised-маске M:
mean_M sum_k[(abs(ybar_k)/mu_Base,k)*(output_k-ybar_k)^2]/2.
mu_Base считается на scored Base для полного рецепта или на его S4-mask
для S4-рецепта; одна пара mu используется всеми q-моделями этого рецепта.
Loss R_k: mean_M[(abs(ybar_k)/mu_fold,k)*(r_k-(ybar_k-g_k))^2].
mu_fold fit только на scored rows трёх Meta training folds, final — на всей Meta.
Пустая loss-mask обновляет state, но пропускает optimizer и weight decay.
Нулевой суммарный вес, nonfinite или undefined WP блокируют соответствующий fit.

R input z имеет 120 float32-компонент:
scaled raw112, scale4, clipped G(2), clipped selected E(2).
На warmup scale4/E(2)=0; G/raw доступны на всём префиксе.
Контроль без E имеет те же 120 компонент с E-каналами, равными нулю
на всех строках; q и остальные входы сохраняются.

Основной итог: clip(float32(g_k+r_k), -2,2).
Для HALF/fallback r заменяется указанной ниже поправкой до финального clipping.
Global WP — один pooled score на ordered Meta, отдельно t0/t1 и их среднее,
с исходными target-весами; folds и sequence-WP не усредняются.

## 3. Общие профили обучения

### 3.1. Neural N, base GRU и residual R

Все neural-варианты используют профиль N, кроме явных overrides.
В final repeat seed заменяется на 19; scaler/gate/split/S4 остаются прежними.

~~~toml
[neural_N]
dtype = "float32"
initialization_device = "cpu"
seed = 17
epochs = 3
checkpoint = "fixed final epoch3"
batch_sequences = 8
chunk_steps = 256
tbptt_detach = true
gradient_accumulation = 1
optimizer = "AdamW"
learning_rate = 0.001
betas = [0.9, 0.999]
epsilon = 1e-8
weight_decay_ndim_ge_2 = 0.0001
weight_decay_bias = 0.0
amsgrad = false
foreach = false
fused = false
scheduler = "none"
gradient_norm_clip = 1.0
gradient_norm_type = 2.0
dropout = 0.0
amp = false
tf32 = false
deterministic_algorithms = true
cudnn_benchmark = false
intraop_threads = 4
interop_threads = 4
~~~

Одно обновление на непустой chunk, последний chunk — 32 строки, без padding.
Epoch-order — существующий research_neural.epoch_order с epoch=1,2,3,
seed соответствующего fit и numeric tie-break. Нет checkpoint-selection по
Meta/Screen; дополнительные эпохи запрещены. Техническое восстановление из
проверенного состояния допускается по §12.4, без смены научного рецепта.

Base B64: GRU(input=112, hidden=64, layers=2), bias=true, unidirectional,
batch_first=true, Linear(64,2), без activation/LayerNorm/BatchNorm.
Fresh CPU Generator(seed) на каждую модель; порядок GRU tensors:
layer0/1 weight_ih, weight_hh, bias_ih, bias_hh, каждый Uniform(±1/sqrt(hidden));
затем head Xavier uniform gain1, bias0. Hidden zero [2,batch,hidden].

R-STD: две независимые GRU(120,32,2)+Linear(32,1), тот же профиль N и
порядок инициализации с bound 1/sqrt(32). Каждая fold/head начинает fresh fit.
Начальное состояние zero; на оценке eval, no gradients, веса фиксированы.
Сохраняются initial/final SHA, optimizer, order SHA и loss history;
необрезанная OOF-поправка сохраняется либо восстанавливается по fold-weights.
Каждый новый G/E checkpoint проходит synthetic20k parity с единым C++ GRU-ядром
до генерации Meta predictions; CUDA training-forward служит reference.
R на Meta оценивается offline-forward той же обученной torch.GRU, без отдельной
Python production-модели. Все его fold/final checkpoints проходят native gate
до использования замороженного CPU streaming pipeline на Confirm.

### 3.2. Линейный и простой контроли

На каждом новом наборе G/E predictions считаются G, E, AVG=0.5*(g+e).
LIN — две weighted ridge-поправки на scale4+G(2)+E(2), lambda=0.001,
float64 weighted centered normal equations/Cholesky, без jitter/search;
intercept не штрафуется. Восьмимерный scaler fit только на training folds,
population mean/std по всем их строкам, transform float32.
Вес и target — как у R; final формула g+LIN с clipping.
LIN и R используют одни folds и одинаковые held-out sequences.
Нужные новые LIN-fit включены в CPU-квоты соответствующего этапа.

### 3.3. LightGBM L и CatBoost C

Два независимых регрессора по целям; X1-S4 для G/E, исходные z120/full mask
для R. Inputs/labels/weights float32, CPU-внутренние histogram sums могут
иметь собственную точность. Любой выход приводится к float32 до сложения
поправки и scoring. Все строки loss-mask с нулевым весом остаются в
детерминированном training layout; обработка histories выполнена до отбора.

L: LightGBM 4.7.0, один набор параметров для G/E/R; для R меняется только
target и training-part. Число итераций фиксировано, eval-set для selection нет.

~~~toml
[lightgbm_L]
boosting_type = "gbdt"
tree_learner = "serial"
objective = "regression_l2"
metric = "None"
num_boost_round = 300
learning_rate = 0.05
num_leaves = 31
max_depth = 8
min_data_in_leaf = 1000
min_sum_hessian_in_leaf = 0.001
min_gain_to_split = 0.0
lambda_l1 = 0.0
lambda_l2 = 1.0
max_bin = 63
bin_construct_sample_cnt = 200000
feature_fraction = 1.0
bagging_fraction = 1.0
bagging_freq = 0
boost_from_average = true
linear_tree = false
extra_trees = false
feature_pre_filter = false
zero_as_missing = false
use_missing = false
device_type = "cpu"
num_threads = 8
deterministic = true
force_col_wise = true
histogram_pool_size = 512
seed = 17
data_random_seed = 17
feature_fraction_seed = 17
bagging_seed = 17
early_stopping_round = 0
sequence_batch_rows = 32768
~~~

sequence_batch_rows — параметр существующего file/Sequence-loader, не
параметр lgb.train. histogram_pool_size указан в MiB и не является лимитом
полной RAM. Booster checkpoint — ровно iteration300, без выбора по Meta.

C: предлагаемый CatBoost 1.2.10 CPU; categorical/text/embedding inputs отсутствуют.

~~~toml
[catboost_C]
task_type = "CPU"
loss_function = "RMSE"
eval_metric = "RMSE"
iterations = 300
learning_rate = 0.05
depth = 6
grow_policy = "SymmetricTree"
l2_leaf_reg = 3.0
boosting_type = "Plain"
bootstrap_type = "No"
rsm = 1.0
random_strength = 0.0
border_count = 63
feature_border_type = "GreedyLogSum"
nan_mode = "Forbidden"
leaf_estimation_method = "Gradient"
leaf_estimation_iterations = 1
leaf_estimation_backtracking = "No"
boost_from_average = true
has_time = true
random_seed = 17
thread_count = 8
use_best_model = false
allow_writing_files = false
~~~

Eval-set/early stopping отсутствуют; checkpoint — iteration300.
has_time сохраняет порядок входных объектов, но не объявляет seq_ix временем.
GPU CatBoost и его недетерминированный рецепт не являются fallback.

Weights L/C: abs(ybar_k)/mu_training,k. G/E target=ybar_k,
R target=ybar_k-g_k. Начальная константа — weighted training mean,
без G как init_score или baseline для residual: g прибавляется только снаружи.
Bins/borders fit только на training-part текущего fit, без held-out Meta.
Quantization/borders не переиспользуются между folds; для двух целей одного
training-part можно переиспользовать одинаковые feature borders при SHA-проверке.

Основной предлагаемый CB loader уточнён по v1 (§13): float32 Fortran-order
.npy memmap и Pool, затем CPU quantize(border_count=63,
feature_border_type=GreedyLogSum, random_seed=seed). Fit-строки, row-order,
labels/weights и training-only borders прежние; научные параметры C не меняются.
Labels/weights хранятся отдельно. Если есть C-order spool, bounded transpose
идёт по 32768 строк; предпочтителен прямой F-layout без второй полной копии.
Проверяются float32 bits, row-order, labels/weights и borders. Одновременно
живут максимум C/F layout одного training-part и один quantized Pool;
targets обучаются последовательно. Mmap не гарантирует малый RSS, отсутствие
полной копии внутри Pool ещё надо измерить. Mapping закрывается только после
завершения quantization и всех consumers. Автоматического TSV-fallback,
изменения S4/borders при OOM нет. used_ram_limit не является общим RAM guard.

## 4. Матрица самостоятельных рецептов

A00 — неизменный первый опыт; все остальные — новые самостоятельные протоколы.
Без изменения G/R его no-E контроль переиспользуется; при их изменении учтён
новый no-E OOF. Каждый такой OOF — 8 fit: 4 folds × 2 головы.

| ID | Конкретный рецепт / override | Главный контроль | Новые fit без final refit | Перспектива до измерений |
|---|---|---|---|---|
| A00 | Выполненный B64 X0 full + R-STD; сохранить Meta fail и выбранную LIN | G, E, AVG, LIN; исходные gates | 0 новых base/OOF fit, SHA-reuse | Известное основание |
| A01 | G0+R-STD, E-каналы=0; oracle AVG только диагностика | A00, G0 | 8 R | Высокая диагностическая ценность |
| A02 | 4 E копируют G0 final weights, fresh AdamW N, 3 fine-tune эпохи; отдельно G+ из G0 на всём Base, те же 3 эпохи и fresh optimizer | A00, A01 и G+ + R(no E) | 4 E + 1 G+ + 16 R | Высокая для малых q |
| A03 | R-ZERO: N и GRU tensors как R-STD, но head.weight=0 и head.bias=0 | A00 и соответствующий no-E | 16 R | Средняя |
| A04 | HALF: beta=0.5 для обеих целей; g+float32(0.5*r_STD) | A00 beta=1 и A01 с тем же beta | 0; inference исходных R | Средняя при низких затратах |
| A05P | PROB: one-hot заменяется четырьмя frozen gate probabilities, прочие входы/R-STD прежние | A00 и no-E PROB | 16 R | Низкая–средняя |
| A05F | FALLBACK: a=clip((max(p)-0.70)/0.20,0,1); итог g+a*r_STD, одинаковый a для целей | A00 и A01 с тем же a | 0; новый inference/scoring | Низкая–средняя |
| A06 | SHARED-HEAD: frozen G0, 4 Linear(64,2) на top hidden, обучаются на Base своего q | A00, A01 | 4 головы + 8 R | Средняя для качества, высокая для компактности |
| A07 | SHARED-ADAPTER: frozen G0, на q адаптер 64→16→64 и Linear(64,2) | A06, A00, A01 | 4 adapter/head + 8 R | Средняя–высокая |
| A08 | G/E GRU(112,96,2)+Linear(96,2), N/full; R прежний 120→32→1 | A00 и собственный G96+R(no E) | 5 base GRU + 16 R | Средняя |
| A09 | G/E GRU(448,64,2)+Linear(64,2), N/full, X1 scaler; R raw112 прежний | A00 и собственный GX1+R(no E) | 5 base GRU + 16 R | Средняя |
| A09S | A09 с supervised S4-mask только G/E; scaler X1 по всем Base-строкам | A09; опорный family-control для A11/A12 | 5 base GRU + 16 R | Контроль сопоставимости |
| A10L | G/E=A00; оба R — L на z120/full; отдельно no-E L | A00, A01, LIN | 16 L | Средняя |
| A10C | G/E=A00; оба R — C на z120/full; отдельно no-E C | A00, A01, LIN | 16 C | Неопределённая |
| A11L | G=GX1-S4 из A09S, E=4×L на X1-S4; R-STD | A09S, его no-E и соответствующий AVG/LIN | 8 L + 8 R | Средняя–высокая |
| A11C | G=GX1-S4 из A09S, E=4×C на X1-S4; R-STD | Те же контроли | 8 C + 8 R | Неопределённая |
| A12L | G=L X1-S4, E из A11L, R-STD; свой no-E | A11L и A09S | 2 L + 16 R | Средняя |
| A12C | G=C X1-S4, E из A11C, R-STD; свой no-E | A11C и A09S | 2 C + 16 R | Неопределённая |
| A13 | Анализ всех OOF, bootstrap, стоимости и ошибок | Все соответствующие контроли | 0 | Обязательный этап |

A02 меняет initialization, а не learning rate или число эпох относительно
scratch E: lr остаётся 0.001. Fine-tune epoch-order заново 1,2,3 как у scratch,
optimizer-state не копируется. Для G+ действует то же правило. Основной G
в FT-кандидате — исходный G0, не G+. G+ используется только как заранее
заданный контроль дополнительного обучения.

A06 heads начинают с копии Linear головы G0. A07 вычисляет
h_q=h+U_q*ReLU(D_q*h+b_D)+b_U, head_q(h_q).
D: Kaiming uniform, fan_in/ReLU, fresh CPU Generator(seed) на q;
U,b_D,b_U=0, head_q копирует G0. Обучаются только новые tensors профилем N.
На каждой последовательности frozen GRU G0 проходит все строки в eval/no-grad,
на warmup все головы получают общий прогретый h; затем используется одна
выбранная голова. Собственного recurrent state у голов/адаптеров нет.
Full hidden-cache Base не создаётся: bounded forward на текущем batch/chunk.
R warmup сохраняет нулевые scale/E-каналы. Совместное обучение ядра исключено.

A04/A05F используют необрезанную r из тех же fold weights, а не разность
уже clipped итогового прогноза и g. При max(p)≤0.70 fallback точно равен G;
при max(p)≥0.90 равен исходному G+R. Пороги не подбираются, вероятности не
объявляются откалиброванными. A05P и A05F сначала оцениваются отдельно.

Во всех family-сравнениях A09S/A11/A12 X1, S4 loss-rows и Base scaler одинаковы.
Такой отрицательный результат относится к ограниченному S4-рецепту, а не к
возможностям полного full-row boosting. Полный A09 остаётся отдельной абляцией.

После reuse A00 широкий проход требует **20 новых base GRU, 168 residual
GRU, 8 head/adapter-комплектов и 52 обучения бустинга**, плюс LIN и отдельно
учтённые final fit. L08 сохраняет отдельный приоритет и бюджет §11/config.
Исторический A00 R-final не выполнялся после отрицательного Meta-gate.
Для полного сравнения теперь предусмотрен отдельный A00R-B: final R-STD
на всей Meta и C768-D score, с прежними численными параметрами. Это новая
benchmark-стадия, не перезапись результата A00 или открытие его Screen.
Пара final R-STD переиспользуется A04/A05F; входит в cap B17fit без роста квот.

## 5. Комбинации: конечное правило выбора

Все оценки ниже development. Компонент допускается к комбинации, если к своему
заданному контролю delta mean≥0.0005 и обе delta target≥-0.001.
Отсутствие такого сигнала закрывает соответствующий слот, а не открывает
другую модель/порог. Условия независимого подтверждения строже и заданы в §7.

R* — лучший допустимый residual-компонент из ZERO, HALF, L, C на G0/E0.
Q* — лучший допустимый confidence-компонент из PROB, FALLBACK.
Лучший определяется по mean WP; при разнице≤1e-6 выбирается меньший
измеренный wall, затем меньший peak RAM, затем лексикографический ID.
Фактор R* не содержит Q*, чтобы тройной опыт имел три отдельных изменения.

| ID | Точная конструкция | Fit и контроль |
|---|---|---|
| C1 | FT из A02 + R* | Повторный full/no-E OOF выбранного R; G/E reuse |
| C2 | Лучший допустимый из A06/A07 + R* | То же; общий frozen G0 не дообучается |
| C3 | Лучший допустимый из A11L/A11C + R* | То же; GX1-S4 и E reuse |
| C4 | G/E GRU(448,96,2), X1/full, профиль N; R-STD | 5 новых base GRU + 16 R; сравнение с A08, A09 и собственным no-E |
| MIX | На G0/E0 отдельно для t0/t1 выбрать лучший из R-STD, L, C | Только сборка одинаковых OOF-строк; контроль — лучший единый residual-рецепт; при совпадении skip |
| T1 | Лучший допустимый C1/C2/C3 + Q* | PROB меняет scale4 и требует нового OOF; FALLBACK умножает r после forward. Все R-параметры R* сохраняются |

C4 допускается при положительном сигнале A08 и A09 к A00.
T1 запускается лишь если его пара и Q* прошли development-условие.
Одна пара сравнивается с обоими одиночными компонентами и общей базой,
тройная — со своей парой и Q*. Дельты WP не складываются.
Для нового z или новых G/E weights R переобучается; LIN и no-E пересчитываются,
кроме доказуемого SHA-reuse. В C/T для HALF beta остаётся 0.5, для FALLBACK
пороги 0.70/0.90. Дополнительный обучаемый beta/temperature не вводится.

## 6. Численный бюджет предложения

### 6.1. Единицы, резервы и профили ресурсов

Все часы — квоты для планирования, **не измеренный расход и не обещание
достаточности**. E — рабочая плановая квота; H — жёсткий потолок.
CPU-ч — сумма user+kernel CPU-времени дерева принадлежащих запуску процессов,
а не wall CPU-воркера. GPU-ч — wall-время резервирования единственного CUDA
worker на GPU-стадиях, включая его transfers; это proxy, не GPU utilization.
CPU-only стадии имеют GPU-квоту 0. Wall — фактическая длительность стадии.
Секунды для config: часы×3600; GiB=2^30 байт.

В таблице резерв G/C отделён от рабочей квоты и включён в H:
G-reserve≥max(0.5*E_G, cap одного дорогого GPU-fit);
C-reserve≥max(0.5*E_C, cap одного дорогого CPU-fit).
Сверх C-reserve внутри H защищён **1 CPU-ч=3600 CPU-с на завершение каждой
стадии**, плюс финальное закрытие программы. Обычный fit не расходует резервы.
Техническое восстановление может использовать предусмотренный recovery-резерв
внутри H; защищённые 3600 CPU-с завершения сохраняются. До восстановления
пересчитывается остаток на текущий fit и обязательные проверки. Все попытки
суммируются, счётчик не обнуляется. Новые научные варианты резерв не открывает.
Wall H не меньше 1.5*E_wall.

| Профиль | Peak RAM | Peak VRAM | Owned disk, включая общий persistent | Минимум свободного disk во время работы |
|---|---:|---:|---:|---:|
| D: подготовка/анализ | 16 GiB | 0 | 72 GiB | 32 GiB |
| N: neural | 32 GiB | 12 GiB | 90 GiB | 32 GiB |
| R: CPU residual boosting | 48 GiB | 0 | 128 GiB | 64 GiB |
| T: tree/mixed | 48 GiB | 12 GiB на CUDA-стадиях, иначе 0 | 192 GiB | 64 GiB |
| V: CPU benchmark/inference | 32 GiB | 0 | 90 GiB | 32 GiB |
| K: отдельный L08 config, его owned output | 16 GiB | 12 GiB | 32 GiB | 16 GiB |

Общий persistent evidence cap — 64 GiB; profiles disk считают его один раз,
а не на каждый рецепт. Scratch выполняется последовательно: один spool/pool,
одна fold/view/цель, без дубликатов полного X1 или нескольких train pools.
На admission требуются RAM free≥profile cap+8 GiB; для GPU — минимум 14 GiB
free VRAM и устройство не меньше 16 GiB. Disk free до стадии должен покрывать
новое размещение до её cap плюс её free-floor. Неизвестная телеметрия — отказ.

Допускается только один принадлежащий программе fit/worker одновременно,
никакого параллельного CPU fit с GPU fit. CPU threads: N=4, L/C=8.
Ресурсы R4/чужих процессов не отбираются, процессы не завершаются.

### 6.2. Полные caps одного fit

Эти пределы действуют внутри H стадии и нужны для вычисления резервов.
Остановка по cap означает незавершённую работу с бюджетным блокером,
а не completed и не отрицательный результат качества.

| Один fit | GPU-ч cap | CPU-ч cap | Wall-ч cap |
|---|---:|---:|---:|
| B64/X0 или один E того же размера | 2 | 8 | 3 |
| B96/X0 или B64/X1, включая S4 | 4 | 16 | 6 |
| B96/X1 | 8 | 32 | 10 |
| R-GRU одна голова, fold-train1536 | 0.5 | 2 | 1 |
| SHARED head или adapter/head одного q | 1.5 | 6 | 2 |
| L одна residual-голова | 0 | 6 | 2 |
| L один E | 0 | 12 | 3 |
| L один G | 0 | 16 | 4 |
| C одна residual-голова | 0 | 20 | 4 |
| C один E | 0 | 32 | 6 |
| C один G | 0 | 48 | 8 |
| Final R-GRU одна голова, Meta2048 | 0.75 | 3 | 1.5 |
| Final L одна residual-голова, Meta2048 | 0 | 8 | 3 |
| Final C одна residual-голова, Meta2048 | 0 | 28 | 5 |

Новые early stopping по качеству, меньший training batch/dtype, иной stride,
число деревьев или дополнительная эпоха не являются способом уложиться в бюджет.
Ошибка загрузчика, DLL, сборки или сохранения исправляется; незавершённый fit
разрешено технически повторить по тем же параметрам и seed в суммарном H.
При нехватке ресурсов работа остаётся незавершённой до устранения причины;
исчерпание H требует отдельного принятия численного продолжения бюджета.
Текущие caps не доказывают фактическую ёмкость машины.

### 6.3. Бюджет каждой стадии

Порядок цифр в тройках: **GPU-ч / CPU-ч / wall-ч**.
C1–C3/T1 имеют консервативный envelope под худший residual-вариант:
он не разрешает одновременно обучить GRU, L и C. При reuse и skips квота
остаётся неиспользованной; она не переносится на новые опыты.

| ID | E: G / C / W | H: G / C / W | Включённый резерв G / C, плюс 1 CPU-ч закрытия | Профиль |
|---|---|---|---|---|
| P00 | 0 / 8 / 12 | 0 / 18 / 24 | 0 / 4 | D |
| O1 | 0 / 24 / 48 | 0 / 50 / 96 | 0 / 12 | V |
| L08 | 0.5 / 1.5 / 1 | 1.5 / 4.5 / 2 | 0.5 / 1.5 | K |
| A00 | 0 / 0.5 / 1 | 0 / 3 / 2 | 0 / 0.5 | D |
| A01 | 2 / 4 / 5 | 4 / 10 / 10 | 1 / 2 | N |
| A02 | 8 / 18 / 15 | 16 / 40 / 30 | 4 / 9 | N |
| A03 | 4 / 8 / 8 | 8 / 18 / 16 | 2 / 4 | N |
| A04 | 0.2 / 2 / 2 | 1 / 6 / 4 | 0.1 / 1 | N |
| A05P | 4 / 8 / 8 | 8 / 18 / 16 | 2 / 4 | N |
| A05F | 0.2 / 2 / 2 | 1 / 6 / 4 | 0.1 / 1 | N |
| A06 | 3 / 6 / 8 | 6 / 14 / 16 | 1.5 / 6 | N |
| A07 | 4 / 8 / 10 | 8 / 18 / 20 | 2 / 6 | N |
| A08 | 10 / 24 / 20 | 20 / 50 / 40 | 5 / 16 | N |
| A09 | 11 / 30 / 24 | 22 / 62 / 48 | 5.5 / 16 | N |
| A09S | 11 / 30 / 24 | 22 / 62 / 48 | 5.5 / 16 | N |
| A10L | 0 / 48 / 10 | 0 / 100 / 20 | 0 / 24 | R |
| A10C | 0 / 160 / 28 | 0 / 322 / 56 | 0 / 80 | R |
| A11L | 2 / 24 / 8 | 4 / 50 / 16 | 1 / 12 | T |
| A11C | 2 / 96 / 18 | 4 / 194 / 36 | 1 / 48 | T |
| A12L | 4 / 24 / 10 | 8 / 50 / 20 | 2 / 16 | T |
| A12C | 4 / 96 / 18 | 8 / 194 / 36 | 2 / 48 | T |
| A13 | 0 / 12 / 8 | 0 / 26 / 16 | 0 / 6 | D |
| C1 | 4 / 160 / 30 | 8 / 322 / 60 | 2 / 80 | T |
| C2 | 4 / 160 / 30 | 8 / 322 / 60 | 2 / 80 | T |
| C3 | 4 / 160 / 30 | 8 / 322 / 60 | 2 / 80 | T |
| C4 | 18 / 48 / 32 | 36 / 98 / 64 | 9 / 32 | N |
| MIX | 0 / 2 / 2 | 0 / 6 / 4 | 0 / 1 | D |
| T1 | 4 / 160 / 30 | 8 / 322 / 60 | 2 / 80 | T |
| B17fit | 16 / 512 / 112 | 32 / 1026 / 224 | 8 / 256 | T |
| B17native | 4 / 64 / 80 | 8 / 130 / 160 | 2 / 32 | T |
| B17score | 0 / 128 / 160 | 0 / 258 / 320 | 0 / 64 | V |
| O2 | 0 / 24 / 48 | 0 / 50 / 96 | 0 / 12 | V |
| F19 | 40 / 800 / 160 | 80 / 1602 / 320 | 20 / 400 | T |
| Ffit | 2 / 64 / 16 | 4 / 130 / 32 | 1 / 32 | T |
| Fnative | 1 / 16 / 24 | 2 / 34 / 48 | 0.5 / 8 | T |
| B19score | 0 / 8 / 12 | 0 / 18 / 24 | 0 / 4 | V |
| Fconfirm | 0 / 32 / 40 | 0 / 66 / 80 | 0 / 16 | V |
| Pclose | 0 / 8 / 12 | 0 / 18 / 24 | 0 / 4 | D |

P00 — подготовка реализации, synthetic contract checks и freeze без научного
fit. A13 — общий анализ. Pclose — финальный audit/SHA/ledger и закрытие.
Fnative включает export в единое C++ GRU-ядро, native parity и ограниченный
local runtime двух финалистов; упаковка ZIP и платформа не включены.
F19/Ffit/Fconfirm описаны в §7 и требуют собственных допусков.
Порядок широкой ветви: A/Meta → C/T/MIX → B17fit → B17native → B17score →
F19 → Ffit → Fnative → B19score → Fconfirm (только отдельный независимый gate)
→ Pclose. L08 имеет свой gate и приоритет §11. B-score сейчас не разрешены.
O1 — общие layout/buffer/cache приёмы; O2 — ограниченное ускорение выбранных
кандидатов. Все time/fit budgets включают неиспользуемые условные слоты.

| Объём программы | Сумма E G/C/W, ч | Сумма H G/C/W, ч |
|---|---|---|
| A00–A13, новые fit/OOF и контроли с reuse A00 | 69.4 / 600.5 / 227 | 140 / 1243 / 454 |
| Вся матрица, включая общий benchmark, L08, оптимизации и два финалиста | 166.9 / 2980 / 1106 | 335.5 / 6039.5 / 2212 |

Это потолок конкретной конечной программы, а не обещание потратить всю квоту.
Условные слоты могут не открыться. Peak ресурсов при последовательном запуске
не суммируется: максимум 48 GiB RAM, 12 GiB VRAM и 192 GiB owned disk.
В общей квоте должны оставаться резервы ещё не открытых стадий и Pclose.
Локальные stages и глобальный ledger ограничиваются одновременно.

Прежние 35–70 GPU-ч/52 boosting fits были оценкой одной волны без полного
операционного бюджета. Новая смета добавляет обязательный A09S-контроль,
подготовку/scoring, комбинации, повторение и подтверждение. **52 boosting fit
относятся только к самостоятельным опытам**; их S4/repeat/control-состав
теперь задан явно. CPU-квоты CatBoost — предложенный консервативный envelope,
измерений CatBoost нет.

### 6.4. Файлы, память и калибровка

Полный float32 X1 на Base+Meta: 8192×20000×448×4 байт = 273.4375 GiB.
Он не создаётся. Для полных neural-рецептов — потоковый X1/scaler; для
boosting G/E с S4 максимум 6144×4976 loss-строк:
float32 X1 spool около 51.1 GiB; CB TSV 452 столбца по ≤16 байт
на ячейку с разделителем — около 206 GiB. Это сравнение с прежним TSV-вариантом, который больше не выбран основным.
Новый F-order float32 файл имеет те же ≈51.1 GiB; два C/F layout — ≈102.2 GiB.
С quantized pool, labels/weights и 64 GiB persistent они должны помещаться
в T=192 GiB. Для R fold F-order z120 — ≈13.7 GiB вместо TSV≈56.5 GiB.
Эти размеры следуют из dtype/shape; фактический RSS и peak disk не измерены.

LightGBM использует bounded file/Sequence blocks; CatBoost — F-order mapped
Pool и training-only quantization. Новый layout/Pool и peak RAM ещё не проверены. Если оценка структур + buffers не
укладывается в profile, fit не допускается; max_bin/rows не уменьшаются
автоматически. Quantization не превращает весь pipeline в доказанно out-of-core.

Первый предусмотренный fit каждого нового профиля одновременно калибрует
его квоту; дополнительных pilot-fit нет. Изменять E/H по его результату
можно только новым утверждённым freeze, не внутри запуска. Уже учтённые
неудачные попытки остаются в ledger. Остаток времени/денег не открывает
новые модели или tuning. Удаление owned scratch требует полномочия в
команде запуска, проверки ownership/пути и завершения всех потребителей;
история evidence не удаляется ради quota.

## 7. Анализ и подтверждение

### 7.1. Development и рекомендации

На ordered Meta объединяются OOF всех folds, вычисляются один Global WP,
дельты обеих целей и mean к указанным контролям. Paired bootstrap:
1000 повторов целых seq_ix, sampling with replacement, seed17,
обычные percentile 95% intervals. Они описательные после множественного
development-отбора и не являются независимым подтверждением.

- Развивать: delta mean≥0.0005, каждая delta target≥-0.001 и lower95%>0.
- Уточнить: тот же полезный point delta, но интервал включает 0.
- Отложить: нет заданного point-сигнала или нарушен target-gate.
- Технический сбой/budget_incomplete: работа не завершена; исправление или
  конкретный ресурсный блокер, без ранжирования модели по качеству.

Комбинации используют point-gate §5; «уточнить» может войти в один уже
предусмотренный слот, но не получает автоматического дополнительного поиска.
A00 сохраняет свои исходные gates даже при иной классификации выше;
отрицательный Meta A00 не открывает его Screen.
Для новых обязательных опытов Meta-критерий определяет перспективность и
переход к комбинациям/подтверждению, но не отменяет полный C768-D benchmark.
Худший WP после полного сравнения — нормальный завершённый отрицательный исход.

После A13 и комбинаций выбираются два допустимых лучших полных pipeline
по одинаковому Meta score и зафиксированному tie-break. По каждому
отчёт хранит score/CI, стоимость G/E/R, вклад к no-E, RAM/disk, SHA и статус
native runtime (до Fnative — unverified). Прирост к G сам по себе не
доказывает полезность E или практическое улучшение сильного контроля.

### 7.2. F19, Ffit, Fconfirm и Fnative

F19: ровно два выбранных pipeline повторяются с seed19 и теми же ordered
Base/Meta/folds/S4-mask/scalers/gate. Fresh G/E/R/деревья получают seed19;
в FT и SHARED сначала строится соответствующий G seed19, нужные ancestors
и совпадающие контроли переиспользуются по SHA. G/E не видят Meta.
F19 включает OOF выбранных residual-семейств и необходимых no-E контролей,
без нового выбора архитектуры/головы/порогов по seed19.

Ffit: финальные R двух выбранных seed19 pipeline на всей Meta — максимум
4 single-head fit. Совпадающие seed17 finals уже строятся в B17fit и не
повторяются. G/E не дообучаются на Meta. Все weights фиксируются до B-score.

C768-D (§12) — уже использованный wave2 Confirm768. B17score/B19score дают
сопоставимые development-строки всех допущенных рецептов. Fconfirm означает
**другое независимо согласованное подтверждение**; его ID сейчас не выбраны.
Wave2 Confirm использован для отбора, прежний P3 Confirm пересекается с Base.
Новый split/official valid этой командой не открываются. Fconfirm остаётся HOLD
до отдельного решения по данным/истории/точным ID/SHA; envelope рассчитан на
768 sequences, но не является разрешением выбрать их.

Основной якорь C768-D — сохранённый P3 LightGBM X1 + GRU17 50/50 из
comparable_confirm_v4, без переобучения, с прежними scaler и деревьями 299/296.
A12L-S4 его не подменяет. Второй якорь — exact final 5+2 LIN из того же прогона.
Дополнительный seed19-контроль для независимого Fconfirm — сохранённый P3
GRU19 с тем же P3 LightGBM, при подтверждённом provenance и disjointness.
Если этих bindings нет, Fconfirm не открывается.

Fconfirm: один проход для двух кандидатов × двух seeds и двух seed-контролей.
Четыре первичных контраста candidate−seed-matched strong control.
Для каждого требуются delta mean≥0.0005, обе delta target≥0 и lower
двустороннего 98.75% bootstrap CI>0. Bootstrap 10000 целых sequences,
seed17, quantiles 0.00625/0.99375: Bonferroni на 4 первичных контраста
при family alpha=0.05. Интервалы приближённые, предполагают пригодность
последовательностей как блоков повторной выборки. Все четыре решения
публикуются; secondary не заменяют primary и не меняют пороги задним числом.

Fnative — после отбора на Meta/F19 и финального fit R, **до Fconfirm**,
без ускорения как научного gate:
одно C++ GRU-ядро для всех GRU-размеров, SHARED state и heads/adapters,
без независимой Python production-GRU. Training-model forward допустим
только как reference. На synthetic20k для всех выбранных fold/final checkpoints
и development-последовательностях проверяются warmup/reset/causality/full-chunk-row parity;
предлагаемый допуск max_abs≤5e-5, delta Global WP≤1e-6, finite outputs.
Четыре Meta-последовательности для real-data parity/latency выбираются по одной
на q, минимальным SHA256("5plus2-followup/native\n17\n{seq_ix}\n") внутри класса,
с numeric tie-break. Истинный q используется только для покрытия диагностики.
Latency: первые 2048 need_prediction callbacks после прогрева × 4 sequences ×
3 повтора; p50/p95/p99/max и RSS записываются без платформенных claims.
Конкретные ID и допуски принимаются при native freeze. Непройденная parity
оставляет Confirm закрытым; менять численный pipeline между Meta и Confirm
без этого gate нельзя.

## 8. Implementation, evidence и оставшиеся блокеры

Текущие source не считаются готовым runner всей матрицы. Нужны поддержка
H96/X1/S4, FT initialization, SHARED heads/adapters, PROB/fallback,
z120-boosting, CB bounded loader, reuse bindings и численные guards.
Это работы подготовки будущего допуска; сейчас production-код не меняется.

Существующий ScaleRunGuard считает wall всей попытки как GPU proxy, а
time.process_time не заменяет полный учёт дочерних workers. Для нового
разделения CPU/GPU стадий нужны проверенные accounting/admission правила.
Встроенные CatBoost/LightGBM параметры не объявляются RAM/sandbox enforcement.
До synthetic/интеграционной проверки guards новые численные H не названы
фактически исполняемыми ограничениями.

Будущий единый evidence set:
artifacts/runs/scale_specialists_followup_20261102/ с immutable stage subdirs,
общими protocol/memberships/versions/SHA, source snapshots, fit/initial/final
weights, scalers/gate, raw OOF corrections/predictions, metric moments/CI,
matched controls, reviews и append-only ledger расходов/attempts/reuse.
Каталог сейчас не создаётся. Публикация артефактов/очистка — по ownership,
без перезаписи исходного evidence первого опыта или R4.

До любого fit/score остаются:

1. Принятие точных Base/Meta/Screen/folds и отдельного Confirm gate;
   проверка materialized ID, source/membership SHA и истории holdout.
2. Пользовательское принятие выбранных рецептов и численных E/H/резервов;
   recipe/source/implementation protocol SHA. SHA этого MD не является
   самоссылочным protocol SHA; final digest вычисляется после принятия snapshot.
3. Реализация и synthetic checks по imports/callers/CLI/config, scaler,
   full-row state при S4, folds, residual weights/clipping, budget/accounting,
   loader equivalence, ownership и fail-closed behavior.
4. Реальный resource preflight GPU/VRAM/RAM/disk и чужих процессов после
   отдельного разрешения; ёмкость не доказана текущими metadata.
5. Отдельная команда на конкретный frozen рецепт/этап/бюджет и доступ к данным.
   Screen, Confirm, valid и submission не открываются командой на docs.

Текущая правка — **L0**, без новых измерений качества или runtime. Ближайшая
рекомендуемая работа — review и принятие спецификации, затем отдельно
разрешённая подготовка implementation/freeze; обучение пока запрещено.

## 10. Почему старый R отстал от LIN

Основание — frozen OOF Meta2048 из
`base_meta/oof/result.json` (SHA256
`ab93ac41b9b75c95a208a8a5c53ccdd67a29753cdef58f8311f0035f18c2f802`).
LIN получил WP `0.424884234`, старый R — `0.418924811`, разница
`R−LIN=-0.005959423`. Отставание есть по обеим целям: `-0.005795142` для t0
и `-0.006123704` для t1.

Диагностика показывает не общий запрет на временную модель, а плохую постановку
старого R:

- по folds разница mean R−LIN: `+0.000007`, `-0.005879`, `-0.001100`,
  `-0.015473`; основной симптом — нестабильная генерализация, особенно fold3;
- R проиграл LIN на всех predicted-q маршрутах, сильнее всего на q1/q2:
  `-0.017889` и `-0.012469`;
- RMS поправки R к G был `[0.2654, 0.2058]`, у LIN — `[0.1650, 0.1666]`:
  R систематически вносил более крупную поправку;
- старый R одновременно получал 112 raw-входов и 8 не стандартизованных
  q/G/E-входов, тогда как LIN решал выпуклую задачу на восьми стандартизованных
  признаках. В суммарной норме весов raw-группа доминировала;
- fixed epoch3 при TBPTT256 не вышел на plateau, однако просто добавлять эпохи
  нельзя: это смешало бы недообучение с уже наблюдаемой пере-коррекцией.

Вывод: сначала надо отделить полезность временной нелинейности от повторного
обучения простой калибровки G/E. Поэтому следующий рецепт начинает точно с LIN,
видит только те же восемь стандартизованных признаков и учит малый residual.

## 11. Следующий приоритетный рецепт: LIN + residual-GRU8

После диагностики отставания старого R от LIN пользователь выбрал один узкий
следующий рецепт. Он имеет приоритет перед широкой матрицей §4–§5; остальные
рецепты не получают разрешения автоматически.

- Контроль — уже зафиксированный `5+2 LIN`.
- Вход каждой из двух независимых моделей — только восемь значений
  `predicted q one-hot4 + clipped G2 + clipped selected E2`, стандартизованных
  точными fold-train scaler LIN. `raw112` запрещены.
- Архитектура — GRU `8→8`, один слой, scalar head, 441 параметр на цель.
  GRU инициализируется seed17, output head начинается точно с нуля.
- Target — `clip(y_k)-clip(LIN_k)`, итог — `clip(LIN_k+r_k,-2,2)`.
- Обучение — 3 фиксированные эпохи, AdamW и TBPTT-профиль исходного опыта;
  checkpoint только final epoch3, без подбора эпохи.
- Meta OOF использует прежние четыре folds и точные frozen LIN каждого fold.
  Основной контроль: candidate против LIN на одних held-out sequences/rows/mask.
- В уточнённой будущей ревизии финальная пара обучается на Meta2048 поверх
  frozen final LIN и оценивается на C768-D независимо от знака Meta-дельты.
  Meta-gate решает дальнейшее развитие, а не отменяет завершение сравнения.
  Это **повторное development-сравнение**, без независимости holdout.
- В общей таблице допустима строка только при совпадении Confirm membership,
  scorer, mask и exact LIN control; статус обязательно `development/reused`.

Исполняемая спецификация и SHA-привязки находятся в
[`configs/experiment_lin_residual_gru_v1.toml`](../../configs/experiment_lin_residual_gru_v1.toml).
На 02.11.2026 реализация подготовлена и закреплена только для synthetic/unit-
проверок. Freeze:
[`experiment_lin_residual_gru_v1.freeze.json`](../../configs/experiment_lin_residual_gru_v1.freeze.json),
SHA256 `fcb729974c304ad9b32e678c36ace09d042d3765ec971c1d1c4e315322b6689a`.
Leakage/reproducibility и validation verdict для этой стадии —
`PASS_WITH_RISKS`: статические bindings и synthetic-контракты проверены, но
до завершения текущего запуска качество и native parity не подтверждены.
Split/recipe/data access/run приняты пользователем; resource ceilings удалены
по отдельной команде. Confirm требует отдельного разрешения после Meta-result.

### 8.1. Фактическое выполнение LIN + residual-GRU8

- Первая Meta OOF-попытка `9f4bac5e8ccd44a5ac1b430ab3ef6c9d`
  завершила четыре folds и перешла из `oof.score` в `final_meta`. Такой переход
  в frozen-коде возможен только при `meta_gate.status=pass`.
- Старый resource guard остановил следующий этап по `ScaleBudgetExceeded`.
  Общая transaction cleanup удалила staging, поэтому точная OOF-метрика,
  predictions и fold-checkpoints не восстановимы. Gate-pass подтверждён
  SHA-цепочкой accounting, но численное OOF-значение не заявляется.
- Resume `final_meta_only` проверил prior run-id, порядок стадий, hash-chain и
  причину остановки, не повторяя OOF. Результат опубликован в
  `artifacts/runs/lin_residual_gru_20261102/meta`; manifest SHA256
  `b15fffa57a12ab8ca15b3ce94490baf935d1906a8ba87a2eda20bf52dc07c589`.
- Финальные checkpoints: `LINR0.pt` SHA256
  `23a4e512d0acaf8686fb84c2814333749a2c262ee0a355f3295f0a93e55580c3`,
  `LINR1.pt` SHA256
  `973e64c7fb3980d6ab23e1ab4dee0bde82eebe8116aeb6f6145e8c20f09be697`.
- Новые runtime ceilings отсутствуют; чужие workers фиксируются как telemetry и
  не блокируют параллельные исследования. Wall-time не используется как чистый
  benchmark при совместном использовании ресурсов.
- Fault-tolerance issue зафиксирован: будущие OOF и final fit должны
  публиковаться как две отдельные атомарные стадии, чтобы сбой final fit не мог
  удалить завершённый OOF evidence.
- Confirm768 не читался. Строка общей таблицы `model_results.md` допустима только
  после отдельного разрешения и оценки LIN и кандидата на том же Confirm768.

### 8.2. Task spec: сопоставимый C768-D для L08

- Режим: patch → validation; основная роль — experiment manager, reviewer —
  leakage/reproducibility, затем validation.
- Цель: один раз оценить frozen L08 и exact final 5+2 LIN на одинаковом ordered
  C768-D одним Global WP scorer и получить paired sequence bootstrap.
- Non-goals: refit, tuning, новый seed, новый split, Screen/valid/submission,
  изменение модели или контрольной prediction.
- Comparison binding: membership SHA
  `921bb02ac431fb88f04a73e0516b30cead6cb5a7b340b96eeb3033ea4618a420`,
  768 последовательностей, 15 283 968 scored rows, `need_prediction`, float32,
  clip `[-2,2]`, `abs(clipped target)`, pooled Global WP. Recomputed LIN обязан
  совпасть с ранее опубликованным prediction SHA
  `83e6228bb321f3cfb6847db354eb771b6c00ccc3d621b2c056d47c8efb336906`.
- Permissions: split/recipe/final weights completed; reused Confirm-scoring явно
  разрешён командой пользователя `го` 02.11.2026. Independent holdout claim —
  false; результат имеет статус `development/reused`.
- Resource policy: preflight/telemetry без runtime ceilings; чужие workers
  разрешены. Runtime не используется как чистый benchmark.
- Acceptance: immutable freeze/authorization, exact artifact/code/source SHA,
  identical rows/mask/scorer, exact LIN prediction SHA, candidate metrics,
  paired CI, atomic evidence publication и обновление единой таблицы по WP.

Фактический результат C768-D:

- evidence: `artifacts/runs/lin_residual_gru_20261102/comparable_confirm`,
  manifest SHA256
  `a8ea1dd9f4dc4542ec27833217fe2ac322ba3610035fac70863157adc8126183`;
- exact LIN prediction SHA совпал с прежним:
  `83e6228bb321f3cfb6847db354eb771b6c00ccc3d621b2c056d47c8efb336906`;
- L08: `t0=0.4062629317`, `t1=0.4264837353`, mean `0.4163733335`;
- LIN: `t0=0.4047260900`, `t1=0.4292021971`, mean `0.4169641435`;
- Δ L08−LIN: `t0=+0.0015368417`, `t1=−0.0027184618`,
  mean `−0.0005908100`; paired 95% CI mean
  `[−0.0025961380; +0.0012864629]`;
- относительно общего LightGBM+GRU17 контроля mean Δ `+0.0022162502`;
- вывод: небольшая temporal residual-GRU не улучшила сильный LIN; ухудшение
  также не подтверждено интервалом. Результат development/reused, без
  independent holdout claim и без tuning на Confirm.
- leakage/reproducibility: `PASS_WITH_RISKS` — membership/rows/mask/scorer и
  exact control SHA совпали, но Confirm повторно использован, native parity L08
  не проверялась, а точный Meta OOF score утрачен;
- validation: `PASS_WITH_RISKS` — artifact manifest и prediction/moments SHA
  проверены, WP независимо восстановлен из sequence moments побитово точно.

### 8.3. Отдельная диагностика ухудшения `t1` без tuning на Confirm

Граница анализа: C768-D используется только для post-hoc разложения уже
опубликованного результата. Ни один параметр, checkpoint, feature, seed или
следующий рецепт по C768-D не выбирается. Любой следующий кандидат сначала
фиксируется и выбирается только по Meta OOF; C768-D повторно не открывается как
источник решений.

Разложение сохранённых `candidate/control moments.npz` без повторного чтения
данных показало:

- для `t1` weighted covariance выросла с `0.3067074` до `0.3132257`
  (`+2.13%`), но weighted prediction SD вырос сильнее: с `0.5470127` до
  `0.5621990` (`+2.78%`); поэтому WP снизился с `0.4292022` до `0.4264837`;
- локальная sequence-correlation выросла на `58.6%` последовательностей,
  медианная локальная дельта `+0.001760`. Это только описательная диагностика,
  не замена pooled Global WP;
- в квартилях по суммарному target-весу `t1` pooled дельты равны
  `+0.002469`, `+0.002592`, `-0.001571`, `-0.011321`. Отрицательный общий
  результат сконцентрирован в наиболее весомом квартиле, а не распределён
  равномерно;
- у независимых голов final-fit weighted MSE монотонно снижался все три эпохи:
  `t0 1.384249 → 1.380134`, `t1 1.404198 → 1.398483`. Признака технического
  срыва обучения нет; более вероятен mismatch residual-MSE и корреляционной
  метрики: поправка повышает covariance, но чрезмерно расширяет prediction;
- paired CI для общей `t1`-дельты `[-0.006042; +0.000226]` включает ноль.
  Поэтому вывод диагностический: наблюдается нестабильность/over-dispersion,
  но доказанного систематического ухудшения ещё нет.

Для честной локализации был заранее зафиксирован точный replay прежнего
frozen Meta2048 OOF, потому что первая попытка удалила OOF predictions и
fold checkpoints. Replay не менял рецепт: те же четыре folds, exact fold LIN,
seed17, GRU8, три эпохи и scorer. До запуска были зафиксированы:

1. raw OOF residual и итоговые predictions для обеих целей;
2. pooled и per-fold `Δt0/Δt1`, covariance и prediction SD;
3. заранее заданные time buckets и target-weight buckets;
4. residual amplitude, clipping rate и знак поправки;
5. fold checkpoints, memberships, SHA и полный ledger.

Confirm не входил в replay или decision rule. Запуск был отдельно разрешён,
после технического прерывания продолжен из SHA-проверенных fold-checkpoints и
опубликован в
`artifacts/runs/lin_residual_gru_t1_diagnostic_20261102/meta_oof`; manifest
SHA256 `a7a561fdd029dfc6492538475d9198709f59276060ef02d98390e8b3b4887af4`.
`completion.json` подтверждает `confirm_read=false`, `screen_read=false`,
`diagnostic_only=true`, наличие полных OOF artifacts и завершённые 4 folds.

Точный Meta2048 OOF результат:

- LIN: `t0=0.4256385314`, `t1=0.4241299366`, mean `0.4248842340`;
- L08: `t0=0.4283611668`, `t1=0.4256842347`, mean `0.4270227008`;
- Δ L08−LIN: `t0=+0.0027226355`, `t1=+0.0015542981`,
  mean `+0.0021384668`; frozen Meta-gate пройден;
- `t1` улучшился во всех четырёх folds: от `+0.000794` до `+0.002558`.
  Следовательно, общего отставания `t1` от LIN на Meta нет; есть более слабый
  и менее устойчивый выигрыш, чем у `t0`;
- pooled `t1` covariance выросла на `1.33%`, prediction SD — на `0.96%`,
  поэтому WP вырос. Для `t0` изменения сильнее: covariance `+8.74%`,
  prediction SD `+8.05%`;
- слабое место воспроизвелось без Confirm: в верхнем квартиле по `t1`
  target-weight Δ=`−0.002502`, а для predicted route 0 Δ=`−0.001315`.
  В этих срезах prediction SD растёт быстрее covariance — тот же механизм,
  который post-hoc наблюдался на C768-D;
- по времени `t1`-выигрыш убывает: `+0.003667` на шагах 99–1023,
  `+0.001920` на 1024–4095 и `+0.001327` после 4096;
- RMS поправки `t1=0.08205` против `t0=0.13728`; это не глобально слишком
  большая `t1`-поправка. Проблема локальна и зависит от распределения:
  high-weight/route0 участки получают лишнее расширение variance.

Итог без tuning на Confirm: ухудшение `t1` на C768-D не является общим срывом
обучения. Это distribution-sensitive over-dispersion: aggregate Meta остаётся
положительным, но наиболее весомый квартиль и route0 уже отрицательны. Следующий
рецепт можно фиксировать только по Meta и training-only статистикам; прямое
gating по target-weight невозможно на inference, поэтому допустимая гипотеза —
training-only variance calibration/regularization `t1`, а не параметр,
подобранный по C768-D.

## 9. Ссылки на параметры

- [LightGBM Parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html):
  значения L взяты из существующего pilot-рецепта, overrides CPU threads,
  фиксированный checkpoint, loader и pool указаны явно.
- [CatBoost common parameters](https://catboost.ai/docs/en/references/training-parameters/common):
  профиль C — новый фиксированный рецепт; его качество не проверено.
- [CatBoost file quantization](https://catboost.ai/docs/en/concepts/python-reference_utils_quantize):
  bounded file loading и ограничения used_ram_limit; интеграция ещё не проверена.
- [CatBoost 1.2.10](https://pypi.org/project/catboost/1.2.10/):
  установленный pin; training/quantization этой правкой не проверялись.

## 12. Обязательный общий протокол сравнения и единая таблица

> **Раздел 12 ниже сохранён только как история старого C768-D-протокола и не
> разрешает его scoring.** Действующий binding задан в §0: U512, единственный
> контроль LightGBM + GRU17 50/50, полный запрет пересечения U512 с
> Fit/Meta/Tune. Refit нужен только ветвям с таким пересечением; U512 scoring
> чистых готовых моделей разрешён текущей командой.

### 12.1. Два неизменных якоря и C768-D

По текущему поручению каждый новый опыт заранее регистрируется в единой
таблице [model_results.md](../model_results.md), включая L08, no-E контроли,
комбинации и отрицательные/незавершённые исходы. Число из Meta нельзя выдавать
за оценку на общем benchmark. До scoring вместо WP стоит «—», не 0.

| Поле общего benchmark | Фиксация |
|---|---|
| cohort_id | C768-D: ordered wave2 Confirm768, уже использованный development |
| source membership | memberships.confirm из configs/research_wave2_split.json; SHA файла 20ba61747365f63594498f6a6e015538307a939f29b9ad96892b8f70070703e4 |
| ordered-membership SHA | 921bb02ac431fb88f04a73e0516b30cead6cb5a7b340b96eeb3033ea4618a420 |
| Объём | 768 полных sequences, по 20000 строк; 15283968 scored rows |
| mask / metric | need_prediction; float32 до clip[-2,2], abs(clipped target), float64 pooled moments, mean двух WP |
| Основной якорь | Exact saved P3 LightGBM X1 + GRU17 50/50 из comparable_confirm_v4; опубликованный mean 0.414157 |
| Предыдущий 5+2-кандидат | Exact final 5+2 LIN из того же прогона; опубликованный mean 0.416964 |
| Исходный comparison protocol SHA | 996cf5239f9e6cfa8597c95460e58f1e17b7410d722f441998a2fb93d48d6661 |
| Интерпретация | development/reused; не независимое подтверждение |

Числа якорей здесь только округлённые ориентиры из отчёта. Для дельт/CI
используются сохранённые неокруглённые values и sequence-moments/predictions,
с проверкой их SHA. Их scoring не повторяется только ради новой строки.
Существующий research_scale_compare поддерживает один парный опыт: его
bindings можно переиспользовать, но это не готовый runner всех новых ID.

Якоря нельзя переобучать, менять их scaler, tree counts, alpha или dtype и
продолжать называть прежним контролем. P3 сохраняет собственные Fit2048 scaler,
новые G/E — Base6144 scaler; унификация оценки не означает подмену preprocessing.
A12L-S4 — дополнительный контроль семейства, не замена опубликованного P3.
При смене binary/runtime численная приёмка проверяет frozen predictions.

### 12.2. Запись каждого опыта

Перед запуском protocol фиксирует recipe_id/seed, Base/Meta/folds/source SHA,
все preprocessing/target/loss masks (full/S4), checkpoint policy, gate classifier,
G/E/R/weights/control hashes, точный cohort_id, scorer/mask/target SHA,
число rows и streams/reset/clip semantics. Eval IDs не попадают в fit,
scaler/quantization, выбор checkpoint, classifier, подбор beta/temperature.

В общей таблице для C768-D у каждого результата: t0, t1, mean, delta к
сохранённому P3 и delta к exact LIN. Статус содержит seed, development/reused,
gate, CI и evidence link; стоимость/память/runtime и полные bindings лежат
в связанном result JSON. Разница training size или S4/full обозначается в
recipe: одинаковая оценка позволяет сравнить полные pipelines, но сама по
себе не доказывает чистый эффект архитектуры. Для него остаются matched controls.

Основной результат шага сопоставляется и с общими якорями, и с заранее
выбранным непосредственным предшественником: A02 с A00, A07 с A06,
A11 с A09S, A12 с A11, C с обоими компонентами, L08 с LIN.
Дельта к предыдущему варианту и парный bootstrap фиксируются в JSON;
сравнение произвольных чисел из разных cohorts запрещено.

Исторические P3 Confirm/P2 Compare/P1 Compare остаются в той же таблице
с собственными cohort labels. Они не участвуют в сортировке/дельтах C768-D.
Перенос старого рецепта на другие Fit или повторное обучение — новая строка,
а не перезапись исторической оценки.

### 12.3. Когда появляется сопоставимое число

- Все A/C/T/L08 получают одинаковый C768-D contract до начала работы.
  Публикуются и отрицательные общие benchmark-результаты; удачные строки
  не отбираются отдельно для таблицы.
- Каждый начатый обязательный новый рецепт доводится до успешного fit,
  final Meta-fit, проверенных predictions, полного C768-D и записи в таблице.
  Отрицательная Meta-дельта не отменяет этот цикл. Исторические решения A00
  сохраняются; A00R-B отдельно достраивает его benchmark. Для L08 перед fit
  переиздаётся прежняя условная спецификация по новому правилу §11.
- B17fit — будущая стадия финальных Meta-fit всех обязательных новых рецептов,
  независимо от Meta-качества. Верхняя квота: до 64 single-head GRU-R и 24
  tree-R, плюс LIN; набор фиксируется до fit, совпадающие artifacts
  переиспользуются. A00R-B/A04/A05F используют одну пару final R-STD.
- B17native проверяет каждый frozen pipeline до общего CPU scoring.
  B17score выполняет ровно один заранее разрешённый C768-D проход каждого
  допущенного ID и его новых matched controls. Строки по частичному набору
  sequences не публикуются как полный C768-D.
- Кандидаты на C/T фиксируются по Meta-правилам до просмотра их benchmark.
  Два финалиста выбираются после общей development-сводки; F19 повторяет
  уже выбранные рецепты без нового tuning. B19score публикует их seed19
  на том же C768-D, с тем же главным якорем P3-GRU17.
- L08 сохраняет численные параметры и caps своего config; Meta-gate остаётся
  критерием развития. Полный C768-D обязателен и при худшем Meta WP, после
  обновления соответствующего config/runner/freeze. Сейчас они не меняются.
- Повторное использование C768-D делает итог адаптивным development.
  Новый независимый Fconfirm требует другого явно принятого набора и
  отдельного разрешения. Он не отменяется, но сейчас заблокирован.

B17/B19 бюджеты — envelope полного охвата. Reuse и невыбранные условные
комбинации оставляют квоту неиспользованной, не открывая другую модель.
Пустой WP у начатого опыта означает временно незавершённую работу, а не
допустимую замену запланированного benchmark техническим отчётом.

### 12.4. Техническое восстановление и критерий завершения

Технический статус и качество — две разные оси. Рабочие состояния:
planned → running → recovering → running → completed.
Completed требует всех предусмотренных fit/OOF/final-fit, проверок,
полного C768-D с matched controls, записи WP/дельт/CI в общей таблице и
закрытого evidence/ledger. Качество completed-опыта может быть хуже контроля.

При ошибке выясняется причина, выполняется исправление, проверяется затронутый
контракт и продолжается только незавершённый этап. Корректные готовые artifacts
сохраняются и переиспользуются по SHA. Resume допустим из проверенного состояния
с optimizer/RNG/order/cursor; если его нет, текущий незавершённый fit повторяется
с исходной initialization/seed и тем же рецептом. Предыдущий расход остаётся
в общем ledger. Число технических попыток отдельно не ограничивается, но H
и защищённый бюджет закрытия не превышаются. Изменённый код получает revision/SHA
и review затронутого контракта; ошибка не маскируется старым freeze.
Исправления и технические повторы внутри уже разрешённых рецепта и бюджета
не требуют согласования каждого старта. Отдельное решение нужно для изменения
научного рецепта, данных или утверждённого лимита, а не для обычного восстановления.

Нельзя менять scientific loss, epochs, seed, data membership, batch, scaler,
dtype или модель ради устранения сбоя без отдельного решения по рецепту.
Если продолжение невозможно в H или требует такого изменения, статус —
незавершён/ожидает решения с конкретной причиной, а не «эксперимент завершён».
Ни ошибка, ни nonfinite/невалидный scorer не объявляются плохим WP модели.
Текущая команда уточняет порядок работы, обучение по-прежнему не запускается.

## 13. Анализ оптимизаций v1 и применение в v2

Scope чтения разрешён текущей командой: только код/документация проекта
C:/Users/Ilya/PycharmProjects/Alpha-Connectome-ML-Competition.
Его веса, predictions, datasets и build-кеши не импортировались; старые скрипты
не запускались, файлы не менялись/не удалялись. Вывод ниже — L0 по коду и
описаниям, не измерение ускорения/RSS в v2. Политика GPU-fit из v1 не переносится
на фиксированные CPU-рецепты L/C этой программы.

### 13.1. Приёмы, применимость и приоритет

| Приём / источник v1 | Что наблюдается в v2 | Применение и ожидаемая польза | Приоритет и gate |
|---|---|---|---|
| Один C++ buffer-callback: [native_runtime.py](../../../Alpha-Connectome-ML-Competition/src/alpha_connectome/native_runtime.py), [submission.md](../../../Alpha-Connectome-ML-Competition/docs/submission.md) | GRU уже native, но Pipeline/scale routing/R/features/mix частично оркестрируются Python/NumPy | Один opaque context: raw cast, X0/X1, gate, G/selected E, R/LIN, mix/clip/reset; переиспользуемые buffers, models загружаются один раз. Потенциал CPU и RSS высокий, конкретная величина не измерена | O1, полный callback/ABI/None/warmup parity |
| SIMD packing и ordered GRU: [gru_inference_cell.h](../../../Alpha-Connectome-ML-Competition/src/alpha_connectome/gru_inference_cell.h) | native_gru.cpp уже AVX2, SIMD по output channels и транспонированные weights | Расширить одно ядро на H8/H32/H64/H96, I8/112/120/448, 1/2 слоя и 1/2 выхода; для H8 нужен собственный малый kernel. Общий preprocessing только при одинаковых bytes scaler, независимый state каждой модели | O1; «добавить AVX2» само по себе не новая оптимизация |
| Compiled numeric forest блоками 16: [compiled_forest.py](../../../Alpha-Connectome-ML-Competition/src/alpha_connectome/compiled_forest.py) | FastLGB уже использует SingleRowFast C API, но evaluator остаётся generic LightGBM | Специализированный C++ по frozen model, exact float32 split cut, double leaves/ordered sum; применим G/E и R-LGB с width448/120 | O1; threshold-edge/native/native acceptance, без обещания конкретного speedup |
| Компактный CatBoost C++ export: [catboost_t168_native.py](../../../Alpha-Connectome-ML-Competition/src/alpha_connectome/catboost_t168_native.py) | CPU CatBoost только установлен, adapter ещё отсутствует | Native numeric evaluator без pandas/Torch/LightGBM в callback; восстановить точные border/leaf/scale/bias constants, проверить API нового exporter | O1; исходные CBM сохраняются, unsupported graph отклоняется |
| Точный cache сумм первого входного слоя после 22/33 одинаковых float32: тот же GRU header | Такого cache в v2 нет | Небольшой per-model cache только совпадающих prefix sums, recurrent часть всегда считается. Для I120/448 нужен собственный допустимый вариант, исходный v1 cache ограничен I112 | O2; bitwise outputs/state, cache reset и full-callback ABBA; hit-rate пока неизвестен |
| Guarded SIMD exp/tanh, fallback libm: тот же header | В v2 scalar exp(float)/tanh(float), другая арифметика | Возможен отдельный точный fast path после retarget к исходным expf/tanhf v2; не обычная замена активации полиномом | O2, повышенный риск; неопределённое округление идёт в исходный math path |
| Fortran-order mapped CatBoost: [catboost_t168_fit2048.py](../../../Alpha-Connectome-ML-Competition/src/alpha_connectome/catboost_t168_fit2048.py) | Прежний план предполагал TSV, Pool-код v2 ещё не реализован | F-order float32 .npy, bounded conversion, CPU quantization и release только после всех consumers. X1-S4 raw≈51.1 GiB вместо TSV≈206 GiB, R fold≈13.7 вместо≈56.5 | O1; это расчёт места по shape, zero-copy/RSS ещё не доказаны |
| Общие .npy caches/mmap: [lightgbm_training.py](../../../Alpha-Connectome-ML-Competition/src/alpha_connectome/lightgbm_training.py) | Row-group reader и memmap predictions уже есть; Meta многократно собирается | Один immutable raw112 Meta cache при необходимости (≈17.1 GiB), z120 собирается по batch; общие G/E predictions, no-E/prob/half — views, без полного z120 на каждый рецепт | O1; cache по data/scaler/membership/mask/layout SHA, learned borders только fold-train |
| Content-addressed build cache/PGO: compiled_forest.py + native_runtime.py | Есть manifest GRU, нет общего registry всех будущих adapters | Key включает model SHA, representation/feature order/scaler, trees, generator/core/adapter ABI, compiler/flags/platform/CPU ISA. PGO только на frozen target-free Base traces | O1 cache, O2 PGO; новая запись — bounded acceptance, затем reuse без пересборки/score |
| Lifecycle/checkpoints: [quickstart.md](../../../Alpha-Connectome-ML-Competition/docs/quickstart.md) | Evidence A00 уже сохранён; будущие ветви не должны дублировать raw/ancestors | Сохранять initial/final/referenced/recovery по protocol; runtime-export без optimizer, исходный training checkpoint с optimizer остаётся. Удалять только разрешённый owned scratch после consumers | Pclose; сейчас никакой очистки нет |

### 13.2. Почему нельзя просто скопировать старое ядро

В v1 reset/update affine может начинаться с суммы двух bias, затем складывать
input/recurrent contributions. В v2 gi и gh накапливаются отдельно, затем
складываются. Exp(double)→float в v1 и exp(float) в v2 тоже не тождественны
побитово. Поэтому механическая замена header может изменить frozen predictions,
хотя формула GRU на бумаге совпадает. Переносятся приёмы packing/buffer/cache,
с сохранением **арифметического DAG v2**, а не весь private kernel.

Для чистой оптимизации уже принятого native path нужны bitwise float32
outputs и states к frozen native reference, включая threshold edges, прогрев,
reset, need_prediction=false, full/chunk/row. Допуск Torch/native при первом
добавлении новой архитектуры — иной gate; им нельзя прикрыть regression
существующего runtime. Fast-math/FMA/FP16/int8 не включаются как бесплатное
ускорение: изменение численной модели требует нового рецепта и качества.

Общий код ядра не означает общий learned recurrent state. A06/A07 — отдельные
архитектурные гипотезы с новыми fit. В точном ускорении G/E/R состояния не
сливаются. G/E predictions, используемые R-state, вычисляются и на строках
без внешнего ответа; оптимизация None не должна их обнулить.

### 13.3. Что в v1 не дало устойчивого выигрыша

Документация [timeout-прохода](../../../Alpha-Connectome-ML-Competition/docs/working_plans/submission23v2_timeout_fix_20261027.md)
сохраняет отрицательные результаты: cache forest leaf/path примерно удвоил
время, interval coding по умолчанию выключен, общий машинный код H96 ухудшил
callback при включённом cache, huge pages/arena не помогли. Prefix-cache дал
локальный сигнал, но отдельная kernel-скорость не предсказала общий callback.
Это сообщения v1, не повторённые измерения в v2.

Поэтому не включать эти варианты по наличию старого кода. Сначала качество
модели, затем один изолированный runtime-кандидат и парный callback benchmark:
4 зафиксированных development sequences, одинаковый workload/weights/masks,
1 CPU, 7 ABBA/BAAB-пар, startup отдельно, p50/p95/p99/CPU/RSS и output SHA.
Без целевого Linux/платформенного замера не обещать уложиться в их лимит.

### 13.4. RAM/disk и замороженные результаты

Предпочтительны выделенные один раз buffers/weights, bounded row groups,
float32 binary .npy без object/pickle, readonly mmap и один живой Pool.
Mmap не ограничивает working set; копирование Pool/advanced indexing и page
residency проверяются отдельно. Полный DataFrame и конкатенация всех Parquet
не нужны. Lossless compression у холодных небольших metadata/weights допустима,
горячий mmap-cache должен оставаться mmap-совместимым.

Не менять существующие evidence, frozen prediction bytes и правила сохранения
optimizer ради экономии. Дедупликация и lifecycle применяются к новым owned
outputs: один SHA-объект/несколько ссылок, реестр consumers, bounded recovery,
проверка ссылок перед удалением. Старые build cache/PGO не считаются принятыми
для v2 даже при похожем имени. Готовый benchmark-result численно переиспользуется,
если изменился лишь доказанно побитовый runtime, без нового адаптивного выбора.

Дополнительные первичные справки:
[CatBoost Pool](https://catboost.ai/docs/en/concepts/python-reference_pool)
описывает быстрый float32 numeric input; F-order/mmap конкретно проверяется в v2.
[GCC FP options](https://gcc.gnu.org/onlinedocs/gcc/Optimize-Options.html)
описывают запрет contraction и эффекты fast-math. Это не измерения нашей сборки.

## 14. Две параллельные сессии: A06/A07 и residual LightGBM

**Актуальное уточнение пользователя 2026-11-02:** «Убери блокировку по чужим
Python-процессам и запускай A06/A07 и residual LightGBM параллельно. Текущий
запуск не прерывай; готовые OOF, веса и метрики сохраняй независимо от следующих
стадий». Это заменяет ниже историческое ожидание выхода legacy/unknown Python:
наличие таких PID — только telemetry, не запрет старта. Сохраняются фактические
проверки доступной RAM/VRAM/disk и reservations новых workers, scientific
freeze и раздельные immutable checkpoints каждой завершённой стадии.
Текущий процесс не меняется/не перезапускается. При сбое следующей стадии
готовые fits/OOF/метрики не удаляются и не вычисляются заново; новые runner
проверяют это synthetic failure-injection перед длительным fit.

### 14.1. Task spec и полномочия

Команда пользователя 2026-11-02: «Подготовь допуск параллельных workers и
создай две сессии: A06/A07 и residual LightGBM. Текущий запуск не прерывай,
задай общие лимиты ресурсов. Все эксперименты доводи до конца, результаты
добавляй в docs/model_results.md».

Режим: patch/validation, основная роль experiment_manager; отдельная проверка
leakage/reproducibility перед freeze и validation по фактическим командам.
Цель — общий admission и две законченные исследовательские ветви. Пользователь
поручил установить численные лимиты и выполнить выбранные рецепты с проверками;
это делегирование выбора бюджета, а не утверждение о принятии ещё не созданного SHA.
Recipe/split принимаются по ссылке на §2–4: seed17, исходные Base6144/Meta2048,
четыре исходных fold и C768-D. Будущий SHA фиксируется перед fit; fit разрешён
только после точного freeze, положительного review и resource admission.
Screen, новый независимый Confirm, другие направления, seed19 и ZIP не открыты.

SHARED-сессия выполняет A06, A07 и необходимый A01-контроль без E; готовый
SHA-совместимый A01 переиспользует. LightGBM-сессия выполняет A10L и A10L-NOE.
Обе включают final fit, native parity и полный общий development benchmark
C768-D (§12), даже при отрицательном Meta-gate. Это конечный scope двух сессий,
а не разрешение на всю матрицу §6 или комбинации C/T/MIX. Технические ошибки
исправляются с продолжением того же опыта, успешные артефакты сохраняются;
расход попыток суммируется. В текущем AGENTS.md по отдельной команде пользователя
убрана обязательная установка лимитов времени. Для этих двух новых сессий
`enforce_time_budgets=false`: E/H времени остаются плановыми ориентирами и
учётом, не вызывают остановку fit и не требуют продления ради завершения.
Действуют явно порученные здесь ограничения одновременной ёмкости ресурсов.

CPU/GPU/wall значения таблицы ниже не являются runtime timeout. Это уточнение
имеет приоритет над ранним текстом задания новых сессий о жёстком H. Смена
scope/seed/данных/рецепта по-прежнему не разрешена техническим восстановлением.

Canonical numeric contract: `configs/parallel_workers_v1.json`. Он заменяет
запрет параллельных workers в §6.1 только для этих новых сессий. Бюджет и
загруженный guard текущего L08 остаются прежними. Его source/config/freeze/
authorization и каталог запуска не изменяются этой подготовкой.

### 14.2. Общие лимиты и порядок допуска

| Ресурс | Общий предел новых workers | SHARED | Residual LightGBM |
|---|---:|---:|---:|
| Workers | 2, максимум один CUDA | 1 | 1, CPU-only |
| CPU-потоки | 12 | 4 | 8 |
| RAM процесса и его дочерних процессов | 32 GiB | 16 GiB | 16 GiB |
| VRAM | 12 GiB; минимум 2 GiB свободно на устройстве | 12 GiB | 0 |
| Owned disk новых сессий | 96 GiB; минимум 32 GiB свободно на C: | 32 GiB | 48 GiB |

До admission оставляют не меньше 8 GiB доступной RAM сверх ещё не занятой
части действующих reservations. Старые readonly evidence не дублируются и
не входят в новый owned disk, но их место уже учтено системной disk telemetry.
Retained outputs новых ветвей продолжают входить в disk cap после выхода worker.
16 GiB для LGB — ограничение нового bounded Sequence-loader, а не утверждение,
что прежний профиль R/48 GiB уже укладывается в него. Снижение числа строк,
деревьев, признаков, batch, эпох или точности ради лимита запрещено.
При нехватке ресурсов новый worker ждёт, работающий не вытесняется.

В памяти уже работающего L08 остаётся старое правило «любой другой Python —
foreign worker». Поэтому до его естественного завершения новые сессии только
читают и готовят отдельные файлы через shell; не запускают Python, pytest,
pip, fit или data admission. Root готовит общий модуль, gate и tests без Python.
PowerShell gate проверяет системные PID до старта интерпретатора. Пустой
sandbox-local `Get-Process` не доказывает выход: gate требует host-visible CIM,
при запрете возвращает telemetry_unavailable. Read-only shell gate и реальные
workers запускаются с host process visibility. Для coordinator synthetic checks
предусмотрен `-ValidationProbe`, который не разрешает fit. Команда:
`powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File
scripts/parallel_worker_gate.ps1` (ExecutionPolicy только этого shell-процесса).
Exit 75 означает ждать без Python, 74 — исправить видимость телеметрии.
После старта Python всё равно получает атомарную lease. При гонке старта двух
ещё незарегистрированных интерпретаторов процесс выходит без fit и повторяет
admission с задержкой, не прерывая допущенного worker. Нельзя
переименовывать Python, инжектировать код или обходить legacy guard. Его
не прерывают и не перезапускают ради concurrency. Ожидание допуска не расходует
научный fit-бюджет; вычислительное wall начинается после admission.

После выхода legacy worker root выполняет synthetic checks и включает policy.
Один GPU worker SHARED и один CPU worker LGB получают атомарные reservations.
Реестр сверяет PID вместе со временем создания, учитывает дочерние процессы,
проверяет RAM/disk/VRAM и CPU/wall/GPU-proxy на границах chunk/stage. Живой PID
не снимается по одному лишь просроченному heartbeat; неизвестный Python и
неполная телеметрия закрывают новый admission. Resource lease не заменяет
проверку scientific freeze/authorization. Лимиты cooperative; наличие config
не является доказательством жёсткого OS enforcement или достаточной скорости.

### 14.3. Плановый расход двух сессий целиком, без остановки по времени

Единицы — §6.1. E/H и резервы ниже сохраняют плановый запас на дорогой fit
и завершение; они не ограничивают длительность и не резервируют wall-очередь.
Все повторы входят в учёт той же строки. Источник секунд — JSON.

| Сессия / стадия | E GPU / CPU / wall, ч | H GPU / CPU / wall, ч | Recovery reserve GPU / CPU, ч |
|---|---|---|---|
| SHARED: preparation | 0 / 8 / 12 | 0 / 18 / 24 | 0 / 4 |
| SHARED: A01 control | 2 / 4 / 5 | 4 / 10 / 10 | 1 / 2 |
| SHARED: A06 | 3 / 6 / 8 | 6 / 14 / 16 | 1.5 / 6 |
| SHARED: A07 | 4 / 8 / 10 | 8 / 18 / 20 | 2 / 6 |
| SHARED: final A01/A06/A07 и LIN | 3 / 12 / 6 | 6 / 26 / 12 | 1.5 / 9 |
| SHARED: native/benchmark/publication | 1 / 24 / 24 | 2 / 50 / 48 | 1 / 20 |
| LGB: preparation | 0 / 8 / 12 | 0 / 18 / 24 | 0 / 4 |
| LGB: A10L full/no-E OOF | 0 / 48 / 10 | 0 / 100 / 20 | 0 / 24 |
| LGB: final full/no-E | 0 / 16 / 8 | 0 / 50 / 16 | 0 / 16 |
| LGB: native/benchmark/publication | 0 / 24 / 24 | 0 / 50 / 48 | 0 / 24 |
| Всего, суммы worker-wall | 13 / 158 / 119 | 26 / 354 / 238 | 7 / 115 |

Это плановые ориентиры, не runtime-потолки и не измеренный прогноз. GPU-время — wall
резервирования GPU worker, не utilization. Worker-wall суммируется даже при
параллельном выполнении; очередь вне admission не включается. Квоты выделены
из уже описанных слотов программы, не складываются с ними второй раз и не
переносятся на новые опыты при reuse. Резервы подготовки/scoring учитывают
полный обязательный конец опыта, а не только OOF-fit. Суммарно защищено 10
CPU-ч на завершение десяти стадий, помимо recovery reserve.

### 14.4. Владение файлами, интеграция и критерий завершения

Root владеет `research_parallel.py`, `parallel_worker_gate.ps1`,
`parallel_workers_v1.json`, `test_research_parallel.py` и этим разделом.
SHARED владеет новым `research_shared.py`, `prepare_shared.py`, своими config/
freeze/authorization/tests и изменениями единого native GRU после выхода L08.
LGB владеет новым `research_lgb_residual.py`, `prepare_lgb_residual.py` и своими
config/freeze/authorization/tests; не меняет общие neural/resource/native файлы.
Новые orchestrators нужны потому, что существующий runner фиксирует исходные
G/E/R и не поддерживает ни SHARED-heads/adapters, ни LGB residual; metric,
features, epoch-order, loader primitives и единое GRU-ядро переиспользуются.
Прочие текущие файлы, `.idea/`, старый проект и старые runs не изменяются.

Новые evidence roots: `artifacts/runs/shared_a06_a07_20261102` и
`artifacts/runs/residual_lgb_a10l_20261102`; до допуска fit их не создают.
Coordination state в `artifacts/coordination/parallel_workers_v1` не является
evidence set и не даёт доступа к данным. Удаление только собственных temporary
spools после закрытия всех consumers; final weights/predictions/метрики/SHA/
ledger сохраняются. Общие зависимости читаются по SHA, не перезаписываются.

Обе сессии обновляют только свои регистрации в `docs/model_results.md` под
общим document lock: перечитывают свежую таблицу под lock, проверяют binding,
публикуют реальные WP t0/t1/mean, Δ к P3 и LIN, matched-control CI, стоимость
и ссылку на собственный result JSON. Чужие строки и сортировка исторических
cohorts сохраняются. Root не подставляет Meta-score или выдуманные результаты.
Конец задачи — валидные OOF/final/native/C768-D evidence и опубликованная строка
для каждого обязательного варианта; crash/retry/очередь не являются концом.

Допуск подготовлен и проверен 2026-11-02: `python -m pytest
tests/test_research_parallel.py -q` — **18 passed in 1.17s**. Проверены реальные
конкурирующие процессы и document lock, запрет legacy/unknown Python, PID reuse,
невытеснение живого PID по heartbeat, накопление расходов после неудачи,
восстановление между append-only journal и state mirror, отсутствие остановки
по CPU/GPU/wall времени, отсутствие тяжёлых probe/fsync в каждом chunk и
Windows Job accounting завершившихся дочерних процессов. Это resource/synthetic
evidence, не качество, полнота датасета, скорость моделей или разрешение на
обход scientific freeze. Статический review: leakage PASS_WITH_RISKS,
validation PASS_WITH_RISKS в указанном scope, agent-pack уровень L0.

Host-visible smoke probe без чтения данных и CUDA allocation: 20 logical CPU,
43.42 GiB доступной RAM, 14.22 GiB свободной VRAM, 144.04 GiB свободного disk.
Защищённые PID 26828/32328 вышли сами: старый L08 был остановлен собственным
ScaleBudgetExceeded, не новыми workers. Его сессия отдельно готовит техническое
продолжение. Root не менял его source/config/freeze/authorization или evidence.
Значения host probe — снимок до новых fits, ёмкость каждого рецепта проверяется
его фактическим admission и наблюдением в предусмотренном fit.

По повторной команде пользователя «запускай параллельные сессии» policy
включается после этих проверок. Созданы SHARED thread
`01a199db-8379-7763-b184-8b90f34a2d3a` и residual LGB thread
`01a199db-8de8-7e93-a13e-97c84b947ec6`. Они самостоятельно выполняют свои
synthetic checks/freeze/review и всю разрешённую цепочку до C768-D/таблицы.
Если старый L08 возобновится с legacy single-worker guard, конфликт admission
устраняется до его следующего fit; работающий процесс не инжектируется и не
останавливается. Очередь или несовместимый preflight не считаются результатом.

## 15. Post-A16: совместная проверка трёх замороженных кандидатов

Команда пользователя от 2026-11-05 разрешает изменить исследовательский
workflow и документацию. Этот раздел задаёт порядок будущего отбора, но сам по
себе не разрешает fit, Meta/U512 scoring, полный valid, сборку ZIP или отправку
на платформу. Текущие A12L, A11C/A12C и A15 не прерываются и не меняют свои
замороженные рецепты.

Для §15 действует текущий контроль из `AGENTS.md` и `docs/model_results.md` —
A14-ENS: BLEND-RAW. Исторический LightGBM + GRU17 из §0 сохраняется как прежний
контроль датированного плана и не используется для новых delta этого workflow.

### 15.1. Цель и кандидаты

Цель — проверить небольшое заранее объявленное семейство продолжений A16, не
подбирая состав или веса по U512. Рабочие обозначения K1–K3 не являются новыми
ID моделей и заменяются постоянными ID только при создании точных freeze.

| Кандидат | Формула и источник |
|---|---|
| K1 | A14 с target-wise весами A10C/A10L/LIN, условными по causal predicted-scale route; точный источник — принятый лидер `experiment_a14_scale_blend_v1` |
| K2 | convex target-wise blend замороженного K1 и A11L-LIN; веса выбираются только на exact Meta2048 OOF |
| K3 | convex target-wise blend K1, A11L-LIN и ровно одного нового источника из фиксированного пула A12L, A12L-LIN, A11C, A11C-LIN, A12C, A12C-LIN; источник и веса выбираются только на exact Meta2048 OOF |

K1 обязан сначала пройти собственный frozen Meta acceptance. Если K1 отклонён,
K2 и K3 в этом workflow не создаются: исходный A14 или текущий A16 не
подставляются задним числом. K3 допускается только после полного evidence
источника: frozen recipe, final weights, честные Meta OOF predictions, native
parity и нулевое пересечение Fit/Meta/Tune с U512. Пул третьего источника
зафиксирован таблицей выше; отсутствующий или отклонённый элемент помечается
недоступным и не заменяется новым вариантом. U512 не участвует в выборе
источника.

### 15.2. Внутренний отбор и единый freeze

1. K1 использует уже заданный nested four-fold протокол conditional A14.
2. Для K2 и K3 веса подбираются отдельно для `t0` и `t1` на тех же ordered
   Meta2048 и четырёх folds. Base-модели и источники внутри folds не
   переобучаются; используются только сохранённые OOF predictions.
3. Выбор третьего источника для K3 максимизирует добавочную cross-fitted mean WP
   относительно K2. Exact tie разрешается в пользу меньшего runtime, затем
   меньшего числа параметров, затем лексикографического постоянного ID.
4. До открытия U512 одновременно замораживаются три независимых formula/config,
   source prediction SHA, веса, scorer, mask, dtype, clipping, memberships,
   текущий A14 control artifact и текущий A16 reference artifact.
5. Любое отсутствие source SHA, несовпадение порядка строк/folds или изменение
   источника после freeze даёт `HOLD`; техническая ошибка не открывает новые
   веса, компоненты, folds или кандидатов.

### 15.3. Однократная U512-транзакция

После отдельного разрешения K1–K3 оцениваются в одной evidence-транзакции на
exact ordered U512: 512 полных последовательностей, 10 240 000 processed rows,
10 189 312 scored rows и membership SHA
`f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d`.

- Все три используют один canonical pooled Global WP, `need_prediction`,
  `float32`, clipping `[-2,2]` и вес `abs(clipped target)`.
- Компонентные U512 predictions вычисляются или читаются один раз и связываются
  SHA; смеси считаются потоково без повторного fit.
- Публикуются K1, K2 и K3, включая отрицательные результаты. Нельзя оставить в
  таблице только победителя.
- Победитель — максимальный exact mean WP. Exact tie разрешается меньшим
  числом ненулевых компонент, затем порядком K1, K2, K3.
- После просмотра U512 нельзя менять веса, третий источник, route policy или
  формулу. Любая новая гипотеза получает новый freeze и не входит в эту
  транзакцию.

U512 уже является reused development benchmark. Выбор лучшего из трёх сохраняет
численную сопоставимость, но не даёт независимого подтверждения и должен быть
так помечен в `docs/model_results.md` и `docs/research_report.md`.

### 15.4. Стоимость, runtime и выпуск

Этот workflow не разрешает новые model fits: он использует завершённые модели и
сохранённые Meta/U512 predictions. Подбор смесей и scoring выполняются CPU-only
потоковым чтением; нельзя материализовать дубликаты всех источников в RAM.
Фактические CPU/RAM/disk расходы записываются в единый ledger будущего evidence
set, без выдуманного wall-time лимита.

Исследовательские ZIP для всех трёх не собираются. После U512 только победитель
может получить отдельный submission freeze, runtime implementation, synthetic и
real-data parity. Полный valid и платформенная отправка требуют отдельных
разрешений. Проигравшие сохраняют predictions, metrics, moments и provenance,
но не расходуют полный valid примерно по одному callback на каждую модель.

### 15.5. Gate перед реализацией

До создания K1–K3 config требуются:

1. завершённый и принятый K1 Meta-result;
2. завершённые A12L/A11C/A12C либо формально закрытые ветви с заранее
   определённым допустимым пулом третьего источника;
3. отдельный leakage/reproducibility review exact Meta folds и U512 exclusion;
4. отдельный validation review implementation и publication transaction;
5. новый resource preflight и явное разрешение пользователя на точный freeze.

До выполнения этих условий долговечное знание находится в этом разделе; новые
placeholder-конфиги, каталоги evidence и строки `U512 · план` не создаются.

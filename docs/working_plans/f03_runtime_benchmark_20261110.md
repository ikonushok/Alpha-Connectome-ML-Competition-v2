# F03-FIXED-HALF runtime benchmark

Статус: **V1 остановлен до чтения данных из-за нарушения Windows DLL import
order; V2 остановлен на warmup из-за переставленных source/target осей.
Оба fix подтверждены red-to-green тестами; V3 freeze/preflight завершены.
Запуск V3 требует отдельной
команды на итоговый SHA. U512 и scoring закрыты**.

## Scope

- Goal: измерить warm CUDA inference time и memory полного F03 dual-G/E графа.
- Membership: восемь полных Meta-последовательностей, первые две каждого
  predicted prefix route в замороженном Meta-порядке.
- Input: feature-only `train.parquet`; targets и `is_scored` не читаются.
- Outputs: control, F02 и fixed-half predictions для проверки фактического
  исполнения; метрика не считается.
- Non-goals: fit, выбор коэффициента, quality gate, U512, ZIP, submission и
  platform-runtime claim.

Raw112 восьми последовательностей предварительно читаются в RAM. Отдельно
измеряются model load, один untimed warmup и один timed inference каждой
последовательности с CUDA synchronization. Evidence сохраняет per-sequence wall
time, throughput, CUDA allocated/reserved peaks и process peak working set.

## Gates

- Split: unchanged Meta2048; benchmark subset consists only of complete train
  sequences and balanced predicted routes.
- V1/V2: сохранены как неуспешные попытки; evidence sets не опубликованы.
- Recipe: `configs/experiment_f03_fixed_half_v3.benchmark.freeze.json`.
- Preflight: `configs/experiment_f03_fixed_half_v3.benchmark.preflight.json`.
- DLL gate: subprocess обязан подтвердить `LightGBM -> Torch -> PyArrow` до freeze.
- Joint-layout gate: F02 получает `[rows, 3 sources, 2 targets]`.
- Fit: not applicable.
- Run/data permission: false until a separate SHA-bound command.
- Scoring/U512/submission permission: false.

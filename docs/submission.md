# Создание сабмита и проверка времени

Официальные требования сверены **27.10.2026** по
[Submission guide](https://wundernn.io/connectome/docs/submission_guide).

## Контракт платформы

- Один ZIP размером не более 20 MB.
- `solution.py` находится в корне ZIP.
- В нём есть класс `PredictionModel`, создаваемый без аргументов.
- Метод `predict(data_point)` вызывается на каждой строке.
- `data_point.state` — 112 `float32`-признаков в исходном порядке.
- При `need_prediction == false` метод возвращает `None`, но всё равно обновляет
  состояние.
- Иначе возвращаются два конечных числа формы `(2,)` в порядке `[t0, t1]`.
- Состояние сбрасывается при смене `seq_ix`.
- Используются только текущая и прошлые строки своей последовательности.
- Среда: Linux, Python 3.11, 1 vCPU, 16 GB RAM, без GPU и сети.
- Лимит полного инференса — 60 минут.

В этом проекте финальный выход дополнительно обязан быть обрезан в `[-2, 2]`.

## Каталог будущего решения

Сборка выполняется из отдельного чистого каталога, например:

```text
package/
├── solution.py
├── native_runtime.py
├── model/
│   └── weights.bin
└── native/
    └── inference.so
```

Не собирайте ZIP из корня исследовательского проекта: туда попадут лишние файлы.
Пути внутри `solution.py` должны считаться от его собственного расположения.

## Сборка ZIP

Финальный ZIP создаётся **только** проверенным `finish_build` из старого проекта.
Локальная упаковка через `zipfile`, `build_submission()` или новый
candidate-specific builder запрещена. Обёртка проверяет SHA legacy-builder и
legacy-runtime, требует frozen raw control, проверяет package, candidate ZIP,
извлечённый ZIP и callback, и лишь затем создаёт final ZIP.

```powershell
python scripts/build_submission.py `
  --source artifacts/runs/candidate/package `
  --control artifacts/runs/candidate/control_source.npz `
  --output artifacts/submissions/submission_candidate.zip
```

Единственные допустимые эталоны структуры и процесса:

- `submission_a10c_legacy_v3.zip`, прошедший platform CHECK;
- `submission_a14_blend_legacy_v1.zip`, прошедший platform CHECK.

Локальные тесты и полный valid не дают статуса «готов к отправке». После загрузки
готовность подтверждает только успешный platform CHECK. Отклонённый ZIP и весь
его candidate-specific builder удаляются, чтобы их нельзя было использовать как
шаблон.

## Проверка callback и затрат времени

### 1. Одна последовательность

Первый запуск проверяет 20 000 вызовов, прогрев, форму ответа, конечность и
clipping. Targets не читаются:

```powershell
python scripts/validate_submission.py `
  --submission artifacts/submissions/submission_candidate.zip `
  --max-sequences 1 `
  --output-json artifacts/runs/candidate/timing_1seq.json
```

Это примерно `1 / 1873` полного valid по числу последовательностей. Оценка полного
времени в JSON полезна только для грубого раннего отсева.

### 2. Короткий представительный замер

После исправного smoke-run:

```powershell
python scripts/validate_submission.py `
  --submission artifacts/submissions/submission_candidate.zip `
  --max-sequences 32 `
  --output-json artifacts/runs/candidate/timing_32seq.json
```

32 последовательности — около 1,7% valid. При необходимости запуск повторяется с
другим `--start-row-group`, чтобы не судить по одному участку. Сравниваются:

- `model_init_seconds`;
- `callback_and_contract_seconds`;
- `total_wall_seconds` и `process_cpu_seconds`;
- `estimated_full_valid_seconds`;
- `peak_rss_bytes`;
- `prediction_sha256`.

Для проверки детерминизма два одинаковых запуска должны дать одинаковый
`prediction_sha256`. Времена совпадать не обязаны.

### 3. Проверка качества

Флаг `--score` дополнительно читает targets и `is_scored` и считает канонический
Global WP:

```powershell
python scripts/validate_submission.py `
  --submission artifacts/submissions/submission_candidate.zip `
  --max-sequences 32 `
  --score
```

Не смешивайте этот результат с чистым замером runtime: чтение targets и подсчёт
метрики добавляют работу, которой нет внутри `PredictionModel`.

### 4. Полный valid

Только после отбора модели по качеству запускается полный проход:

```powershell
python scripts/validate_submission.py `
  --submission artifacts/submissions/submission_candidate.zip `
  --max-sequences 0 `
  --output-json artifacts/runs/candidate/timing_full_valid.json
```

Для приёмки этот запуск выполняется в Linux-контейнере, максимально близком к
официальной среде, с жёсткими ограничениями `1 vCPU`, `16 GB RAM` и без сети.
Замер на Windows или экстраполяция короткого прогона не доказывают прохождение
60-минутного лимита. Конкретный container image фиксируется вместе с runtime
модели, потому что набор библиотек пока ещё не выбран.

## Что сохранять для кандидата

Минимальный evidence-набор:

1. итоговый ZIP, его размер и SHA-256;
2. JSON короткого замера;
3. JSON полного Linux/1CPU-прогона;
4. `prediction_sha256` повторного прогона;
5. версии Python, библиотек, ОС и CPU;
6. фактический peak RSS и полное wall-time;
7. результат проверки качества отдельно от runtime.

Скорость не используется для выбора лучшей исследовательской модели. Сначала
сравнивается качество, затем проверяются и оптимизируются только выбранные
кандидаты.

## Резерв для следующего A18-E10

Для следующего сабмита планируем полные леса на предсказанных `q1/q2` и лимиты
FAST `160/80/112` на `q3/q4`. Пересчёт сохранённых моментов exact U512 дал
**0,440932 WP** против **0,440360** у FAST (**+0,000572**). Маршрут выбран после
просмотра U512, поэтому это диагностическая оценка. Перед сборкой нужно сверить
фактическое время FAST у организатора и замерить гибрид на Linux с одним vCPU.
[Моменты полной версии и FAST](../artifacts/runs/research_v2/a18_e10_50_50_20261109/fast_160_80_112/moments.npz)

## A14-ENS BLEND-RAW: сборка 04.11.2026

Отобранный A14 собран через успешный legacy-контур старого проекта без обучения
и изменения научного рецепта. Runtime объединяет общий проход G/E, A10L,
A10C-t1 и LIN в одном native callback; A10C-t0 не включён, потому что его
зафиксированный вес равен нулю.

- ZIP: `artifacts/submissions/a14_blend_legacy_v1_20261104/submission_a14_blend_legacy_v1.zip`;
- размер: 3 890 781 байт; SHA-256:
  `771b3bb15ae0761c40e5f9c9aa24cb3025aa57828e5e040a63a080dfc812ae84`;
- canonical legacy builder: package, candidate ZIP, extracted ZIP и final ZIP —
  `passed`; один native-вызов на строку, сеть отключена, Python 3.11;
- smoke после извлечения: 256 строк, 99 `None`, 157 предсказаний,
  0 отличающихся float32-битов;
- независимая synthetic parity: max abs `2.5034e-6`, mean abs `2.8931e-7`,
  ни одного отклонения больше `1e-4`;
- повторные 32 valid-последовательности дали одинаковый prediction SHA-256
  `f6202446dee96110b8688d12a144e2de1cbd69edcb4358ac0952be6a9710f293`.

Полный read-only valid-прогон выполнен в контейнере
`alpha-ct20-h96x2-validation:20261027` с 1 CPU, 16 GB RAM и без сети:
1873 последовательности, 37 460 000 строк, 37 274 573 предсказания,
`full_valid_measured=true`, wall `984.934 с` (16 мин 24.93 с), callback
`902.154 с`, peak RSS `332 824 576` байт. Это измерение локального Linux/WSL2
контура, не результат официальной платформы.

На одинаковых первых 32 valid-последовательностях callback A14 занял
`16.586 с`, успешный A10C — `14.371 с`: A14 медленнее в `1.154×`.
Опубликованное платформенное время A10C — 16 мин 52 с; полный локальный A14
оказался на 27.07 с быстрее этого числа, но прямое ранжирование времени между
разными средами не считается доказательством платформенной скорости.

Проверки закрывают прежние классы отказа: неверная структура/импорты ZIP,
незарегистрированные native-библиотеки, расхождение после извлечения,
неверные `None`/shape/dtype/finite/clipping и локальный 60-минутный TIMEOUT.
На платформе A14 legacy-v1 прошёл CHECK: score `0,64377`, время `23 мин 1 с`,
peak memory `625 MB`. Это последний подтверждённый успешный шаблон ансамблевого
submission; локальные direct/A16 варианты шаблонами не являются.

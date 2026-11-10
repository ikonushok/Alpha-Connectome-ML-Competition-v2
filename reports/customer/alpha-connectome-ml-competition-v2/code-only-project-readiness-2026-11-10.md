# Code-only readiness — 10.11.2026

## Summary

- Verdict: **PASS_WITH_RISKS для архивного snapshot; HOLD для исполнения**
- Readiness stage: Integration MVP исследовательского pipeline
- Practical readiness estimate: основные experiment/evaluation контуры реализованы,
  но текущий интеграционный baseline не зелёный.
- Validation level / evidence level: L3
- Validation basis: 102 Python modules, 92 scripts, 77 test files, 855 configs;
  полный pytest: 678 passed, 28 failed, 3 errors, 12 skipped.
- Audit mode: `code-only`
- Report type: `code-only-project-readiness`
- Target project: `Alpha-Connectome-ML-Competition-v2`
- Excluded context: docs не использовались как доказательство реализации.
- Main risk: код и immutable freeze inputs развивались неатомарно.

Код реализует чтение последовательностей, causal feature/state contracts,
Global Weighted Pearson, семейства GRU/LightGBM/CatBoost, resource admission,
точные U512 runners и submission validation. Это не заготовка, но множество
веток остаются историческими транзакциями с жёсткими SHA, поэтому общий suite
ломается при изменении общих исходников или канонической таблицы.

## What Is Implemented In Code

| Area | Evidence | Status |
|---|---|---|
| Метрика и порядок признаков | `metric.py`, `features.py`, tests | реализовано |
| Streaming GRU/boosting | `research_*.py`, native/runtime scripts | реализовано несколькими ветками |
| Exact U512 | T01/T02/T04/F03 runners | реализовано |
| Resource admission | `research_parallel.py`, queue/resource modules | реализовано, Windows-specific |
| Submission | legacy-bound builder и validators | реализовано, permission-gated |
| CI | GitHub workflow отсутствует | не реализовано |

## Code-Visible Tasks

| Task inferred from code | Readiness | Evidence | Main gap |
|---|---|---|---|
| Подготовить frozen experiment | высокая локальная | `prepare_*.py` | слишком много versioned configs |
| Выполнить GPU fit/inference | средняя | `run_*.py` | доступность CUDA/Docker |
| Сравнить exact U512 | высокая | U512 runners/scorer | reused development set |
| Собрать submission | средняя | build/validate scripts | привязка к legacy Windows path |
| Восстановить исторический запуск | средняя | configs + evidence SHA | часть evidence только локальна |

## Code Project Map

- Languages and frameworks: Python 3.12, NumPy, PyArrow, PyTorch CUDA,
  LightGBM, CatBoost; C++/native runtime fragments.
- Entrypoints: `scripts/prepare_*`, `scripts/run_*`, submission validators.
- Services/UI/database/queues: сетевого сервиса, UI и БД нет; локальные file
  ledgers и resource queues.
- External integrations: CUDA, Docker Desktop, legacy submission builder,
  внешние Parquet.
- Tests and CI: 721 collected pytest cases; CI config не обнаружен.
- Deployment: submission ZIP/runtime; обычного deploy/monitoring контура нет.

## Strengths Visible In Code

| Strength | Evidence | Why it matters |
|---|---|---|
| Fail-closed permissions | freeze/authorization validators | снижает случайный fit/scoring |
| SHA-bound evidence | manifests, ledgers, configs | сохраняет provenance |
| Causal contracts | feature/state tests | защищает от leakage |
| GPU-only enforcement | runtime modules/tests | соответствует научному контракту |

## Gaps And Risks

| Priority | Area | Evidence | Impact |
|---|---|---|---|
| P0 | T02/T04 self-verification | 5 reproduced failures | canonical docs не проходят verifier |
| P1 | Freeze drift | A00R/T02/q-gate failures | исторические inspectors блокируют checkout |
| P1 | Test environment profiles | CUDA/Docker failures | общий suite смешивает code regression и host capability |
| P2 | Reproducibility | нет lock до этого snapshot | исходный env нельзя было восстановить точно |

## Mandatory Bug Discovery

- Status: `REPRODUCED`
- Candidate count: 3
- Strongest candidate: T02 verifier требует старую T04 closure после фактического
  exact U512 запуска T04.
- Reproduction status: существующие tests воспроизвели конфликт.
- Proposed test-first next step: versioned publication binding, сохраняющий
  старый T02 seal и принимающий новую T04 evidence row.

## Readiness Assessment

- Current stage: Integration MVP / research pilot.
- Why not lower: основные вычислительные и evidence pipelines реализованы и
  сотни контрактных тестов проходят.
- Why not production-ready: suite не зелёный, нет CI, evidence локален,
  GPU/Docker и legacy paths platform-specific.
- Smallest next validation step: отдельный CPU-only collection profile и
  устранение T02/T04 contradiction.

## Evidence Log

- Files inspected: `src/`, `scripts/`, `tests/`, `configs/`, `pyproject.toml`,
  `.gitignore`, Git status/history.
- Commands run: `git status --porcelain=v1 -uall`; `git ls-files`;
  `rg -n 'TODO|FIXME|...'`; `.\.venv\Scripts\python.exe -m pytest`;
  `.\.venv\Scripts\python.exe -B -m pytest tests/test_f03_fixed_half.py tests/test_f03_u512.py tests/test_research_parallel.py tests/test_research_stage_requests.py`.
- Command outcomes: 721 tests; 678 passed, 28 failed, 3 errors, 12 skipped.
  Затронутый subset: 42 passed.
- Claims not verified: external data, training, platform callback, full parity.
- Residual risk: локальные ignored artifacts не защищены удалённым Git.

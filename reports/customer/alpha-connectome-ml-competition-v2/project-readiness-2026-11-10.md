# Project readiness — 10.11.2026

## Summary

- Verdict: **HOLD для продолжения вычислений, PASS_WITH_RISKS для паузы**
- Readiness stage: исследовательский pilot
- Practical readiness estimate: результаты и provenance достаточны для
  возобновления, но не для автоматического нового запуска.
- Validation level / evidence level: L3
- Validation basis: docs-vs-code трассировка, Git inventory, полный pytest.
- Audit mode: `docs-vs-code + runtime`
- Report type: `project-readiness`
- Target project: `Alpha-Connectome-ML-Competition-v2`
- Main risk: множество исторических веток смешаны в одном активном suite.

Проект достиг полезной исследовательской стадии: есть сопоставимые exact U512
результаты, platform SCORE MG14-R и строгие evidence contracts. Лучший локальный
кандидат T01-R r3 ещё не имеет platform результата. Проект правильно замораживать
как research snapshot, а не как завершённый submission release.

## Project Goals

- Stated goals: causal two-target sequence regression, общий U512 comparison,
  GPU training/inference, reproducible evidence.
- Inferred goals: исследовать семейства моделей и сохранить безопасный путь к
  platform submission.
- Non-goals текущей заморозки: fit, scoring, новые ZIP, изменение evidence.

## Product Maturity

| Product layer | Current maturity | What is mature | What is missing |
|---|---|---|---|
| Научный протокол | pilot | causal/scorer/U512 contracts | независимый holdout |
| Модели | pilot | T01/MG14 и несколько сравнений | новый подтверждающий benchmark |
| Runtime | beta-like локально | MG14 platform SCORE | общий portable runtime |
| Reproducibility | MVP | SHA/manifests/ledgers | зелёный suite и remote artifacts |
| Operations | prototype | resource admission | CI, monitoring, rollback |

## Specification Sources

- Specification traceability: v1
- Specification availability: PRESENT
- Inspected requirement scope: данные, causality, U512 comparison, GPU policy,
  run gates, submission publication.
- Excluded or conflicting sources and applicability rationale: датированные
  working plans считаются provenance, а не текущим результатом.

| Source | Version / date | Approval status | Target release / component | Applicability decision |
|---|---|---|---|---|
| `AGENTS.md` | 2026-11 | current | весь репозиторий | применим |
| `docs/data_contract.md` | current | canonical | данные/метрика | применим |
| `docs/model_results_v2.md` | 2026-11-06+ | canonical | результаты | применим |
| `configs/splits_v1.json` | draft | not frozen | исходный опыт | блокирует fit |
| `configs/experiment_v1.toml` | draft | pending | исходный опыт | блокирует fit |

## Requirements Traceability

| Requirement | Source | Expected behavior | Implementation evidence | Verification evidence | Status | Gap / next check |
|---|---|---|---|---|---|---|
| R-01 | data contract | causal rows/state | feature/runtime code | contract tests | PARTIAL | полный suite не зелёный |
| R-02 | AGENTS | exact ordered U512 | U512 runners/config | F03/T01 results | CONFIRMED | reused development only |
| R-03 | AGENTS | GPU-only training | runtime guards | GPU tests present | PARTIAL | CUDA сейчас недоступен |
| R-04 | AGENTS | no fit without gates | authorization validators | static inspection | CONFIRMED | run permission false |
| R-05 | AGENTS | submission only via legacy builder | build script | исторические scores | PARTIAL | текущий release не проверялся |
| R-06 | results v2 | одна каноническая таблица | Markdown table | static inspection | CONFIRMED | T02 verifier stale |

## Reproducibility

- Dependency evidence: `pyproject.toml` плюс новый точный
  `requirements-freeze-20261110.txt`.
- Build evidence: native/submission builders существуют, не запускались.
- Test evidence: полный suite выполнен, результат fail.
- Runtime evidence: текущая CUDA unavailable, Docker API permission denied.
- Required environment: Windows, Python 3.12, CUDA/PyTorch, Docker для T06,
  локальные Parquet и legacy builder для release.
- Missing evidence: fresh environment install, green CPU suite, GPU parity,
  platform CHECK текущего кандидата.

## Security And Reliability

- Secrets: явные ключи/пароли в доступном дереве не обнаружены.
- Local paths: legacy builder содержит абсолютные Windows paths; переносимость
  ограничена намеренно.
- Reliability: atomic manifests и ledgers сильны; versioned binding drift —
  главный риск.
- State handling: causal reset/warmup contracts присутствуют, но не все ветки
  подтверждены текущим зелёным suite.

## Readiness Assessment

- Current stage: research pilot / Integration MVP.
- What blocks next stage: test/freeze drift, недоступный GPU/Docker профиль,
  отсутствие независимого holdout и remote evidence storage.
- Smallest next validation step: versioned T02/T04 verifier и CPU-only suite.

## Evidence Log

- Files inspected: `AGENTS.md`, router/roles, README, data contract, model
  results, split/recipe configs, source/scripts/tests.
- Commands run: Git inventory, file-size inventory, `pip freeze`, full pytest.
- Claims not verified: data integrity, fit reproducibility, submission runtime.
- Residual risk: 153,4 GiB ignored evidence остаётся только локально.

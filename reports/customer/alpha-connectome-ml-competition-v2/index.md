# Аудит временной заморозки

## Executive Decision

- Target project: `Alpha-Connectome-ML-Competition-v2`
- Verdict: **HOLD как release, PASS_WITH_RISKS как research snapshot**
- Practical readiness stage: исследовательский pilot с сильным локальным evidence
- Main decision: код, конфиги и документы можно сохранить как исторический
  snapshot, но нельзя считать текущий checkout зелёным или готовым к новому fit.
- Main reason: полный suite дал 28 failures и 3 errors; часть freeze bindings
  устарела, CUDA/Docker недоступны.
- Evidence level: L3
- Validation basis: инвентаризация всего Git/worktree, проверка контрактов и
  полный запуск 721 pytest cases; затронутый subset — 42 passed.
- Auditor workflow: `project-readiness-auditor 0.1.6`.

## Three Main Risks

| Risk | Why it matters | First proof needed |
|---|---|---|
| Drift freeze/SHA bindings | Исторические инспекторы блокируют текущий код | Разделить immutable history и active contracts, затем CPU-only suite |
| T02/T04 publication contradiction | Канонический документ больше не проходит собственный verifier | Новый versioned binding для фактически выполненного T04 |
| Нет воспроизводимого GPU/Docker контура | GPU-only parity и runtime сейчас не проверяются | Доступный CUDA/Docker host и отдельный GPU test profile |

## Reports

| Report | Purpose | Best audience |
|---|---|---|
| [code-only-project-readiness-2026-11-10.md](code-only-project-readiness-2026-11-10.md) | Что реально реализовано | разработчики |
| [project-readiness-2026-11-10.md](project-readiness-2026-11-10.md) | Соответствие целей и реализации | владелец исследования |
| [bug-audit-2026-11-10.md](bug-audit-2026-11-10.md) | Конкретные дефекты и test-first порядок | следующий рабочий цикл |

## Recommended Work Order

| Step | Action | Reason |
|---:|---|---|
| 1 | Не запускать новые эксперименты | split/recipe/run gates закрыты |
| 2 | Исправить versioned T02/T04 publication contract | убрать доказанный self-check конфликт |
| 3 | Разделить CPU-only и GPU-required pytest profiles | получить честный базовый сигнал |
| 4 | Обновить только активные freeze bindings | не переписывать исторический evidence |
| 5 | После зелёного snapshot решить, продолжать ли T01/MG14 линию | она значительно сильнее F03 |

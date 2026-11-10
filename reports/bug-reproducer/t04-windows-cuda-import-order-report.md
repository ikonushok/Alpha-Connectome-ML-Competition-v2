# Bug Reproducer: T04 Windows CUDA import order

## FIX_PROVEN

Meta continuation stopped before its first row because the GPU CLI imported
CatBoost before Torch. On this Windows environment, `catboost -> torch` fails
deterministically with `WinError 1114` while loading `torch/lib/c10.dll`, while
`torch -> catboost -> pyarrow` initializes CUDA successfully.

The approved regression test covers both T04 GPU entrypoints. It failed twice
before the fix and passed twice after the fix. The complete T04 unit suite passed:
`18 passed in 22.61s`.

Approved production change:

- `scripts/prepare_q_normalized.py`: preload Torch before CatBoost for `run` and `resume`.
- `scripts/run_t04_u512.py`: preload Torch before CatBoost for `run`.

No model weights, recipe, split, targets, metric, or predictions changed. All four
model SHA-256 values remain unchanged; no Meta prediction file exists. Refit is
neither required nor authorized. A new SHA-bound continuation freeze is required
before Meta can resume because the previous failed attempt added evidence files.

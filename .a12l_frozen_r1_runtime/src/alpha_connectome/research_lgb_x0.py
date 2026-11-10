"""R4 current-row LightGBM ablation; no data loading or stage opening here.

The runner supplies an R4 store and ``validate_binding()``. That callback must
validate the common frozen recipe, memberships, source/scaler SHA, resource
allocation and closed downstream gates. It returns the provenance documented
in ``fit_lgb`` and is called before data access and again before selection.
Historical P1/P2/P3 entrypoints and their stage gates remain independent.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path
import platform
import tempfile
import time

import numpy as np

from .features import FEATURE_NAMES
from . import research_lgb as common


RECIPE_ID = "R4-LGB-X0"
STAGE = "R4"
REPRESENTATION = "X0"
FEATURE_COUNT = 112
SEQUENCE_BATCH_ROWS = common.P3_SEQUENCE_BATCH_ROWS


def recipe_spec(*, num_threads: int) -> dict:
    """One exact recipe; execution threads must be allocated before freezing."""
    if type(num_threads) is not int or num_threads <= 0:
        raise ValueError("R4 requires an explicitly allocated positive thread count")
    recipe, _, _ = common._settings()
    recipe = dict(recipe, representation=REPRESENTATION, num_threads=num_threads,
                  scaler="shared P2 Fit512-only X0 scaler; immutable values",
                  early_stopping_part="Tune128 only",
                  binning_fit_part="Fit512 only; Tune uses Dataset reference=Fit",
                  control="P2-LGB X1; ablation of explicit causal history")
    return {
        "recipe_id": RECIPE_ID, "stage": STAGE, "seed": 17,
        "representation": REPRESENTATION, "feature_count": FEATURE_COUNT,
        "feature_names": list(FEATURE_NAMES), "recipe": recipe,
        "execution": {"num_threads": num_threads,
                      "dataset_backend": common.P3_DATASET_BACKEND,
                      "sequence_batch_rows": SEQUENCE_BATCH_ROWS},
        "comparison": {
            "standalone_control": "P2-LGB",
            "fixed_blend": [RECIPE_ID, "P2-GRU"], "alpha": [0.5, 0.5],
            "blend_control": "P2-LGB/P2-GRU 50/50",
            "formula": "clip(float32(0.5*clip(LGB) + 0.5*clip(GRU)), -2, 2)",
            "selection": "no alpha fit; both selected bases immutable",
            "compare": "development only, after all R4 selections are locked",
            "confirm": "closed",
        },
    }


class LGBX0Model(common.LGBModel):
    representation = REPRESENTATION


def _checked_binding(validate_binding, spec):
    # Snapshot by value: mutation of a callback-owned dict must not mask drift.
    binding = json.loads(json.dumps(validate_binding(), allow_nan=False))
    if (binding.get("stage") != STAGE or binding.get("recipe_id") != RECIPE_ID
            or binding.get("recipe_spec") != spec):
        raise ValueError("R4 binding does not identify this frozen X0 recipe")
    for key in ("protocol_sha256", "source_recipe_sha256", "source_manifest_sha256"):
        digest = binding.get(key)
        if (not isinstance(digest, str) or len(digest) != 64
                or any(char not in "0123456789abcdef" for char in digest)):
            raise ValueError(f"R4 binding lacks {key}")
    return binding


def fit_lgb(store, output_dir, *, num_threads: int, validate_binding) -> LGBX0Model:
    """Fit two X0 boosters, preserving all P2 scientific hyperparameters.

    Required store API: ``stage='R4'``, ``ids(role)``,
    ``iter_sequences(role, 'X0')`` and float32 ``weight_mean[2]``. The shared
    store supplies already Fit-scaled inputs and enforces access permissions.

    Required zero-argument callback result: stage, recipe_id, recipe_spec equal
    to ``recipe_spec(num_threads=...)``, protocol_sha256, source_recipe_sha256,
    source_manifest_sha256. Additional provenance is preserved. The callback
    must raise on failed freeze/review, SHA, membership, scaler or gate checks;
    passing an unchecked dict is not a real-data launch authorization.
    """
    spec = recipe_spec(num_threads=num_threads)
    if getattr(store, "stage", None) != STAGE:
        raise ValueError("X0 fit requires the common R4 store")
    binding = _checked_binding(validate_binding, spec)
    import lightgbm as lgb

    native_runtime = common._native_runtime_binding(lgb)
    started, cpu_started = time.monotonic(), time.process_time()
    recipe = spec["recipe"]
    _, params, _ = common._settings()
    params = dict(params, num_threads=num_threads)
    fit_ids, tune_ids = list(store.ids("fit")), list(store.ids("tune"))
    if (not fit_ids or not tune_ids or len(set(fit_ids)) != len(fit_ids)
            or len(set(tune_ids)) != len(tune_ids) or set(fit_ids) & set(tune_ids)):
        raise ValueError("Fit/Tune must be nonempty, unique, disjoint sequence lists")
    means = np.asarray(store.weight_mean)
    if (means.dtype != np.float32 or means.shape != (2,)
            or not np.isfinite(means).all() or np.any(means <= 0)):
        raise ValueError("Fit weight means must be two positive finite float32 values")
    means = means.copy()
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in common._OWNED_OUTPUTS):
        raise FileExistsError("preserve existing LGB attempt; use a fresh output directory")
    sources = {str(path.relative_to(common.ROOT)): common._sha256(path) for path in
               (Path(__file__), Path(common.__file__), common.CONFIG_PATH,
                Path(__file__).with_name("features.py"), Path(__file__).with_name("metric.py"))}

    def recheck():
        if binding != _checked_binding(validate_binding, spec):
            raise ValueError("R4 stage binding changed during X0 fit")
        if (list(store.ids("fit")) != fit_ids or list(store.ids("tune")) != tune_ids
                or not np.array_equal(store.weight_mean, means)):
            raise ValueError("R4 memberships/weight means changed during X0 fit")
        if any(common._sha256(common.ROOT / path) != digest for path, digest in sources.items()):
            raise ValueError("R4 X0 implementation changed during fit")

    scratch = Path(tempfile.mkdtemp(prefix=".lgb-scratch-", dir=output)).resolve()
    datasets = []
    try:
        fit = common._materialize(store, "fit", fit_ids, scratch, FEATURE_COUNT, representation=REPRESENTATION)
        tune = common._materialize(store, "tune", tune_ids, scratch, FEATURE_COUNT, representation=REPRESENTATION)
        measured = np.abs(fit.targets).mean(axis=0, dtype=np.float64).astype(np.float32)
        if not np.allclose(means, measured, rtol=2e-6, atol=1e-8):
            raise ValueError("store.weight_mean disagrees with scored Fit targets")
        fit_weights, tune_weights = np.abs(fit.targets) / means, np.abs(tune.targets) / means
        recheck()
        common._write_json(output / "lgb_fit.json", {
            "recipe_id": RECIPE_ID, "stage": STAGE, "recipe_spec": spec,
            "stage_binding": binding, "lightgbm_parameters": params,
            "feature_count": FEATURE_COUNT, "representation": REPRESENTATION,
            "fit_weight_mean": means.tolist(), "fit_seq_ix": fit_ids, "tune_seq_ix": tune_ids,
            "fit_sequences": fit.sequence_rows, "tune_sequences": tune.sequence_rows,
            "fit_scaled_data_sha256": fit.data_sha256, "tune_scaled_data_sha256": tune.data_sha256,
            "source_sha256": sources, "native_runtime": native_runtime,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "lightgbm": lgb.__version__},
            "scratch_feature_bytes": fit.path.stat().st_size + tune.path.stat().st_size,
            "binning": "Fit only; Tune reference=Fit; reuse bins across targets",
            "compare_opened": False,
        })
        fit_dataset = common._dataset(lgb, fit, fit_weights, params, sequence_batch_rows=SEQUENCE_BATCH_ROWS)
        datasets.append(fit_dataset)
        fit.path.unlink()
        tune_dataset = common._dataset(lgb, tune, tune_weights, params, reference=fit_dataset,
                                       sequence_batch_rows=SEQUENCE_BATCH_ROWS)
        datasets.append(tune_dataset)
        tune.path.unlink()
        recheck()
        print(f"{RECIPE_ID} bins ready: Fit={len(fit.targets)}, Tune={len(tune.targets)}, features={FEATURE_COUNT}", flush=True)
        boosters, iterations, selections = common._fit_boosters(
            lgb, RECIPE_ID, recipe, params, fit, tune, fit_weights, tune_weights,
            fit_dataset, tune_dataset, output,
        )
        recheck()
        common._write_json(output / "lgb_model.json", {
            "recipe_id": RECIPE_ID, "stage": STAGE, "representation": REPRESENTATION,
            "recipe_spec": spec, "stage_binding": binding,
            "feature_count": FEATURE_COUNT, "num_threads": num_threads,
            "native_runtime": native_runtime, "selected_on": "tune", "compare_opened": False,
            "targets": selections, "total_wall_seconds": time.monotonic() - started,
            "total_process_cpu_seconds": time.process_time() - cpu_started,
        })
        return LGBX0Model(tuple(boosters), tuple(iterations), FEATURE_COUNT, num_threads, RECIPE_ID, STAGE)
    finally:
        datasets.clear()
        gc.collect()
        if scratch.parent != output or not scratch.name.startswith(".lgb-scratch-"):
            raise RuntimeError("scratch cleanup escaped this attempt directory")
        for name in ("fit.x.float32", "tune.x.float32"):
            (scratch / name).unlink(missing_ok=True)
        scratch.rmdir()


def load_lgb(output_dir) -> LGBX0Model:
    """Reload selected X0 trees with their checksums and native runtime binding."""
    import lightgbm as lgb

    runtime = common._native_runtime_binding(lgb)
    output = Path(output_dir).resolve()
    manifest = json.loads((output / "lgb_model.json").read_text(encoding="utf-8"))
    spec = recipe_spec(num_threads=manifest["num_threads"])
    if (manifest["recipe_id"] != RECIPE_ID or manifest["stage"] != STAGE
            or manifest["representation"] != REPRESENTATION or manifest["feature_count"] != FEATURE_COUNT
            or manifest["recipe_spec"] != spec or manifest["native_runtime"] != runtime
            or manifest["selected_on"] != "tune" or manifest["compare_opened"] is not False):
        raise ValueError("unsupported or changed R4 X0 model manifest/runtime")
    _checked_binding(lambda: manifest["stage_binding"], spec)
    boosters, iterations = common._load_boosters(lgb, output, manifest)
    return LGBX0Model(tuple(boosters), tuple(iterations), FEATURE_COUNT, manifest["num_threads"], RECIPE_ID, STAGE)


def blend_with_p2_gru(lgb_predictions, gru_predictions) -> np.ndarray:
    """Fixed offline 50/50 blend; caller binds P2 GRU selection and row order."""
    from .research_blend import blend_predictions

    return blend_predictions(lgb_predictions, gru_predictions, [0.5, 0.5])

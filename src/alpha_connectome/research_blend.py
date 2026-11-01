"""Frozen offline C0/C1 blends of the selected R1 and GRU predictions.

The shared evaluator receives the real X0 sequences. An explicit sequence-ID
cursor selects persisted base predictions; features are never replaced by IDs.
This is offline ensemble evidence, not a production streaming implementation.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import (
    EVIDENCE, MOMENT_NAMES, ROOT, ResearchStore, canonical_hash, evaluate,
    file_hash, utc_now, versions, write_json,
)


SPEC = {
    "schema": "research_blend_v1",
    "base_order": ["W1-R1", "W1-GRU"],
    "formula": "clip(float32(alpha * clip(R1) + (1-alpha) * clip(GRU)), -2, 2)",
    "dtype": "float32 inputs, coefficients, arithmetic and predictions",
    "clip": [-2, 2],
    "scorer": "alpha_connectome.metric.GlobalWeightedPearson",
    "fit_role": "tune",
    "evaluation": "offline saved predictions; not production streaming runtime",
    "base_parameters": "immutable selected weights; no refit",
    "recipes": {
        "C0": {"alpha": [0.5, 0.5], "selection": "fixed before Tune"},
        "C1": {"grid": [i / 20 for i in range(21)],
               "selection": "maximize global wp_t0 and wp_t1 separately on Tune64",
               "tie": "exact score ties choose smaller alpha", "fit": "Tune ensemble fit"},
    },
    "membership": "P1 Tune64 exact frozen whole-sequence order",
    "memory": "one whole target sequence at a time; base predictions mmap",
    "forbidden": ["compare during fit", "meta", "confirm", "valid", "base refit"],
}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _weights(weights):
    alpha = np.asarray(weights, dtype=np.float32)
    if alpha.shape != (2,) or not np.isfinite(alpha).all() or np.any((alpha < 0) | (alpha > 1)):
        raise ValueError("weights must be two finite alpha values in [0,1]")
    return alpha


def blend_predictions(ridge, gru, weights):
    """Blend two full sequences; clipping precedes and follows float32 mixing."""
    alpha = _weights(weights)
    ridge, gru = np.asarray(ridge, np.float32), np.asarray(gru, np.float32)
    if ridge.ndim != 2 or ridge.shape[1] != 2 or gru.shape != ridge.shape:
        raise ValueError("base predictions must have matching [steps,2] shapes")
    if not np.isfinite(ridge).all() or not np.isfinite(gru).all():
        raise ValueError("nonfinite base prediction")
    result = alpha * np.clip(ridge, -2, 2) + (np.float32(1) - alpha) * np.clip(gru, -2, 2)
    return np.clip(result, -2, 2).astype(np.float32, copy=False)


class _Bases:
    def __init__(self, directories, ids, role):
        if len(directories) != 2 or not ids or len(ids) != len(set(ids)):
            raise ValueError("two ordered bases and unique nonempty memberships required")
        self.ids = list(ids)
        self.predictions, self.moments, self.rows, self.provenance = [], [], [], []
        for directory in map(Path, directories):
            metrics = _json(directory / "metrics.json")
            if metrics["role"] != role or metrics["sequence_count"] != len(ids):
                raise ValueError("base evaluation role/count mismatch")
            hashes = {name: file_hash(directory / name) for name in ("predictions.npy", "moments.npz", "metrics.json")}
            if (hashes["predictions.npy"] != metrics["predictions_sha256"]
                    or hashes["moments.npz"] != metrics["moments_sha256"]):
                raise ValueError("base prediction/moments SHA mismatch")
            with np.load(directory / "moments.npz", allow_pickle=False) as data:
                if not np.array_equal(data["seq_ix"], ids):
                    raise ValueError("base sequence order mismatch")
                if not np.array_equal(data["names"], MOMENT_NAMES):
                    raise ValueError("base moment names mismatch")
                moments, rows = data["moments"].copy(), data["rows"].copy()
            if moments.shape != (len(ids), 6, 2) or rows.shape != (len(ids),):
                raise ValueError("base moments shape mismatch")
            predictions = np.load(directory / "predictions.npy", mmap_mode="r", allow_pickle=False)
            if predictions.dtype != np.float32 or predictions.shape != (len(ids), SEQUENCE_LENGTH, 2):
                raise ValueError("base predictions require float32 whole sequences")
            self.predictions.append(predictions)
            self.moments.append(moments)
            self.rows.append(rows)
            self.provenance.append({"directory": str(directory.resolve()), "sha256": hashes})

    def check_sequence(self, number, y, mask):
        if y.shape != (SEQUENCE_LENGTH, 2) or mask.shape != (SEQUENCE_LENGTH,):
            raise ValueError("whole-sequence targets/mask required")
        for predictions, expected, rows in zip(self.predictions, self.moments, self.rows):
            prediction = predictions[number]
            if not np.isfinite(prediction).all():
                raise ValueError("nonfinite base prediction")
            scorer = GlobalWeightedPearson()
            scorer.update(y, prediction, mask)
            actual = np.stack([getattr(scorer, name) for name in MOMENT_NAMES])
            if scorer.rows != rows[number] or not np.array_equal(actual, expected[number]):
                raise ValueError("base moments disagree with ResearchStore targets/mask")


class _OrderedBlendStore:
    """Validate alignment and expose the current real sequence to the predictor."""
    def __init__(self, store, role, bases, weights):
        self.store, self.role, self.bases = store, role, bases
        self.weights = _weights(weights)
        self.current = None

    def ids(self, role):
        if role != self.role:
            raise ValueError("unexpected evaluation role")
        return self.bases.ids.copy()

    def iter_sequences(self, role, representation):
        count = 0
        for number, (seq_ix, x, y, mask) in enumerate(self.store.iter_sequences(role, representation)):
            if number >= len(self.bases.ids) or seq_ix != self.bases.ids[number]:
                raise ValueError("ResearchStore iteration order mismatch")
            self.bases.check_sequence(number, y, mask)
            self.current = (seq_ix, number)
            yield seq_ix, x, y, mask
            if self.current is not None:
                raise RuntimeError("predictor did not consume sequence")
            count += 1
        if count != len(self.bases.ids):
            raise ValueError("ResearchStore sequence count mismatch")

    def predict_sequence(self, x):
        if self.current is None:
            raise RuntimeError("prediction called outside explicit sequence order")
        _, number = self.current
        self.current = None
        return blend_predictions(self.bases.predictions[0][number], self.bases.predictions[1][number], self.weights)


def evaluate_blend(store, role, basepredictiondirs, weights, outputdir):
    """Evaluate frozen alphas with shared scorer/moments, respecting store gates.

    basepredictiondirs is ordered (R1, GRU); weights is (alpha_t0, alpha_t1).
    Compare permission is owned by ResearchStore/coordinator, never opened here.
    """
    if role not in ("tune", "compare"):
        raise PermissionError("blend evaluation supports only Tune or authorized Compare")
    if role == "compare" and not (Path(store.root) / "compare_open.json").is_file():
        raise PermissionError("Compare is closed")
    alpha = _weights(weights)
    bases = _Bases(basepredictiondirs, store.ids(role), role)
    outputdir = Path(outputdir)
    outputdir.mkdir(parents=True, exist_ok=False)
    adapter = _OrderedBlendStore(store, role, bases, alpha)
    write_json(outputdir / "provenance.json", {
        "role": role, "alpha": alpha.tolist(), "base_order": SPEC["base_order"],
        "memberships": bases.ids, "membership_sha256": canonical_hash(bases.ids),
        "bases": bases.provenance, "evaluation": SPEC["evaluation"],
        "source_sha256": file_hash(__file__), "created_utc": utc_now(),
    }, exclusive=True)
    return evaluate(adapter, role, adapter.predict_sequence, outputdir, "X0")


def select_weights(grid_scores):
    """Ascending, exact ties retain the first/smaller alpha per target."""
    if [item["alpha"] for item in grid_scores] != SPEC["recipes"]["C1"]["grid"]:
        raise ValueError("grid must be the frozen ascending 21 values")
    alpha = []
    for target in ("wp_t0", "wp_t1"):
        scores = np.asarray([item[target] for item in grid_scores], np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite grid score")
        best = int(np.argmax(scores))
        if grid_scores[best]["undefined_targets"]:
            raise ValueError("undefined target metric at selected grid point")
        alpha.append(grid_scores[best]["alpha"])
    return alpha


def fit_grid(store, basepredictiondirs):
    """One streaming Tune pass, accumulating 21 canonical global scorers."""
    bases = _Bases(basepredictiondirs, store.ids("tune"), "tune")
    scorers = [GlobalWeightedPearson() for _ in SPEC["recipes"]["C1"]["grid"]]
    count = 0
    for number, (seq_ix, _, y, mask) in enumerate(store.iter_sequences("tune", "X0")):
        if number >= len(bases.ids) or seq_ix != bases.ids[number]:
            raise ValueError("ResearchStore iteration order mismatch")
        bases.check_sequence(number, y, mask)
        for alpha, scorer in zip(SPEC["recipes"]["C1"]["grid"], scorers):
            p = blend_predictions(bases.predictions[0][number], bases.predictions[1][number], [alpha, alpha])
            scorer.update(y, p, mask)
        count += 1
    if count != len(bases.ids):
        raise ValueError("ResearchStore sequence count mismatch")
    grid = [{"alpha": alpha, **scorer.result()}
            for alpha, scorer in zip(SPEC["recipes"]["C1"]["grid"], scorers)]
    return select_weights(grid), grid


def _selected_bases(stage):
    directories, bindings = [], []
    for recipe in SPEC["base_order"]:
        path = stage / "selections" / f"{recipe}.json"
        value = _json(path)
        if value["recipe_id"] != recipe:
            raise ValueError("base recipe ID mismatch")
        for artifact, digest in value["artifacts"].items():
            if file_hash(EVIDENCE / artifact) != digest:
                raise ValueError("selected base artifact changed")
        selection = value["selection"]
        choice = selection["choice"]
        directory = (EVIDENCE / selection["attempt_dir"] / "tune" if recipe == "W1-R1"
                     else EVIDENCE / selection["model_dir"] / f"tune_epoch_{int(choice['epoch']):02d}")
        if _json(directory / "metrics.json") != choice["tune"]:
            raise ValueError("base Tune evaluation differs from immutable selection")
        directories.append(directory)
        bindings.append({"recipe_id": recipe, "selection_path": str(path.relative_to(ROOT)),
                         "selection_sha256": file_hash(path), "selected_artifacts": value["artifacts"],
                         "tune_directory": str(directory.relative_to(ROOT)),
                         "tune_predictions_sha256": choice["tune"]["predictions_sha256"],
                         "tune_moments_sha256": choice["tune"]["moments_sha256"]})
    return directories, bindings


def run_tune(outputdir=EVIDENCE / "blends"):
    """Freeze the recipe/binding, run C0/C1, and lock both before Compare."""
    started, cpu_started = time.monotonic(), time.process_time()
    stage, outputdir = EVIDENCE / "P1", Path(outputdir)
    if (stage / "compare_open.json").exists():
        raise PermissionError("both blend selections must precede Compare")
    protocol, ready = _json(stage / "protocol.json"), _json(stage / "ready.json")
    if ready["protocol_sha256"] != file_hash(stage / "protocol.json"):
        raise ValueError("P1 protocol changed")
    if protocol["status"] != "frozen" or not protocol["run_permission"]:
        raise PermissionError("P1 protocol not authorized")
    if protocol["versions"] != versions():
        raise ValueError("runtime changed")
    if (protocol["preprocessing_code_sha256"] != file_hash(ROOT / "src/alpha_connectome/research.py")
            or protocol["scorer_sha256"] != file_hash(ROOT / "src/alpha_connectome/metric.py")):
        raise ValueError("common code/scorer changed")
    directories, bindings = _selected_bases(stage)
    ids = protocol["memberships"]["tune"]
    if len(ids) != 64:
        raise ValueError("this recipe requires frozen Tune64")
    bases = _Bases(directories, ids, "tune")
    outputdir.mkdir(parents=True, exist_ok=False)
    write_json(outputdir / "SPEC.json", {"spec": SPEC, "spec_sha256": canonical_hash(SPEC),
               "frozen_utc": utc_now()}, exclusive=True)
    prefit = {
        "status": "frozen", "authorization": "delegated C0/C1 Tune-fit; docs/methodology.md section 8",
        "budget": "open_by_explicit_user_request", "compare_opened": False,
        "protocol_sha256": ready["protocol_sha256"], "ready_sha256": file_hash(stage / "ready.json"),
        "spec_file_sha256": file_hash(outputdir / "SPEC.json"),
        "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in
                          [Path(__file__), ROOT / "tests/test_research_blend.py",
                           ROOT / "src/alpha_connectome/research.py", ROOT / "src/alpha_connectome/metric.py"]},
        "memberships": ids, "membership_sha256": canonical_hash(ids),
        "base_selections": bindings, "base_evaluations": bases.provenance,
        "target_mask_sha256": {str(seq): {name: ready["source_array_hashes"][str(seq)][name]
                                        for name in ("y", "mask")} for seq in ids},
        "versions": versions(), "created_utc": utc_now(),
    }
    write_json(outputdir / "binding.json", prefit, exclusive=True)
    try:
        for seq in ids:
            for name, digest in prefit["target_mask_sha256"][str(seq)].items():
                if file_hash(stage / "cache" / "raw" / str(seq) / f"{name}.npy") != digest:
                    raise ValueError("Tune targets/mask SHA mismatch")
        store = ResearchStore()
        alpha, grid = fit_grid(store, directories)
        write_json(outputdir / "grid_scores.json", grid, exclusive=True)
        selections = {}
        for recipe, weights in (("C0", [0.5, 0.5]), ("C1", alpha)):
            metrics = evaluate_blend(store, "tune", directories, weights, outputdir / recipe / "tune")
            selections[recipe] = {
                "recipe_id": recipe, "alpha": weights, "alpha_float32": _weights(weights).tolist(),
                "tune": metrics, "evaluation": SPEC["evaluation"],
                "base_order": SPEC["base_order"], "base_selections": bindings,
                "memberships": ids, "membership_sha256": canonical_hash(ids),
                "binding_sha256": file_hash(outputdir / "binding.json"),
                "grid_scores_sha256": file_hash(outputdir / "grid_scores.json"),
                "selection_bias": "C1 alphas and GRU checkpoint selected on Tune; not independent quality",
            }
        # No selection is written if the coordinator opened Compare meanwhile.
        if (stage / "compare_open.json").exists():
            raise PermissionError("Compare opened during blend Tune-fit; selections not locked")
        if file_hash(__file__) != prefit["source_sha256"][str(Path(__file__).relative_to(ROOT))]:
            raise ValueError("blend source changed during fit")
        _, final_bindings = _selected_bases(stage)
        if final_bindings != bindings:
            raise ValueError("base selection changed during blend fit")
        for recipe, selection in selections.items():
            write_json(outputdir / "selections" / f"{recipe}.json",
                       {**selection, "locked_utc": utc_now(), "compare_opened": False}, exclusive=True)
        result = {"status": "selected", "wall_seconds": time.monotonic() - started,
                  "process_cpu_seconds": time.process_time() - cpu_started,
                  "selection_sha256": {recipe: file_hash(outputdir / "selections" / f"{recipe}.json")
                                       for recipe in selections},
                  "created_utc": utc_now(), "compare_opened": False,
                  "lifecycle": "retain base predictions, binding, grid, selections, Tune predictions/moments; no scratch"}
        write_json(outputdir / "completion.json", result, exclusive=True)
        return {**result, "results": {key: {"alpha": value["alpha"], "tune": value["tune"]}
                                     for key, value in selections.items()}}
    except BaseException as exc:
        write_json(outputdir / "failure.json", {"error": str(exc), "type": type(exc).__name__,
                   "utc": utc_now(), "wall_seconds": time.monotonic() - started,
                   "process_cpu_seconds": time.process_time() - cpu_started}, exclusive=True)
        raise


if __name__ == "__main__":
    print(json.dumps(run_tune(), ensure_ascii=False, indent=2, allow_nan=False))

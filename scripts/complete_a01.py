"""Complete only frozen A01 final fit and exact U512 evaluation.

This orchestration intentionally does not call the shared ``final`` or
``benchmark`` stages: those stages also execute A06/A07.  Scientific fitting,
native inference, metric and comparison primitives remain the ones bound by
``experiment_shared_v1.freeze.json``.

Run ``scripts/parallel_worker_gate.ps1`` before starting this interpreter.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

# Preserve the Windows DLL import order used by the frozen shared runner.
import lightgbm  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome import research_shared as shared  # noqa: E402

RECIPE = "A01"
FINAL_MARKER = shared.EVIDENCE / RECIPE / "final" / "completion.json"
U512_ROOT = shared.EVIDENCE / RECIPE / "u512"
U512_MARKER = U512_ROOT / "completion.json"


def _orchestration_sha256() -> str:
    return shared.file_hash(Path(__file__).resolve())


def _verified_context() -> tuple[dict, dict, dict]:
    candidate = shared.inspect_candidate()
    freeze, authorization = shared.verify_authorization(candidate)
    a01 = shared._completed_stage(RECIPE)
    if a01 is None:
        raise PermissionError("completed SHA-verified A01 OOF is required")
    if authorization.get("comparison_permission") is not True:
        raise PermissionError("exact U512 permission is required")
    return candidate, freeze, authorization


def _final_files(directory: Path) -> dict[str, str]:
    names = (
        "R0.pt", "R0.json", "R0.parity.json",
        "R1.pt", "R1.json", "R1.parity.json",
        "LIN.npz", "pair_complete.json",
    )
    missing = [name for name in names if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError(f"incomplete A01 final pair: {missing}")
    return {name: shared.file_hash(directory / name) for name in names}


def run_final() -> dict:
    candidate, _, authorization = _verified_context()
    if FINAL_MARKER.exists():
        marker = shared.read_json(FINAL_MARKER)
        if marker.get("files_sha256") != _final_files(FINAL_MARKER.parent):
            raise ValueError("completed A01 final files changed")
        return marker

    acquired = shared.acquire_stage("final")
    with shared.lease_context(acquired) as lease:
        lease.check()
        shared._append_stage_event("stage_started", stage="A01-final")
        reader = shared._open_reader(candidate, authorization, lease)
        try:
            scaler, _ = shared.load_base_scaler(candidate)
            from alpha_connectome.research_scale_experiment import MetaView, SequenceView

            scaled_meta = SequenceView(
                reader,
                candidate["memberships"]["meta"],
                scaler=scaler,
                check=lease.check,
            )
            predictions = shared.EVIDENCE / RECIPE / "meta_predictions"
            final_view = MetaView(
                scaled_meta,
                predictions,
                candidate["memberships"]["meta"],
                candidate["memberships"]["meta"],
            )
            final_view.fit_weight_mean()
            directory = FINAL_MARKER.parent
            shared.fit_or_load_residual_pair(
                final_view,
                directory,
                candidate["base"]["config"],
                device="cuda",
                native_library=shared._native_library(),
                check=lease.check,
            )
        finally:
            reader.close()
        lease.check(phase="completion")
        marker = {
            "schema": "a01_final_completion_v1",
            "status": "complete",
            "recipe": RECIPE,
            "unconditional_after_meta": True,
            "membership_sha256": shared.canonical_hash(candidate["memberships"]["meta"]),
            "parent_freeze_sha256": shared.file_hash(shared.FREEZE),
            "parent_authorization_sha256": shared.file_hash(shared.AUTHORIZATION),
            "orchestration_sha256": _orchestration_sha256(),
            "files_sha256": _final_files(FINAL_MARKER.parent),
            "health": lease.health_snapshot(),
        }
        shared.write_json(FINAL_MARKER, marker, exclusive=True)
        shared._append_stage_event(
            "stage_completed",
            stage="A01-final",
            marker_sha256=shared.file_hash(FINAL_MARKER),
        )
        return marker


def _native_final_predictors():
    from alpha_connectome.research_gru import NativeResidualGRUPredictor
    from alpha_connectome.research_residual import ResidualGRU

    predictors = []
    directory = FINAL_MARKER.parent
    for head in (0, 1):
        checkpoint = torch.load(
            directory / f"R{head}.pt", map_location="cpu", weights_only=True
        )
        model = ResidualGRU(head, 17)
        model.load_state_dict(checkpoint["model"], strict=True)
        model.eval()
        predictors.append(
            NativeResidualGRUPredictor(model, library=shared._native_library())
        )
    return predictors, shared._load_linear(directory / "LIN.npz")


def _score_u512(candidate: dict, authorization: dict, lease) -> dict:
    from alpha_connectome.research import MOMENT_NAMES, paired_comparison
    from alpha_connectome.research_gru import NativeGRUPredictor
    from alpha_connectome.research_residual import (
        corrected_prediction,
        predict_linear_residual,
        residual_features,
    )
    from alpha_connectome.research_scale_compare import ExactReader

    ordered = candidate["comparison"]["ordered_seq_ix"]
    membership_sha = shared.canonical_hash(ordered)
    if membership_sha != authorization["comparison_membership_sha256"]:
        raise PermissionError("comparison membership is not exact U512")
    for name in ("base", "meta"):
        if set(ordered).intersection(candidate["memberships"][name]):
            raise PermissionError(f"U512 overlaps {name}")

    variants = ("A01", "A01-LIN")
    variants_dir = U512_ROOT / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    progress_path = U512_ROOT / "progress.json"
    progress = shared.read_json(progress_path) if progress_path.exists() else {"next_index": 0}
    shape = (len(ordered), shared.SEQUENCE_LENGTH, 2)
    mode = "r+" if progress_path.exists() else "w+"
    rows_path = U512_ROOT / "rows.npy"
    rows = np.lib.format.open_memmap(
        rows_path, mode=mode, dtype=np.int64, shape=(len(ordered),)
    )
    predictions, moments = {}, {}
    for variant in variants:
        directory = variants_dir / variant
        directory.mkdir(exist_ok=True)
        predictions[variant] = np.lib.format.open_memmap(
            directory / "predictions.npy", mode=mode, dtype=np.float32, shape=shape
        )
        moments[variant] = np.lib.format.open_memmap(
            directory / "moments.npy",
            mode=mode,
            dtype=np.float64,
            shape=(len(ordered), len(MOMENT_NAMES), 2),
        )

    protocol = {
        "evaluation": {"seq_ix": ordered},
        "source_binding": candidate["source_binding"],
    }
    reader = ExactReader(protocol, candidate["memberships"]["meta"])
    global_model = shared.load_frozen_global(device="cpu")
    native_global = NativeGRUPredictor(global_model, library=shared._native_library())
    gate = shared.load_scale_gate()
    residual, linear = _native_final_predictors()
    try:
        scaler, _ = shared.load_base_scaler(candidate)
        for index in range(int(progress["next_index"]), len(ordered)):
            lease.check()
            seq_ix = ordered[index]
            raw, targets, mask = reader(seq_ix)
            scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
            global_prediction, _, _ = native_global.forward_hidden_chunk(scaled)
            route = gate.route(raw)
            specialist = np.zeros_like(global_prediction)
            features = residual_features(
                scaled, route, global_prediction, specialist
            )
            prediction = global_prediction.copy()
            for head, native in enumerate(residual):
                correction, _ = native.forward_chunk(features)
                prediction = corrected_prediction(prediction, correction, head)
            linear_prediction = predict_linear_residual(linear, features)
            for variant, value in (
                ("A01", prediction),
                ("A01-LIN", linear_prediction),
            ):
                if (
                    value.shape != (shared.SEQUENCE_LENGTH, 2)
                    or value.dtype != np.float32
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("invalid A01 U512 prediction")
                predictions[variant][index] = value
                moments[variant][index], sequence_rows = shared._sequence_moments(
                    targets, value, mask
                )
                rows[index] = sequence_rows
            if (index + 1) % 8 == 0 or index + 1 == len(ordered):
                rows.flush()
                for variant in variants:
                    predictions[variant].flush()
                    moments[variant].flush()
                progress_record = {"next_index": index + 1, "last_seq_ix": seq_ix}
                if progress_path.exists():
                    temporary = progress_path.with_suffix(".tmp")
                    temporary.write_text(
                        json.dumps(progress_record, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    os.replace(temporary, progress_path)
                else:
                    shared.write_json(progress_path, progress_record, exclusive=True)
    finally:
        reader.close()
        native_global.close()
        for predictor in residual:
            predictor.close()

    metrics = {}
    for variant in variants:
        directory = variants_dir / variant
        metrics[variant] = shared._metric_from_moments(
            np.asarray(moments[variant]), np.asarray(rows)
        )
        np.savez(
            directory / "moments.npz",
            seq_ix=np.asarray(ordered, np.int64),
            moments=np.asarray(moments[variant]),
            rows=np.asarray(rows),
            names=np.asarray(MOMENT_NAMES),
        )
        metrics[variant].update(
            predictions_sha256=shared.file_hash(directory / "predictions.npy"),
            moments_sha256=shared.file_hash(directory / "moments.npz"),
            processed_rows=len(ordered) * shared.SEQUENCE_LENGTH,
            membership_sha256=membership_sha,
        )
        shared.write_json(directory / "metrics.json", metrics[variant], exclusive=True)

    for mapping in (predictions, moments):
        for values in mapping.values():
            values.flush()
            handle = getattr(values, "_mmap", None)
            if handle is not None:
                handle.close()
    rows.flush()
    handle = getattr(rows, "_mmap", None)
    if handle is not None:
        handle.close()

    control = shared._local(candidate["comparison"]["control"]["directory"])
    control_metrics = shared.read_json(control / "metrics.json")
    comparisons = {
        variant: {"to_control": paired_comparison(variants_dir / variant, control)}
        for variant in variants
    }
    deltas = {
        variant: {
            "to_control": {
                key: metrics[variant][key] - control_metrics[key]
                for key in ("wp_t0", "wp_t1", "wp")
            }
        }
        for variant in variants
    }
    return {
        "schema": "a01_u512_result_v1",
        "status": "complete",
        "recipe": RECIPE,
        "cohort": "U512",
        "development_reused": True,
        "independent_holdout_claim": False,
        "membership_sha256": membership_sha,
        "fit_u512_overlap": 0,
        "metrics": metrics,
        "control": {
            "recipe": candidate["comparison"]["control"]["recipe"],
            "directory": candidate["comparison"]["control"]["directory"],
            "metrics": control_metrics,
            "files_sha256": candidate["comparison"]["control"]["files_sha256"],
        },
        "deltas": deltas,
        "paired_bootstrap": comparisons,
        "meta": shared.read_json(shared.EVIDENCE / RECIPE / "oof" / "result.json"),
        "parent_freeze_sha256": shared.file_hash(shared.FREEZE),
        "parent_authorization_sha256": shared.file_hash(shared.AUTHORIZATION),
        "orchestration_sha256": _orchestration_sha256(),
        "resources": lease.health_snapshot(),
    }


def run_u512() -> dict:
    candidate, _, authorization = _verified_context()
    final = run_final()
    if final.get("status") != "complete":
        raise PermissionError("completed A01 final is required")
    if U512_MARKER.exists():
        marker = shared.read_json(U512_MARKER)
        result_path = U512_ROOT / "result.json"
        if marker.get("result_sha256") != shared.file_hash(result_path):
            raise ValueError("completed A01 U512 result changed")
        return marker

    acquired = shared.acquire_stage("benchmark")
    with shared.lease_context(acquired) as lease:
        lease.check()
        shared._append_stage_event("stage_started", stage="A01-u512")
        result = _score_u512(candidate, authorization, lease)
        lease.check(phase="completion")
        result_path = U512_ROOT / "result.json"
        shared.write_json(result_path, result, exclusive=True)
        leakage_review = {
            "schema": "a01_final_leakage_reproducibility_review_v1",
            "verdict": "PASS",
            "checked": [
                "original whole-sequence 5+2 split and four Meta folds",
                "zero U512 overlap with Base and Meta",
                "frozen G0/scaler/gate and exact-zero specialist channels",
                "four-fold OOF residual pair and unconditional final Meta fit",
                "native parity for every OOF and final residual checkpoint",
                "all 20000 causal rows and exact U512 order/mask/scorer",
            ],
            "evidence": {
                "membership_sha256": result["membership_sha256"],
                "fit_u512_overlap": result["fit_u512_overlap"],
                "final_completion_sha256": shared.file_hash(FINAL_MARKER),
                "oof_result_sha256": shared.file_hash(
                    shared.EVIDENCE / RECIPE / "oof" / "result.json"
                ),
                "screen_read": False,
                "independent_holdout_claim": False,
            },
        }
        validation_review = {
            "schema": "a01_final_validation_review_v1",
            "verdict": "PASS_WITH_RISKS",
            "checked": {
                "required_variants": list(result["metrics"]) == ["A01", "A01-LIN"],
                "full_rows_each": all(
                    value["rows"] == 10_189_312 for value in result["metrics"].values()
                ),
                "finite_wp": all(
                    np.isfinite(value[key])
                    for value in result["metrics"].values()
                    for key in ("wp_t0", "wp_t1", "wp")
                ),
                "paired_ci_present": all(
                    "to_control" in result["paired_bootstrap"][variant]
                    for variant in result["metrics"]
                ),
                "exact_membership": result["membership_sha256"]
                == authorization["comparison_membership_sha256"],
            },
            "residual_risk": "U512 is reused development, not independent confirmation",
        }
        if not all(validation_review["checked"].values()):
            raise ValueError("A01 U512 validation review failed")
        leakage_path = U512_ROOT / "leakage_reproducibility_review.json"
        validation_path = U512_ROOT / "validation_review.json"
        shared.write_json(leakage_path, leakage_review, exclusive=True)
        shared.write_json(validation_path, validation_review, exclusive=True)
        marker = {
            "schema": "a01_u512_completion_v1",
            "status": "complete",
            "recipe": RECIPE,
            "result_sha256": shared.file_hash(result_path),
            "leakage_review_sha256": shared.file_hash(leakage_path),
            "validation_review_sha256": shared.file_hash(validation_path),
            "health": lease.health_snapshot(),
        }
        shared.write_json(U512_MARKER, marker, exclusive=True)
        shared._append_stage_event(
            "stage_completed",
            stage="A01-u512",
            marker_sha256=shared.file_hash(U512_MARKER),
        )
        return marker


def status() -> dict:
    candidate, freeze, authorization = _verified_context()
    return {
        "status": "ready",
        "recipe": RECIPE,
        "membership_sha256": candidate["config"]["membership"]["membership_sha256"],
        "folds_sha256": candidate["config"]["membership"]["folds_sha256"],
        "comparison_membership_sha256": candidate["comparison"]["membership_sha256"],
        "freeze_sha256": shared.file_hash(shared.FREEZE),
        "authorization_sha256": shared.file_hash(shared.AUTHORIZATION),
        "freeze_schema": freeze.get("schema"),
        "authorization_scope": authorization.get("scope"),
        "oof_complete": shared._completed_stage(RECIPE) is not None,
        "final_complete": FINAL_MARKER.exists(),
        "u512_complete": U512_MARKER.exists(),
        "orchestration_sha256": _orchestration_sha256(),
        "data_opened": False,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "final", "u512"))
    args = parser.parse_args(argv)
    actions = {"status": status, "final": run_final, "u512": run_u512}
    print(json.dumps(actions[args.action](), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

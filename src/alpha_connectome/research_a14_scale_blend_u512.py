"""Post-hoc exact U512 diagnostic for the frozen conditional A14/K1 formula.

The Meta gate remains failed under its predeclared threshold.  This module only
applies the already selected full-Meta formula to the canonical ordered U512
membership after an explicit user override.  It performs no model fit and does
not publish to docs/model_results.md.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import (MOMENT_NAMES, canonical_hash, file_hash, paired_comparison,
                       utc_now, write_json)
from .research_residual_ensemble import (_moments, _pool, convex_prediction)


ROOT = Path(__file__).resolve().parents[2]
PARENT_FREEZE = ROOT / "configs/experiment_a14_scale_blend_v1.r7.freeze.json"
PARENT_SELECTION = ROOT / "artifacts/runs/a14_scale_blend_20261104/selection.json"
PARENT_SELECTION_COMPLETE = ROOT / "artifacts/runs/a14_scale_blend_20261104/selection.complete.json"
META_CANDIDATE = ROOT / "artifacts/runs/a14_scale_blend_20261104/meta_candidate/metrics.json"
META_CONTROL = ROOT / "artifacts/runs/a14_scale_blend_20261104/meta_control/metrics.json"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"
A14_CONTROL = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW"
A10C_PREDICTIONS = ROOT / "artifacts/runs/residual_catboost_a10c_20261102/benchmark/attempt_001/A10C/predictions.npy"
A10L_PREDICTIONS = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/benchmark/attempt_001/A10L/predictions.npy"
LIN_PREDICTIONS = ROOT / "artifacts/runs/universal_compare_u512_20261102/five_plus_two_lin/predictions.npy"
PROTOCOL = ROOT / "configs/experiment_a14_scale_blend_v1.r8.u512.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_a14_scale_blend_v1.r8.u512.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_a14_scale_blend_v1.r8.u512.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_a14_scale_blend_v1.r8.u512.validation_review.json"
OUTPUT = ROOT / "artifacts/runs/a14_scale_blend_20261104/posthoc_u512"
EXPECTED_PARENT_SHA = "346ca12ac55af85994206eadc177b2d1980615588e084c82127e418ed69c7226"
EXPECTED_U512_SHA = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _digest(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _bindings() -> dict:
    paths = {
        "parent_freeze": PARENT_FREEZE,
        "parent_selection": PARENT_SELECTION,
        "parent_selection_complete": PARENT_SELECTION_COMPLETE,
        "meta_candidate_metrics": META_CANDIDATE,
        "meta_control_metrics": META_CONTROL,
        "u512_config": U512_CONFIG,
        "a14_control_predictions": A14_CONTROL / "predictions.npy",
        "a14_control_metrics": A14_CONTROL / "metrics.json",
        "a14_control_moments": A14_CONTROL / "moments.npz",
        "a10c_predictions": A10C_PREDICTIONS,
        "a10l_predictions": A10L_PREDICTIONS,
        "lin_predictions": LIN_PREDICTIONS,
        "implementation": Path(__file__),
        "cli": ROOT / "scripts/score_a14_scale_blend_posthoc_u512.py",
        "metric": ROOT / "src/alpha_connectome/metric.py",
        "runtime_research": ROOT / "src/alpha_connectome/research.py",
        "runtime_scale": ROOT / "src/alpha_connectome/research_scale.py",
        "runtime_scale_compare": ROOT / "src/alpha_connectome/research_scale_compare.py",
        "runtime_catboost_residual": ROOT / "src/alpha_connectome/research_catboost_residual.py",
        "runtime_residual_ensemble": ROOT / "src/alpha_connectome/research_residual_ensemble.py",
        "data_contract": ROOT / "docs/data_contract.md",
    }
    return {name: {"path": path.relative_to(ROOT).as_posix(),
                   "sha256": file_hash(path), "bytes": path.stat().st_size}
            for name, path in paths.items()}


def inspect() -> dict:
    if file_hash(PARENT_FREEZE) != EXPECTED_PARENT_SHA:
        raise ValueError("A14/K1 r7 parent freeze changed")
    selection = _json(PARENT_SELECTION)
    complete = _json(PARENT_SELECTION_COMPLETE)
    if (selection.get("schema") != "a14_scale_blend_selection_v1"
            or selection.get("status") != "selected_meta_only"
            or selection.get("u512_opened") is not False
            or complete.get("selection_sha256") != file_hash(PARENT_SELECTION)):
        raise ValueError("completed frozen K1 selection required")
    candidate, control = _json(META_CANDIDATE), _json(META_CONTROL)
    delta = {key: candidate[key] - control[key] for key in ("wp_t0", "wp_t1", "wp")}
    parent = _json(PARENT_FREEZE)
    acceptance = parent["recipe"]["acceptance"]
    gate = (delta["wp"] >= acceptance["minimum_crossfit_mean_delta"]
            and delta["wp_t0"] >= acceptance["minimum_crossfit_target_delta"]
            and delta["wp_t1"] >= acceptance["minimum_crossfit_target_delta"])
    if gate:
        raise ValueError("post-hoc override is only bound to the observed negative Meta gate")
    u512 = _json(U512_CONFIG)
    membership = [int(value) for value in u512["ordered_seq_ix"]]
    if (len(membership) != 512 or canonical_hash(membership) != EXPECTED_U512_SHA
            or u512.get("membership_sha256") != EXPECTED_U512_SHA):
        raise ValueError("canonical U512 membership changed")
    control_u512 = _json(A14_CONTROL / "metrics.json")
    if (control_u512.get("membership_sha256") != EXPECTED_U512_SHA
            or control_u512.get("sequence_count") != 512
            or control_u512.get("rows") != 10_189_312):
        raise ValueError("A14 U512 control binding changed")
    return {"selection": selection, "meta_candidate": candidate,
            "meta_control": control, "meta_delta": delta,
            "membership": membership, "u512_control": control_u512}


def freeze() -> dict:
    if PROTOCOL.exists():
        existing = _json(PROTOCOL)
        if existing.get("source_bindings") != _bindings():
            raise ValueError("existing U512 amendment freeze changed")
        return {"status": "already_frozen", "freeze_sha256": file_hash(PROTOCOL)}
    inspected = inspect()
    formula = inspected["selection"]["final"]
    record = {
        "schema": "a14_scale_blend_posthoc_u512_freeze_v1",
        "status": "frozen_pending_reviews_and_authorization",
        "parent_freeze_sha256": EXPECTED_PARENT_SHA,
        "scope": "Exact ordered U512 diagnostic of frozen K1 after negative Meta gate; no fit, tuning, Screen/Confirm, valid, ZIP, submission or docs publication.",
        "interpretation": "post-hoc development diagnostic; the original frozen Meta gate remains failed",
        "formula": formula,
        "formula_sha256": _digest(formula),
        "meta": {"candidate": inspected["meta_candidate"],
                 "control": inspected["meta_control"],
                 "delta": inspected["meta_delta"], "frozen_gate_passed": False},
        "comparison_binding": {
            "membership": "exact ordered U512",
            "membership_sha256": EXPECTED_U512_SHA,
            "sequence_count": 512, "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "control": "A14-ENS: BLEND-RAW",
            "control_metrics": inspected["u512_control"],
            "scorer": "canonical pooled Global WP; need_prediction; float32; clip[-2,2]; abs(clipped target)",
        },
        "permissions_required": {"u512_data_read": True, "u512_score": True,
                                 "new_fit": False, "docs_model_results_write": False},
        "source_bindings": _bindings(), "created_utc": utc_now(),
    }
    write_json(PROTOCOL, record, exclusive=True)
    return {"status": "frozen", "freeze_sha256": file_hash(PROTOCOL)}


def authorize(user_command: str) -> dict:
    if AUTHORIZATION.exists():
        return _json(AUTHORIZATION)
    protocol = _json(PROTOCOL)
    freeze_sha = file_hash(PROTOCOL)
    for path, schema in ((LEAKAGE_REVIEW, "a14_scale_blend_posthoc_u512_leakage_review_v1"),
                         (VALIDATION_REVIEW, "a14_scale_blend_posthoc_u512_validation_review_v1")):
        review = _json(path)
        if (review.get("schema") != schema or review.get("freeze_sha256") != freeze_sha
                or review.get("verdict") not in ("PASS", "PASS_WITH_RISKS")):
            raise PermissionError("positive SHA-bound reviews required")
    if protocol.get("status") != "frozen_pending_reviews_and_authorization":
        raise ValueError("invalid post-hoc U512 freeze")
    record = {
        "schema": "a14_scale_blend_posthoc_u512_authorization_v1",
        "status": "authorized", "freeze_sha256": freeze_sha,
        "user_command": user_command,
        "permissions": {"u512_data_read": True, "u512_score": True,
                        "new_fit": False, "docs_model_results_write": False},
        "negative_meta_gate_acknowledged": True,
        "posthoc_development_diagnostic": True, "created_utc": utc_now(),
    }
    write_json(AUTHORIZATION, record, exclusive=True)
    return record


def _verify_authorized() -> dict:
    inspected = inspect()
    protocol, authorization = _json(PROTOCOL), _json(AUTHORIZATION)
    if (authorization.get("status") != "authorized"
            or authorization.get("freeze_sha256") != file_hash(PROTOCOL)
            or authorization.get("permissions") != {
                "u512_data_read": True, "u512_score": True,
                "new_fit": False, "docs_model_results_write": False}):
        raise PermissionError("exact post-hoc U512 authorization required")
    if protocol.get("source_bindings") != _bindings():
        raise ValueError("post-hoc U512 source binding changed")
    return inspected


def score() -> dict:
    complete = OUTPUT / "complete.json"
    if complete.is_file():
        return _json(OUTPUT / "result.json")
    inspected = _verify_authorized()
    if OUTPUT.exists():
        raise FileExistsError("incomplete post-hoc U512 output exists; do not overwrite")
    OUTPUT.mkdir(parents=True)
    import torch  # noqa: F401 -- preserve proven Windows DLL import order
    from . import research_catboost_residual as cat
    from .research_scale_compare import ExactReader

    cat_inspected = cat.inspect_protocol()
    reader = ExactReader(cat._reader_protocol(cat_inspected, include_confirm=True),
                         cat_inspected["memberships"]["meta"])
    arrays = [
        np.load(A10C_PREDICTIONS, mmap_mode="r", allow_pickle=False),
        np.load(A10L_PREDICTIONS, mmap_mode="r", allow_pickle=False),
        np.load(LIN_PREDICTIONS, mmap_mode="r", allow_pickle=False).reshape(512, SEQUENCE_LENGTH, 2),
    ]
    control_predictions = np.load(A14_CONTROL / "predictions.npy", mmap_mode="r", allow_pickle=False)
    expected_shape = (512, SEQUENCE_LENGTH, 2)
    if any(value.shape != expected_shape or value.dtype != np.float32 for value in arrays):
        raise ValueError("U512 source prediction shape/dtype changed")
    if control_predictions.shape != expected_shape or control_predictions.dtype != np.float32:
        raise ValueError("A14 control prediction shape/dtype changed")
    prediction_map = np.lib.format.open_memmap(
        OUTPUT / "predictions.npy", mode="w+", dtype=np.float32, shape=expected_shape)
    sequence_moments = np.empty((512, len(MOMENT_NAMES), 2), np.float64)
    rows = np.empty(512, np.int64)
    route_counts = np.zeros(4, np.int64)
    metric = GlobalWeightedPearson()
    formula = inspected["selection"]["final"]
    try:
        with _pool().acquire("residual_ensemble", "u512") as lease:
            for position, seq in enumerate(inspected["membership"]):
                with lease.unit():
                    raw, target, mask = reader(seq)
                    route = int(cat_inspected["candidate"]["gate"].route(raw))
                    route_counts[route] += 1
                    weights = np.asarray([formula[target_index]["weights"][route]
                                          for target_index in range(2)], np.float32)
                    weights[:, 2] = np.float32(1.0) - weights[:, 0] - weights[:, 1]
                    prediction = convex_prediction([value[position] for value in arrays], weights)
                    if not np.array_equal(prediction[:, 0], control_predictions[position, :, 0]):
                        raise ValueError("K1 t0 must exactly replay A14 control")
                    prediction_map[position] = prediction
                    one = GlobalWeightedPearson(); one.update(target, prediction, mask)
                    sequence_moments[position] = _moments(one)
                    rows[position] = int(mask.sum())
                    metric.update(target, prediction, mask)
            prediction_map.flush()
            metrics = {**metric.result(), "sequence_count": 512,
                       "membership_sha256": canonical_hash(inspected["membership"]),
                       "predictions_sha256": file_hash(OUTPUT / "predictions.npy")}
            np.savez(OUTPUT / "moments.npz",
                     seq_ix=np.asarray(inspected["membership"], np.int64),
                     moments=sequence_moments, rows=rows, names=np.asarray(MOMENT_NAMES))
            metrics["moments_sha256"] = file_hash(OUTPUT / "moments.npz")
            write_json(OUTPUT / "metrics.json", metrics, exclusive=True)
            control = inspected["u512_control"]
            delta = {key: metrics[key] - control[key] for key in ("wp_t0", "wp_t1", "wp")}
            result = {
                "schema": "a14_scale_blend_posthoc_u512_result_v1",
                "status": "complete", "development_reused": True,
                "independent_holdout_claim": False, "posthoc_after_negative_meta_gate": True,
                "membership_sha256": EXPECTED_U512_SHA,
                "candidate": metrics, "control": control, "delta": delta,
                "paired": paired_comparison(OUTPUT, A14_CONTROL),
                "route_counts": route_counts.tolist(),
                "formula_sha256": _digest(formula),
                "freeze_sha256": file_hash(PROTOCOL),
                "authorization_sha256": file_hash(AUTHORIZATION),
                "new_fit_performed": False, "docs_model_results_modified": False,
                "resources": lease.check(force=True), "created_utc": utc_now(),
            }
            write_json(OUTPUT / "result.json", result, exclusive=True)
            write_json(complete, {"status": "complete",
                                  "result_sha256": file_hash(OUTPUT / "result.json"),
                                  "created_utc": utc_now()}, exclusive=True)
            return result
    finally:
        reader.close()
        for value in [*arrays, control_predictions]:
            if getattr(value, "_mmap", None) is not None:
                value._mmap.close()


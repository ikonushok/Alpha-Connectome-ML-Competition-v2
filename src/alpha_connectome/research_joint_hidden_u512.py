"""One authorized exact-U512 evaluation of the frozen post-hoc JH01 head."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Mapping

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import MOMENT_NAMES, bootstrap_scores, canonical_hash, file_hash, write_json
from .research_joint_hidden_meta_head import (
    E10StateExtractor,
    build_head_features,
    metric_moments,
    predict_head_gpu,
)


ROOT = Path(__file__).resolve().parents[2]
U512_SHA = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
FREEZE = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r6.u512.freeze.json"
AUTHORIZATION = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r6.u512.authorization.json"
LEAKAGE_REVIEW = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r6.u512.leakage_review.json"
VALIDATION_REVIEW = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r6.u512.validation_review.json"
OUTPUT = ROOT / "artifacts/runs/research_v2/joint_hidden_meta_head_20261109/u512_override_001"
U512 = ROOT / "configs/universal_compare_u512.json"
R4 = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r4.freeze.json"
R5 = ROOT / "configs/experiment_joint_hidden_meta_head_v1.r5.submission_override.json"
META_RESULT = ROOT / "artifacts/runs/research_v2/joint_hidden_meta_head_20261109/attempt_001/result.json"
FINAL = ROOT / "artifacts/runs/research_v2/joint_hidden_meta_head_20261109/submission_override_001"
FINAL_MODEL = FINAL / "final_model.npz"
FINAL_FIT = FINAL / "final_fit.json"
FAST = ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/fast_160_80_112"
FAST_PREDICTIONS = FAST / "predictions.npy"
FAST_MOMENTS = FAST / "moments.npz"
FAST_RESULT = FAST / "result.json"
FAST_PROTOCOL = FAST / "protocol.freeze.json"
E10 = ROOT / "artifacts/runs/research_v2/T01/e10_s17_base6144"
E10_PREDICTIONS = E10 / "u512/predictions.npy"
E10_FIT = E10 / "fit.membership.json"
A16 = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512"
BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 20261109
PERMISSIONS = {
    "u512_data_read": True,
    "u512_gpu_inference": True,
    "u512_score": True,
    "new_fit": False,
    "recipe_or_membership_change": False,
    "platform_upload": False,
    "git_publication": False,
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _source_paths() -> list[Path]:
    return [
        Path(__file__),
        ROOT / "scripts/run_joint_hidden_u512.py",
        ROOT / "src/alpha_connectome/research_joint_hidden_meta_head.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/research.py",
        ROOT / "src/alpha_connectome/research_scale_compare.py",
        ROOT / "docs/data_contract.md",
        U512,
        R4,
        R5,
        META_RESULT,
        FINAL_MODEL,
        FINAL_FIT,
        FAST_PREDICTIONS,
        FAST_MOMENTS,
        FAST_RESULT,
        FAST_PROTOCOL,
        E10 / "epoch-010.pt",
        E10 / "scaler.npz",
        E10_FIT,
        E10_PREDICTIONS,
        A16 / "metrics.json",
        A16 / "moments.npz",
    ]


def _bindings() -> dict:
    return {
        path.relative_to(ROOT).as_posix(): {
            "sha256": file_hash(path),
            "bytes": path.stat().st_size,
        }
        for path in _source_paths()
    }


def inspect() -> dict:
    u512, recipe, override = _read(U512), _read(R4), _read(R5)
    ids = [int(value) for value in u512["ordered_seq_ix"]]
    if (u512.get("schema") != "universal_comparison_u512_v1"
            or len(ids) != 512 or len(set(ids)) != 512
            or canonical_hash(ids) != U512_SHA
            or u512.get("membership_sha256") != U512_SHA):
        raise ValueError("immutable exact ordered U512 binding changed")
    comparison = recipe["comparison_binding"]
    if (comparison.get("membership_sha256") != U512_SHA
            or comparison.get("sequence_count") != 512
            or recipe["split"].get("u512_overlap") != 0
            or recipe["split"].get("base_u512_overlap") != 0):
        raise ValueError("JH01 recipe is not bound cleanly to exact U512")
    if (override.get("comparison_binding", {}).get("membership_sha256") != U512_SHA
            or override.get("comparison_binding", {}).get("replacement_allowed") is not False):
        raise ValueError("post-hoc override changed the common U512 binding")
    meta = _read(META_RESULT)
    if (meta.get("gate", {}).get("decision") != "STOP" or meta.get("final_fit") is not False):
        raise ValueError("observed frozen Meta STOP changed")
    final = _read(FINAL_FIT)
    if (final.get("status") != "complete" or final.get("posthoc_override") is not True
            or final.get("model_sha256") != file_hash(FINAL_MODEL)
            or final.get("u512_membership_sha256") != U512_SHA):
        raise ValueError("post-hoc final JH01 model binding changed")
    fast_result, fast_protocol = _read(FAST_RESULT), _read(FAST_PROTOCOL)
    if (fast_result.get("status") != "PASS"
            or fast_result.get("membership_sha256") != U512_SHA
            or fast_result.get("prediction_sha256") != file_hash(FAST_PREDICTIONS)
            or fast_result.get("moments_sha256") != file_hash(FAST_MOMENTS)
            or fast_protocol.get("comparison", {}).get("ordered_seq_ix") != ids):
        raise ValueError("frozen FAST U512 control changed")
    a16 = _read(A16 / "metrics.json")
    if (a16.get("membership_sha256") != U512_SHA
            or a16.get("sequence_count") != 512
            or a16.get("rows") != 10_189_312
            or a16.get("moments_sha256") != file_hash(A16 / "moments.npz")):
        raise ValueError("canonical A16 U512 control changed")
    e10_fit = set(map(int, _read(E10_FIT)["seq_ix"]))
    if e10_fit & set(ids):
        raise ValueError("E10 fit membership overlaps exact U512")
    expected = (512, SEQUENCE_LENGTH, 2)
    for path in (FAST_PREDICTIONS, E10_PREDICTIONS):
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if value.shape != expected or value.dtype != np.float32:
                raise ValueError(f"invalid frozen U512 array: {path}")
        finally:
            if value._mmap is not None:
                value._mmap.close()
    with np.load(FINAL_MODEL, allow_pickle=False) as model:
        if (model["coefficients"].shape != (2, 195)
                or model["intercept"].shape != (2,)
                or model["active"].shape != (2, 195)):
            raise ValueError("invalid frozen final JH01 model")
    return {
        "ids": ids,
        "u512": u512,
        "recipe": recipe,
        "fast_result": fast_result,
        "fast_protocol": fast_protocol,
        "a16": a16,
        "overlap": {"meta": 0, "base": 0, "e10_fit": 0},
    }


def freeze() -> dict:
    inspected = inspect()
    if FREEZE.exists():
        existing = _read(FREEZE)
        if existing.get("source_bindings") != _bindings():
            raise ValueError("existing JH01 U512 freeze differs from current sources")
        return {"status": "already_frozen", "freeze_sha256": file_hash(FREEZE)}
    record = {
        "schema": "joint_hidden_meta_head_u512_freeze_v1",
        "status": "frozen_pending_reviews_and_authorization",
        "scope": "One GPU inference/scoring pass of frozen JH01 on immutable exact ordered U512; no fit, tuning, alternate membership, valid score, platform upload or Git publication.",
        "scientific_context": {
            "meta_gate": "STOP",
            "posthoc_override": True,
            "development_reused": True,
            "independent_holdout_claim": False,
        },
        "comparison_binding": {
            "evaluation": "exact ordered U512",
            "membership_sha256": U512_SHA,
            "ordered_seq_ix": inspected["ids"],
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "scorer": "src/alpha_connectome/metric.py:GlobalWeightedPearson",
            "mask": "need_prediction; rows 0..98 update state and are not scored",
            "control": {
                "name": "A16-ENS: A14 + A11L-LIN",
                "metrics": inspected["a16"],
            },
            "parent_fast": inspected["fast_result"]["metrics"]["fast"],
            "overlap": inspected["overlap"],
        },
        "candidate": {
            "name": "JH01",
            "model_sha256": file_hash(FINAL_MODEL),
            "upstream_fast_predictions_sha256": file_hash(FAST_PREDICTIONS),
            "e10_checkpoint_sha256": file_hash(E10 / "epoch-010.pt"),
            "device": "cuda:0",
            "prediction_dtype": "float32",
        },
        "bootstrap": {
            "repetitions": BOOTSTRAP_REPETITIONS,
            "seed": BOOTSTRAP_SEED,
            "unit": "whole sequence",
        },
        "gate": {
            "candidate_mean_at_least": 0.45,
            "candidate_mean_strictly_above_fast": True,
            "both_target_deltas_vs_fast_strictly_above_zero": True,
            "paired95_mean_delta_vs_fast_lower_strictly_above_zero": True,
        },
        "permissions_required": PERMISSIONS,
        "source_bindings": _bindings(),
        "created_utc": _utc(),
    }
    write_json(FREEZE, record, exclusive=True)
    return {"status": "frozen", "freeze_sha256": file_hash(FREEZE)}


def authorize(user_command: str) -> dict:
    if not user_command.strip():
        raise ValueError("nonempty user command required")
    freeze_record = _read(FREEZE)
    freeze_sha = file_hash(FREEZE)
    if freeze_record.get("status") != "frozen_pending_reviews_and_authorization":
        raise ValueError("invalid JH01 U512 freeze")
    for path, schema in (
        (LEAKAGE_REVIEW, "joint_hidden_meta_head_u512_leakage_review_v1"),
        (VALIDATION_REVIEW, "joint_hidden_meta_head_u512_validation_review_v1"),
    ):
        review = _read(path)
        if (review.get("schema") != schema or review.get("freeze_sha256") != freeze_sha
                or review.get("verdict") not in {"PASS", "PASS_WITH_RISKS"}):
            raise PermissionError("positive SHA-bound U512 reviews required")
    if AUTHORIZATION.exists():
        existing = _read(AUTHORIZATION)
        if existing.get("freeze_sha256") != freeze_sha:
            raise ValueError("existing authorization binds another freeze")
        return existing
    record = {
        "schema": "joint_hidden_meta_head_u512_authorization_v1",
        "status": "authorized",
        "freeze_sha256": freeze_sha,
        "user_command": user_command,
        "permissions": PERMISSIONS,
        "created_utc": _utc(),
    }
    write_json(AUTHORIZATION, record, exclusive=True)
    return record


def _verify_authority() -> tuple[dict, dict]:
    inspected = inspect()
    freeze_record, authorization = _read(FREEZE), _read(AUTHORIZATION)
    if freeze_record.get("source_bindings") != _bindings():
        raise ValueError("JH01 U512 sources changed after freeze")
    if (authorization.get("status") != "authorized"
            or authorization.get("freeze_sha256") != file_hash(FREEZE)
            or authorization.get("permissions") != PERMISSIONS):
        raise PermissionError("exact JH01 U512 authorization required")
    return inspected, freeze_record


def _paired(candidate: np.ndarray, reference: np.ndarray, indices: np.ndarray) -> dict:
    difference = bootstrap_scores(candidate, indices) - bootstrap_scores(reference, indices)
    ci = np.quantile(difference, [0.025, 0.975], axis=0)
    mean_ci = np.quantile(difference.mean(axis=1), [0.025, 0.975])
    return {
        "repetitions": len(indices),
        "seed": BOOTSTRAP_SEED,
        "ci95_delta_t0": ci[:, 0].tolist(),
        "ci95_delta_t1": ci[:, 1].tolist(),
        "ci95_delta_mean": mean_ci.tolist(),
    }


def u512_gate_decision(candidate: Mapping, fast: Mapping, paired_fast: Mapping) -> dict:
    delta = {key: float(candidate[key] - fast[key]) for key in ("wp_t0", "wp_t1", "wp")}
    checks = {
        "candidate_mean_at_least_0_45": float(candidate["wp"]) >= 0.45,
        "candidate_mean_strictly_above_fast": delta["wp"] > 0,
        "both_target_deltas_vs_fast_strictly_above_zero": delta["wp_t0"] > 0 and delta["wp_t1"] > 0,
        "paired95_mean_delta_vs_fast_lower_strictly_above_zero": paired_fast["ci95_delta_mean"][0] > 0,
    }
    return {"decision": "PASS" if all(checks.values()) else "STOP", "checks": checks, "delta": delta}


def score() -> dict:
    complete = OUTPUT / "complete.json"
    if complete.exists():
        return _read(OUTPUT / "result.json")
    inspected, freeze_record = _verify_authority()
    if OUTPUT.exists():
        raise FileExistsError("incomplete JH01 U512 evidence exists; preserve it for review")
    OUTPUT.mkdir(parents=True)
    import torch
    from .research_scale_compare import ExactReader
    from .research_scale_io import Ledger

    if not torch.cuda.is_available():
        raise RuntimeError("JH01 U512 inference requires CUDA; CPU fallback is forbidden")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    ids = inspected["ids"]
    with np.load(FINAL_MODEL, allow_pickle=False) as saved:
        model = {name: saved[name].copy() for name in ("coefficients", "intercept", "active")}
    fast = np.load(FAST_PREDICTIONS, mmap_mode="r", allow_pickle=False)
    saved_e10 = np.load(E10_PREDICTIONS, mmap_mode="r", allow_pickle=False)
    predictions = np.lib.format.open_memmap(
        OUTPUT / "predictions.npy", mode="w+", dtype=np.float32,
        shape=(512, SEQUENCE_LENGTH, 2),
    )
    candidate_total = GlobalWeightedPearson()
    candidate_moments = np.empty((512, len(MOMENT_NAMES), 2), np.float64)
    rows = np.empty(512, np.int64)
    reader = extractor = None
    ledger = Ledger(OUTPUT)
    started = time.perf_counter()
    e10_max_abs = 0.0
    try:
        ledger.append("u512_started", freeze_sha256=file_hash(FREEZE), sequences=512)
        reader = ExactReader(
            {"source_binding": inspected["fast_protocol"]["source_binding"],
             "evaluation": {"seq_ix": ids}},
            [],
        )
        extractor = E10StateExtractor(device="cuda:0")
        for position, seq_ix in enumerate(ids):
            raw, targets, mask = reader(seq_ix)
            lower, upper, e10 = extractor.extract(raw)
            drift = float(np.max(np.abs(e10 - saved_e10[position])))
            e10_max_abs = max(e10_max_abs, drift)
            if drift > 2e-5:
                raise ValueError(f"frozen E10 U512 replay drift at position {position}: {drift}")
            features = build_head_features(fast[position], e10, upper, lower)
            candidate = predict_head_gpu(features, model, device="cuda:0")
            predictions[position] = candidate
            candidate_total.update(targets, candidate, mask)
            candidate_moments[position], rows[position] = metric_moments(targets, candidate, mask)
            if (position + 1) % 32 == 0:
                predictions.flush()
                ledger.append("u512_progress", sequences=position + 1,
                              seconds=time.perf_counter() - started)
                print(f"JH01 exact U512 {position + 1}/512", flush=True)
        predictions.flush()
        if int(rows.sum()) != 10_189_312:
            raise ValueError("JH01 U512 scored-row coverage changed")
        candidate_metrics = candidate_total.result()
        if candidate_metrics["rows"] != 10_189_312 or candidate_metrics["undefined_targets"]:
            raise ValueError("undefined JH01 U512 metric")
        with np.load(FAST_MOMENTS, allow_pickle=False) as saved:
            if not np.array_equal(saved["seq_ix"], np.asarray(ids, np.int64)):
                raise ValueError("FAST moments membership changed")
            fast_moments = saved["fast"].copy()
        with np.load(A16 / "moments.npz", allow_pickle=False) as saved:
            if not np.array_equal(saved["seq_ix"], np.asarray(ids, np.int64)):
                raise ValueError("A16 moments membership changed")
            a16_moments = saved["moments"].copy()
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        indices = rng.integers(0, 512, size=(BOOTSTRAP_REPETITIONS, 512))
        paired_fast = _paired(candidate_moments, fast_moments, indices)
        paired_a16 = _paired(candidate_moments, a16_moments, indices)
        fast_metrics = inspected["fast_result"]["metrics"]["fast"]
        a16_metrics = inspected["a16"]
        gate = u512_gate_decision(candidate_metrics, fast_metrics, paired_fast)
        with (OUTPUT / "moments.npz").open("xb") as stream:
            np.savez_compressed(stream, seq_ix=np.asarray(ids, np.int64),
                                moments=candidate_moments, rows=rows,
                                names=np.asarray(MOMENT_NAMES))
        delta_a16 = {key: float(candidate_metrics[key] - a16_metrics[key])
                     for key in ("wp_t0", "wp_t1", "wp")}
        result = {
            "schema": "joint_hidden_meta_head_u512_result_v1",
            "status": "complete",
            "candidate": "JH01",
            "development_reused": True,
            "independent_holdout_claim": False,
            "posthoc_after_meta_stop": True,
            "membership_sha256": U512_SHA,
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "metrics": candidate_metrics,
            "control_fast": fast_metrics,
            "control_a16": a16_metrics,
            "delta_vs_fast": gate["delta"],
            "delta_vs_a16": delta_a16,
            "paired_vs_fast": paired_fast,
            "paired_vs_a16": paired_a16,
            "gate": gate,
            "prediction_sha256": file_hash(OUTPUT / "predictions.npy"),
            "moments_sha256": file_hash(OUTPUT / "moments.npz"),
            "final_model_sha256": file_hash(FINAL_MODEL),
            "freeze_sha256": file_hash(FREEZE),
            "authorization_sha256": file_hash(AUTHORIZATION),
            "e10_replay_max_abs": e10_max_abs,
            "seconds": time.perf_counter() - started,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated("cuda:0")),
            "new_fit_performed": False,
            "created_utc": _utc(),
        }
        write_json(OUTPUT / "result.json", result, exclusive=True)
        write_json(complete, {"status": "complete",
                              "result_sha256": file_hash(OUTPUT / "result.json"),
                              "created_utc": _utc()}, exclusive=True)
        ledger.append("u512_complete", result_sha256=file_hash(OUTPUT / "result.json"),
                      decision=gate["decision"])
        return result
    except BaseException as error:
        ledger.append("u512_failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        predictions.flush()
        ledger.close()
        if reader is not None:
            reader.close()
        for value in (fast, saved_e10):
            if value._mmap is not None:
                value._mmap.close()
        torch.cuda.empty_cache()


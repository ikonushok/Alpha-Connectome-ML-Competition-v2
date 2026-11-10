"""Frozen clean-cohort confirmation for the already selected T01 blend.

This is append-only evidence.  It does not alter the earlier T01 selection or
the explicitly non-comparable U512 diagnostic.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

import numpy as np

from .metric import GlobalWeightedPearson
from .research import MOMENT_NAMES, paired_comparison
from . import research_t01_prediction_only as prediction_only
from . import research_t01_u512_diagnostic as prior


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/runs/research_v2/T01/evaluation146_confirm_r2_20261106"
AUTHORIZATION = OUTPUT / "authorization.json"
FREEZE = OUTPUT / "protocol.freeze.json"
PREFLIGHT = OUTPUT / "preflight.json"
RESULT = OUTPUT / "result.json"
LEDGER = OUTPUT / "ledger.jsonl"
MANIFEST = OUTPUT / "manifest.json"
LEAKAGE_REVIEW = OUTPUT / "leakage_review.json"
VALIDATION_REVIEW = OUTPUT / "validation_review.json"

EXPECTED_MEMBERSHIP = prediction_only.EXPECTED_MEMBERSHIP_SHA["evaluation"]
EXPECTED_COUNT = prediction_only.EXPECTED_COUNTS["evaluation"]
EXPECTED_ROWS = EXPECTED_COUNT * (prediction_only.SEQUENCE_LENGTH - prediction_only.WARMUP_STEPS)
USER_COMMAND = "го; может быть и не стоит заморачиваться - так?"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _hash(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
        allow_nan=False).encode()).hexdigest()


def _write(path: Path | str, value: Mapping) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def _ledger(event: str, **details) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous, index = "0" * 64, 0
    if LEDGER.exists():
        lines = [line for line in LEDGER.read_text(encoding="utf-8").splitlines() if line]
        if lines:
            last = json.loads(lines[-1])
            previous, index = last["sha256"], int(last["index"]) + 1
    record = {"index": index, "event": event, "created_utc": _now(),
              "previous_sha256": previous, **details}
    record["sha256"] = _canonical(record)
    with LEDGER.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                allow_nan=False) + "\n")
    return record


def _sources() -> dict[str, Path]:
    manifest = _read(prior.PREDICTION_MANIFEST)
    evaluation = manifest["predictions"]["evaluation"]
    return {
        "implementation": Path(__file__),
        "cli": ROOT / "scripts/run_t01_evaluation146.py",
        "tests": ROOT / "tests/test_research_t01_evaluation146.py",
        "prediction_manifest": prior.PREDICTION_MANIFEST,
        "prediction_freeze": prior.PREDICTION_ROOT / "protocol.freeze.r2.json",
        "prediction_preflight": prior.PREDICTION_ROOT / "preflight.r2.json",
        "memberships": prior.MEMBERSHIPS,
        "candidate_protocol": prior.CANDIDATE_PROTOCOL,
        "selection_result": prior.SELECTION,
        "selection_freeze": prior.SELECTION_FREEZE,
        "metric": ROOT / "src/alpha_connectome/metric.py",
        "prior_blend_implementation": Path(prior.__file__),
        "evaluation_MG14_predictions": ROOT / evaluation["MG14"]["path"],
        "evaluation_A16_predictions": ROOT / evaluation["A16"]["path"],
        "evaluation_MG14_complete": (
            prior.PREDICTION_ROOT / "predictions/evaluation/MG14.complete.json"),
        "evaluation_A16_complete": (
            prior.PREDICTION_ROOT / "predictions/evaluation/A16.complete.json"),
    }


def authorize(user_command: str = USER_COMMAND) -> dict:
    if not user_command.strip():
        raise ValueError("explicit user command required")
    if AUTHORIZATION.exists():
        record = _read(AUTHORIZATION)
        if (record.get("status") != "authorized"
                or record.get("permissions", {}).get("evaluation146_target_read_and_scoring") is not True
                or record.get("permissions", {}).get("fit") is not False):
            raise ValueError("existing Evaluation146 authorization differs")
        return record
    record = {
        "schema": "research_v2_t01_evaluation146_authorization_v1",
        "status": "authorized", "created_utc": _now(),
        "user_command": user_command,
        "permissions": {
            "evaluation146_target_read_and_scoring": True,
            "fit": False, "u512_scoring": False, "submission": False,
            "candidate_or_weight_change": False,
        },
        "claim_limit": "clean known-lineage development confirmation; not an independent-holdout claim",
    }
    _write(AUTHORIZATION, record)
    _ledger("authorized", authorization_sha256=_hash(AUTHORIZATION))
    return record


def freeze() -> dict:
    authorization = _read(AUTHORIZATION)
    prediction = _read(prior.PREDICTION_MANIFEST)
    memberships = _read(prior.MEMBERSHIPS)
    selection = prior._verify_selection()
    if (authorization.get("status") != "authorized"
            or authorization["permissions"].get("candidate_or_weight_change") is not False
            or prediction.get("status") != "complete"
            or prediction.get("membership_binding_sha256") != prediction_only.EXPECTED_BINDING_SHA
            or memberships["evaluation"].get("membership_sha256") != EXPECTED_MEMBERSHIP
            or memberships["evaluation"].get("sequence_count") != EXPECTED_COUNT):
        raise PermissionError("exact frozen T01 Evaluation146 sources required")
    if FREEZE.exists():
        return verify_freeze()
    paths = _sources()
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing Evaluation146 source: {name}")
    weights = _read(prior.SELECTION)["selected_alpha_mg14"]
    if weights != selection["selected_alpha_mg14"]:
        raise ValueError("selected T01 weights changed")
    record = {
        "schema": "research_v2_t01_evaluation146_freeze_v1",
        "status": "frozen_before_evaluation146_target_read",
        "created_utc": _now(),
        "objective": "score the unchanged selected T01 blend against A16 on clean Evaluation146",
        "evaluation": {
            "membership_sha256": EXPECTED_MEMBERSHIP,
            "sequence_count": EXPECTED_COUNT,
            "scored_rows": EXPECTED_ROWS,
            "known_declared_overlap_with_MG14_A16_fit_meta": 0,
            "selection_overlap": 0,
            "target_read_before_freeze": False,
        },
        "candidate": {
            "weights_alpha_MG14_t0_t1": weights,
            "selection_freeze_sha256": _hash(prior.SELECTION_FREEZE),
            "selected_before_u512_open": True,
            "unchanged_after_u512_view": True,
        },
        "metric": {
            "implementation": "src/alpha_connectome/metric.py GlobalWeightedPearson",
            "mask": "need_prediction", "dtype": "float32", "clip": [-2, 2],
            "weight": "abs(clipped target)",
            "aggregation": "global pooled t0/t1 then arithmetic mean",
            "paired_interval": "1000 whole-sequence bootstrap; seed 17; percentile 95%",
        },
        "control": {"id": "A16-ENS", "same_membership_and_scorer": True},
        "files_sha256": {name: _hash(path) for name, path in paths.items()},
        "permissions": authorization["permissions"],
        "claim_limit": authorization["claim_limit"],
    }
    record["payload_sha256"] = _canonical(record)
    _write(FREEZE, record)
    _ledger("protocol_frozen", freeze_sha256=_hash(FREEZE),
            payload_sha256=record["payload_sha256"])
    return record


def verify_freeze() -> dict:
    record = _read(FREEZE)
    payload = {key: value for key, value in record.items() if key != "payload_sha256"}
    if (record.get("status") != "frozen_before_evaluation146_target_read"
            or record.get("payload_sha256") != _canonical(payload)
            or record.get("evaluation", {}).get("target_read_before_freeze") is not False):
        raise ValueError("invalid Evaluation146 freeze")
    for name, path in _sources().items():
        if _hash(path) != record["files_sha256"].get(name):
            raise ValueError(f"frozen Evaluation146 source changed: {name}")
    return record


def preflight(*, data_path: Path | str | None = None) -> dict:
    frozen = verify_freeze()
    if PREFLIGHT.exists():
        record = _read(PREFLIGHT)
        if record.get("freeze_sha256") != _hash(FREEZE):
            raise ValueError("Evaluation146 preflight binds another freeze")
        return record
    memberships = _read(prior.MEMBERSHIPS)
    with prior.TargetReader(memberships["dataset"], data_path):
        pass
    from .research_parallel import _process_details
    from .research_scale_resources import windows_health_snapshot
    health = windows_health_snapshot(OUTPUT)
    projected = EXPECTED_COUNT * prediction_only.SEQUENCE_LENGTH * 2 * 4
    if health["disk_free_bytes"] < projected or health["ram_available_bytes"] < 2 * 2**30:
        raise RuntimeError("insufficient resources for Evaluation146 scoring")
    record = {
        "schema": "research_v2_t01_evaluation146_preflight_v1",
        "status": "PASS", "created_utc": _now(),
        "freeze_sha256": _hash(FREEZE),
        "dataset_check": "size/footer/schema/row counts only; targets not opened",
        "projected_output_bytes": projected, "host_health": health,
        "process": _process_details(os.getpid()),
        "evaluation146_target_read": False,
    }
    _write(PREFLIGHT, record)
    _ledger("preflight", status="PASS", preflight_sha256=_hash(PREFLIGHT))
    return record


def _moments(metric: GlobalWeightedPearson) -> np.ndarray:
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def score(*, data_path: Path | str | None = None) -> dict:
    frozen = verify_freeze()
    authorization = _read(AUTHORIZATION)
    preflight_record = _read(PREFLIGHT)
    if RESULT.exists():
        return _read(RESULT)
    if (authorization["permissions"].get("evaluation146_target_read_and_scoring") is not True
            or preflight_record.get("status") != "PASS"
            or preflight_record.get("freeze_sha256") != _hash(FREEZE)):
        raise PermissionError("Evaluation146 scoring is not ready")
    memberships = _read(prior.MEMBERSHIPS)
    role = memberships["evaluation"]
    prediction = _read(prior.PREDICTION_MANIFEST)["predictions"]["evaluation"]
    paths = {name: ROOT / prediction[name]["path"] for name in ("MG14", "A16")}
    for name, path in paths.items():
        if _hash(path) != prediction[name]["sha256"]:
            raise ValueError(f"sealed Evaluation146 {name} predictions changed")
    weights = np.asarray(frozen["candidate"]["weights_alpha_MG14_t0_t1"], np.float32)
    mg14 = np.load(paths["MG14"], mmap_mode="r", allow_pickle=False)
    a16 = np.load(paths["A16"], mmap_mode="r", allow_pickle=False)
    names = ("T01-BLEND", "A16", "MG14", "50-50")
    totals = {name: GlobalWeightedPearson() for name in names}
    sequence_moments = {name: np.empty((EXPECTED_COUNT, len(MOMENT_NAMES), 2), np.float64)
                        for name in names}
    rows = np.empty(EXPECTED_COUNT, np.int64)
    temporary = OUTPUT / "T01-BLEND.predictions.tmp.npy"
    predictions_path = OUTPUT / "T01-BLEND.predictions.npy"
    if temporary.exists() or predictions_path.exists():
        raise FileExistsError("unbound prior Evaluation146 scoring attempt")
    candidate = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32,
        shape=(EXPECTED_COUNT, prediction_only.SEQUENCE_LENGTH, 2))
    _ledger("evaluation146_scoring_started", weights=weights.tolist())
    try:
        with prior.TargetReader(memberships["dataset"], data_path) as reader:
            for position, (seq_ix, row_group) in enumerate(zip(
                    role["ordered_seq_ix"], role["ordered_row_groups"])):
                targets, mask = reader.read_exact(int(row_group), int(seq_ix))
                current = {
                    "T01-BLEND": prior.blend_predictions(
                        np.asarray(mg14[position]), np.asarray(a16[position]), weights),
                    "A16": np.asarray(a16[position]),
                    "MG14": np.asarray(mg14[position]),
                    "50-50": prior.blend_predictions(
                        np.asarray(mg14[position]), np.asarray(a16[position]), np.float32(.5)),
                }
                candidate[position] = current["T01-BLEND"]
                rows[position] = int(mask.sum())
                for name, values in current.items():
                    totals[name].update(targets, values, mask)
                    one = GlobalWeightedPearson()
                    one.update(targets, values, mask)
                    sequence_moments[name][position] = _moments(one)
                if (position + 1) % 32 == 0 or position + 1 == EXPECTED_COUNT:
                    candidate.flush()
                    _ledger("evaluation146_scoring_progress", next_position=position + 1)
        candidate.flush()
        candidate._mmap.close()
        del candidate
        os.replace(temporary, predictions_path)
    finally:
        for array in (mg14, a16):
            if getattr(array, "_mmap", None) is not None:
                array._mmap.close()
    metrics = {}
    for name in names:
        directory = OUTPUT / name
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "moments.npz",
                 seq_ix=np.asarray(role["ordered_seq_ix"], np.int64),
                 moments=sequence_moments[name], rows=rows,
                 names=np.asarray(MOMENT_NAMES))
        metrics[name] = {
            **totals[name].result(), "sequence_count": EXPECTED_COUNT,
            "membership_sha256": EXPECTED_MEMBERSHIP,
            "moments_sha256": _hash(directory / "moments.npz"),
        }
        if name == "T01-BLEND":
            metrics[name]["predictions_sha256"] = _hash(predictions_path)
        else:
            metrics[name]["predictions_sha256"] = prediction.get(name, {}).get("sha256")
        _write(directory / "metrics.json", metrics[name])
    delta = {key: metrics["T01-BLEND"][key] - metrics["A16"][key]
             for key in ("wp_t0", "wp_t1", "wp")}
    result = {
        "schema": "research_v2_t01_evaluation146_result_v1",
        "status": "complete", "created_utc": _now(),
        "membership_sha256": EXPECTED_MEMBERSHIP,
        "selected_alpha_mg14": weights.tolist(),
        "selection_freeze_sha256": _hash(prior.SELECTION_FREEZE),
        "metrics": metrics, "difference_to_A16": delta,
        "paired_confirmation": paired_comparison(OUTPUT / "T01-BLEND", OUTPUT / "A16"),
        "comparison_status": "CLEAN_KNOWN_LINEAGE_DEVELOPMENT_CONFIRMATION",
        "known_declared_fit_meta_overlap": 0,
        "independent_holdout_claim": False,
        "reason_claim_limited": "prior repository-wide target exposure is not exhaustively disproved",
        "fit": False, "u512_scoring": False, "submission": False,
    }
    _write(RESULT, result)
    leakage = {
        "schema": "research_v2_t01_evaluation146_leakage_review_v1",
        "verdict": "PASS_WITH_RISKS", "created_utc": _now(),
        "checked": ["zero declared overlap with MG14/A16 fit/meta cohorts",
                    "Selection122 and Evaluation146 are disjoint",
                    "weights frozen before Evaluation146 target read",
                    "same ordered membership, mask and scorer for candidate/control"],
        "residual_risk": result["reason_claim_limited"],
    }
    validation = {
        "schema": "research_v2_t01_evaluation146_validation_review_v1",
        "verdict": "PASS_WITH_RISKS", "achieved_level": "L1", "created_utc": _now(),
        "validated": ["sealed prediction hashes", f"{EXPECTED_ROWS} scored rows",
                      "global WP replay", "paired whole-sequence bootstrap"],
        "claim_limit": authorization["claim_limit"],
    }
    _write(LEAKAGE_REVIEW, leakage)
    _write(VALIDATION_REVIEW, validation)
    last = _ledger("evaluation146_scoring_completed", metrics=metrics["T01-BLEND"],
                   difference_to_A16=delta)
    manifest = {
        "schema": "research_v2_t01_evaluation146_manifest_v1", "status": "complete",
        "created_utc": _now(), "authorization_sha256": _hash(AUTHORIZATION),
        "freeze_sha256": _hash(FREEZE), "preflight_sha256": _hash(PREFLIGHT),
        "result_sha256": _hash(RESULT),
        "leakage_review_sha256": _hash(LEAKAGE_REVIEW),
        "validation_review_sha256": _hash(VALIDATION_REVIEW),
        "ledger_last_event_sha256": last["sha256"],
        "publication": "docs/model_results_v2.md T01 narrative only; not U512 numeric columns",
    }
    _write(MANIFEST, manifest)
    return result


def verify() -> dict:
    frozen = verify_freeze()
    result = _read(RESULT)
    manifest = _read(MANIFEST)
    if (result.get("status") != "complete"
            or result.get("membership_sha256") != EXPECTED_MEMBERSHIP
            or result.get("metrics", {}).get("T01-BLEND", {}).get("rows") != EXPECTED_ROWS
            or manifest.get("result_sha256") != _hash(RESULT)
            or manifest.get("freeze_sha256") != _hash(FREEZE)
            or manifest.get("leakage_review_sha256") != _hash(LEAKAGE_REVIEW)
            or manifest.get("validation_review_sha256") != _hash(VALIDATION_REVIEW)):
        raise ValueError("Evaluation146 evidence verification failed")
    for name in ("T01-BLEND", "A16", "MG14", "50-50"):
        metrics = _read(OUTPUT / name / "metrics.json")
        if metrics != result["metrics"][name]:
            raise ValueError(f"Evaluation146 {name} metrics changed")
        if metrics["moments_sha256"] != _hash(OUTPUT / name / "moments.npz"):
            raise ValueError(f"Evaluation146 {name} moments changed")
    return {"status": "PASS", "check": "t01_evaluation146_evidence_pass",
            "freeze_payload_sha256": frozen["payload_sha256"],
            "result_sha256": _hash(RESULT)}

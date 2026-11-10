"""Fail-closed exact-U512 evaluation for the fixed F03 half blend."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Mapping

import lightgbm  # noqa: F401  # Windows DLL order: LightGBM -> Torch -> PyArrow.
import torch  # noqa: F401
import numpy as np

from .research import MOMENT_NAMES, canonical_hash, file_hash, paired_comparison, write_json


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs/experiment_f03_fixed_half_v2.u512.freeze.json"
PREFLIGHT = ROOT / "configs/experiment_f03_fixed_half_v2.u512.preflight.json"
PARENT = ROOT / "configs/experiment_f03_fixed_half_v1.recipe.freeze.json"
RUNTIME_RECIPE = ROOT / "configs/experiment_f03_fixed_half_v3.benchmark.freeze.json"
RUNTIME_EVIDENCE = ROOT / "artifacts/runs/f03_fixed_half_runtime_v3_20261110"
EVIDENCE = ROOT / "artifacts/runs/f03_fixed_half_u512_v2_20261110"
TABLE_CONTROL = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512"
REPLAY_CONTROL = ROOT / "artifacts/runs/research_v2/T01/a16_gpu_u512_calibration_20261106"
U512 = ROOT / "configs/universal_compare_u512.json"


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(value: Path | str) -> Path:
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("binding leaves repository")
    return path


def _payload_valid(value: Mapping) -> bool:
    return value.get("payload_sha256") == canonical_hash(
        {key: item for key, item in value.items() if key != "payload_sha256"}
    )


def inspect_recipe(*, verify_files: bool = True) -> dict:
    recipe = _json(RECIPE)
    if not _payload_valid(recipe) or recipe.get("status") != "FROZEN_AWAITING_EXACT_RUN_PERMISSION":
        raise ValueError("F03 U512 recipe is not an intact freeze")
    for key in ("run_permission", "data_access_permission", "inference_permission",
                "scoring_permission", "u512_permission", "submission_permission"):
        if recipe.get(key) is not False:
            raise PermissionError("freeze cannot grant F03 U512 execution")
    comparison = recipe["comparison"]
    ids = comparison["ordered_seq_ix"]
    if (len(ids) != 512 or len(set(ids)) != 512 or canonical_hash(ids) != comparison["membership_sha256"]
            or comparison["membership_sha256"] != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or comparison["processed_rows"] != 10_240_000
            or comparison["scored_rows"] != 10_189_312):
        raise ValueError("exact U512 membership changed")
    if set(ids) & (set(recipe["fit_membership"]) | set(recipe["meta_membership"])):
        raise ValueError("U512 overlaps F03 ancestors")
    errors = []
    for name, binding in recipe["bindings"].items():
        path = _local(binding["path"])
        if not path.is_file():
            errors.append(f"missing {name}")
        elif verify_files and (path.stat().st_size != binding["bytes"] or file_hash(path) != binding["sha256"]):
            errors.append(f"changed {name}")
    if errors:
        raise ValueError("; ".join(errors))
    return {"status": "PASS", "recipe": recipe, "run_permission": False}


def inspect_execution_candidate(*, verify_files: bool = True) -> dict:
    candidate = inspect_recipe(verify_files=verify_files)
    preflight = _json(PREFLIGHT)
    if (not _payload_valid(preflight) or preflight.get("status") != "PASS"
            or preflight.get("u512_admissible") is not True
            or preflight.get("recipe", {}).get("sha256") != file_hash(RECIPE)
            or preflight.get("recipe", {}).get("payload_sha256") != candidate["recipe"]["payload_sha256"]):
        raise PermissionError("preflight does not admit final F03 U512 recipe")
    return {**candidate, "preflight": preflight}


def _required_authorization(candidate: Mapping) -> dict:
    recipe = candidate["recipe"]
    return {
        "schema": "alpha-connectome.f03-u512-authorization.v1",
        "status": "authorized",
        "run_permission": True,
        "data_access_permission": True,
        "inference_permission": True,
        "scoring_permission": True,
        "u512_permission": True,
        "fit_permission": False,
        "submission_permission": False,
        "recipe_file_sha256": file_hash(RECIPE),
        "recipe_payload_sha256": recipe["payload_sha256"],
        "preflight_file_sha256": file_hash(PREFLIGHT),
        "membership_sha256": recipe["comparison"]["membership_sha256"],
        "replay_control_predictions_sha256": recipe["comparison"]["replay_control"]["predictions_sha256"],
        "table_control_predictions_sha256": recipe["comparison"]["table_control"]["predictions_sha256"],
        "source_binding": recipe["source_binding"],
    }


def require_authorization(authorization: Mapping, candidate=None):
    candidate = inspect_execution_candidate() if candidate is None else candidate
    required = _required_authorization(candidate)
    if any(authorization.get(key) != value for key, value in required.items()):
        raise PermissionError("authorization does not bind exact F03 U512 recipe")
    if not authorization.get("user_command") or not authorization.get("authorized_utc"):
        raise PermissionError("separate user command and timestamp required")
    if set(authorization) != set(required) | {"user_command", "authorized_utc"}:
        raise PermissionError("authorization fields changed")
    from .research_scale_resources import _admitted_capability
    return _admitted_capability(file_hash(RECIPE), dict(authorization))


def _moments(targets, prediction, mask):
    from .metric import GlobalWeightedPearson
    metric = GlobalWeightedPearson(); metric.update(targets, prediction, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def _execute(candidate, authorization, guard):
    from .f03_runtime_benchmark import F03CudaPredictor
    from .metric import GlobalWeightedPearson
    from .research_scale_compare import ExactReader
    from .research_scale_resources import ScaleRunGuard

    admitted = require_authorization(authorization, candidate)
    if (type(guard) is not ScaleRunGuard or not guard.authorized
            or guard.capability.freeze_sha256 != admitted.freeze_sha256
            or guard.capability.authorization_sha256 != admitted.authorization_sha256):
        raise PermissionError("admitted F03 U512 transaction required")
    recipe, output = candidate["recipe"], Path(guard.directory).resolve()
    ids = recipe["comparison"]["ordered_seq_ix"]
    reader = predictor = predictions = None
    started = time.perf_counter()
    try:
        with guard.stage("u512_inference_scoring"):
            reader = ExactReader(
                {"source_binding": recipe["source_binding"], "evaluation": {"seq_ix": ids}},
                recipe["meta_membership"],
            )
            predictor = F03CudaPredictor(recipe["runtime_recipe"], device="cuda:0")
            control_saved = np.load(_local(recipe["comparison"]["replay_control"]["predictions_path"]),
                                    mmap_mode="r", allow_pickle=False)
            shape = (512, 20_000, 2)
            if control_saved.shape != shape or control_saved.dtype != np.float32:
                raise ValueError("frozen U512 control changed shape")
            predictions = np.lib.format.open_memmap(
                output / "predictions.npy", mode="w+", dtype=np.float32, shape=shape,
            )
            totals = {name: GlobalWeightedPearson() for name in ("candidate", "control")}
            moments = {name: np.empty((512, len(MOMENT_NAMES), 2), np.float64) for name in totals}
            rows = np.empty(512, np.int32)
            routes = np.empty(512, np.int8)
            for position, seq in enumerate(ids):
                guard.check()
                raw, targets, mask = reader(seq)
                route, outputs = predictor.predict_components(raw)
                replay_control, candidate_prediction = outputs[0], outputs[2]
                if not np.array_equal(replay_control.view(np.uint32), control_saved[position].view(np.uint32)):
                    delta = float(np.max(np.abs(replay_control - control_saved[position])))
                    raise AssertionError(f"frozen A16 control replay drift at {position}: {delta}")
                predictions[position] = candidate_prediction
                routes[position], rows[position] = route, int(mask.sum())
                for name, value in (("candidate", candidate_prediction), ("control", replay_control)):
                    totals[name].update(targets, value, mask)
                    moments[name][position], _ = _moments(targets, value, mask)
                if (position + 1) % 16 == 0:
                    predictions.flush()
            predictions.flush()
            if int(rows.sum()) != recipe["comparison"]["scored_rows"]:
                raise ValueError("U512 scored-row count changed")
            metrics = {name: total.result() for name, total in totals.items()}
            frozen = recipe["comparison"]["replay_control"]["metrics"]
            if any(abs(metrics["control"][key] - frozen[key]) >= 1e-12 for key in ("wp_t0", "wp_t1", "wp")):
                raise AssertionError("frozen control metric replay drift")
            with (output / "moments.npz").open("xb") as stream:
                np.savez_compressed(stream, seq_ix=np.asarray(ids, np.int64), rows=rows,
                                    moments=moments["candidate"], names=np.asarray(MOMENT_NAMES))
            with (output / "control_moments.npz").open("xb") as stream:
                np.savez_compressed(stream, seq_ix=np.asarray(ids, np.int64), rows=rows,
                                    moments=moments["control"], names=np.asarray(MOMENT_NAMES))
            metrics["candidate"].update(
                sequence_count=512, membership_sha256=recipe["comparison"]["membership_sha256"],
                predictions_sha256=file_hash(output / "predictions.npy"),
                moments_sha256=file_hash(output / "moments.npz"),
            )
            write_json(output / "metrics.json", metrics["candidate"], exclusive=True)
            guard.seal(output / "predictions.npy", output / "moments.npz",
                       output / "control_moments.npz", output / "metrics.json")
        with guard.stage("comparison"):
            bootstrap = paired_comparison(output, REPLAY_CONTROL)
            delta_replay = {key: metrics["candidate"][key] - metrics["control"][key]
                            for key in ("wp_t0", "wp_t1", "wp")}
            table = recipe["comparison"]["table_control"]["metrics"]
            delta_table = {key: metrics["candidate"][key] - table[key]
                           for key in ("wp_t0", "wp_t1", "wp")}
            result = {
                "schema": "alpha-connectome.f03-u512-result.v1", "status": "complete",
                "development_reused": True, "independent_holdout_claim": False,
                "membership_sha256": recipe["comparison"]["membership_sha256"],
                "metrics": metrics["candidate"],
                "replay_control": metrics["control"], "table_control": table,
                "delta_to_replay_control": delta_replay,
                "delta_to_table_control": delta_table,
                "paired_bootstrap_to_replay_control": bootstrap,
                "control_bitwise_replay": True, "fit_performed": False,
                "coefficient_search_performed": False, "wall_seconds": time.perf_counter() - started,
            }
            write_json(output / "result.json", result, exclusive=True)
            write_json(output / "completion.json", {
                "status": "complete", "sequences": 512, "processed_rows": 10_240_000,
                "scored_rows": 10_189_312, "u512_read": True, "scoring_performed": True,
                "fit_performed": False, "submission_permission": False,
            }, exclusive=True)
            guard.seal(output / "result.json", output / "completion.json")
        return result
    finally:
        if predictions is not None:
            predictions.flush(); predictions._mmap.close()
        if predictor is not None:
            predictor.close()
        if reader is not None:
            reader.close()


def launch(authorization_path: Path | str):
    authorization_path = _local(authorization_path)
    authorization = _json(authorization_path)
    candidate = inspect_execution_candidate()
    capability = require_authorization(authorization, candidate)
    from .research_scale_resources import execute_evidence_transaction, windows_health_snapshot

    def probe():
        return windows_health_snapshot(EVIDENCE.parent)

    def execute(staging, registry, guard):
        require_authorization(authorization, inspect_execution_candidate())
        write_json(staging / "authorization.json", authorization, exclusive=True)
        write_json(staging / "protocol.json", {
            "recipe_file_sha256": file_hash(RECIPE),
            "recipe_payload_sha256": candidate["recipe"]["payload_sha256"],
            "authorization_sha256": file_hash(authorization_path),
            "preflight_sha256": file_hash(PREFLIGHT),
            "membership_sha256": candidate["recipe"]["comparison"]["membership_sha256"],
            "replay_control_predictions_sha256": candidate["recipe"]["comparison"]["replay_control"]["predictions_sha256"],
            "table_control_predictions_sha256": candidate["recipe"]["comparison"]["table_control"]["predictions_sha256"],
            "u512_permission": True, "fit_permission": False, "submission_permission": False,
        }, exclusive=True)
        guard.seal(staging / "authorization.json", staging / "protocol.json")
        _execute(candidate, authorization, guard)

    return execute_evidence_transaction(EVIDENCE, execute, probe, capability=capability)

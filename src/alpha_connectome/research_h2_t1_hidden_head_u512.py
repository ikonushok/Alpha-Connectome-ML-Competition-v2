"""Guarded exact-U512 development evaluation for the frozen H2 t1 head.

The completed H2 fit is immutable.  This module only replays the already
frozen final FAST graph on the permanent ordered U512 membership, replaces
t1 with the single saved H2 head, and scores both branches together.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
from typing import Mapping

import numpy as np

from .data import SEQUENCE_LENGTH
from .research import MOMENT_NAMES, bootstrap_scores, canonical_hash, file_hash, write_json
from .research_h2_t1_hidden_head import (
    build_t1_features,
    compose_asymmetric_predictions,
    development_gate,
    predict_t1_gpu,
    verify_recipe,
    verify_u512_invariant,
)
from .research_joint_hidden_meta_head import E10StateExtractor, metric_moments


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "configs/experiment_h2_t1_hidden_head_v1.u512.freeze.json"
IMPLEMENTATION = ROOT / "configs/experiment_h2_t1_hidden_head_v1.u512.implementation.freeze.json"
FIT = ROOT / "artifacts/runs/research_v2/h2_t1_hidden_head_20261109/attempt_001"
OUTPUT = FIT / "u512"
FAST = ROOT / "artifacts/runs/research_v2/a18_e10_50_50_20261109/fast_160_80_112"
E10 = ROOT / "artifacts/runs/research_v2/T01/e10_s17_base6144/u512/predictions.npy"
U512_SHA = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
PERMISSIONS = {
    "external_data_read": True,
    "cached_statistics_fit_read": False,
    "Meta_feature_generation": False,
    "Meta_score": False,
    "model_fit": False,
    "research_inference": True,
    "U512_read_or_score": True,
    "Screen": False,
    "Confirm": False,
    "submission": False,
    "results_table_edit": False,
    "git_publish": False,
}


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _bound_path(value: str) -> Path:
    path = (ROOT / value).resolve()
    try:
        path.relative_to(ROOT.resolve())
    except ValueError as error:
        raise ValueError("H2 U512 binding leaves repository") from error
    return path


def _verify_payload(value: Mapping, schema: str) -> None:
    payload = value.get("payload_sha256")
    body = dict(value)
    body.pop("payload_sha256", None)
    if value.get("schema") != schema or payload != canonical_hash(body):
        raise ValueError(f"invalid {schema} payload")


def _verify_file(binding: Mapping) -> Path:
    path = _bound_path(binding["path"])
    if (not path.is_file() or file_hash(path) != binding["sha256"]
            or path.stat().st_size != binding["bytes"]):
        raise ValueError(f"H2 U512 binding changed: {binding['path']}")
    return path


def verify_protocol() -> dict:
    protocol = _read(PROTOCOL)
    _verify_payload(protocol, "h2_t1_hidden_head_u512_protocol_v1")
    recipe = verify_recipe()
    invariant = verify_u512_invariant(recipe)
    comparison = protocol["comparison"]
    if (protocol.get("experiment_id") != recipe["experiment_id"]
            or protocol.get("status") != "frozen_evaluation_closed"
            or protocol.get("permissions") != {key: False for key in PERMISSIONS}
            or comparison.get("membership") != "exact ordered U512"
            or comparison.get("membership_sha256") != U512_SHA
            or comparison.get("membership_sha256") != invariant["invariant"]["membership_sha256"]
            or comparison.get("sequence_count") != 512
            or comparison.get("processed_rows") != 10_240_000
            or comparison.get("scored_rows") != 10_189_312):
        raise ValueError("H2 U512 protocol changed")
    for binding in protocol["bindings"].values():
        _verify_file(binding)
    universal = _read(_bound_path(protocol["bindings"]["u512_manifest"]["path"]))
    if (universal.get("membership_sha256") != U512_SHA
            or universal.get("ordered_seq_ix") != comparison.get("ordered_seq_ix")):
        raise ValueError("exact ordered U512 changed")
    return protocol


def verify_implementation(protocol: Mapping | None = None) -> dict:
    protocol = verify_protocol() if protocol is None else protocol
    implementation = _read(IMPLEMENTATION)
    _verify_payload(implementation, "h2_t1_hidden_head_u512_implementation_v1")
    if (implementation.get("status") != "implemented_evaluation_closed"
            or implementation.get("protocol_sha256") != file_hash(PROTOCOL)
            or implementation.get("permissions") != {key: False for key in PERMISSIONS}):
        raise ValueError("H2 U512 implementation seal changed")
    for binding in implementation["source_bindings"].values():
        _verify_file(binding)
    return implementation


def verify_authorization(path: Path | str | None) -> tuple[dict, dict, dict, dict]:
    if path is None:
        raise PermissionError("separate exact-U512 authorization is required")
    authorization_path = _bound_path(str(path))
    authorization = _read(authorization_path)
    _verify_payload(authorization, "h2_t1_hidden_head_u512_authorization_v1")
    protocol = verify_protocol()
    implementation = verify_implementation(protocol)
    if (authorization.get("experiment_id") != protocol["experiment_id"]
            or authorization.get("stage") != "exact_u512_development_evaluation"
            or authorization.get("attempt") != 1
            or authorization.get("protocol_sha256") != file_hash(PROTOCOL)
            or authorization.get("implementation_sha256") != file_hash(IMPLEMENTATION)
            or authorization.get("permissions") != PERMISSIONS
            or authorization.get("output_directory") != OUTPUT.relative_to(ROOT).as_posix()
            or not str(authorization.get("user_command", "")).strip()):
        raise PermissionError("authorization does not bind exact H2 U512 scope")
    preflight_path = _bound_path(authorization["preflight_path"])
    preflight = _read(preflight_path)
    _verify_payload(preflight, "h2_t1_hidden_head_u512_preflight_v1")
    if (file_hash(preflight_path) != authorization.get("preflight_sha256")
            or preflight.get("status") != "PASS"
            or preflight.get("protocol_sha256") != file_hash(PROTOCOL)
            or preflight.get("implementation_sha256") != file_hash(IMPLEMENTATION)):
        raise PermissionError("H2 U512 preflight binding changed")
    for name in ("leakage_review", "validation_review"):
        review_path = _bound_path(authorization[f"{name}_path"])
        review = _read(review_path)
        if (file_hash(review_path) != authorization.get(f"{name}_sha256")
                or review.get("stage") != "exact_u512_development_evaluation"
                or review.get("run_allowed") is not True
                or review.get("U512_read_or_score") is not True):
            raise PermissionError(f"H2 U512 {name} binding changed")
    return protocol, implementation, authorization, preflight


def _verify_live_device(preflight: Mapping) -> None:
    import catboost
    import lightgbm
    import torch

    backend = preflight["backend"]
    observed = {
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "cudnn": torch.backends.cudnn.version(),
        "lightgbm": lightgbm.__version__,
        "catboost": catboost.__version__,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    }
    if not torch.cuda.is_available() or observed != backend:
        raise RuntimeError("live CUDA backend differs from H2 U512 preflight")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def _load_fast_runtime():
    directory = FAST.resolve()
    score_path = directory / "score_cuda.py"
    before = list(sys.path)
    try:
        sys.path.insert(0, str(directory))
        spec = importlib.util.spec_from_file_location("h2_frozen_fast_score_cuda", score_path)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load frozen FAST CUDA replay")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path[:] = before


def _raw_digest_update(digest, value: np.ndarray) -> None:
    digest.update(np.ascontiguousarray(value).view(np.uint8))


def _load_model() -> dict:
    with np.load(FIT / "model.npz", allow_pickle=False) as model:
        result = {name: model[name].copy() for name in model.files}
    if (set(result) != {"coefficients", "intercept", "active"}
            or result["coefficients"].shape != (195,)
            or result["coefficients"].dtype != np.float64
            or result["active"].shape != (195,)
            or result["active"].dtype != np.bool_
            or not np.isfinite(result["coefficients"]).all()
            or not np.isfinite(result["intercept"]).all()):
        raise ValueError("invalid frozen H2 t1 model")
    return result


def run_evaluation(authorization_path: Path | str | None) -> dict:
    """Execute exactly one development score on permanent exact ordered U512."""
    protocol, implementation, authorization, preflight = verify_authorization(authorization_path)
    authorization_file = _bound_path(str(authorization_path))
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (None, ":4096:8"):
        raise RuntimeError("incompatible CUBLAS_WORKSPACE_CONFIG")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _verify_live_device(preflight)
    if OUTPUT.exists():
        raise FileExistsError("H2 exact-U512 attempt already exists; evidence is immutable")

    import torch
    from .metric import GlobalWeightedPearson
    from .research_scale_compare import ExactReader
    from .research_scale_io import Ledger
    from .research_t01_gpu import A16CudaPredictor

    OUTPUT.mkdir(parents=True)
    execution = {
        "schema": "h2_t1_hidden_head_u512_execution_v1",
        "status": "frozen_before_evaluation",
        "protocol_sha256": file_hash(PROTOCOL),
        "implementation_sha256": file_hash(IMPLEMENTATION),
        "authorization_sha256": file_hash(authorization_file),
        "preflight_sha256": file_hash(_bound_path(authorization["preflight_path"])),
        "leakage_review_sha256": file_hash(_bound_path(authorization["leakage_review_path"])),
        "validation_review_sha256": file_hash(_bound_path(authorization["validation_review_path"])),
        "permissions": authorization["permissions"],
    }
    execution["payload_sha256"] = canonical_hash(execution)
    write_json(OUTPUT / "execution.freeze.json", execution, exclusive=True)
    ledger = Ledger(OUTPUT)
    reader = None
    candidate_file = None
    started = time.perf_counter()
    try:
        ledger.append("u512_started", execution_sha256=file_hash(OUTPUT / "execution.freeze.json"))
        ids = protocol["comparison"]["ordered_seq_ix"]
        fast_protocol = _read(FAST / "protocol.freeze.json")
        runtime = _load_fast_runtime()
        checked_fast_protocol = runtime.checked()
        if checked_fast_protocol != fast_protocol:
            raise ValueError("frozen FAST protocol closure changed")
        reader = ExactReader({"source_binding": fast_protocol["source_binding"],
                              "evaluation": {"seq_ix": ids}}, [])
        fast_saved = np.load(FAST / "predictions.npy", mmap_mode="r", allow_pickle=False)
        e10_saved = np.load(E10, mmap_mode="r", allow_pickle=False)
        shape = (512, SEQUENCE_LENGTH, 2)
        if any(value.shape != shape or value.dtype != np.float32
               for value in (fast_saved, e10_saved)):
            raise ValueError("frozen U512 prediction inputs changed")
        candidate_file = np.lib.format.open_memmap(
            OUTPUT / "predictions.npy", mode="w+", dtype=np.float32, shape=shape)
        model = _load_model()
        extractor = E10StateExtractor(device="cuda:0")
        runtime = _load_fast_runtime()
        totals = {name: GlobalWeightedPearson() for name in ("candidate", "fast")}
        moments = {name: np.empty((512, len(MOMENT_NAMES), 2), np.float64)
                   for name in totals}
        rows = np.empty(512, np.int32)
        routes = np.empty(512, np.int8)
        digests = {name: hashlib.sha256() for name in (
            "e10_replay", "e10_saved", "fast_replay", "fast_saved", "candidate_t0")}
        with A16CudaPredictor(device="cuda:0") as a16, torch.inference_mode():
            replay = runtime.PairedReplay(a16, checked_fast_protocol)
            for position, seq_ix in enumerate(ids):
                raw, targets, mask = reader(seq_ix)
                lower, upper, e10 = extractor.extract(raw)
                _raw_digest_update(digests["e10_replay"], e10)
                _raw_digest_update(digests["e10_saved"], e10_saved[position])
                if not np.array_equal(e10.view(np.uint32), e10_saved[position].view(np.uint32)):
                    raise AssertionError(f"E10 replay drift at U512 position {position}")
                route, branches = replay(raw, e10)
                fast = branches["fast"]
                _raw_digest_update(digests["fast_replay"], fast)
                _raw_digest_update(digests["fast_saved"], fast_saved[position])
                if not np.array_equal(fast.view(np.uint32), fast_saved[position].view(np.uint32)):
                    raise AssertionError(f"FAST replay drift at U512 position {position}")
                features = build_t1_features(fast, e10, upper, lower)
                t1 = predict_t1_gpu(features, model, device="cuda:0")
                candidate = compose_asymmetric_predictions(fast, t1)
                _raw_digest_update(digests["candidate_t0"], candidate[:, 0])
                candidate_file[position] = candidate
                routes[position], rows[position] = route, int(mask.sum())
                for name, prediction in (("candidate", candidate), ("fast", fast)):
                    totals[name].update(targets, prediction, mask)
                    moments[name][position], _ = metric_moments(targets, prediction, mask)
                if (position + 1) % 32 == 0:
                    candidate_file.flush()
                    ledger.append("u512_progress", sequences=position + 1,
                                  seconds=time.perf_counter() - started)
                    print(f"H2 exact U512 {position + 1}/512", flush=True)
        candidate_file.flush()
        if int(rows.sum()) != protocol["comparison"]["scored_rows"]:
            raise AssertionError("H2 U512 scored-row count changed")
        metrics = {name: total.result() for name, total in totals.items()}
        if any(value["rows"] != 10_189_312 or value["undefined_targets"]
               for value in metrics.values()):
            raise AssertionError("H2 U512 metric contract failed")
        expected_fast = protocol["comparison"]["fast_metric"]
        drift = {key: metrics["fast"][key] - expected_fast[key]
                 for key in ("wp_t0", "wp_t1", "wp")}
        if max(map(abs, drift.values())) >= 1e-12:
            raise AssertionError(f"historical FAST metric drift: {drift}")
        rng = np.random.default_rng(protocol["bootstrap"]["seed"])
        indices = rng.integers(0, 512, size=(protocol["bootstrap"]["replicates"], 512))
        candidate_boot = bootstrap_scores(moments["candidate"], indices).mean(axis=1)
        fast_boot = bootstrap_scores(moments["fast"], indices).mean(axis=1)
        t0_identity = np.array_equal(
            np.load(OUTPUT / "predictions.npy", mmap_mode="r", allow_pickle=False)[:, :, 0].view(np.uint32),
            fast_saved[:, :, 0].view(np.uint32),
        )
        gate = development_gate(metrics["candidate"], metrics["fast"],
                                candidate_boot - fast_boot,
                                t0_bitwise_identity=t0_identity)
        with (OUTPUT / "moments.npz").open("xb") as stream:
            np.savez_compressed(stream, seq_ix=np.asarray(ids, np.int64), rows=rows,
                                routes=routes, names=np.asarray(MOMENT_NAMES),
                                bootstrap_indices=indices, **moments)
        table = protocol["comparison"]["table_control_metric"]
        result = {
            "schema": "h2_t1_hidden_head_u512_result_v1",
            "status": gate["decision"],
            "development_reused": True,
            "independent_holdout_claim": False,
            "membership": "exact ordered U512",
            "membership_sha256": U512_SHA,
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": int(rows.sum()),
            "candidate": metrics["candidate"],
            "fast_control": metrics["fast"],
            "gate": gate,
            "delta_vs_table_control": {key: metrics["candidate"][key] - table[key]
                                       for key in ("wp_t0", "wp_t1", "wp")},
            "table_control_name": protocol["comparison"]["table_control_name"],
            "fast_metric_replay_delta": drift,
            "t0_bitwise_identity_all_rows": t0_identity,
            "e10_bitwise_identity_all_rows": digests["e10_replay"].hexdigest()
                                                == digests["e10_saved"].hexdigest(),
            "fast_bitwise_identity_all_rows": digests["fast_replay"].hexdigest()
                                                 == digests["fast_saved"].hexdigest(),
            "raw_sha256": {key: value.hexdigest() for key, value in digests.items()},
            "predictions_sha256": file_hash(OUTPUT / "predictions.npy"),
            "moments_sha256": file_hash(OUTPUT / "moments.npz"),
            "seconds": time.perf_counter() - started,
            "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
            "screen_opened": False,
            "submission_opened": False,
        }
        write_json(OUTPUT / "result.json", result, exclusive=True)
        ledger.append("u512_complete", result_sha256=file_hash(OUTPUT / "result.json"),
                      status=result["status"])
        return result
    except BaseException as error:
        ledger.append("u512_failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if candidate_file is not None:
            candidate_file.flush()
        if reader is not None:
            reader.close()
        ledger.close()


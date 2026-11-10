"""Authorized feature-only runtime benchmark for the frozen F03 graph.

The module has no training, scoring or U512 entry point.  External Parquet and
CUDA access are available only after an authorization bound to the exact
benchmark freeze and preflight has been admitted.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
from typing import Mapping

import lightgbm  # noqa: F401  # Windows DLL bootstrap: LightGBM -> Torch -> PyArrow.
import torch  # noqa: F401
import numpy as np

from .features import FEATURE_NAMES
from .research import canonical_hash, file_hash, utc_now, write_json


ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "configs/experiment_f03_fixed_half_v3.benchmark.freeze.json"
PREFLIGHT = ROOT / "configs/experiment_f03_fixed_half_v3.benchmark.preflight.json"
F03_RECIPE = ROOT / "configs/experiment_f03_fixed_half_v1.recipe.freeze.json"
EVIDENCE = ROOT / "artifacts/runs/f03_fixed_half_runtime_v3_20261110"
SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(relative: str | Path) -> Path:
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("binding leaves the repository")
    return path


def _payload_valid(document: Mapping) -> bool:
    return document.get("payload_sha256") == canonical_hash(
        {key: value for key, value in document.items() if key != "payload_sha256"}
    )


def inspect_recipe(*, verify_files: bool = True) -> dict:
    """Static inspection; never resolves the external data path or allocates CUDA."""
    recipe = _json(RECIPE)
    if not _payload_valid(recipe):
        raise ValueError("F03 benchmark payload changed")
    if recipe.get("status") != "FROZEN_AWAITING_SEPARATE_RUN_PERMISSION":
        raise ValueError("F03 benchmark is not frozen")
    for key in ("run_permission", "data_access_permission", "benchmark_permission",
                "scoring_permission", "u512_permission", "submission_permission"):
        if recipe.get(key) is not False:
            raise PermissionError("benchmark freeze cannot grant execution permission")
    if file_hash(F03_RECIPE) != recipe["f03_recipe"]["file_sha256"]:
        raise ValueError("parent F03 recipe changed")
    parent = _json(F03_RECIPE)
    if (not _payload_valid(parent)
            or parent.get("status") != "FROZEN_NO_RUN_PERMISSION"
            or parent.get("run_permission") is not False
            or parent.get("u512_permission") is not False):
        raise ValueError("parent F03 recipe is invalid")

    ids = recipe["benchmark_membership"]["seq_ix"]
    routes = recipe["benchmark_membership"]["expected_routes"]
    if (len(ids) != 8 or len(set(ids)) != 8 or len(routes) != 8
            or canonical_hash(ids) != recipe["benchmark_membership"]["membership_sha256"]
            or np.bincount(np.asarray(routes), minlength=4).tolist() != [2, 2, 2, 2]):
        raise ValueError("benchmark membership changed")
    if recipe["benchmark_membership"]["source_role"] != "train":
        raise ValueError("benchmark must remain inside train Meta sequences")
    if recipe["measurement_protocol"] != {
        "raw_cache": "preload exact feature-only sequences before model construction",
        "warmup": "one untimed prediction on the first sequence",
        "measured": "one prediction per frozen sequence in order; CUDA synchronize around each call",
        "outputs": "save control, F02 and fixed-half float32 predictions after timed inference",
        "timing": "perf_counter wall seconds; model loading, warmup and measured inference reported separately",
        "memory": "torch CUDA allocated/reserved peaks plus transaction process peak working set",
    }:
        raise ValueError("benchmark measurement protocol changed")

    errors = []
    for name, binding in recipe["bindings"].items():
        path = _local(binding["path"])
        if not path.is_file():
            errors.append(f"missing binding {name}")
        elif verify_files and (
            path.stat().st_size != binding["bytes"] or file_hash(path) != binding["sha256"]
        ):
            errors.append(f"changed binding {name}")
    if errors:
        raise ValueError("; ".join(errors))
    if any("u512" in binding["path"].lower() for binding in recipe["bindings"].values()):
        raise ValueError("U512 artifact entered benchmark bindings")
    return {"status": "PASS", "recipe": recipe, "run_permission": False,
            "u512_permission": False}


def _required_authorization(candidate: Mapping) -> dict:
    recipe = candidate["recipe"]
    return {
        "schema": "alpha-connectome.f03-runtime-authorization.v3",
        "status": "authorized",
        "run_permission": True,
        "data_access_permission": True,
        "benchmark_permission": True,
        "inference_permission": True,
        "scoring_permission": False,
        "u512_permission": False,
        "submission_permission": False,
        "recipe_file_sha256": file_hash(RECIPE),
        "recipe_payload_sha256": recipe["payload_sha256"],
        "preflight_file_sha256": file_hash(PREFLIGHT),
        "f03_recipe_file_sha256": file_hash(F03_RECIPE),
        "benchmark_membership_sha256": recipe["benchmark_membership"]["membership_sha256"],
        "train_path": recipe["data_source"]["resolved_path"],
        "train_footer_sha256": recipe["data_source"]["footer_sha256"],
    }


def inspect_execution_candidate(*, verify_files: bool = True) -> dict:
    candidate = inspect_recipe(verify_files=verify_files)
    preflight = _json(PREFLIGHT)
    if (not _payload_valid(preflight) or preflight.get("status") != "PASS"
            or preflight.get("benchmark_admissible") is not True
            or preflight.get("recipe", {}).get("sha256") != file_hash(RECIPE)
            or preflight.get("recipe", {}).get("payload_sha256")
            != candidate["recipe"]["payload_sha256"]):
        raise PermissionError("preflight does not admit the final F03 benchmark")
    return {**candidate, "preflight": preflight}


def require_authorization(authorization: Mapping, candidate=None):
    candidate = inspect_execution_candidate() if candidate is None else candidate
    required = _required_authorization(candidate)
    if any(authorization.get(key) != value for key, value in required.items()):
        raise PermissionError("authorization does not bind the final F03 benchmark")
    if not isinstance(authorization.get("user_command"), str) or not authorization["user_command"].strip():
        raise PermissionError("authorization must record the separate user run command")
    if not isinstance(authorization.get("authorized_utc"), str) or not authorization["authorized_utc"].strip():
        raise PermissionError("authorization must record its creation time")
    if set(authorization) != set(required) | {"user_command", "authorized_utc"}:
        raise PermissionError("authorization contains unknown or missing fields")
    from .research_scale_resources import _admitted_capability
    return _admitted_capability(file_hash(RECIPE), dict(authorization))


class FeatureOnlyBenchmarkReader:
    """Read only the exact frozen Meta benchmark features from train.parquet."""

    def __init__(self, recipe: Mapping, authorization: Mapping, guard) -> None:
        import pyarrow.parquet as pq
        from .data import footer_sha256, validate_schema

        if (authorization.get("data_access_permission") is not True
                or authorization.get("benchmark_permission") is not True
                or authorization.get("scoring_permission") is not False
                or authorization.get("u512_permission") is not False
                or guard is None or getattr(guard, "authorized", False) is not True):
            raise PermissionError("admitted feature-only benchmark permission required")
        guard.check()
        source = recipe["data_source"]
        self.path = Path(source["resolved_path"]).resolve()
        if str(self.path) != authorization.get("train_path"):
            raise ValueError("resolved train path was not authorized")
        stat = self.path.stat()
        if stat.st_size != source["bytes"] or footer_sha256(self.path) != source["footer_sha256"]:
            raise ValueError("train Parquet fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        self.stat, self.guard = stat, guard
        validate_schema(self.parquet.schema_arrow, "train")
        if (self.parquet.num_row_groups != source["row_groups"]
                or self.parquet.metadata.num_rows != source["rows"]):
            raise ValueError("train Parquet shape changed")
        self.indices = {int(key): int(value) for key, value in source["row_groups_by_seq"].items()}
        if set(self.indices) != set(recipe["benchmark_membership"]["seq_ix"]):
            raise ValueError("benchmark row-group index changed")

    def __call__(self, seq: int) -> np.ndarray:
        if type(seq) is not int or seq not in self.indices:
            raise PermissionError("sequence is outside the frozen benchmark")
        self.guard.check()
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns):
            raise ValueError("train source changed during benchmark")
        columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_NAMES]
        table = self.parquet.read_row_group(self.indices[seq], columns=columns, use_threads=False)
        keys = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if (len(keys) != SEQUENCE_LENGTH or np.any(keys != seq)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH, dtype=steps.dtype))
                or mask.dtype != np.bool_
                or not np.array_equal(mask, steps >= WARMUP_STEPS)):
            raise ValueError("benchmark sequence key/order/mask changed")
        values = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]), dtype=np.float32
        )
        if values.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES)) or not np.isfinite(values).all():
            raise ValueError("benchmark features are malformed")
        return values

    def close(self) -> None:
        self.parquet.close()


class F03CudaPredictor:
    """Exact dual-G/E F03 graph with the shared A11 branch evaluated once."""

    def __init__(self, recipe: Mapping, *, device: str = "cuda") -> None:
        import torch
        from .research_gru import ResearchGRU
        from .research_t01_gpu import A16CudaPredictor

        if torch.device(device).type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("F03 benchmark requires CUDA")
        self.device = torch.device(device)
        self.control = A16CudaPredictor(device=device)
        self.new_models = {}
        for name in ("G", "E1", "E2", "E3", "E4"):
            binding = recipe["new_ge"][name]
            saved = torch.load(_local(binding["path"]), map_location="cpu", weights_only=True)
            model = ResearchGRU(17)
            model.load_state_dict(saved["model"], strict=True)
            self.new_models[name] = model.to(self.device).eval()
        with np.load(_local(recipe["new_ge"]["scaler"]["path"]), allow_pickle=False) as saved:
            self.new_scaler = (saved["mean"].copy(), saved["scale"].copy())
        self.f02_weights = torch.as_tensor(
            recipe["parent_weights"]["f02_joint"], dtype=torch.float32, device=self.device
        )

    def _scale_predictions(self, models, scaled: np.ndarray, route: int):
        import torch
        values = torch.as_tensor(scaled, dtype=torch.float32, device=self.device)[None]
        global_prediction, _ = models["G"].forward_chunk(values)
        states = []
        for name in ("E1", "E2", "E3", "E4"):
            _, state = models[name].forward_chunk(values[:, :WARMUP_STEPS])
            states.append(state)
        tail, _ = models[f"E{route + 1}"].forward_chunk(values[:, WARMUP_STEPS:], states[route])
        specialist = torch.zeros((SEQUENCE_LENGTH, 2), dtype=torch.float32, device=self.device)
        specialist[WARMUP_STEPS:] = tail[0]
        return global_prediction[0], specialist

    def _a14_sources(self, scaled, route, global_prediction, specialist):
        import torch
        from .research_t01_gpu import _residual_features
        features = _residual_features(scaled, route, global_prediction, specialist)
        features_cuda = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        base = torch.clamp(features_cuda[:, 116:118], -2.0, 2.0)
        cat = torch.clamp(base + self.control.cat_pair.predict_tensor(features), -2.0, 2.0)
        lgb = torch.clamp(base + self.control.lgb_pair.predict_tensor(features), -2.0, 2.0)
        linear = self.control.a14_linear.predict_tensor(features_cuda)
        return torch.stack((cat, lgb, linear), dim=2).clamp(-2.0, 2.0)

    def predict_components(self, raw: np.ndarray):
        import torch
        from .research import expanded_features
        from .research_t01_gpu import _residual_features

        values = np.asarray(raw)
        if (values.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES)) or values.dtype != np.float32
                or not np.isfinite(values).all()):
            raise ValueError("F03 requires one complete finite float32 sequence")
        old_scaled = np.ascontiguousarray(
            (values - self.control.x0_scaler[0]) / self.control.x0_scaler[1], dtype=np.float32
        )
        new_scaled = np.ascontiguousarray(
            (values - self.new_scaler[0]) / self.new_scaler[1], dtype=np.float32
        )
        with torch.inference_mode():
            route = self.control.gate.route(values)
            old_g, old_e = self._scale_predictions(self.control.scale_models, old_scaled, route)
            old_sources = self._a14_sources(old_scaled, route, old_g, old_e)
            old_a14 = (old_sources * self.control.a14_weights[None]).sum(dim=2).clamp(-2, 2)

            x1 = np.ascontiguousarray(
                (expanded_features(values, "X1") - self.control.x1_scaler[0])
                / self.control.x1_scaler[1], dtype=np.float32,
            )
            x1_cuda = torch.as_tensor(x1, dtype=torch.float32, device=self.device)[None]
            a11_global, _ = self.control.a11_global.forward_chunk(x1_cuda)
            a11_selected = torch.zeros((SEQUENCE_LENGTH, 2), dtype=torch.float32, device=self.device)
            a11_selected[WARMUP_STEPS:] = self.control.a11_specialists[route].predict_tensor(
                x1[WARMUP_STEPS:]
            )
            a11_features = _residual_features(old_scaled, route, a11_global[0], a11_selected)
            a11 = self.control.a11_linear.predict_tensor(a11_features)
            control = ((torch.ones(2, device=self.device) - self.control.a16_weights) * old_a14
                       + self.control.a16_weights * a11).clamp(-2, 2)

            new_g, new_e = self._scale_predictions(self.new_models, new_scaled, route)
            new_sources = self._a14_sources(old_scaled, route, new_g, new_e)
            joint_sources = torch.cat((new_sources.transpose(1, 2), a11[:, None, :]), dim=1)
            f02 = torch.empty((SEQUENCE_LENGTH, 2), dtype=torch.float32, device=self.device)
            for target in (0, 1):
                f02[:, target] = (
                    joint_sources[:, :, target] @ self.f02_weights[target]
                ).clamp(-2, 2)
            fixed_half = (np.float32(0.5) * control + np.float32(0.5) * f02).clamp(-2, 2)
            outputs = tuple(
                output.to("cpu", dtype=torch.float32).numpy()
                for output in (control, f02, fixed_half)
            )
        return route, outputs

    def close(self) -> None:
        import torch
        self.new_models.clear()
        self.control.close()
        torch.cuda.empty_cache()


def _execute(candidate, authorization, guard) -> dict:
    import lightgbm  # Preserve the proven Windows DLL import order.
    import torch
    del lightgbm
    from .research_neural import configure_runtime
    from .research_scale_resources import ScaleRunGuard

    admitted = require_authorization(authorization, candidate)
    if (type(guard) is not ScaleRunGuard or not guard.authorized
            or guard.capability.freeze_sha256 != admitted.freeze_sha256
            or guard.capability.authorization_sha256 != admitted.authorization_sha256):
        raise PermissionError("F03 benchmark requires its admitted transaction guard")
    output = Path(guard.directory).resolve()
    recipe = candidate["recipe"]
    reader = predictor = None
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        with guard.stage("runtime"):
            runtime = configure_runtime("cuda")
            write_json(output / "runtime.json", runtime, exclusive=True)
            guard.seal(output / "runtime.json")

        with guard.stage("feature_cache"):
            reader = FeatureOnlyBenchmarkReader(recipe, authorization, guard)
            raw = [reader(seq) for seq in recipe["benchmark_membership"]["seq_ix"]]
            write_json(output / "input.json", {
                "seq_ix": recipe["benchmark_membership"]["seq_ix"],
                "membership_sha256": recipe["benchmark_membership"]["membership_sha256"],
                "rows": len(raw) * SEQUENCE_LENGTH,
                "columns": len(FEATURE_NAMES),
                "targets_read": False,
                "is_scored_read": False,
            }, exclusive=True)
            guard.seal(output / "input.json")

        with guard.stage("model_load"):
            before = time.perf_counter()
            predictor = F03CudaPredictor(recipe)
            torch.cuda.synchronize()
            model_load_seconds = time.perf_counter() - before
            model_memory = {
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
            }

        with guard.stage("warmup"):
            torch.cuda.synchronize()
            before = time.perf_counter()
            warmup_route, _ = predictor.predict_components(raw[0])
            torch.cuda.synchronize()
            warmup_seconds = time.perf_counter() - before

        with guard.stage("measured_inference"):
            torch.cuda.reset_peak_memory_stats()
            predictions = np.empty((len(raw), 3, SEQUENCE_LENGTH, 2), dtype=np.float32)
            records = []
            for position, (seq, values) in enumerate(zip(
                recipe["benchmark_membership"]["seq_ix"], raw
            )):
                guard.check()
                torch.cuda.synchronize()
                before = time.perf_counter()
                route, outputs = predictor.predict_components(values)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - before
                for index, value in enumerate(outputs):
                    predictions[position, index] = value
                records.append({"seq_ix": seq, "route": route, "wall_seconds": elapsed})
            inference_seconds = sum(record["wall_seconds"] for record in records)
            gpu_memory = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            }
            with (output / "predictions.npy").open("xb") as stream:
                np.save(stream, predictions)
            prediction_sha = file_hash(output / "predictions.npy")
            write_json(output / "benchmark.json", {
                "schema": "alpha-connectome.f03-runtime-result.v3",
                "status": "complete",
                "scope": "CUDA inference from preloaded raw112; Parquet I/O and model loading reported separately",
                "model_load_seconds": model_load_seconds,
                "model_memory": model_memory,
                "warmup_seconds": warmup_seconds,
                "warmup_route": warmup_route,
                "records": records,
                "inference_seconds": inference_seconds,
                "mean_seconds_per_sequence": inference_seconds / len(records),
                "rows_per_second": len(records) * SEQUENCE_LENGTH / inference_seconds,
                "gpu_memory": gpu_memory,
                "predictions_sha256": prediction_sha,
                "predictions_shape": list(predictions.shape),
                "scoring_performed": False,
                "u512_read": False,
                "created_utc": utc_now(),
            }, exclusive=True)
            guard.seal(output / "predictions.npy", output / "benchmark.json")

        with guard.stage("completion"):
            require_authorization(authorization, inspect_execution_candidate())
            write_json(output / "completion.json", {
                "status": "complete",
                "benchmark": "F03-FIXED-HALF",
                "sequences": len(raw),
                "processed_rows": len(raw) * SEQUENCE_LENGTH,
                "targets_read": False,
                "scoring_performed": False,
                "u512_read": False,
                "u512_permission": False,
                "submission_permission": False,
                "wall_seconds": time.monotonic() - started,
                "cpu_seconds": time.process_time() - cpu_started,
            }, exclusive=True)
            guard.seal(output / "completion.json")
        return _json(output / "benchmark.json")
    finally:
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
            "benchmark_membership_sha256": candidate["recipe"]["benchmark_membership"]["membership_sha256"],
            "scoring_permission": False,
            "u512_permission": False,
            "submission_permission": False,
        }, exclusive=True)
        guard.seal(staging / "authorization.json", staging / "protocol.json")
        _execute(candidate, authorization, guard)

    return execute_evidence_transaction(EVIDENCE, execute, probe, capability=capability)

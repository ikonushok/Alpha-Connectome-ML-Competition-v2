"""T01 selection and explicitly non-comparable U512 diagnostic scoring.

The legacy MG14 source was fitted on 418/512 U512 sequences.  This module may
therefore compute and publish the requested arithmetic comparison, but it must
never admit that number to the comparable U512 table or use it for promotion.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
from typing import Mapping

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ[_name] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np

from .features import TARGET_NAMES
from .metric import GlobalWeightedPearson
from .research import MOMENT_NAMES, paired_comparison
from . import research_t01_prediction_only as prediction_only


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "artifacts/runs/research_v2/T01/u512_diagnostic_20261106"
AUTHORIZATION = OUTPUT / "authorization.json"
FREEZE = OUTPUT / "protocol.freeze.json"
PREFLIGHT = OUTPUT / "preflight.json"
SELECTION = OUTPUT / "selection/result.json"
SELECTION_FREEZE = OUTPUT / "selection/freeze.json"
U512_RESULT = OUTPUT / "u512/result.json"
MANIFEST = OUTPUT / "manifest.json"
LEDGER = OUTPUT / "ledger.jsonl"

PREDICTION_ROOT = ROOT / "artifacts/runs/research_v2/T01/prediction_only_20261106"
PREDICTION_MANIFEST = PREDICTION_ROOT / "manifest.json"
MEMBERSHIPS = ROOT / "artifacts/runs/research_v2/T01/candidate_freeze_20261106/memberships.candidate.json"
CANDIDATE_PROTOCOL = ROOT / "artifacts/runs/research_v2/T01/candidate_freeze_20261106/protocol.candidate.json"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"
SOURCE_INDEX = ROOT / "artifacts/runs/research_20261101/source_index.json"
A16_U512 = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/predictions.npy"
A16_METRICS = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/metrics.json"
DOC = ROOT / "docs/model_results_v2.md"

SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99
ALPHAS = np.asarray([index / 20 for index in range(21)], dtype=np.float32)
EXPECTED_BINDING = "c2cee9c12e183c5f47ffa3dba345bebcb85f398ce8262da1ef191f81ec5b8d9b"
EXPECTED_U512 = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
EXPECTED_A16_SHA = "74a98f3e52ef52780eefeb4f03fb4cb8fec5cf8afc616745bd838dcf4e35170b"
OVERLAP_FIT8485 = 418
OVERLAP_FIT8192 = 403


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _hash(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _write(path: Path | str, value: Mapping) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def _ledger(event: str, **details) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous, index = "0" * 64, 0
    if LEDGER.exists():
        for expected, line in enumerate(LEDGER.read_text(encoding="utf-8").splitlines()):
            record = json.loads(line)
            digest = record.pop("sha256")
            if (record["index"] != expected or record["previous_sha256"] != previous
                    or _canonical(record) != digest):
                raise ValueError("T01 U512 ledger changed")
            previous, index = digest, expected + 1
    record = {"index": index, "previous_sha256": previous, "created_utc": _now(),
              "event": event, **details}
    record["sha256"] = _canonical(record)
    with LEDGER.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return record


def blend_predictions(mg14: np.ndarray, a16: np.ndarray, alpha) -> np.ndarray:
    left, right = np.asarray(mg14), np.asarray(a16)
    weight = np.asarray(alpha, dtype=np.float32)
    if (left.shape != right.shape or left.ndim != 2 or left.shape[1] != 2
            or left.dtype != np.float32 or right.dtype != np.float32
            or weight.shape not in ((), (2,)) or np.any((weight < 0) | (weight > 1))
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("invalid T01 blend inputs")
    left = np.clip(left, -2, 2).astype(np.float32, copy=False)
    right = np.clip(right, -2, 2).astype(np.float32, copy=False)
    result = weight * left + (np.float32(1) - weight) * right
    return np.clip(result.astype(np.float32, copy=False), -2, 2).astype(np.float32, copy=False)


def _selected_weights(grid: list[Mapping]) -> tuple[list[float], dict]:
    if len(grid) != len(ALPHAS):
        raise ValueError("complete frozen alpha grid required")
    t0 = np.asarray([entry["metrics"]["wp_t0"] for entry in grid], np.float64)
    t1 = np.asarray([entry["metrics"]["wp_t1"] for entry in grid], np.float64)
    if not np.isfinite(t0).all() or not np.isfinite(t1).all():
        raise ValueError("nonfinite selection grid")
    # ALPHAS is ascending, so np.argmax implements the exact smaller-alpha tie break.
    indices = [int(np.argmax(t0)), int(np.argmax(t1))]
    weights = [float(ALPHAS[index]) for index in indices]
    metrics = {"wp_t0": float(t0[indices[0]]), "wp_t1": float(t1[indices[1]])}
    metrics["wp"] = (metrics["wp_t0"] + metrics["wp_t1"]) / 2
    return weights, metrics


def authorize(user_command: str) -> dict:
    if not user_command.strip():
        raise ValueError("explicit user command required")
    if AUTHORIZATION.exists():
        existing = _read(AUTHORIZATION)
        if (existing.get("schema") != "research_v2_t01_u512_diagnostic_authorization_v1"
                or existing.get("status") != "authorized"
                or existing.get("user_command") != user_command
                or existing.get("permissions", {}).get("u512_target_read_and_scoring") is not True
                or existing.get("permissions", {}).get("promotion_or_comparable_claim") is not False):
            raise ValueError("T01 U512 authorization already differs")
        return existing
    prediction = _read(PREDICTION_MANIFEST)
    protocol = _read(CANDIDATE_PROTOCOL)
    if (prediction.get("status") != "complete"
            or prediction.get("membership_binding_sha256") != EXPECTED_BINDING
            or protocol["u512_policy"].get("comparable") is not False
            or protocol["u512_policy"].get("mg14_fit8485_overlap_count") != OVERLAP_FIT8485
            or protocol["u512_policy"].get("publication")
            != "docs/model_results_v2.md only, in an explicitly non-comparable diagnostic section; do not fill the main T01 numeric row or docs/model_results.md"):
        raise ValueError("T01 prediction evidence/U512 diagnostic policy changed")
    record = {
        "schema": "research_v2_t01_u512_diagnostic_authorization_v1",
        "status": "authorized",
        "created_utc": _now(),
        "user_command": user_command,
        "prediction_manifest_sha256": _hash(PREDICTION_MANIFEST),
        "permissions": {
            "selection_target_read_and_scoring": True,
            "freeze_selected_weights_before_u512": True,
            "u512_feature_inference": True,
            "u512_target_read_and_scoring": True,
            "publish_non_comparable_diagnostic_to_model_results_v2": True,
            "evaluation146_target_read": False,
            "fit": False,
            "submission": False,
            "promotion_or_comparable_claim": False,
        },
        "mandatory_label": "diagnostic/non-comparable: MG14 Fit8485 overlaps 418/512 U512",
    }
    _write(AUTHORIZATION, record)
    _ledger("authorized", authorization_sha256=_hash(AUTHORIZATION))
    return record


def _source_paths() -> dict[str, Path]:
    prediction = _read(PREDICTION_MANIFEST)
    paths = {
        "implementation": Path(__file__),
        "cli": ROOT / "scripts/run_t01_u512_diagnostic.py",
        "tests": ROOT / "tests/test_research_t01_u512_diagnostic.py",
        "authorization": AUTHORIZATION,
        "prediction_manifest": PREDICTION_MANIFEST,
        "prediction_freeze": PREDICTION_ROOT / "protocol.freeze.r2.json",
        "prediction_preflight": PREDICTION_ROOT / "preflight.r2.json",
        "prediction_implementation": ROOT / "src/alpha_connectome/research_t01_prediction_only.py",
        "memberships": MEMBERSHIPS,
        "candidate_protocol": CANDIDATE_PROTOCOL,
        "metric": ROOT / "src/alpha_connectome/metric.py",
        "u512_config": U512_CONFIG,
        "source_index": SOURCE_INDEX,
        "a16_u512": A16_U512,
        "a16_metrics": A16_METRICS,
        "mg14_runtime": PREDICTION_ROOT / "mg14_container_runtime.json",
    }
    for role in ("selection",):
        for model in ("MG14", "A16"):
            record = prediction["predictions"][role][model]
            paths[f"{role}_{model}_predictions"] = ROOT / record["path"]
            paths[f"{role}_{model}_complete"] = (
                PREDICTION_ROOT / "predictions" / role / f"{model}.complete.json")
    return paths


def freeze() -> dict:
    authorization = _read(AUTHORIZATION)
    prediction = _read(PREDICTION_MANIFEST)
    memberships = _read(MEMBERSHIPS)
    u512 = _read(U512_CONFIG)
    if (authorization.get("status") != "authorized"
            or prediction.get("status") != "complete"
            or memberships.get("membership_binding_sha256") != EXPECTED_BINDING
            or u512.get("membership_sha256") != EXPECTED_U512
            or len(u512.get("ordered_seq_ix", [])) != 512
            or _hash(A16_U512) != EXPECTED_A16_SHA):
        raise PermissionError("exact T01/U512 authorization and sources required")
    if FREEZE.exists():
        return verify_freeze()
    paths = _source_paths()
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"missing T01 U512 source: {name}")
    record = {
        "schema": "research_v2_t01_u512_diagnostic_freeze_v1",
        "status": "frozen_before_target_read",
        "created_utc": _now(),
        "objective": "select T01 weights on Selection122, then compute requested non-comparable U512 diagnostic against A16",
        "selection": {"membership_sha256": memberships["selection"]["membership_sha256"],
                      "sequence_count": 122, "target_read": True},
        "u512": {"membership_sha256": EXPECTED_U512, "sequence_count": 512,
                 "scored_rows": 10_189_312, "target_read": True,
                 "development_reused": True, "comparable": False,
                 "mg14_fit8485_overlap": OVERLAP_FIT8485,
                 "mg14_fit8192_overlap": OVERLAP_FIT8192},
        "blend": {"base_order": ["MG14", "A16"], "alphas": ALPHAS.tolist(),
                  "per_target": True, "tie_break": "ascending alpha; smaller MG14 weight",
                  "formula": "clip(float32(alpha*clip(MG14)+(1-alpha)*clip(A16)),-2,2)"},
        "metric": {"implementation": "src/alpha_connectome/metric.py GlobalWeightedPearson",
                   "mask": "need_prediction", "dtype": "float32", "clip": [-2, 2],
                   "weight": "abs(clipped target)", "aggregation": "global pooled t0/t1 then mean"},
        "control": {"id": "A16-ENS", "predictions_sha256": EXPECTED_A16_SHA,
                    "metrics": _read(A16_METRICS)},
        "resource_limits": {"logical_cpus": 2, "ram_bytes": 4 * 2**30, "gpu": False},
        "files_sha256": {name: _hash(path) for name, path in paths.items()},
        "permissions": authorization["permissions"],
    }
    record["payload_sha256"] = _canonical(record)
    _write(FREEZE, record)
    _ledger("protocol_frozen", freeze_sha256=_hash(FREEZE),
            payload_sha256=record["payload_sha256"])
    return record


def verify_freeze() -> dict:
    record = _read(FREEZE)
    payload = {key: value for key, value in record.items() if key != "payload_sha256"}
    if (record.get("status") != "frozen_before_target_read"
            or record.get("payload_sha256") != _canonical(payload)
            or record.get("u512", {}).get("comparable") is not False):
        raise ValueError("invalid T01 U512 freeze")
    for name, path in _source_paths().items():
        if _hash(path) != record["files_sha256"].get(name):
            raise ValueError(f"frozen T01 U512 source changed: {name}")
    return record


class TargetReader:
    """Exact service+target projection; never requests feature columns."""
    def __init__(self, dataset: Mapping, data_path: Path | str | None = None):
        import pyarrow.parquet as pq
        from .data import footer_sha256, validate_schema
        from .paths import load_data_paths
        self.path = Path(data_path).resolve() if data_path else load_data_paths().train.resolve()
        self.stat = self.path.stat()
        if (self.stat.st_size != dataset["bytes"]
                or footer_sha256(self.path) != dataset["footer_sha256"]):
            raise ValueError("train.parquet identity changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        if (self.parquet.num_row_groups != dataset["row_groups"]
                or self.parquet.metadata.num_rows != dataset["rows"]):
            raise ValueError("train.parquet dimensions changed")
        self.columns = ("seq_ix", "step_in_seq", "need_prediction", *TARGET_NAMES)

    def read_exact(self, row_group: int, seq_ix: int) -> tuple[np.ndarray, np.ndarray]:
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns):
            raise ValueError("train.parquet changed during scoring")
        table = self.parquet.read_row_group(row_group, columns=list(self.columns), use_threads=False)
        seq = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        targets = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]), dtype=np.float32)
        if (len(table) != SEQUENCE_LENGTH or np.any(seq != seq_ix)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH, dtype=steps.dtype))
                or mask.dtype != np.bool_ or not np.array_equal(mask, steps >= WARMUP_STEPS)
                or targets.shape != (SEQUENCE_LENGTH, 2)
                or not np.isfinite(targets[mask]).all()):
            raise ValueError(f"invalid scoring row group {row_group}")
        return targets, mask

    def close(self):
        self.parquet.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def preflight(*, data_path: Path | str | None = None) -> dict:
    frozen = verify_freeze()
    if PREFLIGHT.exists():
        existing = _read(PREFLIGHT)
        if existing.get("freeze_sha256") != _hash(FREEZE):
            raise ValueError("T01 U512 preflight binds another freeze")
        return existing
    memberships = _read(MEMBERSHIPS)
    # Metadata/schema only; no row-group target pages are opened in preflight.
    with TargetReader(memberships["dataset"], data_path):
        pass
    from .research_parallel import _process_details
    from .research_scale_resources import windows_health_snapshot
    OUTPUT.mkdir(parents=True, exist_ok=True)
    health = windows_health_snapshot(OUTPUT)
    projected = 2 * 512 * SEQUENCE_LENGTH * 2 * 4
    if (health["ram_available_bytes"] < frozen["resource_limits"]["ram_bytes"]
            or health["disk_free_bytes"] < projected):
        raise RuntimeError("insufficient frozen T01 U512 resources")
    record = {
        "schema": "research_v2_t01_u512_diagnostic_preflight_v1", "status": "PASS",
        "created_utc": _now(), "freeze_sha256": _hash(FREEZE),
        "dataset_check": "size/footer/schema/row counts only; targets not opened",
        "projected_output_bytes": projected, "host_health": health,
        "process": _process_details(os.getpid()), "resource_limits": frozen["resource_limits"],
        "selection_target_read": False, "u512_target_read": False,
    }
    _write(PREFLIGHT, record)
    _ledger("preflight", status="PASS", preflight_sha256=_hash(PREFLIGHT),
            host_health=health)
    return record


def _ready() -> tuple[dict, dict, dict]:
    frozen = verify_freeze()
    preflight_record = _read(PREFLIGHT)
    authorization = _read(AUTHORIZATION)
    if (preflight_record.get("status") != "PASS"
            or preflight_record.get("freeze_sha256") != _hash(FREEZE)
            or authorization.get("status") != "authorized"):
        raise PermissionError("T01 U512 scoring is not ready")
    return frozen, authorization, _read(MEMBERSHIPS)


def select(*, data_path: Path | str | None = None) -> dict:
    _, authorization, memberships = _ready()
    if SELECTION.exists():
        return _read(SELECTION)
    if authorization["permissions"].get("selection_target_read_and_scoring") is not True:
        raise PermissionError("Selection target scoring not authorized")
    prediction = _read(PREDICTION_MANIFEST)["predictions"]["selection"]
    mg_path, a16_path = ROOT / prediction["MG14"]["path"], ROOT / prediction["A16"]["path"]
    if (_hash(mg_path) != prediction["MG14"]["sha256"]
            or _hash(a16_path) != prediction["A16"]["sha256"]):
        raise ValueError("Selection predictions changed")
    mg14 = np.load(mg_path, mmap_mode="r", allow_pickle=False)
    a16 = np.load(a16_path, mmap_mode="r", allow_pickle=False)
    metrics = [GlobalWeightedPearson() for _ in ALPHAS]
    role = memberships["selection"]
    _ledger("selection_scoring_started", sequence_count=role["sequence_count"])
    try:
        with TargetReader(memberships["dataset"], data_path) as reader:
            for position, (seq_ix, row_group) in enumerate(zip(
                    role["ordered_seq_ix"], role["ordered_row_groups"])):
                targets, mask = reader.read_exact(int(row_group), int(seq_ix))
                for alpha, metric in zip(ALPHAS, metrics):
                    metric.update(targets, blend_predictions(
                        np.asarray(mg14[position]), np.asarray(a16[position]), alpha), mask)
    finally:
        for array in (mg14, a16):
            if getattr(array, "_mmap", None) is not None:
                array._mmap.close()
    grid = [{"alpha_mg14": float(alpha), "metrics": metric.result()}
            for alpha, metric in zip(ALPHAS, metrics)]
    weights, selected_metrics = _selected_weights(grid)
    result = {
        "schema": "research_v2_t01_selection_v1", "status": "selected",
        "created_utc": _now(), "membership_sha256": role["membership_sha256"],
        "sequence_count": role["sequence_count"], "scored_rows": role["scored_rows"],
        "grid": grid, "selected_alpha_mg14": weights,
        "selected_metrics": selected_metrics,
        "controls": {"A16": grid[0]["metrics"], "MG14": grid[-1]["metrics"],
                     "50/50": grid[10]["metrics"]},
        "tie_break": "ascending alpha; exact tie chooses smaller MG14 weight",
        "evaluation146_target_read": False, "u512_target_read": False,
    }
    _write(SELECTION, result)
    selection_freeze = {
        "schema": "research_v2_t01_selection_freeze_v1",
        "status": "frozen_before_u512_open", "created_utc": _now(),
        "result_sha256": _hash(SELECTION), "selected_alpha_mg14": weights,
        "membership_sha256": role["membership_sha256"],
        "u512_membership_sha256": EXPECTED_U512,
        "u512_target_read_before_freeze": False,
    }
    selection_freeze["payload_sha256"] = _canonical(selection_freeze)
    _write(SELECTION_FREEZE, selection_freeze)
    _ledger("selection_frozen", result_sha256=_hash(SELECTION),
            selection_freeze_sha256=_hash(SELECTION_FREEZE), weights=weights)
    return result


def _verify_selection() -> dict:
    record = _read(SELECTION_FREEZE)
    payload = {key: value for key, value in record.items() if key != "payload_sha256"}
    if (record.get("status") != "frozen_before_u512_open"
            or record.get("result_sha256") != _hash(SELECTION)
            or record.get("payload_sha256") != _canonical(payload)
            or record.get("u512_target_read_before_freeze") is not False):
        raise ValueError("selected T01 weights are not frozen")
    return record


class U512Writer:
    def __init__(self):
        self.directory = OUTPUT / "u512"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "MG14.npy"
        self.progress = self.directory / "MG14.progress.json"
        self.complete = self.directory / "MG14.complete.json"
        self.shape = (512, SEQUENCE_LENGTH, 2)
        if self.complete.exists():
            record = _read(self.complete)
            if record.get("predictions_sha256") != _hash(self.path):
                raise ValueError("completed U512 MG14 predictions changed")
            self.mapping, self.next_position, self.digests = None, 512, record["sequence_sha256"]
        elif self.progress.exists():
            progress = _read(self.progress)
            self.mapping = np.load(self.path, mmap_mode="r+", allow_pickle=False)
            self.next_position = int(progress["next_position"])
            self.digests = list(progress["sequence_sha256"])
            if (self.mapping.shape != self.shape or self.mapping.dtype != np.float32
                    or self.next_position != len(self.digests)):
                raise ValueError("invalid U512 MG14 resume state")
            for position, digest in enumerate(self.digests):
                if prediction_only._array_hash(self.mapping[position]) != digest:
                    raise ValueError("U512 MG14 completed prefix changed")
        else:
            if self.path.exists():
                raise FileExistsError("unbound U512 MG14 prediction file")
            self.mapping = np.lib.format.open_memmap(
                self.path, mode="w+", dtype=np.float32, shape=self.shape)
            self.next_position, self.digests = 0, []
            self._checkpoint()

    def _checkpoint(self):
        _write(self.progress, {"schema": "research_v2_t01_u512_mg14_progress_v1",
                               "membership_sha256": EXPECTED_U512,
                               "next_position": self.next_position,
                               "sequence_sha256": self.digests, "updated_utc": _now()})

    def write(self, position: int, prediction: np.ndarray):
        if self.mapping is None or position != self.next_position:
            raise ValueError("nonsequential U512 MG14 write")
        value = np.asarray(prediction)
        if (value.shape != (SEQUENCE_LENGTH, 2) or value.dtype != np.float32
                or not np.isfinite(value).all()):
            raise ValueError("invalid U512 MG14 prediction")
        self.mapping[position] = value
        self.mapping.flush()
        self.digests.append(prediction_only._array_hash(self.mapping[position]))
        self.next_position += 1
        self._checkpoint()

    def seal(self, resources: Mapping) -> dict:
        if self.next_position != 512:
            raise ValueError("incomplete U512 MG14 prediction array")
        if self.mapping is not None:
            self.mapping.flush()
            self.mapping._mmap.close()
            self.mapping = None
        record = {"schema": "research_v2_t01_u512_mg14_complete_v1", "status": "complete",
                  "membership_sha256": EXPECTED_U512, "sequence_count": 512,
                  "processed_rows": 10_240_000, "shape": list(self.shape), "dtype": "float32",
                  "predictions": self.path.relative_to(ROOT).as_posix(),
                  "predictions_sha256": _hash(self.path), "sequence_sha256": self.digests,
                  "feature_only": True, "target_read": False, "resources": dict(resources),
                  "created_utc": _now()}
        _write(self.complete, record)
        return record


def generate_u512_mg14(*, data_path: Path | str | None = None,
                       legacy_package: Path | str = prediction_only.LEGACY_PACKAGE) -> dict:
    _, authorization, memberships = _ready()
    _verify_selection()
    if authorization["permissions"].get("u512_feature_inference") is not True:
        raise PermissionError("U512 feature inference not authorized")
    prediction_only.verify_mg14_runtime()
    monitor = prediction_only.ResourceMonitor()
    writer = U512Writer()
    if writer.next_position == 512:
        return _read(writer.complete)
    u512 = _read(U512_CONFIG)["ordered_seq_ix"]
    census = dict(_read(SOURCE_INDEX)["census"])
    model = prediction_only._load_legacy_model(legacy_package)
    _ledger("u512_mg14_generation_started", next_position=writer.next_position,
            resources=monitor.sample())
    try:
        with prediction_only.FeatureOnlyReader(memberships, data_path) as reader:
            for position in range(writer.next_position, 512):
                seq_ix = int(u512[position])
                raw, mask = reader.read_exact(int(census[seq_ix]), seq_ix)
                writer.write(position, prediction_only.predict_mg14_sequence(
                    model, raw, seq_ix, mask))
                if (position + 1) % 16 == 0 or position == 511:
                    _ledger("u512_mg14_progress", next_position=position + 1,
                            resources=monitor.sample())
    finally:
        model.close()
    record = writer.seal(monitor.sample())
    _ledger("u512_mg14_completed", predictions_sha256=record["predictions_sha256"],
            resources=record["resources"])
    return record


def _moments(metric: GlobalWeightedPearson) -> np.ndarray:
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def score_u512(*, data_path: Path | str | None = None) -> dict:
    frozen, authorization, memberships = _ready()
    selection = _verify_selection()
    if U512_RESULT.exists():
        return _read(U512_RESULT)
    if authorization["permissions"].get("u512_target_read_and_scoring") is not True:
        raise PermissionError("U512 scoring not authorized")
    mg_complete = _read(OUTPUT / "u512/MG14.complete.json")
    mg_path = ROOT / mg_complete["predictions"]
    if (mg_complete.get("membership_sha256") != EXPECTED_U512
            or mg_complete.get("target_read") is not False
            or mg_complete.get("predictions_sha256") != _hash(mg_path)):
        raise ValueError("U512 MG14 predictions are not sealed")
    weights = np.asarray(selection["selected_alpha_mg14"], np.float32)
    u512 = _read(U512_CONFIG)["ordered_seq_ix"]
    census = dict(_read(SOURCE_INDEX)["census"])
    mg14 = np.load(mg_path, mmap_mode="r", allow_pickle=False)
    a16 = np.load(A16_U512, mmap_mode="r", allow_pickle=False)
    temporary = OUTPUT / "u512/T01-BLEND.predictions.tmp.npy"
    final_predictions = OUTPUT / "u512/T01-BLEND.predictions.npy"
    if temporary.exists() or final_predictions.exists():
        raise FileExistsError("unbound prior U512 blend scoring attempt")
    candidate_map = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.float32, shape=(512, SEQUENCE_LENGTH, 2))
    names = ("T01-BLEND", "A16", "MG14", "50-50")
    totals = {name: GlobalWeightedPearson() for name in names}
    sequence_moments = {name: np.empty((512, len(MOMENT_NAMES), 2), np.float64)
                        for name in names}
    rows = np.empty(512, np.int64)
    _ledger("u512_scoring_started", weights=weights.tolist(), comparable=False,
            overlap_fit8485=OVERLAP_FIT8485)
    try:
        with TargetReader(memberships["dataset"], data_path) as reader:
            for position, seq_ix in enumerate(u512):
                targets, mask = reader.read_exact(int(census[int(seq_ix)]), int(seq_ix))
                predictions = {
                    "T01-BLEND": blend_predictions(np.asarray(mg14[position]),
                                                   np.asarray(a16[position]), weights),
                    "A16": np.asarray(a16[position]),
                    "MG14": np.asarray(mg14[position]),
                    "50-50": blend_predictions(np.asarray(mg14[position]),
                                                np.asarray(a16[position]), np.float32(.5)),
                }
                candidate_map[position] = predictions["T01-BLEND"]
                rows[position] = int(mask.sum())
                for name, prediction in predictions.items():
                    totals[name].update(targets, prediction, mask)
                    one = GlobalWeightedPearson(); one.update(targets, prediction, mask)
                    sequence_moments[name][position] = _moments(one)
                if (position + 1) % 32 == 0 or position == 511:
                    candidate_map.flush()
                    _ledger("u512_scoring_progress", next_position=position + 1)
        candidate_map.flush(); candidate_map._mmap.close(); del candidate_map
        os.replace(temporary, final_predictions)
    finally:
        for array in (mg14, a16):
            if getattr(array, "_mmap", None) is not None:
                array._mmap.close()
    metrics = {}
    for name in names:
        directory = OUTPUT / "u512" / name
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "moments.npz", seq_ix=np.asarray(u512, np.int64),
                 moments=sequence_moments[name], rows=rows, names=np.asarray(MOMENT_NAMES))
        metrics[name] = {**totals[name].result(), "sequence_count": 512,
                         "membership_sha256": EXPECTED_U512,
                         "moments_sha256": _hash(directory / "moments.npz")}
        if name == "T01-BLEND":
            metrics[name]["predictions_sha256"] = _hash(final_predictions)
        elif name == "A16":
            metrics[name]["predictions_sha256"] = EXPECTED_A16_SHA
        elif name == "MG14":
            metrics[name]["predictions_sha256"] = mg_complete["predictions_sha256"]
        _write(directory / "metrics.json", metrics[name])
    control = _read(A16_METRICS)
    if any(abs(metrics["A16"][key] - control[key]) > 1e-15
           for key in ("wp_t0", "wp_t1", "wp")):
        raise ValueError("replayed A16 U512 control metric changed")
    delta = {key: metrics["T01-BLEND"][key] - metrics["A16"][key]
             for key in ("wp_t0", "wp_t1", "wp")}
    result = {
        "schema": "research_v2_t01_u512_diagnostic_result_v1", "status": "complete",
        "created_utc": _now(), "membership_sha256": EXPECTED_U512,
        "selected_alpha_mg14": weights.tolist(), "selection_freeze_sha256": _hash(SELECTION_FREEZE),
        "metrics": metrics, "diagnostic_difference_to_A16": delta,
        "paired_diagnostic": paired_comparison(OUTPUT / "u512/T01-BLEND", OUTPUT / "u512/A16"),
        "comparison_status": "INVALID_FOR_COMMON_RANKING_NON_COMPARABLE",
        "reason": f"MG14 Fit8485 overlaps {OVERLAP_FIT8485}/512 U512 sequences",
        "development_reused": True, "independent_holdout_claim": False,
        "fit": False, "evaluation146_target_read": False, "submission": False,
    }
    _write(U512_RESULT, result)
    leakage = {
        "schema": "research_v2_t01_u512_leakage_review_v1", "verdict": "PASS_WITH_RISKS",
        "checked": ["weights selected only on disjoint Selection122",
                    "weights frozen before U512 target open", "exact U512 order/mask/scorer",
                    "no fit and Evaluation146 remained closed"],
        "blocking_risk_for_comparable_claim": result["reason"],
        "allowed_claim": "diagnostic arithmetic comparison only",
        "created_utc": _now(),
    }
    validation = {
        "schema": "research_v2_t01_u512_validation_review_v1", "verdict": "PASS_WITH_RISKS",
        "achieved_level": "L1", "validated": ["sealed source predictions",
            "A16 metric exact replay", "10,189,312 scored rows", "paired whole-sequence diagnostic"],
        "forbidden_claim": "comparable improvement, ranking, promotion, or independent holdout",
        "created_utc": _now(),
    }
    _write(OUTPUT / "leakage_review.json", leakage)
    _write(OUTPUT / "validation_review.json", validation)
    last = _ledger("u512_scoring_completed", candidate_metrics=metrics["T01-BLEND"],
                   diagnostic_difference_to_A16=delta, comparable=False)
    manifest = {
        "schema": "research_v2_t01_u512_diagnostic_manifest_v1", "status": "complete",
        "created_utc": _now(), "authorization_sha256": _hash(AUTHORIZATION),
        "freeze_sha256": _hash(FREEZE), "preflight_sha256": _hash(PREFLIGHT),
        "selection_sha256": _hash(SELECTION), "selection_freeze_sha256": _hash(SELECTION_FREEZE),
        "u512_result_sha256": _hash(U512_RESULT),
        "leakage_review_sha256": _hash(OUTPUT / "leakage_review.json"),
        "validation_review_sha256": _hash(OUTPUT / "validation_review.json"),
        "ledger_last_event_sha256": last["sha256"], "comparable": False,
        "publication": "docs/model_results_v2.md explicit non-comparable diagnostic section only",
    }
    _write(MANIFEST, manifest)
    return result


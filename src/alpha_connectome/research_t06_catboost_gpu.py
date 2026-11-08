"""Fail-closed T06 CatBoost GPU runner.

Read-only commands do not open external data.  Fit and research inference require
an immutable freeze plus a stage authorization.  There is no CPU training or
CPU research-inference fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
import tomllib
from typing import Any

import numpy as np

from .metric import GlobalWeightedPearson
from .research_lgb import _materialize
from .research_t05 import canonical_hash, file_hash
from .research_t05_runner import T05SequenceStore, _ErrorDiversity, live_resources
from .research_t06 import (
    CANDIDATE_LAYOUT,
    CONTROL_LAYOUT,
    K_NEIGHBORS,
    LAYOUTS,
    PrefixRetrievalIndex,
    layout_feature_count,
    layout_feature_names,
    validate_split_document,
)
from .research_t06_runner import T06FeatureStore


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ID = "T06-prefix-retrieval-catboost-gpu-v1"
CONFIG_PATH = ROOT / "configs/research_v2_t06_prefix_retrieval_catboost_gpu_v1.toml"
SPLIT_PATH = ROOT / "configs/research_v2_t06_prefix_retrieval_v1.split.json"
FREEZE_SCHEMA = "alpha_connectome_t06_catboost_gpu_freeze_v1"
AUTHORIZATION_SCHEMA = "alpha_connectome_t06_catboost_gpu_authorization_v1"
MODEL_SCHEMA = "alpha_connectome_t06_catboost_gpu_model_v1"

_CATBOOST_KEYS = (
    "task_type", "devices", "loss_function", "eval_metric", "iterations",
    "learning_rate", "depth", "grow_policy", "l2_leaf_reg", "boosting_type",
    "bootstrap_type", "border_count", "feature_border_type", "nan_mode",
    "leaf_estimation_method", "leaf_estimation_iterations", "boost_from_average",
    "has_time", "random_seed", "allow_writing_files", "gpu_ram_part",
)


class StageAdmissionBlocked(RuntimeError):
    def __init__(self, evidence: dict):
        self.evidence = evidence
        super().__init__(f"READY_GPU_STAGE_BLOCKED:{','.join(evidence['blockers'])}")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json_exclusive(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _resolve_owned(root: Path, value: str, prefix: tuple[str, ...]) -> Path:
    path = (root / value).resolve()
    allowed = (root.joinpath(*prefix)).resolve()
    if not path.is_relative_to(allowed) or path == allowed:
        raise PermissionError(f"path is outside the owned T06 GPU root: {path}")
    return path


def _config(root: Path) -> dict:
    return tomllib.loads((root / CONFIG_PATH.relative_to(ROOT)).read_text(encoding="utf-8"))


def catboost_parameters(config: dict) -> dict:
    section = config["catboost"]
    params = {name: section[name] for name in _CATBOOST_KEYS}
    if (
        section.get("version") != "1.2.10"
        or params["task_type"] != "GPU"
        or params["devices"] != "0"
        or params["iterations"] != section.get("fixed_tree_count")
        or params["iterations"] != 300
        or config["inference"].get("research_task_type") != "GPU"
        or config["inference"].get("cpu_research_inference") is not False
    ):
        raise ValueError("T06 CatBoost GPU device/iteration contract changed")
    return params


def resource_projection(layout: str) -> dict:
    width = layout_feature_count(layout)
    rows = 512 * 19_901
    raw = rows * width * np.dtype(np.float32).itemsize
    quantized = rows * width
    vectors = rows * 2 * np.dtype(np.float32).itemsize
    return {
        "layout": layout,
        "fit_rows": rows,
        "features": width,
        "raw_spool_bytes": raw,
        "quantized_payload_bytes": quantized,
        "label_weight_bytes": vectors,
        "peak_scratch_bytes": raw + quantized + vectors + 16 * 1024**2,
        "estimated_ram_bytes": raw + quantized + vectors + 2 * 1024**3,
        "estimated_vram_bytes": quantized * 2 + 1024**3,
        "training_device": "GPU",
        "research_inference_device": "GPU",
    }


def _source_index_paths(root: Path, config: dict) -> tuple[Path, Path, Path]:
    section = config["retrieval_index"]
    directory = (root / section["source_root"]).resolve()
    if not directory.is_relative_to(root):
        raise PermissionError("retrieval index source leaves the repository")
    return (
        directory / section["manifest"],
        directory / section["index_arrays"],
        directory / section["target_templates"],
    )


def validate_candidate(root: str | Path = ROOT) -> dict:
    root = Path(root).resolve()
    config = _config(root)
    split_path = root / SPLIT_PATH.relative_to(ROOT)
    split = validate_split_document(_read_json(split_path), root)
    if split["counts"] != {"fit": 512, "tune": 128, "compare": 256}:
        raise ValueError("T06 GPU split counts changed")
    if any(split["u512_overlap"].values()):
        raise PermissionError("T06 GPU split overlaps exact U512")
    params = catboost_parameters(config)
    manifest_path, arrays_path, targets_path = _source_index_paths(root, config)
    section = config["retrieval_index"]
    expected = (
        (manifest_path, section["manifest_sha256"]),
        (arrays_path, section["index_arrays_sha256"]),
        (targets_path, section["target_templates_sha256"]),
    )
    for path, digest in expected:
        if file_hash(path) != digest:
            raise ValueError(f"T06 GPU retrieval source changed: {path}")
    manifest = _read_json(manifest_path)
    if (
        manifest.get("status") != "fit_index_durable"
        or manifest.get("index_arrays_sha256") != section["index_arrays_sha256"]
        or manifest.get("target_templates_sha256") != section["target_templates_sha256"]
        or manifest.get("freeze_sha256") != section["source_freeze_sha256"]
    ):
        raise ValueError("T06 GPU retrieval source binding changed")
    return {
        "status": "prepared_hold_run_permission",
        "experiment_id": EXPERIMENT_ID,
        "split": split,
        "catboost_parameters": params,
        "layouts": {layout: resource_projection(layout) for layout in LAYOUTS},
        "retrieval_manifest_sha256": file_hash(manifest_path),
        "training_device": "GPU",
        "research_inference_device": "GPU",
        "gpu_training_nondeterministic": True,
        "external_data_read": False,
        "fit_started": False,
        "compare_opened": False,
        "u512_opened": False,
    }


def _code_paths(root: Path) -> tuple[Path, ...]:
    return tuple(root / value for value in (
        "scripts/run_t06_catboost_gpu.py",
        "src/alpha_connectome/features.py",
        "src/alpha_connectome/metric.py",
        "src/alpha_connectome/research_lgb.py",
        "src/alpha_connectome/research_t05.py",
        "src/alpha_connectome/research_t05_runner.py",
        "src/alpha_connectome/research_t06.py",
        "src/alpha_connectome/research_t06_runner.py",
        "src/alpha_connectome/research_t06_catboost_gpu.py",
    ))


def validate_run_authority(
    root: str | Path, freeze_path: str | Path, authorization_path: str | Path, stage: str,
) -> dict:
    if stage not in {"fit", "evaluate"}:
        raise ValueError("stage must be fit or evaluate")
    root = Path(root).resolve()
    freeze_path = (root / freeze_path).resolve()
    authorization_path = (root / authorization_path).resolve()
    if not freeze_path.is_relative_to(root) or not authorization_path.is_relative_to(root):
        raise PermissionError("freeze and authorization must stay in the repository")
    freeze, authorization = _read_json(freeze_path), _read_json(authorization_path)
    config_path = root / CONFIG_PATH.relative_to(ROOT)
    split_path = root / SPLIT_PATH.relative_to(ROOT)
    code = {path.relative_to(root).as_posix(): file_hash(path) for path in _code_paths(root)}
    if freeze.get("schema") != FREEZE_SCHEMA or freeze.get("status") != "frozen":
        raise PermissionError("T06 GPU freeze is absent")
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("T06 GPU experiment identity changed")
    if freeze.get("config_sha256") != file_hash(config_path):
        raise ValueError("T06 GPU config changed after freeze")
    if freeze.get("split_sha256") != file_hash(split_path):
        raise ValueError("T06 GPU split changed after freeze")
    if freeze.get("code_sha256") != code:
        raise ValueError("T06 GPU implementation changed after freeze")
    candidate = validate_candidate(root)
    if candidate["training_device"] != "GPU" or candidate["research_inference_device"] != "GPU":
        raise PermissionError("T06 GPU device contract changed")
    freeze_sha = file_hash(freeze_path)
    review = _read_json(root / freeze["leakage_review"]["path"])
    if review.get("verdict") != "PASS" or review.get("freeze_sha256") != freeze_sha:
        raise PermissionError("T06 GPU leakage/reproducibility review is not bound PASS")
    if (
        authorization.get("schema") != AUTHORIZATION_SCHEMA
        or authorization.get("status") != "authorized"
        or authorization.get("experiment_id") != EXPERIMENT_ID
        or authorization.get("freeze_sha256") != freeze_sha
    ):
        raise PermissionError("T06 GPU authorization does not bind the final freeze")
    permissions = authorization.get("permissions", {})
    required = (
        ("data_read", "fit", "tune_inference")
        if stage == "fit"
        else ("data_read", "compare_inference")
    )
    missing = [name for name in required if permissions.get(name) is not True]
    if missing:
        raise PermissionError(f"T06 GPU {stage} permission is absent: {','.join(missing)}")
    continuation = freeze.get("fit_artifact_resume")
    if continuation is not None:
        allowed_next = continuation.get("allowed_next_stage")
        tune_only = (
            allowed_next == "Tune128 GPU inference only"
            and stage == "fit"
            and permissions.get("compare_inference") is not True
        )
        compare_only = (
            allowed_next == "Compare256 GPU inference only"
            and stage == "evaluate"
            and permissions.get("fit") is not True
            and permissions.get("tune_inference") is not True
        )
        if not (tune_only or compare_only):
            raise PermissionError("T06 GPU continuation Compare authority exceeds its exact stage")
    if any(permissions.get(name) is True for name in (
        "u512_scoring", "confirm_scoring", "submission", "commit", "push",
    )):
        raise PermissionError("T06 GPU authorization exceeds scope")
    if authorization.get("training_device") != "GPU" or authorization.get("research_inference_device") != "GPU":
        raise PermissionError("T06 GPU authorization permits a non-GPU path")
    output = _resolve_owned(root, authorization["output_root"], ("artifacts", "runs", "research_v2", "T06"))
    scratch = _resolve_owned(root, authorization["scratch_root"], ("artifacts", "scratch", "research_v2", "T06"))
    if output == scratch or output in scratch.parents or scratch in output.parents:
        raise PermissionError("T06 GPU durable and scratch roots must be separate")
    return {
        "root": root,
        "freeze": freeze,
        "freeze_path": freeze_path,
        "freeze_sha256": freeze_sha,
        "authorization": authorization,
        "authorization_path": authorization_path,
        "authorization_sha256": file_hash(authorization_path),
        "config": _config(root),
        "config_path": config_path,
        "split_path": split_path,
        "output_root": output,
        "scratch_root": scratch,
    }


def gpu_capability() -> dict:
    import catboost as cb
    import pyarrow as pa
    from catboost.utils import get_gpu_device_count

    count = int(get_gpu_device_count())
    if cb.__version__ != "1.2.10" or count < 1:
        raise RuntimeError("frozen CatBoost GPU backend is unavailable; CPU fallback is forbidden")
    completed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,driver_version,compute_cap,memory.total,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    rows = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not rows or not rows[0].startswith("0,"):
        raise RuntimeError("frozen GPU device 0 is unavailable")
    fields = [value.strip() for value in rows[0].split(",")]
    if len(fields) != 8:
        raise RuntimeError("unexpected nvidia-smi GPU telemetry")
    binary = Path(cb._catboost.__file__).resolve()
    return {
        "catboost_version": cb.__version__, "gpu_device_count": count,
        "index": int(fields[0]), "name": fields[1], "driver_version": fields[2],
        "compute_capability": fields[3],
        "memory_total_bytes": int(fields[4]) * 1024**2,
        "memory_used_bytes": int(fields[5]) * 1024**2,
        "memory_free_bytes": int(fields[6]) * 1024**2,
        "utilization_gpu_pct": int(fields[7]),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "pyarrow_version": pa.__version__,
        "catboost_binary_sha256": file_hash(binary),
        "dtype": str(np.dtype(np.float32)),
        "nvidia_smi": rows,
    }


def _environment_mismatches(freeze: dict, capability: dict) -> list[str]:
    runtime = freeze.get("runtime", {})
    device = freeze.get("device", {})
    expected = {
        "index": device.get("index"),
        "name": device.get("name"),
        "driver_version": device.get("driver_version"),
        "compute_capability": device.get("compute_capability"),
        "memory_total_bytes": device.get("observed_total_vram_bytes"),
        "dtype": device.get("dtype"),
        "python_version": runtime.get("python"),
        "numpy_version": runtime.get("numpy"),
        "pyarrow_version": runtime.get("pyarrow"),
        "catboost_version": runtime.get("catboost"),
        "catboost_binary_sha256": runtime.get("catboost_binary_sha256"),
    }
    return [name for name, value in expected.items() if value is None or capability.get(name) != value]


def _check_frozen_environment(
    authority: dict, capability: dict | None = None, *, raise_on_mismatch: bool = True,
) -> tuple[dict, list[str]]:
    if capability is None:
        try:
            capability = gpu_capability()
        except (ImportError, OSError, subprocess.SubprocessError, RuntimeError) as error:
            raise RuntimeError("READY_GPU_STAGE_BLOCKED:gpu_unavailable") from error
    mismatches = _environment_mismatches(authority.get("freeze", {}), capability)
    if mismatches and raise_on_mismatch:
        raise RuntimeError("READY_GPU_STAGE_BLOCKED:environment")
    return capability, mismatches


def _stage_resource_request(authority: dict, layout: str, stage: str) -> dict:
    projection = resource_projection(layout)
    override = authority.get("freeze", {}).get("stage_resource_override")
    if override is None:
        return projection
    expected_keys = {
        "stage", "purpose", "layout", "bounded_write_bytes",
        "host_free_disk_reserve_bytes", "admission_disk_bytes",
        "ram_request_bytes", "vram_request_bytes", "bounded_write_set",
    }
    if (
        set(override) != expected_keys
        or stage != "compare"
        or not isinstance(authority.get("freeze", {}).get("compare_completion"), dict)
        or override.get("stage") != "compare"
        or override.get("purpose") != "compare_completion_diversity_only"
        or override.get("layout") != layout
        or override.get("bounded_write_set") != [
            "compare_preflight.resumeN.json",
            "compare256_diversity.json",
            "compare256_gate_seal.json",
        ]
        or not isinstance(override.get("bounded_write_bytes"), int)
        or override["bounded_write_bytes"] <= 0
        or not isinstance(override.get("host_free_disk_reserve_bytes"), int)
        or override["host_free_disk_reserve_bytes"] < 0
        or override.get("admission_disk_bytes")
        != override["bounded_write_bytes"] + override["host_free_disk_reserve_bytes"]
        or override.get("ram_request_bytes") != projection["estimated_ram_bytes"]
        or override.get("vram_request_bytes") != projection["estimated_vram_bytes"]
    ):
        raise ValueError("invalid T06 GPU stage resource override")
    completion = authority["freeze"]["compare_completion"]
    output = authority.get("output_root")
    if not isinstance(output, Path):
        raise ValueError("T06 GPU completion output root is absent")
    summary_path = output / "compare256_summary.json"
    primary_seal_path = output / "compare256_primary_gate_seal.json"
    if (
        summary_path.is_symlink()
        or primary_seal_path.is_symlink()
        or not summary_path.is_file()
        or not primary_seal_path.is_file()
        or file_hash(summary_path) != completion.get("source_summary_sha256")
        or file_hash(primary_seal_path) != completion.get("primary_gate_seal_sha256")
    ):
        raise PermissionError("T06 GPU Compare completion source is absent or changed")
    summary = _read_json(summary_path)
    primary_seal = _read_json(primary_seal_path)
    if (
        summary.get("status") != "compare_complete_u512_closed"
        or summary.get("freeze_sha256") != completion.get("source_freeze_sha256")
        or summary.get("u512_opened") is not False
        or summary.get("gate", {}).get("primary_passed") is not False
        or primary_seal.get("schema")
        != "alpha_connectome_t06_catboost_gpu_compare_primary_gate_seal_v1"
        or primary_seal.get("status")
        != "primary_gate_failed_diversity_not_evaluated_u512_closed"
        or primary_seal.get("source_summary_sha256") != file_hash(summary_path)
        or primary_seal.get("u512_opened") is not False
    ):
        raise PermissionError("T06 GPU Compare completion source binding is invalid")
    return {
        **projection,
        "training_peak_scratch_bytes": projection["peak_scratch_bytes"],
        "peak_scratch_bytes": override["admission_disk_bytes"],
        "bounded_write_bytes": override["bounded_write_bytes"],
        "host_free_disk_reserve_bytes": override["host_free_disk_reserve_bytes"],
        "resource_override_purpose": override["purpose"],
    }


def admit_training_stage(authority: dict, layout: str, *, stage: str = "fit") -> dict:
    if stage not in {"fit", "tune", "compare"}:
        raise ValueError("T06 GPU admission stage must be fit, tune or compare")
    projection = _stage_resource_request(authority, layout, stage)
    try:
        gpu, environment_mismatches = _check_frozen_environment(
            authority, raise_on_mismatch=False,
        )
    except RuntimeError as error:
        if str(error) != "READY_GPU_STAGE_BLOCKED:gpu_unavailable":
            raise
        raise StageAdmissionBlocked({
            "schema": "alpha_connectome_t06_catboost_gpu_preflight_v1",
            "stage": stage, "layout": layout, "measured_utc": utc_now(),
            "request": projection,
            "telemetry": {"status": "not_collected_gpu_unavailable_before_cpu_ram_acquisition"},
            "gpu": {"status": "unavailable", "error_type": type(error.__cause__ or error).__name__},
            "environment_mismatches": [],
            "admitted": False, "blockers": ["gpu_unavailable"],
            "cpu_fallback": False, "future_resources_reserved": False,
            "gpu_unavailable_action": "release CPU/RAM and return READY",
        }) from error
    telemetry = live_resources(authority["root"])
    required_threads = authority["config"]["resources"]["preparation_cpu_threads"]
    blockers = []
    if telemetry.get("logical_cpu") is None or telemetry["logical_cpu"] < required_threads:
        blockers.append("cpu_preparation_capacity")
    if telemetry.get("ram_available_bytes") is None or telemetry["ram_available_bytes"] < projection["estimated_ram_bytes"]:
        blockers.append("ram")
    if telemetry.get("disk_free_bytes") is None or telemetry["disk_free_bytes"] < projection["peak_scratch_bytes"]:
        blockers.append("disk")
    if gpu["memory_free_bytes"] < projection["estimated_vram_bytes"]:
        blockers.append("vram")
    if environment_mismatches:
        blockers.append("environment")
    result = {
        "schema": "alpha_connectome_t06_catboost_gpu_preflight_v1",
        "stage": stage, "layout": layout, "measured_utc": utc_now(),
        "request": projection, "telemetry": telemetry, "gpu": gpu,
        "environment_mismatches": environment_mismatches,
        "admitted": not blockers, "blockers": blockers,
        "cpu_fallback": False, "future_resources_reserved": False,
        "gpu_unavailable_action": "release CPU/RAM and return READY",
    }
    if blockers:
        raise StageAdmissionBlocked(result)
    return result


def _bound_preflight(authority: dict, admission: dict) -> dict:
    return {
        **admission,
        "freeze_sha256": authority["freeze_sha256"],
        "authorization_sha256": authority["authorization_sha256"],
    }


def _persist_preflight(authority: dict, filename: str, admission: dict) -> Path:
    path = authority["output_root"] / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        number = 1
        stem, suffix = path.stem, path.suffix
        while (path.parent / f"{stem}.resume{number}{suffix}").exists():
            number += 1
        path = path.parent / f"{stem}.resume{number}{suffix}"
    _write_json_exclusive(path, _bound_preflight(authority, admission))
    return path


def _valid_fit_preflight_ledger(output: Path, authority: dict) -> bool:
    children = list(output.iterdir())
    if not children or any(child.is_symlink() or not child.is_file() for child in children):
        return False
    expected_names = {"fit_preflight.json"}
    expected_names.update(
        f"fit_preflight.resume{number}.json"
        for number in range(1, len(children))
    )
    if {child.name for child in children} != expected_names:
        return False
    for name in sorted(expected_names):
        try:
            evidence = _read_json(output / name)
        except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
            return False
        if (
            evidence.get("schema") != "alpha_connectome_t06_catboost_gpu_preflight_v1"
            or evidence.get("stage") != "fit"
            or evidence.get("layout") != CANDIDATE_LAYOUT
            or not isinstance(evidence.get("request"), dict)
            or not isinstance(evidence.get("telemetry"), dict)
            or not isinstance(evidence.get("gpu"), dict)
            or evidence.get("admitted") is not False
            or not isinstance(evidence.get("blockers"), list)
            or not evidence["blockers"]
            or evidence.get("cpu_fallback") is not False
            or evidence.get("freeze_sha256") != authority["freeze_sha256"]
            or evidence.get("authorization_sha256") != authority["authorization_sha256"]
        ):
            return False
    return True


def _admit_and_persist(authority: dict, layout: str, *, stage: str, filename: str) -> dict:
    try:
        admission = admit_training_stage(authority, layout, stage=stage)
    except StageAdmissionBlocked as error:
        _persist_preflight(authority, filename, error.evidence)
        raise
    _persist_preflight(authority, filename, admission)
    return admission


def _fit_artifact_resume(authority: dict) -> dict | None:
    section = authority.get("freeze", {}).get("fit_artifact_resume")
    if section is None:
        return None
    if (
        not isinstance(section, dict)
        or section.get("status") != "reuse_completed_fit_no_retrain"
        or not isinstance(section.get("artifacts_sha256"), dict)
        or not section["artifacts_sha256"]
    ):
        raise ValueError("invalid T06 GPU fit-artifact resume contract")
    return section


def _validate_fit_artifact_resume(authority: dict) -> dict | None:
    section = _fit_artifact_resume(authority)
    if section is None:
        return None
    output = authority["output_root"].resolve()
    for relative, expected in section["artifacts_sha256"].items():
        candidate = output / relative
        path = candidate.resolve()
        parents = [parent for parent in candidate.parents if parent != output]
        if (
            not path.is_relative_to(output)
            or path == output
            or candidate.is_symlink()
            or any(parent.is_symlink() for parent in parents)
            or not path.is_file()
            or file_hash(path) != expected
        ):
            raise ValueError(f"T06 GPU resumed Fit artifact changed: {relative}")
    return section


def _model_manifest_matches_authority(authority: dict, manifest: dict) -> bool:
    if manifest.get("freeze_sha256") == authority["freeze_sha256"]:
        return True
    section = _validate_fit_artifact_resume(authority)
    return bool(
        section
        and manifest.get("freeze_sha256") == section.get("source_freeze_sha256")
        and manifest.get("authorization_sha256")
        == section.get("source_authorization_sha256")
    )


class ReusableIndexBundle:
    """Load the sealed CPU-prepared retrieval index without reusing CPU model weights."""

    def __init__(self, authority: dict):
        config, root = authority["config"], authority["root"]
        manifest_path, arrays_path, target_path = _source_index_paths(root, config)
        section = config["retrieval_index"]
        if (
            file_hash(manifest_path) != section["manifest_sha256"]
            or file_hash(arrays_path) != section["index_arrays_sha256"]
            or file_hash(target_path) != section["target_templates_sha256"]
        ):
            raise ValueError("reused T06 retrieval index changed")
        self.manifest = _read_json(manifest_path)
        with np.load(arrays_path, allow_pickle=False) as arrays:
            self.seq_ix = np.asarray(arrays["seq_ix"])
            self.embeddings = np.asarray(arrays["embeddings"])
            self.q_labels = np.asarray(arrays["q_labels"])
        self.targets = np.load(target_path, mmap_mode="r")
        self.position = {int(value): number for number, value in enumerate(self.seq_ix)}
        split = _read_json(authority["split_path"])
        identifiers = list(map(int, self.seq_ix))
        self.fold_for: dict[int, int] = {}
        self.fold_indexes: dict[int, PrefixRetrievalIndex] = {}
        for number in range(4):
            held = list(map(int, split["fit_folds"][str(number)]))
            for seq_ix in held:
                if seq_ix in self.fold_for:
                    raise ValueError("T06 GPU Fit fold overlap")
                self.fold_for[seq_ix] = number
            held_set = set(held)
            train = [seq_ix for seq_ix in identifiers if seq_ix not in held_set]
            rows = np.asarray([self.position[seq_ix] for seq_ix in train], dtype=np.int64)
            self.fold_indexes[number] = PrefixRetrievalIndex.fit(
                train, self.embeddings[rows], self.q_labels[rows], self.targets,
                target_rows=rows, k=K_NEIGHBORS,
            )
        if set(self.fold_for) != set(identifiers):
            raise ValueError("T06 GPU folds do not partition exact Fit")
        self.full_index = PrefixRetrievalIndex.fit(
            identifiers, self.embeddings, self.q_labels, self.targets, k=K_NEIGHBORS,
        )

    def index_for(self, role: str, seq_ix: int) -> PrefixRetrievalIndex:
        if role == "fit":
            return self.fold_indexes[self.fold_for[seq_ix]]
        if role in {"tune", "compare"}:
            return self.full_index
        raise ValueError("T06 GPU retrieval role is outside the frozen split")


@dataclass
class CatBoostGpuPair:
    models: tuple[Any, Any]
    layout: str
    paths: tuple[Path, Path]

    def predict(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values)
        width = layout_feature_count(self.layout)
        if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != width:
            raise ValueError(f"expected float32 [rows,{width}] for {self.layout}")
        predictions = np.column_stack([
            model.predict(values, task_type="GPU", thread_count=1) for model in self.models
        ]).astype(np.float32)
        if predictions.shape != (len(values), 2) or not np.isfinite(predictions).all():
            raise ValueError("invalid CatBoost GPU predictions")
        return predictions


def _load_target_checkpoint(cb, directory: Path, layout: str, target: int, authority: dict):
    model_path, record_path = directory / f"t{target}.cbm", directory / f"t{target}.json"
    if not model_path.exists() and not record_path.exists():
        return None
    if not model_path.is_file() or not record_path.is_file():
        raise ValueError(f"partial T06 GPU target checkpoint: {layout}/t{target}")
    record = _read_json(record_path)
    if (
        record.get("layout") != layout
        or record.get("target") != f"t{target}"
        or record.get("trees") != 300
        or record.get("model_sha256") != file_hash(model_path)
        or record.get("freeze_sha256") != authority["freeze_sha256"]
    ):
        raise ValueError(f"T06 GPU target checkpoint binding changed: {layout}/t{target}")
    model = cb.CatBoostRegressor()
    model.load_model(str(model_path))
    if model.tree_count_ != 300:
        raise ValueError("T06 GPU target checkpoint tree count changed")
    return model, model_path, record


def _quantized_pool(
    cb, rows, weights: np.ndarray, target: int, scratch: Path,
    borders: Path, config: dict,
):
    matrix = np.memmap(
        rows.path, dtype=np.float32, mode="r",
        shape=(len(rows.targets), rows.feature_count), order="C",
    )
    pool = None
    try:
        pool = cb.Pool(
            matrix,
            label=np.ascontiguousarray(rows.targets[:, target]),
            weight=np.ascontiguousarray(weights[:, target]),
        )
        pool.quantize(
            border_count=config["catboost"]["border_count"],
            feature_border_type=config["catboost"]["feature_border_type"],
            nan_mode=config["catboost"]["nan_mode"],
            random_seed=config["catboost"]["random_seed"],
            task_type="GPU",
            input_borders=str(borders) if borders.exists() else None,
        )
        if not pool.is_quantized():
            raise RuntimeError("T06 GPU CatBoost Pool was not quantized")
        if not borders.exists():
            pool.save_quantization_borders(str(borders))
        quantized = scratch / f"t{target}.quantized"
        pool.save(str(quantized))
        return pool, matrix, quantized, borders
    except BaseException:
        del pool
        if getattr(matrix, "_mmap", None) is not None:
            matrix._mmap.close()
        raise


def _fit_layout(authority: dict, store: T06FeatureStore, layout: str) -> dict:
    import catboost as cb

    config = authority["config"]
    params = catboost_parameters(config)
    _admit_and_persist(
        authority, layout, stage="fit", filename=f"models/{layout}/preflight.json",
    )
    output = authority["output_root"] / "models" / layout
    scratch = authority["scratch_root"] / "fit" / layout
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "model.json"
    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        if (
            manifest.get("schema") != MODEL_SCHEMA
            or manifest.get("layout") != layout
            or not _model_manifest_matches_authority(authority, manifest)
            or manifest.get("tree_counts") != [300, 300]
        ):
            raise ValueError(f"completed T06 GPU layout changed: {layout}")
        return manifest
    if _fit_artifact_resume(authority) is not None:
        raise PermissionError("T06 GPU continuation freeze forbids retrain")
    scratch.mkdir(parents=True, exist_ok=False)
    rows = None
    deleted: list[dict] = []
    started, cpu_started = time.monotonic(), time.process_time()
    disk_before = shutil.disk_usage(authority["root"]).free
    try:
        rows = _materialize(
            store, "fit", store.ids("fit"), scratch, layout_feature_count(layout),
            representation=layout,
        )
        mean = np.abs(rows.targets).mean(axis=0, dtype=np.float64).astype(np.float32)
        if mean.shape != (2,) or not np.isfinite(mean).all() or np.any(mean <= 0):
            raise ValueError("T06 GPU Fit target weight means are invalid")
        weights = np.abs(rows.targets) / mean
        models, paths, records = [], [], []
        borders = output / "borders.tsv"
        for target in range(2):
            checkpoint = _load_target_checkpoint(cb, output, layout, target, authority)
            if checkpoint is not None:
                model, path, record = checkpoint
                models.append(model); paths.append(path); records.append(record)
                continue
            pool, matrix, quantized, borders = _quantized_pool(
                cb, rows, weights, target, scratch, borders, config,
            )
            target_started, target_cpu = time.monotonic(), time.process_time()
            try:
                model = cb.CatBoostRegressor(**params)
                model.fit(pool, verbose=25)
            finally:
                del pool
                if getattr(matrix, "_mmap", None) is not None:
                    matrix._mmap.close()
                gc.collect()
            if model.tree_count_ != 300:
                raise RuntimeError("T06 GPU fixed 300-tree checkpoint was not reached")
            path = output / f"t{target}.cbm"
            model.save_model(str(path), format="cbm")
            record = {
                "schema": "alpha_connectome_t06_catboost_gpu_target_v1",
                "layout": layout, "target": f"t{target}", "trees": model.tree_count_,
                "model_file": path.name, "model_sha256": file_hash(path),
                "borders_sha256": file_hash(borders),
                "fit_wall_seconds": time.monotonic() - target_started,
                "fit_process_cpu_seconds": time.process_time() - target_cpu,
                "training_device": "GPU", "research_inference_device": "GPU",
                "gpu_nondeterministic": True,
                "freeze_sha256": authority["freeze_sha256"],
            }
            _write_json_exclusive(output / f"t{target}.json", record)
            models.append(model); paths.append(path); records.append(record)
            if quantized.exists():
                deleted.append({"path": quantized.relative_to(authority["root"]).as_posix(), "bytes": quantized.stat().st_size})
                quantized.unlink()
        manifest = {
            "schema": MODEL_SCHEMA, "status": "fit_fixed_300_gpu",
            "experiment_id": EXPERIMENT_ID, "layout": layout,
            "feature_count": layout_feature_count(layout),
            "feature_names_sha256": canonical_hash(layout_feature_names(layout)),
            "fit_membership_sha256": canonical_hash(store.ids("fit")),
            "fit_weight_mean": mean.tolist(), "fit_feature_data_sha256": rows.data_sha256,
            "parameters": params, "targets": records, "tree_counts": [300, 300],
            "training_device": "GPU", "research_inference_device": "GPU",
            "gpu_nondeterministic": True,
            "versions": {"python": platform.python_version(), "numpy": np.__version__, "catboost": cb.__version__},
            "wall_seconds": time.monotonic() - started,
            "process_cpu_seconds": time.process_time() - cpu_started,
            "freeze_sha256": authority["freeze_sha256"],
            "authorization_sha256": authority["authorization_sha256"],
            "compare_opened": False,
        }
        _write_json_exclusive(manifest_path, manifest)
        return manifest
    finally:
        if rows is not None and rows.path.exists():
            deleted.append({"path": rows.path.relative_to(authority["root"]).as_posix(), "bytes": rows.path.stat().st_size})
            rows.path.unlink()
        if scratch.exists():
            allowed = {"fit.x.float32", "t0.quantized", "t1.quantized"}
            unknown = {path.name for path in scratch.iterdir()} - allowed
            if unknown:
                raise RuntimeError(f"unknown T06 GPU scratch files block cleanup: {sorted(unknown)}")
            for path in sorted(scratch.iterdir()):
                deleted.append({"path": path.relative_to(authority["root"]).as_posix(), "bytes": path.stat().st_size})
                path.unlink()
            scratch.rmdir()
        output.mkdir(parents=True, exist_ok=True)
        cleanup = output / "cleanup.json"
        if not cleanup.exists():
            _write_json_exclusive(cleanup, {
                "schema": "alpha_connectome_t06_catboost_gpu_cleanup_v1",
                "stage": f"fit_{layout}", "consumers_remaining": 0,
                "deleted": deleted, "free_bytes_before": disk_before,
                "free_bytes_after": shutil.disk_usage(authority["root"]).free,
                "durable_evidence_deleted": False, "shared_cache_deleted": False,
                "stage_resources_released": True,
            })


def _load_pair(authority: dict, layout: str) -> CatBoostGpuPair:
    import catboost as cb

    _check_frozen_environment(authority)
    directory = authority["output_root"] / "models" / layout
    manifest = _read_json(directory / "model.json")
    if (
        manifest.get("schema") != MODEL_SCHEMA
        or manifest.get("status") != "fit_fixed_300_gpu"
        or manifest.get("layout") != layout
        or manifest.get("training_device") != "GPU"
        or manifest.get("research_inference_device") != "GPU"
        or not _model_manifest_matches_authority(authority, manifest)
    ):
        raise ValueError(f"invalid T06 GPU model manifest: {layout}")
    models, paths = [], []
    for target, record in enumerate(manifest["targets"]):
        path = directory / record["model_file"]
        if record.get("target") != f"t{target}" or file_hash(path) != record["model_sha256"]:
            raise ValueError(f"T06 GPU model binding changed: {layout}/t{target}")
        model = cb.CatBoostRegressor()
        model.load_model(str(path))
        if model.tree_count_ != 300:
            raise ValueError("T06 GPU model tree count changed")
        models.append(model); paths.append(path)
    return CatBoostGpuPair(tuple(models), layout, tuple(paths))


def _score_role(store: T06FeatureStore, pair: CatBoostGpuPair, role: str) -> dict:
    metric = GlobalWeightedPearson()
    started = time.monotonic()
    processed = 0
    for _seq_ix, values, targets, mask in store.iter_sequences(role, pair.layout):
        predictions = pair.predict(np.ascontiguousarray(values, dtype=np.float32))
        metric.update(targets, predictions, mask)
        processed += len(values)
    result = metric.result()
    if result["undefined_targets"]:
        raise ValueError(f"T06 GPU {role} metric is undefined")
    return {
        "role": role, "layout": pair.layout, "processed_rows": processed,
        "scored_rows": result["rows"], "wp_t0": result["wp_t0"],
        "wp_t1": result["wp_t1"], "wp_mean": result["wp"],
        "prediction_device": "GPU", "wall_seconds": time.monotonic() - started,
    }


def _score_error_diversity(
    control_store: T06FeatureStore,
    candidate_store: T06FeatureStore,
    control_pair: CatBoostGpuPair,
    candidate_pair: CatBoostGpuPair,
    role: str,
) -> dict:
    accumulator = _ErrorDiversity()
    missing = object()
    control_rows = control_store.iter_sequences(role, control_pair.layout)
    candidate_rows = candidate_store.iter_sequences(role, candidate_pair.layout)
    for control, candidate in zip_longest(control_rows, candidate_rows, fillvalue=missing):
        if control is missing or candidate is missing:
            raise ValueError("T06 GPU diversity sequence counts differ")
        control_id, control_values, control_targets, control_mask = control
        candidate_id, candidate_values, candidate_targets, candidate_mask = candidate
        if (
            control_id != candidate_id
            or not np.array_equal(control_targets, candidate_targets)
            or not np.array_equal(control_mask, candidate_mask)
        ):
            raise ValueError("T06 GPU diversity memberships or targets differ")
        control_predictions = control_pair.predict(
            np.ascontiguousarray(control_values, dtype=np.float32)
        )
        candidate_predictions = candidate_pair.predict(
            np.ascontiguousarray(candidate_values, dtype=np.float32)
        )
        accumulator.update(
            control_targets, candidate_predictions, control_predictions, control_mask,
        )
    result = accumulator.result()
    result["mean_weighted_error_correlation"] = float(np.mean([
        target["weighted_error_correlation"] for target in result["targets"]
    ]))
    return result


def _release_empty_fit_scratch(scratch: Path) -> None:
    if not scratch.exists():
        return
    descendants = list(scratch.rglob("*"))
    allowed = {
        Path("fit"),
        Path("fit") / CONTROL_LAYOUT,
        Path("fit") / CANDIDATE_LAYOUT,
    }
    if any(
        path.is_symlink()
        or not path.is_dir()
        or path.relative_to(scratch) not in allowed
        for path in descendants
    ):
        raise PermissionError("T06 GPU resume requires released scratch")
    for directory in sorted(descendants, key=lambda path: len(path.parts), reverse=True):
        directory.rmdir()


def _fit_seal_matches_authority(authority: dict, seal_path: Path, seal: dict) -> bool:
    if seal.get("freeze_sha256") == authority["freeze_sha256"]:
        return True
    source = authority.get("freeze", {}).get("compare_source")
    return bool(
        isinstance(source, dict)
        and seal_path.is_file()
        and not seal_path.is_symlink()
        and file_hash(seal_path) == source.get("fit_seal_sha256")
        and seal.get("freeze_sha256") == source.get("fit_seal_freeze_sha256")
    )


def fit_stage(authority: dict) -> dict:
    output, scratch = authority["output_root"], authority["scratch_root"]
    try:
        initial_admission = admit_training_stage(authority, CANDIDATE_LAYOUT, stage="fit")
    except StageAdmissionBlocked as error:
        _persist_preflight(authority, "fit_preflight.json", error.evidence)
        raise
    binding = {
        "schema": "alpha_connectome_t06_catboost_gpu_attempt_v1",
        "stage": "fit", "freeze_sha256": authority["freeze_sha256"],
        "authorization_sha256": authority["authorization_sha256"],
        "config_sha256": file_hash(authority["config_path"]),
        "split_sha256": file_hash(authority["split_path"]),
        "training_device": "GPU", "research_inference_device": "GPU",
        "cpu_fallback": False, "compare_opened": False, "u512_opened": False,
    }
    if output.exists():
        binding_path = output / "binding.json"
        if binding_path.exists():
            existing_binding = _read_json(binding_path)
            valid_binding = existing_binding == binding
            if not valid_binding:
                resume = _validate_fit_artifact_resume(authority)
                valid_binding = bool(
                    resume
                    and file_hash(binding_path) == resume.get("source_binding_sha256")
                    and existing_binding.get("schema") == binding["schema"]
                    and existing_binding.get("stage") == "fit"
                    and existing_binding.get("freeze_sha256")
                    == resume.get("source_freeze_sha256")
                    and existing_binding.get("authorization_sha256")
                    == resume.get("source_authorization_sha256")
                    and existing_binding.get("compare_opened") is False
                    and existing_binding.get("u512_opened") is False
                )
        else:
            valid_binding = _valid_fit_preflight_ledger(output, authority)
            if valid_binding:
                _write_json_exclusive(binding_path, binding)
        if not valid_binding or (output / "fit_seal.json").exists():
            raise PermissionError("T06 GPU resume binding is absent or the fit is already sealed")
    else:
        output.mkdir(parents=True, exist_ok=False)
        _write_json_exclusive(output / "binding.json", binding)
    _persist_preflight(authority, "fit_preflight.json", initial_admission)
    _release_empty_fit_scratch(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    base = T05SequenceStore(authority)
    bundle = ReusableIndexBundle(authority)
    control_store = T06FeatureStore(base, None)
    candidate_store = T06FeatureStore(base, bundle)
    control = _fit_layout(authority, control_store, CONTROL_LAYOUT)
    candidate = _fit_layout(authority, candidate_store, CANDIDATE_LAYOUT)
    _admit_and_persist(
        authority, CANDIDATE_LAYOUT, stage="tune", filename="tune_preflight.json",
    )
    control_pair = _load_pair(authority, CONTROL_LAYOUT)
    candidate_pair = _load_pair(authority, CANDIDATE_LAYOUT)
    tune = {
        CONTROL_LAYOUT: _score_role(control_store, control_pair, "tune"),
        CANDIDATE_LAYOUT: _score_role(candidate_store, candidate_pair, "tune"),
    }
    tune_path = output / "tune_diagnostic.json"
    if tune_path.exists():
        existing = _read_json(tune_path)
        if existing.get("status") != "diagnostic_not_selection" or existing.get("results") != tune:
            raise ValueError("T06 GPU Tune diagnostic changed during resume")
    else:
        _write_json_exclusive(tune_path, {
            "schema": "alpha_connectome_t06_catboost_gpu_tune_v1",
            "status": "diagnostic_not_selection", "results": tune,
            "prediction_device": "GPU", "tree_counts_fixed_before_tune": [300, 300],
        })
    seal = {
        "schema": "alpha_connectome_t06_catboost_gpu_fit_seal_v1",
        "status": "fit_complete_compare_closed", "models": [
            {"layout": control["layout"], "manifest_sha256": file_hash(output / "models" / CONTROL_LAYOUT / "model.json")},
            {"layout": candidate["layout"], "manifest_sha256": file_hash(output / "models" / CANDIDATE_LAYOUT / "model.json")},
        ],
        "retrieval_source_manifest_sha256": authority["config"]["retrieval_index"]["manifest_sha256"],
        "training_device": "GPU", "research_inference_device": "GPU",
        "gpu_nondeterministic": True, "compare_opened": False, "u512_opened": False,
        "freeze_sha256": authority["freeze_sha256"],
    }
    _write_json_exclusive(output / "fit_seal.json", seal)
    if scratch.exists() and not any(scratch.iterdir()):
        scratch.rmdir()
    return seal


def _complete_compare_gate(authority: dict, summary_path: Path) -> dict:
    completion = authority.get("freeze", {}).get("compare_completion")
    if not isinstance(completion, dict):
        raise FileExistsError("preserve the existing T06 GPU Compare256 result")
    _validate_fit_artifact_resume(authority)
    output = authority["output_root"]
    primary_seal_path = output / "compare256_primary_gate_seal.json"
    primary_seal = _read_json(primary_seal_path)
    source_sha = file_hash(summary_path)
    summary = _read_json(summary_path)
    thresholds = completion.get("diversity_gate")
    if (
        primary_seal_path.is_symlink()
        or file_hash(primary_seal_path) != completion.get("primary_gate_seal_sha256")
        or primary_seal.get("schema")
        != "alpha_connectome_t06_catboost_gpu_compare_primary_gate_seal_v1"
        or primary_seal.get("status")
        != "primary_gate_failed_diversity_not_evaluated_u512_closed"
        or primary_seal.get("source_summary_sha256") != source_sha
        or primary_seal.get("u512_opened") is not False
        or source_sha != completion.get("source_summary_sha256")
        or summary.get("freeze_sha256") != completion.get("source_freeze_sha256")
        or summary.get("status") != "compare_complete_u512_closed"
        or summary.get("u512_opened") is not False
        or summary.get("gate", {}).get("primary_passed") is not False
        or thresholds != {
            "mean_delta_min": -0.001,
            "target_delta_min": -0.003,
            "mean_weighted_error_correlation_max_exclusive": 0.98,
        }
    ):
        raise PermissionError("T06 GPU Compare completion binding is invalid")
    diversity_path = output / "compare256_diversity.json"
    gate_path = output / "compare256_gate_seal.json"
    if gate_path.exists():
        raise FileExistsError("preserve the existing T06 GPU Compare gate seal")
    if diversity_path.exists():
        diversity_document = _read_json(diversity_path)
        if (
            diversity_path.is_symlink()
            or file_hash(diversity_path) != completion.get("resume_diversity_sha256")
            or diversity_document.get("schema")
            != "alpha_connectome_t06_catboost_gpu_compare_diversity_v1"
            or diversity_document.get("status")
            != "compare_diversity_complete_u512_closed"
            or diversity_document.get("source_summary_sha256") != source_sha
            or diversity_document.get("freeze_sha256") != authority["freeze_sha256"]
            or diversity_document.get("u512_opened") is not False
            or diversity_document.get("prediction_device") != "GPU"
            or not isinstance(diversity_document.get("diversity"), dict)
        ):
            raise ValueError("T06 GPU Compare diversity evidence changed")
    else:
        base = T05SequenceStore(authority)
        bundle = ReusableIndexBundle(authority)
        stores = {
            CONTROL_LAYOUT: T06FeatureStore(base, None),
            CANDIDATE_LAYOUT: T06FeatureStore(base, bundle),
        }
        pairs = {layout: _load_pair(authority, layout) for layout in LAYOUTS}
        diversity = _score_error_diversity(
            stores[CONTROL_LAYOUT], stores[CANDIDATE_LAYOUT],
            pairs[CONTROL_LAYOUT], pairs[CANDIDATE_LAYOUT], "compare",
        )
        diversity_document = {
            "schema": "alpha_connectome_t06_catboost_gpu_compare_diversity_v1",
            "status": "compare_diversity_complete_u512_closed",
            "diversity": diversity,
            "source_summary_sha256": source_sha,
            "prediction_device": "GPU", "u512_opened": False,
            "freeze_sha256": authority["freeze_sha256"],
        }
        _write_json_exclusive(diversity_path, diversity_document)
    delta = summary["delta"]
    diversity = diversity_document["diversity"]
    diversity_passed = (
        delta["mean"] >= thresholds["mean_delta_min"]
        and delta["t0"] >= thresholds["target_delta_min"]
        and delta["t1"] >= thresholds["target_delta_min"]
        and diversity["mean_weighted_error_correlation"]
        < thresholds["mean_weighted_error_correlation_max_exclusive"]
    )
    gate = {
        "schema": "alpha_connectome_t06_catboost_gpu_compare_gate_v1",
        "status": (
            "compare_gate_positive_u512_closed"
            if diversity_passed else "compare_gate_negative_u512_closed"
        ),
        "primary_passed": False,
        "diversity_only_passed": diversity_passed,
        "source_summary_sha256": source_sha,
        "diversity_sha256": file_hash(diversity_path),
        "u512_opened": False,
        "freeze_sha256": authority["freeze_sha256"],
    }
    _write_json_exclusive(gate_path, gate)
    return gate


def evaluate_stage(authority: dict) -> dict:
    _admit_and_persist(
        authority, CANDIDATE_LAYOUT, stage="compare", filename="compare_preflight.json",
    )
    output = authority["output_root"]
    summary_path = output / "compare256_summary.json"
    if (
        authority.get("freeze", {}).get("stage_resource_override") is not None
        and not summary_path.exists()
    ):
        raise PermissionError(
            "T06 GPU stage resource override permits Compare completion only"
        )
    seal_path = output / "fit_seal.json"
    seal = _read_json(seal_path)
    if (
        seal.get("status") != "fit_complete_compare_closed"
        or seal.get("training_device") != "GPU"
        or seal.get("research_inference_device") != "GPU"
        or not _fit_seal_matches_authority(authority, seal_path, seal)
    ):
        raise PermissionError("T06 GPU fit seal is absent or invalid")
    if summary_path.exists():
        return _complete_compare_gate(authority, summary_path)
    base = T05SequenceStore(authority)
    bundle = ReusableIndexBundle(authority)
    stores = {
        CONTROL_LAYOUT: T06FeatureStore(base, None),
        CANDIDATE_LAYOUT: T06FeatureStore(base, bundle),
    }
    pairs = {layout: _load_pair(authority, layout) for layout in LAYOUTS}
    results = {layout: _score_role(stores[layout], pairs[layout], "compare") for layout in LAYOUTS}
    delta = {
        "t0": results[CANDIDATE_LAYOUT]["wp_t0"] - results[CONTROL_LAYOUT]["wp_t0"],
        "t1": results[CANDIDATE_LAYOUT]["wp_t1"] - results[CONTROL_LAYOUT]["wp_t1"],
        "mean": results[CANDIDATE_LAYOUT]["wp_mean"] - results[CONTROL_LAYOUT]["wp_mean"],
    }
    primary = delta["mean"] > 0 and delta["t0"] >= -0.001 and delta["t1"] >= -0.001
    summary = {
        "schema": "alpha_connectome_t06_catboost_gpu_compare_v1",
        "status": "compare_complete_u512_closed", "results": results, "delta": delta,
        "gate": {"primary_passed": primary},
        "training_device": "GPU", "prediction_device": "GPU",
        "gpu_nondeterministic": True, "u512_opened": False,
        "fit_seal_sha256": file_hash(seal_path),
        "freeze_sha256": authority["freeze_sha256"],
    }
    _write_json_exclusive(summary_path, summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-candidate")
    subparsers.add_parser("project")
    subparsers.add_parser("gpu-preflight")
    for name in ("fit", "evaluate"):
        command = subparsers.add_parser(name)
        command.add_argument("--freeze", type=Path, required=True)
        command.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "validate-candidate":
        print(json.dumps(validate_candidate(root), indent=2, ensure_ascii=False)); return
    if args.command == "project":
        print(json.dumps({layout: resource_projection(layout) for layout in LAYOUTS}, indent=2)); return
    if args.command == "gpu-preflight":
        print(json.dumps(gpu_capability(), indent=2, ensure_ascii=False)); return
    authority = validate_run_authority(root, args.freeze, args.authorization, args.command)
    result = fit_stage(authority) if args.command == "fit" else evaluate_stage(authority)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

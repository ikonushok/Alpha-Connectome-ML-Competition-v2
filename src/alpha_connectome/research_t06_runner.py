"""Fail-closed T06 runner for Fit-cross-fitted prefix retrieval.

Read-only commands do not open the external Parquet dataset.  ``fit`` and
``evaluate`` require an immutable freeze plus a stage-specific authorization.
The exact U512 diagnostic is available only after a positive frozen Compare256
gate and a second, source-bound transaction freeze.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time
import tomllib
from typing import Any

import numpy as np

from .features import FEATURE_NAMES, TARGET_NAMES
from .metric import GlobalWeightedPearson
from .research_t05 import canonical_hash, file_hash
from .research_t05_runner import (
    T05SequenceStore,
    _ErrorDiversity,
    _lightgbm_recipe,
    live_resources,
)
from .research_t06 import (
    A16_METRICS,
    CANDIDATE_LAYOUT,
    CONTROL_LAYOUT,
    DEFAULT_CONFIG,
    DEFAULT_SPLIT,
    K_NEIGHBORS,
    LAYOUTS,
    PrefixRetrievalIndex,
    SCALE_LABELS,
    build_split_document,
    layout_feature_count,
    layout_feature_names,
    prefix_embedding,
    resource_projection,
    transform_t05_sequence,
    transform_with_retrieval,
    validate_candidate,
    validate_split_document,
)


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ID = "T06-prefix-retrieval-lgb-v1"
FREEZE_SCHEMA = "alpha_connectome_t06_freeze_v1"
AUTHORIZATION_SCHEMA = "alpha_connectome_t06_authorization_v1"
SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99
MOMENT_NAMES = ("weight", "mean_y", "mean_p", "yy", "pp", "yp")
GPU_RUNTIME = ROOT / "configs/research_v2_t06_prefix_retrieval_lgb_gpu_v1.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write_json_exclusive(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _resolve_owned(root: Path, value: str, expected: tuple[str, ...]) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.parts[: len(expected)] != expected:
        raise PermissionError(f"T06 path is outside its owned prefix: {value}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise PermissionError(f"T06 path escapes the repository: {value}")
    return resolved


def validate_run_authority(
    root: str | Path,
    freeze_path: str | Path,
    authorization_path: str | Path,
    stage: str,
) -> dict:
    """Validate every binding before importing LightGBM or opening data."""
    if stage not in {"fit", "evaluate", "freeze_u512", "u512"}:
        raise ValueError("stage must be fit, evaluate, freeze_u512 or u512")
    root = Path(root).resolve()
    freeze_path = (root / freeze_path).resolve()
    authorization_path = (root / authorization_path).resolve()
    if not freeze_path.is_relative_to(root) or not authorization_path.is_relative_to(root):
        raise PermissionError("freeze and authorization must stay in the repository")
    freeze, authorization = _read_json(freeze_path), _read_json(authorization_path)
    config_path = root / DEFAULT_CONFIG.relative_to(ROOT)
    split_path = root / DEFAULT_SPLIT.relative_to(ROOT)
    code_paths = (
        root / "scripts/run_t06_prefix_retrieval.py",
        root / "scripts/t06_lgb_gpu_worker.py",
        root / "docker/t06-gpu/Dockerfile",
        root / "src/alpha_connectome/data.py",
        root / "src/alpha_connectome/features.py",
        root / "src/alpha_connectome/metric.py",
        root / "src/alpha_connectome/paths.py",
        root / "src/alpha_connectome/research.py",
        root / "src/alpha_connectome/research_lgb.py",
        root / "src/alpha_connectome/research_q_gate_v2.py",
        root / "src/alpha_connectome/research_scale.py",
        root / "src/alpha_connectome/research_t05.py",
        root / "src/alpha_connectome/research_t05_runner.py",
        root / "src/alpha_connectome/research_t06.py",
        root / "src/alpha_connectome/research_t06_gpu_backend.py",
        root / "src/alpha_connectome/research_t06_runner.py",
    )
    expected_code = {path.relative_to(root).as_posix(): file_hash(path) for path in code_paths}
    if freeze.get("schema") != FREEZE_SCHEMA or freeze.get("status") != "frozen":
        raise PermissionError("T06 final freeze is absent")
    if freeze.get("experiment_id") != EXPERIMENT_ID:
        raise ValueError("T06 experiment identity differs")
    if freeze.get("config_sha256") != file_hash(config_path):
        raise ValueError("T06 recipe config changed after freeze")
    gpu_runtime_path = root / GPU_RUNTIME.relative_to(ROOT)
    gpu_runtime = _read_json(gpu_runtime_path)
    if (
        freeze.get("gpu_runtime_sha256") != file_hash(gpu_runtime_path)
        or gpu_runtime.get("schema") != "alpha_connectome_t06_lgb_gpu_runtime_v1"
        or gpu_runtime.get("training", {}).get("device_type") != "cuda"
        or gpu_runtime.get("training", {}).get("cpu_fallback") is not False
        or gpu_runtime.get("research_inference", {}).get("device") != "gpu"
        or gpu_runtime.get("research_inference", {}).get("cpu_fallback") is not False
    ):
        raise PermissionError("T06 GPU runtime amendment is absent or changed")
    if freeze.get("split_sha256") != file_hash(split_path):
        raise ValueError("T06 split changed after freeze")
    if freeze.get("code_sha256") != expected_code:
        raise ValueError("T06 implementation/scorer binding changed after freeze")
    split_summary = validate_split_document(_read_json(split_path), root)
    if split_summary["counts"] != {"fit": 512, "tune": 128, "compare": 256}:
        raise ValueError("T06 exact split counts differ")
    if any(split_summary["u512_overlap"].values()):
        raise PermissionError("T06 Fit/Tune/Compare overlaps exact U512")
    freeze_sha = file_hash(freeze_path)
    review_path = root / freeze["leakage_review"]["path"]
    review = _read_json(review_path)
    if (
        freeze["leakage_review"].get("required_verdict") != "PASS"
        or review.get("verdict") != "PASS"
        or review.get("freeze_sha256") != freeze_sha
    ):
        raise PermissionError("T06 leakage/reproducibility review is not bound PASS")
    comparison = freeze.get("comparison_binding", {})
    if (
        comparison.get("membership_sha256")
        != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
        or comparison.get("control_id") != "A16-ENS"
        or not _is_sha256(comparison.get("control_artifact_sha256"))
        or comparison.get("common_table_claim_allowed") is not False
    ):
        raise PermissionError("T06 comparison binding is incomplete or overclaims T00")
    if stage in {"freeze_u512", "u512"} and comparison.get("u512_scoring_by_t06") is not True:
        raise PermissionError("T06 U512 diagnostic is absent from this freeze")
    control_path = root / comparison["control_artifact"]
    if file_hash(control_path) != comparison["control_artifact_sha256"]:
        raise ValueError("T06 A16 control artifact changed")

    if (
        authorization.get("schema") != AUTHORIZATION_SCHEMA
        or authorization.get("status") != "authorized"
        or authorization.get("experiment_id") != EXPERIMENT_ID
        or authorization.get("freeze_sha256") != freeze_sha
    ):
        raise PermissionError("T06 authorization does not bind the final freeze")
    permissions = authorization.get("permissions", {})
    if stage == "fit":
        required = ("data_read", "fit")
    elif stage == "evaluate":
        required = ("data_read", "meta_prediction")
    else:
        required = ("data_read", "u512_scoring")
    if any(permissions.get(name) is not True for name in required):
        raise PermissionError(f"T06 {stage} permission is absent")
    if any(permissions.get(name) is True for name in (
        "confirm_scoring", "submission", "commit", "push"
    )):
        raise PermissionError("T06 authorization exceeds this task's scope")
    if permissions.get("u512_scoring") is True and authorization.get(
        "conditional_u512_only_after_compare_gate"
    ) is not True:
        raise PermissionError("T06 U512 permission must remain conditional on Compare256")
    if authorization.get("acknowledges_t00_lineage_hold") is not True:
        raise PermissionError("T06 authorization must preserve the A18/A16 lineage HOLD")
    if not isinstance(authorization.get("user_command"), str) or not authorization["user_command"].strip():
        raise PermissionError("T06 authorization lacks the user's command")
    resources = authorization.get("resources", {})
    threads, ram_cap = resources.get("cpu_threads"), resources.get("ram_bytes_cap")
    if type(threads) is not int or not 1 <= threads <= 6:
        raise ValueError("T06 CPU threads must be 1..6")
    if type(ram_cap) is not int or not 0 < ram_cap <= 12 * 1024**3:
        raise ValueError("T06 RAM cap must be at most 12 GiB")
    if (
        resources.get("gpu_uuid") != gpu_runtime["gpu"]["uuid"]
        or resources.get("training_device") != "GPU"
        or resources.get("research_inference_device") != "GPU"
        or resources.get("cpu_fallback") is not False
    ):
        raise PermissionError("T06 authorization is not GPU-only")
    output = _resolve_owned(
        root, authorization["output_root"], ("artifacts", "runs", "research_v2", "T06")
    )
    scratch = _resolve_owned(
        root,
        authorization["scratch_root"],
        ("artifacts", "scratch", "research_v2", "T06"),
    )
    if output == scratch or output in scratch.parents or scratch in output.parents:
        raise PermissionError("T06 durable and scratch roots must be separate")
    return {
        "root": root,
        "freeze": freeze,
        "freeze_path": freeze_path,
        "freeze_sha256": freeze_sha,
        "authorization": authorization,
        "authorization_path": authorization_path,
        "authorization_sha256": file_hash(authorization_path),
        "config_path": config_path,
        "split_path": split_path,
        "output_root": output,
        "scratch_root": scratch,
        "cpu_threads": threads,
        "ram_bytes_cap": ram_cap,
        "gpu_runtime": gpu_runtime,
    }


def _admit_stage(
    authority: dict,
    stage: str,
    *,
    cpu_threads: int,
    ram_bytes: int,
    additional_disk_bytes: int = 0,
    gpu_required: bool = False,
) -> dict:
    """Measure a stage request; this creates no future reservation or lease."""
    telemetry = live_resources(authority["root"])
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    floor = config["resources"]["minimum_free_disk_after_scratch_bytes"]
    if cpu_threads > authority["cpu_threads"] or cpu_threads > 6:
        raise RuntimeError(f"T06 {stage} CPU request exceeds authorization")
    if ram_bytes > authority["ram_bytes_cap"] or ram_bytes > 12 * 1024**3:
        raise RuntimeError(f"T06 {stage} RAM request exceeds authorization")
    if telemetry["logical_cpu"] is None or telemetry["logical_cpu"] < cpu_threads:
        raise RuntimeError(f"T06 {stage} CPU capacity is unavailable")
    if telemetry["ram_available_bytes"] is None or telemetry["ram_available_bytes"] < ram_bytes:
        raise RuntimeError(f"T06 {stage} RAM is unavailable; retry with a smaller request")
    if telemetry["disk_free_bytes"] - additional_disk_bytes < floor:
        raise RuntimeError(f"T06 {stage} would cross the frozen free-disk floor")
    gpu = None
    if gpu_required:
        from .research_t06_gpu_backend import validate_runtime

        gpu = validate_runtime()
        minimum = int(authority["gpu_runtime"]["gpu"]["minimum_free_memory_mib"])
        if gpu["gpu"]["memory_free_mib"] < minimum:
            raise RuntimeError(f"T06 {stage} is READY: insufficient free GPU memory")
    return {
        "schema": "alpha_connectome_t06_stage_preflight_v1",
        "stage": stage,
        "measured_utc": utc_now(),
        "request": {
            "cpu_threads": cpu_threads,
            "ram_bytes": ram_bytes,
            "additional_disk_bytes": additional_disk_bytes,
            "gpu_required": gpu_required,
            "gpu_uuid": authority["gpu_runtime"]["gpu"]["uuid"] if gpu_required else None,
            "writer_slots": 1 if additional_disk_bytes else 0,
        },
        "telemetry": telemetry,
        "gpu": gpu,
        "admitted": True,
        "future_resources_reserved": False,
        "foreign_processes_modified": False,
    }


def _array_sha256(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(memoryview(np.ascontiguousarray(array)))
    return digest.hexdigest()


def _build_index_stage(authority: dict, base: T05SequenceStore) -> dict:
    output = authority["output_root"] / "models" / "retrieval"
    if output.exists():
        raise FileExistsError("preserve the existing T06 retrieval index")
    projection = resource_projection(CANDIDATE_LAYOUT)
    admission = _admit_stage(
        authority,
        "build_fold_train_index",
        cpu_threads=min(2, authority["cpu_threads"]),
        ram_bytes=min(2 * 1024**3, authority["ram_bytes_cap"]),
        additional_disk_bytes=projection["target_template_cache_bytes"] + 16 * 1024**2,
    )
    output.mkdir(parents=True, exist_ok=False)
    disk_before = shutil.disk_usage(authority["root"]).free
    _write_json_exclusive(output / "preflight.json", admission)
    split = _read_json(authority["split_path"])
    label_path = authority["root"] / split["q_labels"]["path"]
    labels_document = _read_json(label_path)
    if (
        file_hash(label_path) != split["q_labels"]["file_sha256"]
        or labels_document.get("labels_sha256") != split["q_labels"]["labels_sha256"]
    ):
        raise ValueError("T06 scale-label binding changed")
    labels = labels_document["labels"]
    identifiers = base.ids("fit")
    embeddings = np.empty((len(identifiers), 224), dtype=np.float32)
    q_labels = np.empty(len(identifiers), dtype=np.int64)
    target_path = output / "target_templates.npy"
    target_templates = np.lib.format.open_memmap(
        target_path,
        mode="w+",
        dtype=np.float32,
        shape=(len(identifiers), 20_000, 2),
    )
    started = time.monotonic()
    for number, seq_ix in enumerate(identifiers):
        raw, targets, mask = base._raw_sequence(seq_ix)
        embeddings[number] = prefix_embedding(raw)
        q_labels[number] = int(labels[str(seq_ix)])
        target_templates[number] = 0
        target_templates[number, mask] = np.clip(targets[mask], -2, 2)
    target_templates.flush()
    target_sha = file_hash(target_path)
    del target_templates
    arrays_path = output / "index_arrays.npz"
    if arrays_path.exists():
        raise FileExistsError(arrays_path)
    np.savez(
        arrays_path,
        seq_ix=np.asarray(identifiers, dtype=np.int64),
        embeddings=embeddings,
        q_labels=q_labels,
    )

    targets = np.load(target_path, mmap_mode="r")
    positions = {seq_ix: number for number, seq_ix in enumerate(identifiers)}
    fold_summaries = []
    for number in range(4):
        held = list(map(int, split["fit_folds"][str(number)]))
        held_set = set(held)
        train = [seq_ix for seq_ix in identifiers if seq_ix not in held_set]
        train_rows = np.asarray([positions[seq_ix] for seq_ix in train], dtype=np.int64)
        index = PrefixRetrievalIndex.fit(
            train,
            embeddings[train_rows],
            q_labels[train_rows],
            targets,
            target_rows=train_rows,
            k=K_NEIGHBORS,
        )
        fold_summaries.append(
            {
                "fold": number,
                "held_count": len(held),
                "train_count": len(train),
                "held_membership_sha256": canonical_hash(held),
                "train_membership_sha256": canonical_hash(train),
                "normalizer_sha256": _array_sha256(
                    np.concatenate((index.mean, index.scale))
                ),
                "q_centroids_sha256": _array_sha256(index.q_centroids),
                "index_payload_bytes_excluding_shared_targets": index.payload_bytes(),
            }
        )
    full = PrefixRetrievalIndex.fit(
        identifiers, embeddings, q_labels, targets, k=K_NEIGHBORS
    )
    del targets
    manifest = {
        "schema": "alpha_connectome_t06_retrieval_index_v1",
        "status": "fit_index_durable",
        "experiment_id": EXPERIMENT_ID,
        "fit_membership_sha256": canonical_hash(identifiers),
        "fit_folds_sha256": split["fit_folds_sha256"],
        "seq_ix_is_key_not_feature": True,
        "embedding_sha256": _array_sha256(embeddings),
        "q_labels_sha256": _array_sha256(q_labels),
        "index_arrays_file": arrays_path.name,
        "index_arrays_sha256": file_hash(arrays_path),
        "target_templates_file": target_path.name,
        "target_templates_sha256": target_sha,
        "target_templates_bytes": target_path.stat().st_size,
        "target_template_contract": "float32 clipped Fit targets; zero warmup; fold selectors exclude held rows",
        "fold_indexes": fold_summaries,
        "full_fit_index": {
            "normalizer_sha256": _array_sha256(np.concatenate((full.mean, full.scale))),
            "q_centroids_sha256": _array_sha256(full.q_centroids),
            "index_payload_bytes_excluding_shared_targets": full.payload_bytes(),
        },
        "source_binding": base.source_binding,
        "scale_labels": split["q_labels"],
        "freeze_sha256": authority["freeze_sha256"],
        "authorization_sha256": authority["authorization_sha256"],
        "wall_seconds": time.monotonic() - started,
        "cleanup": {
            "deleted": [],
            "reason": "no scratch was created; index and target templates are required model state",
            "free_bytes_before": disk_before,
            "free_bytes_after": shutil.disk_usage(authority["root"]).free,
            "durable_evidence_deleted": False,
            "shared_cache_deleted": False,
            "writer_released": True,
            "stage_resources_released": True,
        },
    }
    _write_json_exclusive(output / "model.json", manifest)
    return manifest


class _IndexBundle:
    def __init__(self, authority: dict):
        root = authority["output_root"] / "models" / "retrieval"
        manifest = _read_json(root / "model.json")
        if (
            manifest.get("status") != "fit_index_durable"
            or manifest.get("freeze_sha256") != authority["freeze_sha256"]
        ):
            raise ValueError("T06 retrieval index is not bound to the current freeze")
        arrays_path, target_path = root / manifest["index_arrays_file"], root / manifest["target_templates_file"]
        if (
            file_hash(arrays_path) != manifest["index_arrays_sha256"]
            or file_hash(target_path) != manifest["target_templates_sha256"]
        ):
            raise ValueError("T06 retrieval model files changed")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            self.seq_ix = arrays["seq_ix"]
            self.embeddings = arrays["embeddings"]
            self.q_labels = arrays["q_labels"]
        self.targets = np.load(target_path, mmap_mode="r")
        self.position = {int(value): number for number, value in enumerate(self.seq_ix)}
        split = _read_json(authority["split_path"])
        self.fold_for: dict[int, int] = {}
        self.fold_indexes: dict[int, PrefixRetrievalIndex] = {}
        identifiers = list(map(int, self.seq_ix))
        for number in range(4):
            held = list(map(int, split["fit_folds"][str(number)]))
            for seq_ix in held:
                if seq_ix in self.fold_for:
                    raise ValueError("T06 Fit fold overlap")
                self.fold_for[seq_ix] = number
            held_set = set(held)
            train = [seq_ix for seq_ix in identifiers if seq_ix not in held_set]
            train_rows = np.asarray([self.position[seq_ix] for seq_ix in train], dtype=np.int64)
            self.fold_indexes[number] = PrefixRetrievalIndex.fit(
                train,
                self.embeddings[train_rows],
                self.q_labels[train_rows],
                self.targets,
                target_rows=train_rows,
                k=K_NEIGHBORS,
            )
        if set(self.fold_for) != set(identifiers):
            raise ValueError("T06 folds do not partition exact Fit")
        self.full_index = PrefixRetrievalIndex.fit(
            identifiers,
            self.embeddings,
            self.q_labels,
            self.targets,
            k=K_NEIGHBORS,
        )
        self.manifest = manifest

    def index_for(self, role: str, seq_ix: int) -> PrefixRetrievalIndex:
        if role == "fit":
            return self.fold_indexes[self.fold_for[seq_ix]]
        if role in {"tune", "compare"}:
            return self.full_index
        raise ValueError("T06 retrieval role is outside the frozen split")

    def payload_bytes(self) -> int:
        return int(
            self.seq_ix.nbytes
            + self.embeddings.nbytes
            + self.q_labels.nbytes
            + self.targets.nbytes
            + self.full_index.payload_bytes()
            + sum(index.payload_bytes() for index in self.fold_indexes.values())
        )


class T06FeatureStore:
    def __init__(self, base: T05SequenceStore, bundle: _IndexBundle | None):
        self.base, self.bundle = base, bundle

    def ids(self, role: str) -> list[int]:
        return self.base.ids(role)

    def iter_sequences(self, role: str, representation: str):
        if representation not in LAYOUTS:
            raise ValueError("T06 representation is not frozen")
        for seq_ix in self.ids(role):
            raw, targets, mask = self.base._raw_sequence(seq_ix)
            if representation == CONTROL_LAYOUT:
                features = transform_t05_sequence(raw, "X1")
            else:
                if self.bundle is None:
                    raise ValueError("T06 retrieval bundle is absent")
                features = transform_with_retrieval(
                    raw, self.bundle.index_for(role, seq_ix), query_seq_ix=seq_ix
                )
            yield seq_ix, features, targets, mask


def _fit_layout(authority: dict, store: T06FeatureStore, layout: str, config: dict) -> dict:
    from . import research_lgb as shared_lgb
    from .research_t06_gpu_backend import run_training

    projection = resource_projection(layout)
    admission = _admit_stage(
        authority,
        f"fit_{layout.lower().replace('+', '_')}",
        cpu_threads=authority["cpu_threads"],
        ram_bytes=min(authority["ram_bytes_cap"], projection["estimated_peak_ram_upper_bytes"]),
        additional_disk_bytes=projection["scratch_spool_bytes"],
    )
    output = authority["output_root"] / "models" / layout
    scratch = authority["scratch_root"] / "fit" / layout
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    _write_json_exclusive(output / "preflight.json", admission)
    disk_before = shutil.disk_usage(authority["root"]).free
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        width = layout_feature_count(layout)
        fit = shared_lgb._materialize(
            store, "fit", store.ids("fit"), scratch, width, representation=layout
        )
        tune = shared_lgb._materialize(
            store, "tune", store.ids("tune"), scratch, width, representation=layout
        )
        mean = np.abs(fit.targets).mean(axis=0, dtype=np.float64).astype(np.float32)
        if mean.shape != (2,) or not np.isfinite(mean).all() or np.any(mean <= 0):
            raise ValueError("T06 Fit target weight means are invalid")
        fit_weights, tune_weights = np.abs(fit.targets) / mean, np.abs(tune.targets) / mean
        recipe, params = _lightgbm_recipe(config, authority["cpu_threads"])
        params = {
            **params,
            "device_type": "cuda",
            "gpu_device_id": 0,
            "deterministic": False,
        }
        arrays = {
            "fit.targets.npy": fit.targets,
            "tune.targets.npy": tune.targets,
            "fit.weights.npy": fit_weights,
            "tune.weights.npy": tune_weights,
        }
        for name, value in arrays.items():
            with (scratch / name).open("xb") as stream:
                np.save(stream, np.ascontiguousarray(value, dtype=np.float32), allow_pickle=False)
        contract = {
            "schema": "alpha_connectome_t06_lgb_cuda_contract_v1",
            "layout": layout,
            "feature_count": width,
            "parameters": params,
            "recipe": recipe,
            "sequence_batch_rows": int(config["lightgbm"]["sequence_batch_rows"]),
            "fit_data_sha256": fit.data_sha256,
            "tune_data_sha256": tune.data_sha256,
            "cpu_fallback": False,
            "gpu_runtime_sha256": file_hash(GPU_RUNTIME),
            "freeze_sha256": authority["freeze_sha256"],
        }
        _write_json_exclusive(scratch / "gpu_contract.json", contract)
        gpu_result = run_training(authority["root"], scratch, output)
        worker = gpu_result["worker"]
        iterations = list(map(int, worker["selected_tree_counts"]))
        selections = worker["targets"]
        manifest = {
            "schema": "alpha_connectome_t06_lgb_model_v1",
            "status": "fit_selected_on_tune",
            "experiment_id": EXPERIMENT_ID,
            "layout": layout,
            "feature_count": width,
            "feature_names_sha256": canonical_hash(layout_feature_names(layout)),
            "fit_membership_sha256": canonical_hash(store.ids("fit")),
            "tune_membership_sha256": canonical_hash(store.ids("tune")),
            "fit_weight_mean": mean.tolist(),
            "fit_feature_data_sha256": fit.data_sha256,
            "tune_feature_data_sha256": tune.data_sha256,
            "recipe": recipe,
            "parameters": params,
            "targets": selections,
            "selected_tree_counts": iterations,
            "gpu_runtime": gpu_result["runtime"],
            "gpu_worker_result_sha256": file_hash(output / "gpu_worker_result.json"),
            "freeze_sha256": authority["freeze_sha256"],
            "authorization_sha256": authority["authorization_sha256"],
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "lightgbm": worker["lightgbm"],
                "nvforest": authority["gpu_runtime"]["container"]["nvforest"],
            },
            "wall_seconds": time.monotonic() - started,
            "process_cpu_seconds": time.process_time() - cpu_started,
            "compare_opened": False,
        }
        _write_json_exclusive(output / "model.json", manifest)
        return manifest
    finally:
        gc.collect()
        allowed = {
            "fit.x.float32",
            "tune.x.float32",
            "fit.targets.npy",
            "tune.targets.npy",
            "fit.weights.npy",
            "tune.weights.npy",
            "gpu_contract.json",
        }
        if scratch.exists():
            unknown = {path.name for path in scratch.iterdir()} - allowed
            if unknown:
                raise RuntimeError(f"unknown T06 scratch files block cleanup: {sorted(unknown)}")
            deleted = []
            for name in sorted(allowed):
                path = scratch / name
                if path.exists():
                    deleted.append(
                        {
                            "path": path.relative_to(authority["root"]).as_posix(),
                            "bytes": path.stat().st_size,
                        }
                    )
                    path.unlink()
            scratch.rmdir()
            receipt = {
                "schema": "alpha_connectome_t06_cleanup_v1",
                "stage": f"fit_{layout}",
                "owned_path_validated": True,
                "consumers_remaining": 0,
                "deleted": deleted,
                "free_bytes_before": disk_before,
                "free_bytes_after": shutil.disk_usage(authority["root"]).free,
                "durable_evidence_deleted": False,
                "shared_cache_deleted": False,
                "writer_released": True,
                "stage_resources_released": True,
            }
            if output.exists() and not (output / "cleanup.json").exists():
                _write_json_exclusive(output / "cleanup.json", receipt)


def fit_stage(authority: dict) -> dict:
    """Fit matched X1 and X1+retrieval; Compare and U512 remain closed."""
    output, scratch = authority["output_root"], authority["scratch_root"]
    output.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(parents=True, exist_ok=False)
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    _write_json_exclusive(
        output / "binding.json",
        {
            "schema": "alpha_connectome_t06_attempt_binding_v1",
            "stage": "fit",
            "freeze_sha256": authority["freeze_sha256"],
            "authorization_sha256": authority["authorization_sha256"],
            "config_sha256": file_hash(authority["config_path"]),
            "split_sha256": file_hash(authority["split_path"]),
            "layouts": list(LAYOUTS),
            "comparison_lineage_hold": True,
            "compare_opened": False,
            "u512_opened": False,
        },
    )
    base = T05SequenceStore(authority)
    control = _fit_layout(authority, T06FeatureStore(base, None), CONTROL_LAYOUT, config)
    index_manifest = _build_index_stage(authority, base)
    bundle = _IndexBundle(authority)
    candidate = _fit_layout(
        authority, T06FeatureStore(base, bundle), CANDIDATE_LAYOUT, config
    )
    del bundle
    gc.collect()
    seal = {
        "schema": "alpha_connectome_t06_fit_seal_v1",
        "status": "fit_complete_compare_closed",
        "models": [
            {
                "layout": manifest["layout"],
                "model_manifest_sha256": file_hash(
                    output / "models" / manifest["layout"] / "model.json"
                ),
                "selected_tree_counts": manifest["selected_tree_counts"],
            }
            for manifest in (control, candidate)
        ],
        "retrieval_index_manifest_sha256": file_hash(output / "models/retrieval/model.json"),
        "retrieval_index_target_templates_sha256": index_manifest[
            "target_templates_sha256"
        ],
        "comparison_lineage_hold": True,
        "compare_opened": False,
        "u512_opened": False,
        "freeze_sha256": authority["freeze_sha256"],
    }
    _write_json_exclusive(output / "fit_seal.json", seal)
    fit_scratch = scratch / "fit"
    if fit_scratch.exists() and not any(fit_scratch.iterdir()):
        fit_scratch.rmdir()
    if scratch.exists() and not any(scratch.iterdir()):
        scratch.rmdir()
    return seal


def _load_model(authority: dict, layout: str):
    from .research_t06_gpu_backend import GPUForestServer

    output = authority["output_root"]
    manifest_path = output / "models" / layout / "model.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("schema") != "alpha_connectome_t06_lgb_model_v1"
        or manifest.get("layout") != layout
        or manifest.get("compare_opened") is not False
    ):
        raise ValueError(f"invalid T06 model manifest: {layout}")
    for target, entry in enumerate(manifest["targets"]):
        path = manifest_path.parent / entry["model_file"]
        if entry["target"] != f"t{target}" or file_hash(path) != entry["model_sha256"]:
            raise ValueError(f"T06 model binding changed: {layout}/t{target}")
        if int(entry["best_iteration"]) != int(entry["stored_tree_count"]):
            raise ValueError(f"T06 stored tree count changed: {layout}/t{target}")
    io_dir = authority["scratch_root"] / "inference" / layout
    io_dir.mkdir(parents=True, exist_ok=False)
    try:
        server = GPUForestServer(
            authority["root"], manifest_path.parent, io_dir, layout_feature_count(layout)
        )
    except BaseException:
        io_dir.rmdir()
        raise
    return manifest, server


def _evaluate_layout(
    authority: dict,
    store: T06FeatureStore,
    layout: str,
) -> dict:
    output = authority["output_root"]
    manifest, predictor = _load_model(authority, layout)
    evaluation = output / "compare256" / layout
    evaluation.mkdir(parents=True, exist_ok=False)
    identifiers = store.ids("compare")
    predictions = np.lib.format.open_memmap(
        evaluation / "predictions.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(identifiers), 20_000, 2),
    )
    scorer = GlobalWeightedPearson()
    feature_seconds = prediction_seconds = 0.0
    try:
        for number, seq_ix in enumerate(identifiers):
            raw, targets, mask = store.base._raw_sequence(seq_ix)
            started = time.perf_counter()
            if layout == CONTROL_LAYOUT:
                values = transform_t05_sequence(raw, "X1")
            else:
                if store.bundle is None:
                    raise ValueError("T06 retrieval bundle is absent")
                values = transform_with_retrieval(
                    raw,
                    store.bundle.index_for("compare", seq_ix),
                    query_seq_ix=seq_ix,
                )
            feature_seconds += time.perf_counter() - started
            started = time.perf_counter()
            current = predictor.predict(values)
            prediction_seconds += time.perf_counter() - started
            predictions[number] = current
            scorer.update(targets, current, mask)
    finally:
        predictor.close()
        predictor.io_dir.rmdir()
    predictions.flush()
    del predictions
    result = {
        "schema": "alpha_connectome_t06_compare_result_v1",
        "layout": layout,
        **scorer.result(),
        "membership_sha256": canonical_hash(identifiers),
        "predictions_sha256": file_hash(evaluation / "predictions.npy"),
        "model_manifest_sha256": file_hash(output / "models" / layout / "model.json"),
        "feature_seconds": feature_seconds,
        "feature_microseconds_per_processed_row": (
            feature_seconds * 1e6 / (len(identifiers) * 20_000)
        ),
        "prediction_seconds": prediction_seconds,
        "freeze_sha256": authority["freeze_sha256"],
        "u512_opened": False,
    }
    if result["undefined_targets"]:
        raise ValueError("T06 Compare metric is undefined")
    _write_json_exclusive(evaluation / "metrics.json", result)
    return result


def evaluate_stage(authority: dict) -> dict:
    """Evaluate matched Compare256 only; common-table/U512 claims stay closed."""
    output = authority["output_root"]
    seal = _read_json(output / "fit_seal.json")
    if (
        seal.get("status") != "fit_complete_compare_closed"
        or seal.get("freeze_sha256") != authority["freeze_sha256"]
        or seal.get("u512_opened") is not False
    ):
        raise PermissionError("T06 fit seal is absent")
    expected_layouts = list(LAYOUTS)
    if [entry["layout"] for entry in seal["models"]] != expected_layouts:
        raise ValueError("T06 fit seal layout order changed")
    for entry in seal["models"]:
        path = output / "models" / entry["layout"] / "model.json"
        if file_hash(path) != entry["model_manifest_sha256"]:
            raise ValueError("T06 model changed after fit seal")
    admission = _admit_stage(
        authority,
        "evaluate_and_profile",
        cpu_threads=min(2, authority["cpu_threads"]),
        ram_bytes=min(4 * 1024**3, authority["ram_bytes_cap"]),
        additional_disk_bytes=2 * 256 * 20_000 * 2 * 4,
        gpu_required=True,
    )
    _write_json_exclusive(output / "compare256_preflight.json", admission)
    disk_before = shutil.disk_usage(authority["root"]).free
    base = T05SequenceStore(authority)
    bundle = _IndexBundle(authority)
    store = T06FeatureStore(base, bundle)
    results = {layout: _evaluate_layout(authority, store, layout) for layout in LAYOUTS}
    prediction_maps = {
        layout: np.load(output / "compare256" / layout / "predictions.npy", mmap_mode="r")
        for layout in LAYOUTS
    }
    diversity = _ErrorDiversity()
    for number, seq_ix in enumerate(store.ids("compare")):
        _raw, targets, mask = base._raw_sequence(seq_ix)
        diversity.update(
            targets,
            prediction_maps[CANDIDATE_LAYOUT][number],
            prediction_maps[CONTROL_LAYOUT][number],
            mask,
        )
    control, candidate = results[CONTROL_LAYOUT], results[CANDIDATE_LAYOUT]
    delta = {
        "wp_t0": candidate["wp_t0"] - control["wp_t0"],
        "wp_t1": candidate["wp_t1"] - control["wp_t1"],
        "wp": candidate["wp"] - control["wp"],
    }
    diversity_result = diversity.result()
    mean_error_correlation = float(
        np.mean(
            [entry["weighted_error_correlation"] for entry in diversity_result["targets"]]
        )
    )
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    primary = delta["wp"] > 0 and delta["wp_t0"] >= -0.001 and delta["wp_t1"] >= -0.001
    diversity_only = (
        delta["wp"] >= -0.001
        and delta["wp_t0"] >= -0.003
        and delta["wp_t1"] >= -0.003
        and mean_error_correlation < 0.98
    )
    summary = {
        "schema": "alpha_connectome_t06_compare_summary_v1",
        "status": "compare_complete_u512_closed",
        "membership_sha256": control["membership_sha256"],
        "control": CONTROL_LAYOUT,
        "candidate": CANDIDATE_LAYOUT,
        "metrics": results,
        "delta_candidate_minus_control": delta,
        "error_diversity": diversity_result,
        "mean_weighted_error_correlation": mean_error_correlation,
        "gate": {
            "primary": primary,
            "diversity_only": diversity_only,
            "passed_for_t07_proposal": primary or diversity_only,
            "rules": config["gates"],
        },
        "retrieval_index_payload_bytes": bundle.payload_bytes(),
        "comparison_lineage_hold": authority["freeze"]["comparison_binding"][
            "lineage_status"
        ],
        "comparable_common_table_result": False,
        "u512_opened": False,
        "cleanup": {
            "deleted": [],
            "reason": "no evaluation scratch/cache created; predictions and metrics are durable evidence",
            "free_bytes_before": disk_before,
            "free_bytes_after": shutil.disk_usage(authority["root"]).free,
            "durable_evidence_deleted": False,
            "shared_cache_deleted": False,
            "writer_released": True,
            "stage_resources_released": True,
        },
        "freeze_sha256": authority["freeze_sha256"],
    }
    _write_json_exclusive(output / "compare256_summary.json", summary)
    return summary


def _raw_sequence_any(base: T05SequenceStore, seq_ix: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read one exact source sequence outside the Fit/Tune/Compare role map."""
    if type(seq_ix) is not int or seq_ix not in base.index:
        raise ValueError("T06 evaluation sequence is absent from the source census")
    columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_NAMES, *TARGET_NAMES]
    table = base.parquet.read_row_group(base.index[seq_ix], columns=columns, use_threads=False)
    keys = table["seq_ix"].to_numpy()
    steps = table["step_in_seq"].to_numpy()
    mask = table["need_prediction"].to_numpy()
    if (
        len(keys) != SEQUENCE_LENGTH
        or np.any(keys != seq_ix)
        or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH, dtype=steps.dtype))
        or mask.dtype != np.bool_
        or not np.array_equal(mask, steps >= WARMUP_STEPS)
    ):
        raise ValueError("T06 U512 sequence key/order/mask changed")
    raw = np.ascontiguousarray(
        np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]), dtype=np.float32
    )
    targets = np.ascontiguousarray(
        np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]), dtype=np.float32
    )
    if not np.isfinite(raw).all() or not np.isfinite(targets[mask]).all():
        raise ValueError("T06 U512 source contains nonfinite scored values")
    return raw, targets, mask


def _sequence_moments(targets: np.ndarray, predictions: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int]:
    scorer = GlobalWeightedPearson()
    scorer.update(targets, predictions, mask)
    return np.stack([getattr(scorer, name) for name in MOMENT_NAMES]), scorer.rows


def freeze_u512_transaction(authority: dict) -> dict:
    """Freeze the two-layout U512 transaction after the internal gate, without data read."""
    _admit_stage(
        authority,
        "freeze_u512_transaction",
        cpu_threads=1,
        ram_bytes=min(1024**3, authority["ram_bytes_cap"]),
    )
    output = authority["output_root"]
    summary_path = output / "compare256_summary.json"
    summary = _read_json(summary_path)
    if (
        summary.get("status") != "compare_complete_u512_closed"
        or summary.get("freeze_sha256") != authority["freeze_sha256"]
        or summary.get("u512_opened") is not False
        or summary.get("gate", {}).get("passed_for_t07_proposal") is not True
    ):
        raise PermissionError("T06 positive Compare256 gate is required before U512 freeze")
    transaction_root = output / "u512"
    if transaction_root.exists():
        raise FileExistsError("preserve the existing T06 U512 transaction")
    transaction_root.mkdir(parents=True, exist_ok=False)
    disk_before = shutil.disk_usage(authority["root"]).free
    config = tomllib.loads(authority["config_path"].read_text(encoding="utf-8"))
    u512_path = authority["root"] / config["comparison"]["membership_config"]
    u512 = _read_json(u512_path)
    ordered = list(map(int, u512["ordered_seq_ix"]))
    if (
        len(ordered) != 512
        or canonical_hash(ordered) != config["comparison"]["membership_sha256"]
        or file_hash(u512_path) != config["comparison"]["membership_config_sha256"]
    ):
        raise ValueError("T06 exact U512 binding changed")
    split = _read_json(authority["split_path"])
    source = _read_json(authority["root"] / split["source_manifest"])
    training = set(
        source["memberships"]["fit"]
        + source["memberships"]["tune"]
        + source["memberships"]["compare"]
    )
    if training & set(ordered):
        raise ValueError("T06 Fit/Tune/Compare overlaps exact U512")

    source_paths = [
        output / "fit_seal.json",
        summary_path,
        output / "models/retrieval/model.json",
        output / "models/retrieval/index_arrays.npz",
        output / "models/retrieval/target_templates.npy",
    ]
    for layout in LAYOUTS:
        manifest_path = output / "models" / layout / "model.json"
        manifest = _read_json(manifest_path)
        source_paths.append(manifest_path)
        source_paths.extend(manifest_path.parent / item["model_file"] for item in manifest["targets"])
    sources_sha256 = {
        path.relative_to(authority["root"]).as_posix(): file_hash(path) for path in source_paths
    }
    freeze = {
        "schema": "alpha_connectome_t06_u512_freeze_v1",
        "status": "frozen",
        "experiment_id": EXPERIMENT_ID,
        "created_utc": utc_now(),
        "initial_freeze_sha256": authority["freeze_sha256"],
        "initial_authorization_sha256": authority["authorization_sha256"],
        "user_command": authority["authorization"]["user_command"],
        "selection": {
            "source": "frozen Compare256 gate before U512",
            "compare256_summary_sha256": file_hash(summary_path),
            "gate": summary["gate"],
            "layouts": list(LAYOUTS),
            "no_post_u512_selection": True,
        },
        "evaluation": {
            "membership_config": u512_path.relative_to(authority["root"]).as_posix(),
            "membership_config_sha256": file_hash(u512_path),
            "membership_sha256": canonical_hash(ordered),
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "development_reused": True,
            "single_transaction": True,
        },
        "metric": authority["freeze"]["comparison_binding"],
        "controls": {
            "common_documented": "A16-ENS",
            "a16_metrics_sha256": authority["freeze"]["comparison_binding"][
                "control_artifact_sha256"
            ],
            "a18_observed_metrics_sha256": authority["freeze"]["comparison_binding"][
                "a18_observed_artifact_sha256"
            ],
            "t00_lineage_status": "HOLD",
        },
        "sources_sha256": sources_sha256,
        "scope": "one exact ordered U512 diagnostic for frozen X1 and X1+RETRIEVAL; no tuning, docs table update, Confirm, submission, commit or push",
        "common_table_claim_allowed": False,
        "run_permission": False,
    }
    freeze_path = transaction_root / "freeze.json"
    _write_json_exclusive(freeze_path, freeze)
    authorization = {
        "schema": "alpha_connectome_t06_u512_authorization_v1",
        "status": "authorized",
        "experiment_id": EXPERIMENT_ID,
        "freeze_sha256": file_hash(freeze_path),
        "initial_freeze_sha256": authority["freeze_sha256"],
        "initial_authorization_sha256": authority["authorization_sha256"],
        "user_command": authority["authorization"]["user_command"],
        "permissions": {
            "data_read": True,
            "u512_scoring": True,
            "docs_update": False,
            "confirm_scoring": False,
            "submission": False,
            "commit": False,
            "push": False,
        },
        "conditional_gate_satisfied": True,
        "created_utc": utc_now(),
    }
    authorization_path = transaction_root / "authorization.json"
    _write_json_exclusive(authorization_path, authorization)
    receipt = {
        "schema": "alpha_connectome_t06_u512_freeze_receipt_v1",
        "freeze_sha256": file_hash(freeze_path),
        "authorization_sha256": file_hash(authorization_path),
        "raw_data_read": False,
        "u512_opened": False,
        "free_bytes_before": disk_before,
        "free_bytes_after": shutil.disk_usage(authority["root"]).free,
        "deleted": [],
        "future_resources_reserved": False,
        "stage_resources_released": True,
    }
    _write_json_exclusive(transaction_root / "freeze_receipt.json", receipt)
    return receipt


def _validate_u512_transaction(authority: dict) -> tuple[list[int], dict]:
    transaction_root = authority["output_root"] / "u512"
    freeze_path, authorization_path = transaction_root / "freeze.json", transaction_root / "authorization.json"
    freeze, authorization = _read_json(freeze_path), _read_json(authorization_path)
    permissions = authorization.get("permissions", {})
    if (
        freeze.get("schema") != "alpha_connectome_t06_u512_freeze_v1"
        or freeze.get("status") != "frozen"
        or freeze.get("run_permission") is not False
        or freeze.get("initial_freeze_sha256") != authority["freeze_sha256"]
        or freeze.get("initial_authorization_sha256") != authority["authorization_sha256"]
        or authorization.get("schema") != "alpha_connectome_t06_u512_authorization_v1"
        or authorization.get("status") != "authorized"
        or authorization.get("freeze_sha256") != file_hash(freeze_path)
        or authorization.get("initial_freeze_sha256") != authority["freeze_sha256"]
        or authorization.get("initial_authorization_sha256") != authority["authorization_sha256"]
        or authorization.get("conditional_gate_satisfied") is not True
        or authorization.get("user_command") != authority["authorization"]["user_command"]
        or permissions.get("data_read") is not True
        or permissions.get("u512_scoring") is not True
        or permissions.get("docs_update") is not False
        or any(
            permissions.get(name) is True
            for name in ("confirm_scoring", "submission", "commit", "push")
        )
        or freeze.get("selection", {}).get("layouts") != list(LAYOUTS)
        or freeze.get("selection", {}).get("no_post_u512_selection") is not True
        or freeze.get("evaluation", {}).get("single_transaction") is not True
        or freeze.get("common_table_claim_allowed") is not False
    ):
        raise PermissionError("T06 U512 transaction authorization differs from its freeze")
    for name, digest in freeze["sources_sha256"].items():
        if file_hash(authority["root"] / name) != digest:
            raise ValueError(f"T06 U512 selected source changed: {name}")
    summary = _read_json(authority["output_root"] / "compare256_summary.json")
    if (
        file_hash(authority["output_root"] / "compare256_summary.json")
        != freeze["selection"]["compare256_summary_sha256"]
        or summary.get("gate", {}).get("passed_for_t07_proposal") is not True
    ):
        raise PermissionError("T06 Compare256 gate changed before U512")
    u512_path = authority["root"] / freeze["evaluation"]["membership_config"]
    u512 = _read_json(u512_path)
    ordered = list(map(int, u512["ordered_seq_ix"]))
    if (
        file_hash(u512_path) != freeze["evaluation"]["membership_config_sha256"]
        or canonical_hash(ordered) != freeze["evaluation"]["membership_sha256"]
        or len(ordered) != freeze["evaluation"]["sequence_count"]
    ):
        raise ValueError("T06 U512 membership changed after transaction freeze")
    return ordered, freeze


def u512_stage(authority: dict) -> dict:
    """Run one exact U512 transaction for the two preselected layouts."""
    from .research import paired_comparison

    ordered, transaction = _validate_u512_transaction(authority)
    output = authority["output_root"]
    transaction_root = output / "u512"
    if any((transaction_root / layout).exists() for layout in LAYOUTS):
        raise FileExistsError("preserve the existing T06 U512 result")
    prediction_bytes = len(ordered) * SEQUENCE_LENGTH * 2 * 4 * len(LAYOUTS)
    admission = _admit_stage(
        authority,
        "u512_single_transaction",
        cpu_threads=min(2, authority["cpu_threads"]),
        ram_bytes=min(4 * 1024**3, authority["ram_bytes_cap"]),
        additional_disk_bytes=prediction_bytes + 64 * 1024**2,
        gpu_required=True,
    )
    _write_json_exclusive(transaction_root / "preflight.json", admission)
    disk_before = shutil.disk_usage(authority["root"]).free
    base = T05SequenceStore(authority)
    bundle = _IndexBundle(authority)
    models = {}
    try:
        for layout in LAYOUTS:
            models[layout] = _load_model(authority, layout)[1]
    except BaseException:
        for model in models.values():
            model.close(force=True)
            model.io_dir.rmdir()
        raise
    scorers = {layout: GlobalWeightedPearson() for layout in LAYOUTS}
    moments: dict[str, list[np.ndarray]] = {layout: [] for layout in LAYOUTS}
    rows: dict[str, list[int]] = {layout: [] for layout in LAYOUTS}
    feature_seconds = {layout: 0.0 for layout in LAYOUTS}
    prediction_seconds = {layout: 0.0 for layout in LAYOUTS}
    writers = {}
    for layout in LAYOUTS:
        directory = transaction_root / layout
        directory.mkdir(parents=True, exist_ok=False)
        writers[layout] = np.lib.format.open_memmap(
            directory / "predictions.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(ordered), SEQUENCE_LENGTH, 2),
        )
    started = time.monotonic()
    try:
        for number, seq_ix in enumerate(ordered):
            raw, targets, mask = _raw_sequence_any(base, seq_ix)
            feature_started = time.perf_counter()
            x1 = transform_t05_sequence(raw, "X1")
            x1_seconds = time.perf_counter() - feature_started
            feature_seconds[CONTROL_LAYOUT] += x1_seconds
            feature_started = time.perf_counter()
            retrieval = bundle.full_index.transform_sequence(raw, query_seq_ix=seq_ix)
            candidate_features = np.ascontiguousarray(
                np.column_stack((x1, retrieval)), dtype=np.float32
            )
            feature_seconds[CANDIDATE_LAYOUT] += (
                x1_seconds + time.perf_counter() - feature_started
            )
            features = {CONTROL_LAYOUT: x1, CANDIDATE_LAYOUT: candidate_features}
            for layout in LAYOUTS:
                predict_started = time.perf_counter()
                predictions = models[layout].predict(features[layout])
                prediction_seconds[layout] += time.perf_counter() - predict_started
                writers[layout][number] = predictions
                scorers[layout].update(targets, predictions, mask)
                packed, current_rows = _sequence_moments(targets, predictions, mask)
                if current_rows != SEQUENCE_LENGTH - WARMUP_STEPS:
                    raise ValueError("T06 U512 per-sequence scored-row count changed")
                moments[layout].append(packed)
                rows[layout].append(current_rows)
            if (number + 1) % 32 == 0 or number + 1 == len(ordered):
                print(json.dumps({"T06/U512": number + 1, "total": len(ordered)}), flush=True)
    finally:
        for writer in writers.values():
            writer.flush()
        writers.clear()
        for model in models.values():
            model.close()
            model.io_dir.rmdir()
    metrics = {}
    for layout in LAYOUTS:
        directory = transaction_root / layout
        result = {
            "schema": "alpha_connectome_t06_u512_metrics_v1",
            "layout": layout,
            **scorers[layout].result(),
            "sequence_count": len(ordered),
            "processed_rows": len(ordered) * SEQUENCE_LENGTH,
            "membership_sha256": canonical_hash(ordered),
            "development_reused": True,
            "independent_holdout_claim": False,
            "feature_seconds": feature_seconds[layout],
            "prediction_seconds": prediction_seconds[layout],
            "feature_microseconds_per_processed_row": feature_seconds[layout]
            * 1e6
            / (len(ordered) * SEQUENCE_LENGTH),
            "transaction_freeze_sha256": file_hash(transaction_root / "freeze.json"),
            "common_table_claim_allowed": False,
        }
        if result["rows"] != transaction["evaluation"]["scored_rows"]:
            raise ValueError("T06 U512 scored-row count changed")
        if result["undefined_targets"]:
            raise ValueError("T06 U512 metric is undefined")
        np.savez(
            directory / "moments.npz",
            seq_ix=np.asarray(ordered, np.int64),
            moments=np.stack(moments[layout]),
            rows=np.asarray(rows[layout], np.int64),
            names=np.asarray(MOMENT_NAMES),
        )
        result["predictions_sha256"] = file_hash(directory / "predictions.npy")
        result["moments_sha256"] = file_hash(directory / "moments.npz")
        _write_json_exclusive(directory / "metrics.json", result)
        metrics[layout] = result
    matched = paired_comparison(
        transaction_root / CANDIDATE_LAYOUT, transaction_root / CONTROL_LAYOUT
    )
    control = metrics[CONTROL_LAYOUT]
    candidate = metrics[CANDIDATE_LAYOUT]
    comparison = authority["freeze"]["comparison_binding"]
    summary = {
        "schema": "alpha_connectome_t06_u512_summary_v1",
        "status": "complete_diagnostic_common_table_hold",
        "membership_sha256": canonical_hash(ordered),
        "sequence_count": len(ordered),
        "processed_rows": len(ordered) * SEQUENCE_LENGTH,
        "scored_rows": transaction["evaluation"]["scored_rows"],
        "metrics": metrics,
        "delta_candidate_minus_x1": {
            "wp_t0": candidate["wp_t0"] - control["wp_t0"],
            "wp_t1": candidate["wp_t1"] - control["wp_t1"],
            "wp": candidate["wp"] - control["wp"],
        },
        "paired_candidate_minus_x1": matched,
        "candidate_delta_to_documented_a16": {
            "wp_t0": candidate["wp_t0"] - comparison["wp_t0"],
            "wp_t1": candidate["wp_t1"] - comparison["wp_t1"],
            "wp": candidate["wp"] - comparison["wp_mean_exact"],
        },
        "candidate_delta_to_observed_a18": {
            "wp": candidate["wp"] - comparison["a18_observed_wp_mean_exact"]
        },
        "development_reused": True,
        "independent_holdout_claim": False,
        "t00_lineage_status": "HOLD",
        "common_table_claim_allowed": False,
        "docs_updated": False,
        "wall_seconds": time.monotonic() - started,
        "cleanup": {
            "deleted": [],
            "reason": "no U512 scratch/cache created; predictions, moments and metrics are durable evidence",
            "free_bytes_before": disk_before,
            "free_bytes_after": shutil.disk_usage(authority["root"]).free,
            "durable_evidence_deleted": False,
            "shared_cache_deleted": False,
            "writer_released": True,
            "stage_resources_released": True,
        },
    }
    _write_json_exclusive(transaction_root / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-candidate")
    subparsers.add_parser("print-split")
    project = subparsers.add_parser("project")
    project.add_argument("--layout", choices=LAYOUTS)
    for name in ("fit", "evaluate", "freeze-u512", "u512"):
        command = subparsers.add_parser(name)
        command.add_argument("--freeze", type=Path, required=True)
        command.add_argument("--authorization", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.command == "validate-candidate":
        print(json.dumps(validate_candidate(root), indent=2, ensure_ascii=False))
        return
    if args.command == "print-split":
        print(json.dumps(build_split_document(root), indent=2, ensure_ascii=False))
        return
    if args.command == "project":
        layouts = (args.layout,) if args.layout else LAYOUTS
        print(json.dumps([resource_projection(layout) for layout in layouts], indent=2))
        return
    stage = args.command.replace("-", "_")
    authority = validate_run_authority(root, args.freeze, args.authorization, stage)
    if args.command == "fit":
        result = fit_stage(authority)
    elif args.command == "evaluate":
        result = evaluate_stage(authority)
    elif args.command == "freeze-u512":
        result = freeze_u512_transaction(authority)
    else:
        result = u512_stage(authority)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

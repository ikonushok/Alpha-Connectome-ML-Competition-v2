from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from alpha_connectome.research_t06 import CANDIDATE_LAYOUT, CONTROL_LAYOUT
from alpha_connectome.research_t06_catboost_gpu import (
    CONFIG_PATH,
    CatBoostGpuPair,
    catboost_parameters,
    resource_projection,
    validate_candidate,
)
from alpha_connectome import research_t06_catboost_gpu as subject


ROOT = Path(__file__).resolve().parents[1]


def test_static_candidate_preserves_split_index_and_closes_execution():
    result = validate_candidate(ROOT)
    assert result["status"] == "prepared_hold_run_permission"
    assert result["split"]["counts"] == {"fit": 512, "tune": 128, "compare": 256}
    assert result["split"]["u512_overlap"] == {"fit": 0, "tune": 0, "compare": 0}
    assert result["retrieval_manifest_sha256"] == (
        "fe6ef6026517de255ee804ff2560bcb230bcf7d6736bc10b33e38b5cd4ac7767"
    )
    assert result["training_device"] == "GPU"
    assert result["research_inference_device"] == "GPU"
    assert result["gpu_training_nondeterministic"] is True
    assert result["external_data_read"] is False
    assert result["fit_started"] is False
    assert result["compare_opened"] is False
    assert result["u512_opened"] is False


def test_recipe_is_fixed_gpu_only_without_cpu_fallback():
    import tomllib

    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    params = catboost_parameters(config)
    assert params["task_type"] == "GPU"
    assert params["devices"] == "0"
    assert params["iterations"] == 300
    assert params["bootstrap_type"] == "No"
    assert params["allow_writing_files"] is False
    assert config["inference"]["research_task_type"] == "GPU"
    assert config["inference"]["cpu_research_inference"] is False
    assert config["catboost"]["selection"].startswith("no Tune selection")
    assert config["execution"] == {
        "data_read": False,
        "fit": False,
        "tune_inference": False,
        "compare_inference": False,
        "u512_scoring": False,
        "confirm_scoring": False,
        "submission": False,
        "commit": False,
        "push": False,
        "run_permission": False,
        "required_before_run": [
            "implementation and tests frozen by SHA",
            "PASS leakage/reproducibility review",
            "live resource preflight",
            "explicit user authorization bound to final freeze SHA",
        ],
    }


def test_resource_projection_matches_exact_fit_rows_and_widths():
    control = resource_projection(CONTROL_LAYOUT)
    candidate = resource_projection(CANDIDATE_LAYOUT)
    assert control["fit_rows"] == candidate["fit_rows"] == 512 * 19_901
    assert control["features"] == 448
    assert candidate["features"] == 463
    assert control["raw_spool_bytes"] == 18_259_247_104
    assert candidate["raw_spool_bytes"] == 18_870_605_824
    assert candidate["peak_scratch_bytes"] == 23_686_548_992
    assert candidate["estimated_ram_bytes"] == 25_817_255_424
    assert candidate["estimated_vram_bytes"] == 10_509_044_736
    assert control["training_device"] == candidate["training_device"] == "GPU"
    assert control["research_inference_device"] == "GPU"


def test_prediction_always_requests_gpu():
    class FakeModel:
        def __init__(self, value):
            self.value = value
            self.calls = []

        def predict(self, values, **kwargs):
            self.calls.append(kwargs)
            return np.full(len(values), self.value, dtype=np.float32)

    first, second = FakeModel(0.25), FakeModel(-0.5)
    pair = CatBoostGpuPair((first, second), CONTROL_LAYOUT, (Path("t0.cbm"), Path("t1.cbm")))
    values = np.zeros((3, 448), dtype=np.float32)
    predictions = pair.predict(values)
    np.testing.assert_array_equal(
        predictions,
        np.asarray([[0.25, -0.5], [0.25, -0.5], [0.25, -0.5]], dtype=np.float32),
    )
    assert first.calls == second.calls == [{"task_type": "GPU", "thread_count": 1}]


def test_prediction_rejects_wrong_dtype_or_width_before_backend_call():
    class NoCall:
        def predict(self, *_args, **_kwargs):
            raise AssertionError("backend must not be called")

    pair = CatBoostGpuPair((NoCall(), NoCall()), CONTROL_LAYOUT, (Path("a"), Path("b")))
    with pytest.raises(ValueError, match="expected float32"):
        pair.predict(np.zeros((2, 448), dtype=np.float64))
    with pytest.raises(ValueError, match="expected float32"):
        pair.predict(np.zeros((2, 447), dtype=np.float32))


def test_training_admission_fails_ready_without_cpu_fallback(monkeypatch):
    projection = resource_projection(CANDIDATE_LAYOUT)
    monkeypatch.setattr(subject, "live_resources", lambda _root: {
        "logical_cpu": 20,
        "ram_available_bytes": projection["estimated_ram_bytes"] - 1,
        "disk_free_bytes": projection["peak_scratch_bytes"] + 1,
    })
    monkeypatch.setattr(subject, "gpu_capability", lambda: {
        "memory_free_bytes": projection["estimated_vram_bytes"] + 1,
    })
    authority = {
        "root": ROOT,
        "config": {"resources": {"preparation_cpu_threads": 4}},
    }
    with pytest.raises(RuntimeError, match="READY_GPU_STAGE_BLOCKED:ram"):
        subject.admit_training_stage(authority, CANDIDATE_LAYOUT)


def test_compare_completion_uses_only_exact_frozen_stage_disk_override(monkeypatch, tmp_path):
    projection = resource_projection(CANDIDATE_LAYOUT)
    disk_request = 1024**3
    output_root = tmp_path / "output"
    output_root.mkdir()
    summary_path = output_root / "compare256_summary.json"
    summary_path.write_text(json.dumps({
        "status": "compare_complete_u512_closed",
        "freeze_sha256": "source-freeze",
        "u512_opened": False,
        "gate": {"primary_passed": False},
    }), encoding="utf-8")
    primary_seal_path = output_root / "compare256_primary_gate_seal.json"
    primary_seal_path.write_text(json.dumps({
        "schema": "alpha_connectome_t06_catboost_gpu_compare_primary_gate_seal_v1",
        "status": "primary_gate_failed_diversity_not_evaluated_u512_closed",
        "source_summary_sha256": subject.file_hash(summary_path),
        "u512_opened": False,
    }), encoding="utf-8")
    freeze = {
        "compare_completion": {
            "source_summary_sha256": subject.file_hash(summary_path),
            "source_freeze_sha256": "source-freeze",
            "primary_gate_seal_sha256": subject.file_hash(primary_seal_path),
        },
        "stage_resource_override": {
            "stage": "compare",
            "purpose": "compare_completion_diversity_only",
            "layout": CANDIDATE_LAYOUT,
            "bounded_write_bytes": 64 * 1024**2,
            "host_free_disk_reserve_bytes": disk_request - 64 * 1024**2,
            "admission_disk_bytes": disk_request,
            "ram_request_bytes": projection["estimated_ram_bytes"],
            "vram_request_bytes": projection["estimated_vram_bytes"],
            "bounded_write_set": [
                "compare_preflight.resumeN.json",
                "compare256_diversity.json",
                "compare256_gate_seal.json",
            ],
        },
    }
    monkeypatch.setattr(subject, "live_resources", lambda _root: {
        "logical_cpu": 20,
        "ram_available_bytes": projection["estimated_ram_bytes"] + 1,
        "disk_free_bytes": disk_request + 1,
    })
    monkeypatch.setattr(subject, "_check_frozen_environment", lambda *_args, **_kwargs: ({
        "memory_free_bytes": projection["estimated_vram_bytes"] + 1,
    }, []))
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "output_root": output_root,
    }

    admission = subject.admit_training_stage(
        authority, CANDIDATE_LAYOUT, stage="compare",
    )

    assert admission["admitted"] is True
    assert admission["request"]["peak_scratch_bytes"] == disk_request
    assert admission["request"]["training_peak_scratch_bytes"] == projection["peak_scratch_bytes"]
    assert admission["request"]["estimated_ram_bytes"] == projection["estimated_ram_bytes"]
    assert admission["request"]["estimated_vram_bytes"] == projection["estimated_vram_bytes"]
    with pytest.raises(ValueError, match="stage resource override"):
        subject.admit_training_stage(authority, CANDIDATE_LAYOUT, stage="fit")
    summary_path.unlink()
    with pytest.raises(PermissionError, match="source is absent or changed"):
        subject.admit_training_stage(authority, CANDIDATE_LAYOUT, stage="compare")


def test_evaluate_stage_resource_override_rejects_missing_completion_summary(
    monkeypatch, tmp_path,
):
    output_root = tmp_path / "output"
    monkeypatch.setattr(subject, "_admit_and_persist", lambda *_args, **_kwargs: {})
    authority = {
        "freeze": {"stage_resource_override": {"purpose": "compare_completion_diversity_only"}},
        "output_root": output_root,
    }

    with pytest.raises(PermissionError, match="Compare completion only"):
        subject.evaluate_stage(authority)

    assert not output_root.exists()


@pytest.mark.parametrize(
    ("field", "mismatched"),
    (
        ("name", "DIFFERENT_GPU"),
        ("driver_version", "0.0"),
        ("compute_capability", "0.0"),
        ("python_version", "0.0.0"),
        ("numpy_version", "0.0.0"),
        ("pyarrow_version", "0.0.0"),
        ("catboost_binary_sha256", "0" * 64),
        ("dtype", "float64"),
    ),
)
def test_training_admission_rejects_environment_different_from_freeze(
    monkeypatch, field, mismatched,
):
    freeze = json.loads(
        (ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v1.freeze.json")
        .read_text(encoding="utf-8")
    )
    projection = resource_projection(CANDIDATE_LAYOUT)
    monkeypatch.setattr(subject, "live_resources", lambda _root: {
        "logical_cpu": 20,
        "ram_available_bytes": projection["estimated_ram_bytes"] + 1,
        "disk_free_bytes": projection["peak_scratch_bytes"] + 1,
    })
    capability = {
        "index": freeze["device"]["index"],
        "name": freeze["device"]["name"],
        "driver_version": freeze["device"]["driver_version"],
        "compute_capability": freeze["device"]["compute_capability"],
        "memory_total_bytes": freeze["device"]["observed_total_vram_bytes"],
        "memory_free_bytes": projection["estimated_vram_bytes"] + 1,
        "python_version": freeze["runtime"]["python"],
        "numpy_version": freeze["runtime"]["numpy"],
        "pyarrow_version": freeze["runtime"]["pyarrow"],
        "catboost_version": freeze["runtime"]["catboost"],
        "catboost_binary_sha256": freeze["runtime"]["catboost_binary_sha256"],
        "dtype": freeze["device"]["dtype"],
    }
    capability[field] = mismatched
    monkeypatch.setattr(subject, "gpu_capability", lambda: capability)
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "config": {"resources": {"preparation_cpu_threads": 4}},
    }

    with pytest.raises(RuntimeError, match="READY_GPU_STAGE_BLOCKED:environment"):
        subject.admit_training_stage(authority, CANDIDATE_LAYOUT)


def test_evaluate_rejects_environment_mismatch_before_opening_artifacts(monkeypatch, tmp_path):
    freeze = json.loads(
        (ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v2.freeze.json")
        .read_text(encoding="utf-8")
    )
    capability = {
        "index": freeze["device"]["index"],
        "name": "DIFFERENT_GPU",
        "driver_version": freeze["device"]["driver_version"],
        "compute_capability": freeze["device"]["compute_capability"],
        "memory_total_bytes": freeze["device"]["observed_total_vram_bytes"],
        "memory_free_bytes": freeze["resources"]["candidate_vram_request_bytes"] + 1,
        "python_version": freeze["runtime"]["python"],
        "numpy_version": freeze["runtime"]["numpy"],
        "pyarrow_version": freeze["runtime"]["pyarrow"],
        "catboost_version": freeze["runtime"]["catboost"],
        "catboost_binary_sha256": freeze["runtime"]["catboost_binary_sha256"],
        "dtype": freeze["device"]["dtype"],
    }
    monkeypatch.setattr(subject, "gpu_capability", lambda: capability)
    projection = resource_projection(CANDIDATE_LAYOUT)
    monkeypatch.setattr(subject, "live_resources", lambda _root: {
        "logical_cpu": 20,
        "ram_available_bytes": projection["estimated_ram_bytes"] + 1,
        "disk_free_bytes": projection["peak_scratch_bytes"] + 1,
    })

    def forbid_artifact_read(_path):
        raise AssertionError("evaluate must reject the environment before opening artifacts")

    monkeypatch.setattr(subject, "_read_json", forbid_artifact_read)
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "output_root": tmp_path / "output",
    }

    with pytest.raises(RuntimeError, match="READY_GPU_STAGE_BLOCKED:environment"):
        subject.evaluate_stage(authority)


def test_blocked_fit_persists_preflight_before_binding_or_data_access(monkeypatch, tmp_path):
    freeze = json.loads(
        (ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v3.freeze.json")
        .read_text(encoding="utf-8")
    )
    projection = resource_projection(CANDIDATE_LAYOUT)
    capability = {
        "index": freeze["device"]["index"],
        "name": freeze["device"]["name"],
        "driver_version": freeze["device"]["driver_version"],
        "compute_capability": freeze["device"]["compute_capability"],
        "memory_total_bytes": freeze["device"]["observed_total_vram_bytes"],
        "memory_free_bytes": projection["estimated_vram_bytes"] - 1,
        "python_version": freeze["runtime"]["python"],
        "numpy_version": freeze["runtime"]["numpy"],
        "pyarrow_version": freeze["runtime"]["pyarrow"],
        "catboost_version": freeze["runtime"]["catboost"],
        "catboost_binary_sha256": freeze["runtime"]["catboost_binary_sha256"],
        "dtype": freeze["device"]["dtype"],
    }
    monkeypatch.setattr(subject, "gpu_capability", lambda: capability)
    resource_calls = []

    def sufficient_cpu_resources(_root):
        resource_calls.append(True)
        return {
            "logical_cpu": 20,
            "ram_available_bytes": projection["estimated_ram_bytes"] + 1,
            "disk_free_bytes": projection["peak_scratch_bytes"] + 1,
        }

    monkeypatch.setattr(subject, "live_resources", sufficient_cpu_resources)

    def forbid_file_hash(_path):
        raise AssertionError("fit must run resource admission before filesystem access")

    monkeypatch.setattr(subject, "file_hash", forbid_file_hash)

    output_root = tmp_path / "output"
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config_path": ROOT / "not-opened-config.toml",
        "split_path": ROOT / "not-opened-split.json",
        "output_root": output_root,
        "scratch_root": tmp_path / "scratch",
    }

    with pytest.raises(RuntimeError, match="READY_GPU_STAGE_BLOCKED:vram"):
        subject.fit_stage(authority)
    assert resource_calls == [True]
    evidence = json.loads((output_root / "fit_preflight.json").read_text(encoding="utf-8"))
    assert evidence["stage"] == "fit"
    assert evidence["layout"] == CANDIDATE_LAYOUT
    assert evidence["admitted"] is False
    assert evidence["blockers"] == ["vram"]
    assert evidence["freeze_sha256"] == "frozen"
    assert evidence["authorization_sha256"] == "authorized"
    assert evidence["cpu_fallback"] is False
    assert not authority["scratch_root"].exists()


@pytest.mark.parametrize(
    "capability_error",
    (
        RuntimeError("frozen CatBoost GPU backend is unavailable"),
        subprocess.CalledProcessError(1, ["nvidia-smi"]),
    ),
)
def test_fit_normalizes_gpu_capability_failure_to_ready_before_io(
    monkeypatch, capability_error, tmp_path,
):
    freeze = json.loads(
        (ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v4.freeze.json")
        .read_text(encoding="utf-8")
    )

    def unavailable_gpu():
        raise capability_error

    monkeypatch.setattr(subject, "gpu_capability", unavailable_gpu)
    monkeypatch.setattr(
        subject,
        "live_resources",
        lambda _root: (_ for _ in ()).throw(
            AssertionError("GPU availability must be resolved before CPU/RAM acquisition")
        ),
    )

    output_root = tmp_path / "output"
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "output_root": output_root,
        "scratch_root": tmp_path / "scratch",
    }

    with pytest.raises(RuntimeError, match="READY_GPU_STAGE_BLOCKED:gpu_unavailable"):
        subject.fit_stage(authority)
    evidence = json.loads((output_root / "fit_preflight.json").read_text(encoding="utf-8"))
    assert evidence["stage"] == "fit"
    assert evidence["layout"] == CANDIDATE_LAYOUT
    assert evidence["admitted"] is False
    assert evidence["blockers"] == ["gpu_unavailable"]
    assert evidence["cpu_fallback"] is False


def test_fit_authority_requires_explicit_tune_inference_permission(monkeypatch, tmp_path):
    freeze_path = (
        ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v5.freeze.json"
    )
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze["code_sha256"] = {
        path.relative_to(ROOT).as_posix(): subject.file_hash(path)
        for path in subject._code_paths(ROOT)
    }
    freeze_sha = subject.file_hash(freeze_path)
    authorization_path = tmp_path / "authorization.json"
    authorization = {
        "schema": subject.AUTHORIZATION_SCHEMA,
        "status": "authorized",
        "experiment_id": subject.EXPERIMENT_ID,
        "freeze_sha256": freeze_sha,
        "permissions": {
            "data_read": True,
            "fit": True,
            "tune_inference": False,
            "compare_inference": False,
            "u512_scoring": False,
            "confirm_scoring": False,
            "submission": False,
            "commit": False,
            "push": False,
        },
        "training_device": "GPU",
        "research_inference_device": "GPU",
        "output_root": "artifacts/runs/research_v2/T06/test-authority-output",
        "scratch_root": "artifacts/scratch/research_v2/T06/test-authority-scratch",
    }
    authorization_path.write_text(json.dumps(authorization), encoding="utf-8")
    original_read_json = subject._read_json
    review_path = (ROOT / freeze["leakage_review"]["path"]).resolve()

    def pass_only_the_bound_review(path):
        resolved = Path(path).resolve()
        if resolved == freeze_path.resolve():
            return freeze
        if resolved == review_path:
            return {"verdict": "PASS", "freeze_sha256": freeze_sha}
        return original_read_json(path)

    monkeypatch.setattr(subject, "_read_json", pass_only_the_bound_review)

    with pytest.raises(PermissionError, match="tune_inference"):
        subject.validate_run_authority(ROOT, freeze_path, authorization_path, "fit")


def test_continuation_freeze_rejects_compare_authority(monkeypatch, tmp_path):
    freeze_path = (
        ROOT / "configs/exact_u512_transaction_coordinator_20261106/"
        "t06.catboost_gpu.v13.freeze.json"
    )
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze["code_sha256"] = {
        path.relative_to(ROOT).as_posix(): subject.file_hash(path)
        for path in subject._code_paths(ROOT)
    }
    freeze_sha = subject.file_hash(freeze_path)
    authorization_path = tmp_path / "authorization.json"
    authorization_path.write_text(
        json.dumps({
            "schema": subject.AUTHORIZATION_SCHEMA,
            "status": "authorized",
            "experiment_id": subject.EXPERIMENT_ID,
            "freeze_sha256": freeze_sha,
            "permissions": {
                "data_read": True,
                "fit": False,
                "tune_inference": False,
                "compare_inference": True,
                "u512_scoring": False,
                "confirm_scoring": False,
                "submission": False,
                "commit": False,
                "push": False,
            },
            "training_device": "GPU",
            "research_inference_device": "GPU",
            "output_root": "artifacts/runs/research_v2/T06/test-continuation-output",
            "scratch_root": "artifacts/scratch/research_v2/T06/test-continuation-scratch",
        }),
        encoding="utf-8",
    )
    original_read_json = subject._read_json
    review_path = (ROOT / freeze["leakage_review"]["path"]).resolve()

    def pass_only_the_bound_review(path):
        resolved = Path(path).resolve()
        if resolved == freeze_path.resolve():
            return freeze
        if resolved == review_path:
            return {"verdict": "PASS", "freeze_sha256": freeze_sha}
        return original_read_json(path)

    monkeypatch.setattr(subject, "_read_json", pass_only_the_bound_review)

    with pytest.raises(PermissionError, match="continuation.*Compare|Compare.*continuation"):
        subject.validate_run_authority(ROOT, freeze_path, authorization_path, "evaluate")

    freeze["fit_artifact_resume"]["allowed_next_stage"] = (
        "Compare256 GPU inference only"
    )
    authority = subject.validate_run_authority(
        ROOT, freeze_path, authorization_path, "evaluate",
    )
    assert authority["authorization"]["permissions"]["compare_inference"] is True
    assert authority["freeze"]["fit_artifact_resume"]["retraining_allowed"] is False


def test_blocked_compare_persists_append_only_preflight_before_artifacts(monkeypatch, tmp_path):
    freeze = json.loads(
        (ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v5.freeze.json")
        .read_text(encoding="utf-8")
    )
    projection = resource_projection(CANDIDATE_LAYOUT)
    capability = {
        "index": freeze["device"]["index"],
        "name": freeze["device"]["name"],
        "driver_version": freeze["device"]["driver_version"],
        "compute_capability": freeze["device"]["compute_capability"],
        "memory_total_bytes": freeze["device"]["observed_total_vram_bytes"],
        "memory_free_bytes": projection["estimated_vram_bytes"] - 1,
        "python_version": freeze["runtime"]["python"],
        "numpy_version": freeze["runtime"]["numpy"],
        "pyarrow_version": freeze["runtime"]["pyarrow"],
        "catboost_version": freeze["runtime"]["catboost"],
        "catboost_binary_sha256": freeze["runtime"]["catboost_binary_sha256"],
        "dtype": freeze["device"]["dtype"],
    }
    monkeypatch.setattr(subject, "gpu_capability", lambda: capability)
    resource_calls = []

    def sufficient_cpu_resources(_root):
        resource_calls.append(True)
        return {
            "logical_cpu": 20,
            "ram_available_bytes": projection["estimated_ram_bytes"] + 1,
            "disk_free_bytes": projection["peak_scratch_bytes"] + 1,
        }

    monkeypatch.setattr(subject, "live_resources", sufficient_cpu_resources)
    monkeypatch.setattr(
        subject,
        "_read_json",
        lambda _path: (_ for _ in ()).throw(
            AssertionError("evaluate must run resource admission before artifact access")
        ),
    )
    output_root = tmp_path / "output"
    output_root.mkdir()
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "output_root": output_root,
    }

    for _attempt in range(2):
        with pytest.raises(RuntimeError, match="READY_GPU_STAGE_BLOCKED:vram"):
            subject.evaluate_stage(authority)
    assert resource_calls == [True, True]
    first = output_root / "compare_preflight.json"
    second = output_root / "compare_preflight.resume1.json"
    first_bytes = first.read_bytes()
    first_evidence = json.loads(first_bytes)
    second_evidence = json.loads(second.read_text(encoding="utf-8"))
    assert first.read_bytes() == first_bytes
    for evidence in (first_evidence, second_evidence):
        assert evidence["stage"] == "compare"
        assert evidence["layout"] == CANDIDATE_LAYOUT
        assert evidence["admitted"] is False
        assert evidence["blockers"] == ["vram"]
        assert evidence["freeze_sha256"] == "frozen"
        assert evidence["authorization_sha256"] == "authorized"
        assert evidence["cpu_fallback"] is False


def test_admission_reports_explicit_stage_layout_and_full_evidence(monkeypatch):
    freeze = json.loads(
        (ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v6.freeze.json")
        .read_text(encoding="utf-8")
    )
    projection = resource_projection(CANDIDATE_LAYOUT)
    capability = {
        "index": freeze["device"]["index"],
        "name": freeze["device"]["name"],
        "driver_version": freeze["device"]["driver_version"],
        "compute_capability": freeze["device"]["compute_capability"],
        "memory_total_bytes": freeze["device"]["observed_total_vram_bytes"],
        "memory_free_bytes": projection["estimated_vram_bytes"] + 1,
        "python_version": freeze["runtime"]["python"],
        "numpy_version": freeze["runtime"]["numpy"],
        "pyarrow_version": freeze["runtime"]["pyarrow"],
        "catboost_version": freeze["runtime"]["catboost"],
        "catboost_binary_sha256": freeze["runtime"]["catboost_binary_sha256"],
        "dtype": freeze["device"]["dtype"],
    }
    monkeypatch.setattr(subject, "gpu_capability", lambda: capability)
    monkeypatch.setattr(subject, "live_resources", lambda _root: {
        "logical_cpu": 20,
        "ram_available_bytes": projection["estimated_ram_bytes"] + 1,
        "disk_free_bytes": projection["peak_scratch_bytes"] + 1,
    })
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "config": {"resources": {"preparation_cpu_threads": 4}},
    }

    result = subject.admit_training_stage(authority, CANDIDATE_LAYOUT, stage="tune")
    assert result["stage"] == "tune"
    assert result["layout"] == CANDIDATE_LAYOUT
    assert result["request"] == projection
    assert result["telemetry"]["logical_cpu"] == 20
    assert result["gpu"]["name"] == freeze["device"]["name"]
    assert result["blockers"] == []
    assert result["admitted"] is True
    assert result["cpu_fallback"] is False


def test_fit_rechecks_resources_and_persists_evidence_before_tune(monkeypatch, tmp_path):
    admission_calls = []
    output_root = tmp_path / "output"

    def record_admission(_authority, layout, *, stage="fit"):
        admission_calls.append((layout, stage))
        return {
            "schema": "alpha_connectome_t06_catboost_gpu_preflight_v1",
            "stage": stage,
            "layout": layout,
            "request": {"layout": layout},
            "telemetry": {"logical_cpu": 20},
            "gpu": {"name": "frozen-gpu"},
            "admitted": True,
            "blockers": [],
            "cpu_fallback": False,
        }

    monkeypatch.setattr(subject, "admit_training_stage", record_admission)
    monkeypatch.setattr(subject, "T05SequenceStore", lambda _authority: object())
    monkeypatch.setattr(subject, "ReusableIndexBundle", lambda _authority: object())
    monkeypatch.setattr(subject, "T06FeatureStore", lambda *_args: object())

    def fake_fit_layout(authority, _store, layout):
        subject.admit_training_stage(authority, layout, stage="fit")
        return {"layout": layout}

    monkeypatch.setattr(subject, "_fit_layout", fake_fit_layout)

    class TuneBoundaryReached(Exception):
        pass

    def stop_at_model_load(_authority, _layout):
        assert admission_calls == [
            (CANDIDATE_LAYOUT, "fit"),
            (CONTROL_LAYOUT, "fit"),
            (CANDIDATE_LAYOUT, "fit"),
            (CANDIDATE_LAYOUT, "tune"),
        ]
        evidence = json.loads((output_root / "tune_preflight.json").read_text(encoding="utf-8"))
        assert evidence["stage"] == "tune"
        assert evidence["layout"] == CANDIDATE_LAYOUT
        assert evidence["freeze_sha256"] == "frozen"
        assert evidence["telemetry"] == {"logical_cpu": 20}
        assert evidence["gpu"] == {"name": "frozen-gpu"}
        assert evidence["cpu_fallback"] is False
        raise TuneBoundaryReached

    monkeypatch.setattr(subject, "_load_pair", stop_at_model_load)
    authority = {
        "root": ROOT,
        "freeze": {},
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "config_path": CONFIG_PATH,
        "split_path": subject.SPLIT_PATH,
        "output_root": output_root,
        "scratch_root": tmp_path / "scratch",
    }

    with pytest.raises(TuneBoundaryReached):
        subject.fit_stage(authority)


def test_blocked_tune_persists_preflight_before_model_io(monkeypatch, tmp_path):
    freeze = json.loads(
        (ROOT / "configs/exact_u512_transaction_coordinator_20261106/t06.catboost_gpu.v7.freeze.json")
        .read_text(encoding="utf-8")
    )
    projection = resource_projection(CANDIDATE_LAYOUT)
    capability_calls = []

    def staged_capability():
        capability_calls.append(True)
        return {
            "index": freeze["device"]["index"],
            "name": freeze["device"]["name"],
            "driver_version": freeze["device"]["driver_version"],
            "compute_capability": freeze["device"]["compute_capability"],
            "memory_total_bytes": freeze["device"]["observed_total_vram_bytes"],
            "memory_free_bytes": (
                projection["estimated_vram_bytes"] + 1
                if len(capability_calls) < 4
                else projection["estimated_vram_bytes"] - 1
            ),
            "python_version": freeze["runtime"]["python"],
            "numpy_version": freeze["runtime"]["numpy"],
            "pyarrow_version": freeze["runtime"]["pyarrow"],
            "catboost_version": freeze["runtime"]["catboost"],
            "catboost_binary_sha256": freeze["runtime"]["catboost_binary_sha256"],
            "dtype": freeze["device"]["dtype"],
        }

    monkeypatch.setattr(subject, "gpu_capability", staged_capability)
    monkeypatch.setattr(subject, "live_resources", lambda _root: {
        "logical_cpu": 20,
        "ram_available_bytes": projection["estimated_ram_bytes"] + 1,
        "disk_free_bytes": projection["peak_scratch_bytes"] + 1,
    })
    monkeypatch.setattr(subject, "T05SequenceStore", lambda _authority: object())
    monkeypatch.setattr(subject, "ReusableIndexBundle", lambda _authority: object())
    monkeypatch.setattr(subject, "T06FeatureStore", lambda *_args: object())

    def fake_fit_layout(authority, _store, layout):
        subject.admit_training_stage(authority, layout, stage="fit")
        return {"layout": layout}

    monkeypatch.setattr(subject, "_fit_layout", fake_fit_layout)
    monkeypatch.setattr(
        subject,
        "_load_pair",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("blocked Tune must not load models")
        ),
    )
    output_root = tmp_path / "output"
    authority = {
        "root": ROOT,
        "freeze": freeze,
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "config_path": CONFIG_PATH,
        "split_path": subject.SPLIT_PATH,
        "output_root": output_root,
        "scratch_root": tmp_path / "scratch",
    }

    with pytest.raises(RuntimeError, match="READY_GPU_STAGE_BLOCKED:vram"):
        subject.fit_stage(authority)
    evidence = json.loads((output_root / "tune_preflight.json").read_text(encoding="utf-8"))
    assert evidence["stage"] == "tune"
    assert evidence["layout"] == CANDIDATE_LAYOUT
    assert evidence["admitted"] is False
    assert evidence["blockers"] == ["vram"]
    assert evidence["freeze_sha256"] == "frozen"
    assert evidence["authorization_sha256"] == "authorized"
    assert evidence["cpu_fallback"] is False


def _fit_resume_preflight(*, freeze_sha="frozen", authorization_sha="authorized"):
    return {
        "schema": "alpha_connectome_t06_catboost_gpu_preflight_v1",
        "stage": "fit",
        "layout": CANDIDATE_LAYOUT,
        "request": {"layout": CANDIDATE_LAYOUT},
        "telemetry": {"logical_cpu": 20},
        "gpu": {"name": "frozen-gpu"},
        "admitted": False,
        "blockers": ["vram"],
        "cpu_fallback": False,
        "freeze_sha256": freeze_sha,
        "authorization_sha256": authorization_sha,
    }


def _install_fit_resume_boundary(monkeypatch):
    monkeypatch.setattr(
        subject,
        "admit_training_stage",
        lambda _authority, layout, *, stage="fit": {
            "schema": "alpha_connectome_t06_catboost_gpu_preflight_v1",
            "stage": stage,
            "layout": layout,
            "request": {"layout": layout},
            "telemetry": {"logical_cpu": 20},
            "gpu": {"name": "frozen-gpu"},
            "admitted": True,
            "blockers": [],
            "cpu_fallback": False,
        },
    )

    class DataBoundaryReached(Exception):
        pass

    monkeypatch.setattr(
        subject,
        "T05SequenceStore",
        lambda _authority: (_ for _ in ()).throw(DataBoundaryReached),
    )
    return DataBoundaryReached


@pytest.mark.parametrize(
    ("case", "mutate"),
    (
        ("foreign-freeze", lambda evidence: evidence.update(freeze_sha256="foreign")),
        (
            "foreign-authorization",
            lambda evidence: evidence.update(authorization_sha256="foreign"),
        ),
        ("wrong-schema", lambda evidence: evidence.update(schema="foreign_schema")),
        ("wrong-stage", lambda evidence: evidence.update(stage="compare")),
        ("wrong-layout", lambda evidence: evidence.update(layout=CONTROL_LAYOUT)),
        ("admitted", lambda evidence: evidence.update(admitted=True)),
        ("empty-blockers", lambda evidence: evidence.update(blockers=[])),
        ("cpu-fallback", lambda evidence: evidence.update(cpu_fallback=True)),
        ("malformed-filename", lambda _evidence: None),
        ("empty-root", lambda _evidence: None),
        ("symlink", lambda _evidence: None),
    ),
)
def test_fit_resume_rejects_untrusted_preflight_before_binding_or_data(
    monkeypatch, tmp_path, case, mutate,
):
    DataBoundaryReached = _install_fit_resume_boundary(monkeypatch)
    output_root = tmp_path / "output"
    output_root.mkdir()
    evidence = _fit_resume_preflight()
    mutate(evidence)
    if case not in {"empty-root", "malformed-filename"}:
        (output_root / "fit_preflight.json").write_text(
            json.dumps(evidence), encoding="utf-8",
        )
    elif case == "malformed-filename":
        (output_root / "fit_preflight.resumeX.json").write_text(
            json.dumps(evidence), encoding="utf-8",
        )
    if case == "symlink":
        original_is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path,
            "is_symlink",
            lambda path: path.name == "fit_preflight.json" or original_is_symlink(path),
        )
    authority = {
        "root": ROOT,
        "freeze": {},
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "config_path": CONFIG_PATH,
        "split_path": subject.SPLIT_PATH,
        "output_root": output_root,
        "scratch_root": tmp_path / "scratch",
    }

    with pytest.raises(PermissionError, match="resume binding"):
        subject.fit_stage(authority)
    assert not (output_root / "binding.json").exists()
    assert not authority["scratch_root"].exists()


def test_fit_resume_accepts_only_contiguous_sha_bound_blocked_preflight_ledger(
    monkeypatch, tmp_path,
):
    DataBoundaryReached = _install_fit_resume_boundary(monkeypatch)
    output_root = tmp_path / "output"
    output_root.mkdir()
    for name in (
        "fit_preflight.json",
        "fit_preflight.resume1.json",
        "fit_preflight.resume2.json",
    ):
        (output_root / name).write_text(
            json.dumps(_fit_resume_preflight()), encoding="utf-8",
        )
    authority = {
        "root": ROOT,
        "freeze": {},
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "config_path": CONFIG_PATH,
        "split_path": subject.SPLIT_PATH,
        "output_root": output_root,
        "scratch_root": tmp_path / "scratch",
    }

    with pytest.raises(DataBoundaryReached):
        subject.fit_stage(authority)
    binding = json.loads((output_root / "binding.json").read_text(encoding="utf-8"))
    assert binding["freeze_sha256"] == "frozen"
    assert binding["authorization_sha256"] == "authorized"
    assert (output_root / "fit_preflight.resume3.json").exists()


def test_score_role_maps_metric_wp_to_wp_mean():
    targets = np.asarray(
        [[-1.0, -0.5], [0.5, 0.75], [1.5, 1.25]], dtype=np.float32,
    )
    predictions = targets.copy()

    class Store:
        def iter_sequences(self, role, layout):
            assert role == "tune"
            assert layout == CONTROL_LAYOUT
            yield 1, np.zeros((3, 448), dtype=np.float32), targets, np.ones(3, dtype=bool)

    class Pair:
        layout = CONTROL_LAYOUT

        @staticmethod
        def predict(values):
            assert values.shape == (3, 448)
            return predictions

    result = subject._score_role(Store(), Pair(), "tune")
    assert result["wp_t0"] == pytest.approx(1.0)
    assert result["wp_t1"] == pytest.approx(1.0)
    assert result["wp_mean"] == pytest.approx(1.0)


def test_fit_resume_accepts_empty_scratch_scaffolding_before_data(monkeypatch, tmp_path):
    DataBoundaryReached = _install_fit_resume_boundary(monkeypatch)
    scratch_root = tmp_path / "scratch"
    (scratch_root / "fit").mkdir(parents=True)
    authority = {
        "root": ROOT,
        "freeze": {},
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "config_path": CONFIG_PATH,
        "split_path": subject.SPLIT_PATH,
        "output_root": tmp_path / "output",
        "scratch_root": scratch_root,
    }

    with pytest.raises(DataBoundaryReached):
        subject.fit_stage(authority)


def test_continuation_only_freeze_blocks_missing_model_before_materialize(
    monkeypatch, tmp_path,
):
    import tomllib

    monkeypatch.setattr(subject, "_admit_and_persist", lambda *_args, **_kwargs: {})

    class RetrainBranchReached(Exception):
        pass

    monkeypatch.setattr(
        subject,
        "_materialize",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RetrainBranchReached),
    )

    class Store:
        @staticmethod
        def ids(role):
            assert role == "fit"
            return ()

    authority = {
        "root": ROOT,
        "freeze": {
            "fit_artifact_resume": {
                "status": "reuse_completed_fit_no_retrain",
                "source_freeze_sha256": "source-freeze",
                "source_authorization_sha256": "source-authorization",
                "artifacts_sha256": {"models/X1/model.json": "0" * 64},
                "retraining_allowed": False,
            },
        },
        "freeze_sha256": "continuation-freeze",
        "authorization_sha256": "continuation-authorization",
        "config": tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8")),
        "output_root": tmp_path / "output",
        "scratch_root": tmp_path / "scratch",
    }

    with pytest.raises(PermissionError, match="retrain"):
        subject._fit_layout(authority, Store(), CONTROL_LAYOUT)


def test_evaluate_persists_compare_preflight_before_artifact_access(monkeypatch, tmp_path):
    output_root = tmp_path / "output"
    output_root.mkdir()
    admission_calls = []

    def record_admission(_authority, layout, *, stage="fit"):
        admission_calls.append((layout, stage))
        return {
            "schema": "alpha_connectome_t06_catboost_gpu_preflight_v1",
            "stage": stage,
            "layout": layout,
            "request": {"layout": layout},
            "telemetry": {"logical_cpu": 20},
            "gpu": {"name": "frozen-gpu"},
            "admitted": True,
            "blockers": [],
            "cpu_fallback": False,
        }

    monkeypatch.setattr(subject, "admit_training_stage", record_admission)

    class CompareBoundaryReached(Exception):
        pass

    def stop_at_artifact_read(_path):
        assert admission_calls == [(CANDIDATE_LAYOUT, "compare")]
        evidence = json.loads((output_root / "compare_preflight.json").read_text(encoding="utf-8"))
        assert evidence["stage"] == "compare"
        assert evidence["layout"] == CANDIDATE_LAYOUT
        assert evidence["freeze_sha256"] == "frozen"
        assert evidence["telemetry"] == {"logical_cpu": 20}
        assert evidence["gpu"] == {"name": "frozen-gpu"}
        assert evidence["cpu_fallback"] is False
        raise CompareBoundaryReached

    monkeypatch.setattr(subject, "_read_json", stop_at_artifact_read)
    authority = {
        "root": ROOT,
        "freeze": {},
        "freeze_sha256": "frozen",
        "authorization_sha256": "authorized",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "output_root": output_root,
    }

    with pytest.raises(CompareBoundaryReached):
        subject.evaluate_stage(authority)


def test_compare_accepts_exact_sha_bound_predecessor_fit_seal(monkeypatch, tmp_path):
    output_root = tmp_path / "output"
    output_root.mkdir()
    seal_path = output_root / "fit_seal.json"
    seal_path.write_text(
        json.dumps({
            "status": "fit_complete_compare_closed",
            "training_device": "GPU",
            "research_inference_device": "GPU",
            "freeze_sha256": "source-tune-freeze",
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(subject, "_admit_and_persist", lambda *_args, **_kwargs: {})

    class CompareDataBoundaryReached(Exception):
        pass

    monkeypatch.setattr(
        subject,
        "T05SequenceStore",
        lambda _authority: (_ for _ in ()).throw(CompareDataBoundaryReached),
    )
    authority = {
        "root": ROOT,
        "freeze": {
            "compare_source": {
                "fit_seal_freeze_sha256": "source-tune-freeze",
                "fit_seal_sha256": subject.file_hash(seal_path),
            },
        },
        "freeze_sha256": "compare-freeze",
        "authorization_sha256": "compare-authorization",
        "config": {"resources": {"preparation_cpu_threads": 4}},
        "output_root": output_root,
    }

    with pytest.raises(CompareDataBoundaryReached):
        subject.evaluate_stage(authority)


def test_compare_completion_seals_predeclared_diversity_gate(tmp_path):
    output_root = tmp_path / "output"
    output_root.mkdir()
    summary_path = output_root / "compare256_summary.json"
    summary_path.write_text(
        json.dumps({
            "status": "compare_complete_u512_closed",
            "delta": {"t0": 0.0026, "t1": -0.00245, "mean": 0.00007},
            "gate": {"primary_passed": False},
            "u512_opened": False,
            "freeze_sha256": "source-compare-freeze",
        }),
        encoding="utf-8",
    )
    source_sha = subject.file_hash(summary_path)
    primary_seal_path = output_root / "compare256_primary_gate_seal.json"
    primary_seal_path.write_text(
        json.dumps({
            "schema": "alpha_connectome_t06_catboost_gpu_compare_primary_gate_seal_v1",
            "status": "primary_gate_failed_diversity_not_evaluated_u512_closed",
            "source_summary_sha256": source_sha,
            "u512_opened": False,
        }),
        encoding="utf-8",
    )
    diversity_path = output_root / "compare256_diversity.json"
    diversity_path.write_text(
        json.dumps({
            "schema": "alpha_connectome_t06_catboost_gpu_compare_diversity_v1",
            "status": "compare_diversity_complete_u512_closed",
            "diversity": {"mean_weighted_error_correlation": 0.95},
            "source_summary_sha256": source_sha,
            "prediction_device": "GPU",
            "u512_opened": False,
            "freeze_sha256": "completion-freeze",
        }),
        encoding="utf-8",
    )
    authority = {
        "freeze": {
            "compare_completion": {
                "source_summary_sha256": source_sha,
                "source_freeze_sha256": "source-compare-freeze",
                "primary_gate_seal_sha256": subject.file_hash(primary_seal_path),
                "resume_diversity_sha256": subject.file_hash(diversity_path),
                "diversity_gate": {
                    "mean_delta_min": -0.001,
                    "target_delta_min": -0.003,
                    "mean_weighted_error_correlation_max_exclusive": 0.98,
                },
            },
        },
        "freeze_sha256": "completion-freeze",
        "output_root": output_root,
    }

    gate = subject._complete_compare_gate(authority, summary_path)
    assert gate["status"] == "compare_gate_positive_u512_closed"
    assert gate["primary_passed"] is False
    assert gate["diversity_only_passed"] is True
    assert gate["u512_opened"] is False


@pytest.mark.skipif(os.name != "nt", reason="Windows import-order contract")
def test_read_only_import_does_not_load_pyarrow_or_start_training():
    code = r'''
import json
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from alpha_connectome import research_t06_catboost_gpu as subject
assert "pyarrow" not in sys.modules
result = subject.validate_candidate(Path(sys.argv[2]))
assert result["external_data_read"] is False
assert result["fit_started"] is False
print(json.dumps({"status": result["status"], "device": result["training_device"]}))
'''
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code, str(ROOT / "src"), str(ROOT)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert json.loads(completed.stdout) == {
        "status": "prepared_hold_run_permission",
        "device": "GPU",
    }

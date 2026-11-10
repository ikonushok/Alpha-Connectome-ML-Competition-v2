from pathlib import Path

import pytest

from alpha_connectome.research_queue_v3 import (
    CleanupManifest,
    ResourceVector,
    StageRequest,
    cleanup_required,
    disk_free_bytes,
    load_json,
    plan_admissions,
    validate_cleanup_manifest,
    validate_queue_policy,
    validate_task_specs,
)


ROOT = Path(__file__).resolve().parents[1]


def stage(task, name, resources, *, priority=1, rank=1, ready=0.0,
          dependencies=(), permission=None, grows_disk=False, cleanup=False,
          produces_scratch=False):
    return StageRequest(
        task_id=task,
        stage_id=name,
        resources=resources,
        priority=priority,
        first_signal_rank=rank,
        ready_since=ready,
        dependencies=tuple(dependencies),
        permission=permission,
        grows_disk=grows_disk,
        cleanup=cleanup,
        produces_scratch=produces_scratch,
    )


def test_checked_in_specs_and_disabled_policy_are_valid():
    queue = load_json(ROOT / "configs/research_v2_work_conserving_queue_v3.json")
    specs = load_json(ROOT / "configs/research_v2_t00_t06.spec.json")
    validate_queue_policy(queue)
    validate_task_specs(specs)
    assert queue["execution_enabled"] is False
    assert specs["execution_enabled"] is False
    assert queue["compute_device_policy"]["training_device"] == "gpu_only"
    assert queue["compute_device_policy"]["cpu_model_fit_forbidden"] is True
    assert queue["compute_device_policy"]["research_inference_device"] == "gpu"
    assert specs["shared_contracts"]["cpu_inference_scope"] == "submission_runtime_timing_and_parity_only"
    fit_stages = [
        stage
        for task in specs["tasks"]
        for stage in task["stages"]
        if stage["id"].startswith("fit_")
    ]
    assert fit_stages
    assert {stage["resource_class"] for stage in fit_stages} == {"gpu_fit"}


def test_unfittable_queue_head_does_not_block_smaller_ready_work():
    oversized = stage("T00", "large", ResourceVector(cpu_threads=9), priority=0)
    small = stage("T01", "small", ResourceVector(cpu_threads=2), priority=1)
    plan = plan_admissions(
        [oversized, small],
        capacity=ResourceVector(cpu_threads=8, ram_bytes=16, vram_bytes=8,
                                disk_bytes=100, io_slots=2),
    )
    assert [item.key for item in plan.selected] == ["T01.small"]
    assert [item.key for item in plan.ready_unselected] == ["T00.large"]


def test_gpu_and_cpu_stages_are_admitted_together_when_live_capacity_fits():
    gpu = stage("T04", "gpu", ResourceVector(cpu_threads=2, ram_bytes=4, vram_bytes=6))
    cpu = stage("T05", "cpu", ResourceVector(cpu_threads=4, ram_bytes=6))
    light = stage("T02", "light", ResourceVector(cpu_threads=1, ram_bytes=1), priority=0)
    plan = plan_admissions(
        [gpu, cpu, light],
        capacity=ResourceVector(cpu_threads=8, ram_bytes=16, vram_bytes=8,
                                disk_bytes=100, io_slots=2),
    )
    assert {item.key for item in plan.selected} == {"T02.light", "T04.gpu", "T05.cpu"}
    assert plan.available_after.cpu_threads == 1
    assert plan.available_after.vram_bytes == 2


def test_active_stage_blocks_only_its_task_and_charges_actual_stage_resources():
    active = stage("T03", "fit", ResourceVector(cpu_threads=3, ram_bytes=5))
    same_task = stage("T03", "seal", ResourceVector(cpu_threads=1, ram_bytes=1))
    other = stage("T00", "report", ResourceVector(cpu_threads=2, ram_bytes=2))
    plan = plan_admissions(
        [same_task, other],
        active=[active],
        capacity=ResourceVector(cpu_threads=8, ram_bytes=12, vram_bytes=0,
                                disk_bytes=100, io_slots=1),
    )
    assert [item.key for item in plan.selected] == ["T00.report"]
    assert ("T03.seal", "task_already_active") in plan.blocked
    assert plan.available_after.cpu_threads == 3


def test_dependencies_and_permissions_do_not_reserve_resources():
    waiting = stage("T01", "legacy", ResourceVector(cpu_threads=6), priority=0,
                    dependencies=("T00.bind",), permission="legacy_project_read")
    ready = stage("T02", "lattice", ResourceVector(cpu_threads=3), priority=1)
    plan = plan_admissions(
        [waiting, ready],
        completed=(),
        permissions=(),
        capacity=ResourceVector(cpu_threads=4, ram_bytes=8, vram_bytes=0,
                                disk_bytes=100, io_slots=1),
    )
    assert [item.key for item in plan.selected] == ["T02.lattice"]
    assert ("T01.legacy", "permission_missing") in plan.blocked


def test_disk_growth_is_blocked_below_floor_but_cleanup_backfills():
    grow = stage("T05", "spool", ResourceVector(cpu_threads=2, ram_bytes=2,
                                                 disk_bytes=35, io_slots=1),
                 priority=0, grows_disk=True)
    cleanup = stage("T02", "cleanup", ResourceVector(cpu_threads=1, io_slots=1),
                    priority=2, cleanup=True)
    plan = plan_admissions(
        [grow, cleanup],
        capacity=ResourceVector(cpu_threads=4, ram_bytes=8, vram_bytes=0,
                                disk_bytes=50, io_slots=1),
        minimum_free_disk_bytes=20,
    )
    assert [item.key for item in plan.selected] == ["T02.cleanup"]
    assert [item.key for item in plan.ready_unselected] == ["T05.spool"]


def test_one_stage_per_task_is_selected_even_when_two_are_ready():
    first = stage("T00", "one", ResourceVector(cpu_threads=1), priority=0)
    second = stage("T00", "two", ResourceVector(cpu_threads=1), priority=1)
    plan = plan_admissions(
        [first, second],
        capacity=ResourceVector(cpu_threads=4, ram_bytes=4, vram_bytes=0,
                                disk_bytes=50, io_slots=1),
    )
    assert [item.key for item in plan.selected] == ["T00.one"]
    assert [item.key for item in plan.ready_unselected] == ["T00.two"]


def test_cleanup_manifest_accepts_only_explicit_owned_scratch_children(tmp_path):
    manifest = CleanupManifest(
        task_id="T00",
        scratch_root=Path("artifacts/scratch/research_v2/T00"),
        delete_paths=(Path("cache"), Path("spool/part.bin")),
        protected_paths=(Path("artifacts/runs/research_v2/T00"),),
    )
    paths = validate_cleanup_manifest(manifest, workspace_root=tmp_path)
    scratch = (tmp_path / manifest.scratch_root).resolve()
    assert paths == (scratch / "cache", scratch / "spool/part.bin")


def test_cleanup_manifest_rejects_escape_glob_and_live_consumers(tmp_path):
    common = dict(task_id="T00", scratch_root=Path("artifacts/scratch/research_v2/T00"))
    with pytest.raises(PermissionError, match="explicit scratch child"):
        validate_cleanup_manifest(
            CleanupManifest(**common, delete_paths=(Path("../T01"),)),
            workspace_root=tmp_path,
        )
    with pytest.raises(PermissionError, match="globs"):
        validate_cleanup_manifest(
            CleanupManifest(**common, delete_paths=(Path("cache/*"),)),
            workspace_root=tmp_path,
        )
    with pytest.raises(PermissionError, match="consumers"):
        validate_cleanup_manifest(
            CleanupManifest(**common, delete_paths=(Path("cache"),), consumer_count=1),
            workspace_root=tmp_path,
        )


def test_enabled_policy_requires_a_frozen_positive_disk_floor():
    policy = dict(load_json(ROOT / "configs/research_v2_work_conserving_queue_v3.json"))
    policy["execution_enabled"] = True
    with pytest.raises(ValueError, match="disk floor"):
        validate_queue_policy(policy)


def test_scratch_producing_stage_requires_cleanup_and_disk_probe_is_read_only(tmp_path):
    scratch_stage = stage(
        "T05",
        "fit",
        ResourceVector(cpu_threads=1),
        produces_scratch=True,
    )
    cleanup_stage = stage(
        "T05",
        "cleanup",
        ResourceVector(cpu_threads=1),
        cleanup=True,
    )
    assert cleanup_required(scratch_stage) is True
    assert cleanup_required(cleanup_stage) is False
    assert disk_free_bytes(tmp_path) > 0

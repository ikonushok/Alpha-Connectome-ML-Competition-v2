"""Pure planning primitives for the research-v2 work-conserving queue.

This module does not launch processes, read competition data, acquire a GPU or
delete files.  A future authorized coordinator may use :func:`plan_admissions`
to decide which already-frozen stages fit the live host inventory, then map the
selected stages to the existing fail-closed resource lease implementation.

Only resources of the current stage are considered.  A task never reserves a
future stage, and an unfittable high-priority stage does not block smaller READY
work.  Cleanup paths are validated here, but deletion belongs to a separately
authorized owner-specific cleanup runner.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
from typing import Iterable, Mapping, Sequence


QUEUE_SCHEMA = "alpha_connectome_work_conserving_queue_v3"
SPEC_SCHEMA = "alpha_connectome_research_v2_specs_v1"
TASK_IDS = tuple(f"T{i:02d}" for i in range(7))
_RESOURCE_FIELDS = ("cpu_threads", "ram_bytes", "vram_bytes", "disk_bytes", "io_slots")
_GLOB_CHARS = frozenset("*?[]")


@dataclass(frozen=True)
class ResourceVector:
    """A numeric request or capacity for one stage."""

    cpu_threads: int = 0
    ram_bytes: int = 0
    vram_bytes: int = 0
    disk_bytes: int = 0
    io_slots: int = 0

    def __post_init__(self) -> None:
        for field in _RESOURCE_FIELDS:
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a non-negative int")

    def fits(self, available: "ResourceVector") -> bool:
        return all(getattr(self, field) <= getattr(available, field) for field in _RESOURCE_FIELDS)

    def add(self, other: "ResourceVector") -> "ResourceVector":
        return ResourceVector(**{
            field: getattr(self, field) + getattr(other, field) for field in _RESOURCE_FIELDS
        })

    def subtract(self, other: "ResourceVector", *, floor_zero: bool = False) -> "ResourceVector":
        values = {field: getattr(self, field) - getattr(other, field) for field in _RESOURCE_FIELDS}
        if floor_zero:
            values = {field: max(0, value) for field, value in values.items()}
        elif any(value < 0 for value in values.values()):
            raise ValueError("resource subtraction would become negative")
        return ResourceVector(**values)


@dataclass(frozen=True)
class StageRequest:
    """One frozen READY stage; lower priority/rank values run first."""

    task_id: str
    stage_id: str
    resources: ResourceVector
    priority: int
    first_signal_rank: int
    ready_since: float
    dependencies: tuple[str, ...] = ()
    permission: str | None = None
    grows_disk: bool = False
    cleanup: bool = False
    produces_scratch: bool = False

    def __post_init__(self) -> None:
        if not self.task_id or not self.stage_id or "." in self.task_id or "." in self.stage_id:
            raise ValueError("task_id and stage_id must be non-empty atomic identifiers")
        if type(self.priority) is not int or self.priority < 0:
            raise ValueError("priority must be a non-negative int")
        if type(self.first_signal_rank) is not int or self.first_signal_rank < 0:
            raise ValueError("first_signal_rank must be a non-negative int")
        if not isinstance(self.ready_since, (int, float)) or not math.isfinite(self.ready_since):
            raise ValueError("ready_since must be finite")
        if self.permission is not None and not self.permission:
            raise ValueError("permission must be a non-empty string or None")
        if len(set(self.dependencies)) != len(self.dependencies):
            raise ValueError("stage dependencies must be unique")
        if self.key in self.dependencies:
            raise ValueError("a stage cannot depend on itself")
        if self.cleanup and self.grows_disk:
            raise ValueError("cleanup cannot be marked as disk-growing")
        if self.resources.disk_bytes and not self.grows_disk:
            raise ValueError("a stage requesting disk growth must set grows_disk")

    @property
    def key(self) -> str:
        return f"{self.task_id}.{self.stage_id}"


@dataclass(frozen=True)
class AdmissionPlan:
    """Selected concurrent stages plus transparent non-admission reasons."""

    selected: tuple[StageRequest, ...]
    ready_unselected: tuple[StageRequest, ...]
    blocked: tuple[tuple[str, str], ...]
    available_after: ResourceVector


def _resource_sum(stages: Iterable[StageRequest]) -> ResourceVector:
    result = ResourceVector()
    for stage in stages:
        result = result.add(stage.resources)
    return result


def plan_admissions(
    requests: Sequence[StageRequest],
    *,
    capacity: ResourceVector,
    reserve: ResourceVector = ResourceVector(),
    active: Sequence[StageRequest] = (),
    completed: Iterable[str] = (),
    permissions: Iterable[str] = (),
    minimum_free_disk_bytes: int = 0,
) -> AdmissionPlan:
    """Select every compatible READY stage that fits current free capacity.

    ``capacity`` is the live host-visible inventory before active queue leases;
    foreign processes must already be reflected by the caller's telemetry.
    ``reserve`` protects the host, not a particular task.  The algorithm skips
    an unfittable queue head and keeps looking for safe backfill work.
    """

    if type(minimum_free_disk_bytes) is not int or minimum_free_disk_bytes < 0:
        raise ValueError("minimum_free_disk_bytes must be a non-negative int")
    keys = [request.key for request in requests]
    if len(set(keys)) != len(keys):
        raise ValueError("stage request keys must be unique")
    completed_set = set(completed)
    permission_set = set(permissions)
    active_task_ids = {stage.task_id for stage in active}
    if len(active_task_ids) != len(active):
        raise ValueError("one active stage per task is required")

    committed = reserve.add(_resource_sum(active))
    available = capacity.subtract(committed, floor_zero=True)
    blocked: list[tuple[str, str]] = []
    ready: list[StageRequest] = []
    for request in requests:
        if request.key in completed_set:
            blocked.append((request.key, "already_completed"))
        elif request.task_id in active_task_ids:
            blocked.append((request.key, "task_already_active"))
        elif request.permission is not None and request.permission not in permission_set:
            blocked.append((request.key, "permission_missing"))
        elif not set(request.dependencies).issubset(completed_set):
            blocked.append((request.key, "dependency_missing"))
        else:
            ready.append(request)

    ready.sort(key=lambda item: (
        0 if item.cleanup else 1,
        item.priority,
        item.first_signal_rank,
        item.ready_since,
        item.key,
    ))
    selected: list[StageRequest] = []
    selected_task_ids: set[str] = set()
    ready_unselected: list[StageRequest] = []
    for request in ready:
        if request.task_id in selected_task_ids:
            ready_unselected.append(request)
            continue
        projected_disk = available.disk_bytes - request.resources.disk_bytes
        disk_safe = (not request.grows_disk or projected_disk >= minimum_free_disk_bytes)
        if request.resources.fits(available) and disk_safe:
            selected.append(request)
            selected_task_ids.add(request.task_id)
            available = available.subtract(request.resources)
        else:
            ready_unselected.append(request)

    return AdmissionPlan(
        selected=tuple(selected),
        ready_unselected=tuple(ready_unselected),
        blocked=tuple(sorted(blocked)),
        available_after=available,
    )


@dataclass(frozen=True)
class CleanupManifest:
    """Task-owned cleanup proposal.  Validation never deletes the paths."""

    task_id: str
    scratch_root: Path
    delete_paths: tuple[Path, ...]
    protected_paths: tuple[Path, ...] = ()
    consumer_count: int = 0

    def __post_init__(self) -> None:
        if not self.task_id:
            raise ValueError("cleanup task_id is required")
        if type(self.consumer_count) is not int or self.consumer_count < 0:
            raise ValueError("consumer_count must be a non-negative int")
        if not self.delete_paths:
            raise ValueError("cleanup manifest must name explicit paths")


def _resolve_under(root: Path, value: Path) -> Path:
    return value.resolve() if value.is_absolute() else (root / value).resolve()


def validate_cleanup_manifest(manifest: CleanupManifest, *, workspace_root: Path) -> tuple[Path, ...]:
    """Return resolved safe deletion targets or fail closed.

    Globs, workspace/scratch-root deletion, path escapes, protected ancestors
    and live consumers are rejected.  A future cleanup runner must re-run this
    validation immediately before deletion and write a free-space receipt.
    """

    if manifest.consumer_count:
        raise PermissionError("cleanup is blocked while consumers remain")
    workspace = Path(workspace_root).resolve()
    scratch = _resolve_under(workspace, Path(manifest.scratch_root))
    if scratch == workspace or not scratch.is_relative_to(workspace):
        raise PermissionError("scratch root must be a task-specific workspace child")
    relative_scratch = scratch.relative_to(workspace)
    if len(relative_scratch.parts) < 3:
        raise PermissionError("scratch root is too broad for cleanup")

    protected = tuple(_resolve_under(workspace, Path(path)) for path in manifest.protected_paths)
    resolved: list[Path] = []
    for raw in manifest.delete_paths:
        raw_path = Path(raw)
        if any(character in str(raw_path) for character in _GLOB_CHARS):
            raise PermissionError("cleanup globs are forbidden")
        target = _resolve_under(scratch, raw_path)
        if target == scratch or not target.is_relative_to(scratch):
            raise PermissionError("cleanup target must be an explicit scratch child")
        for keep in protected:
            if target == keep or target.is_relative_to(keep) or keep.is_relative_to(target):
                raise PermissionError("cleanup target overlaps a protected path")
        resolved.append(target)
    if len(set(resolved)) != len(resolved):
        raise ValueError("cleanup targets must be unique")
    return tuple(resolved)


def disk_free_bytes(path: Path) -> int:
    """Read current free disk bytes without changing filesystem state."""

    return int(shutil.disk_usage(Path(path)).free)


def cleanup_required(stage: StageRequest) -> bool:
    return stage.produces_scratch and not stage.cleanup


def load_json(path: Path) -> Mapping:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("top-level JSON object required")
    return value


def validate_queue_policy(value: Mapping) -> None:
    if value.get("schema") != QUEUE_SCHEMA:
        raise ValueError("unsupported queue schema")
    if type(value.get("execution_enabled")) is not bool:
        raise ValueError("execution_enabled must be boolean")
    policy = value.get("policy")
    if not isinstance(policy, dict):
        raise ValueError("queue policy is required")
    required_true = (
        "no_future_stage_reservations",
        "one_active_stage_per_task",
        "backfill_any_ready_stage_that_fits",
        "release_resources_at_durable_checkpoint",
        "yield_gpu_after_gpu_stage",
        "do_not_hold_slot_while_waiting_dependency_or_permission",
    )
    if any(policy.get(key) is not True for key in required_true):
        raise ValueError("queue is not work-conserving")
    if policy.get("allow_exclusive_task_ownership") is not False:
        raise ValueError("exclusive task ownership is forbidden")
    device = value.get("compute_device_policy")
    if not isinstance(device, dict):
        raise ValueError("compute device policy is required")
    if device.get("training_device") != "gpu_only":
        raise ValueError("all model training must use GPU")
    if device.get("cpu_model_fit_forbidden") is not True:
        raise ValueError("CPU model fit must be forbidden")
    if device.get("cpu_training_fallback_forbidden") is not True:
        raise ValueError("CPU training fallback must be forbidden")
    if device.get("research_inference_device") != "gpu":
        raise ValueError("research inference must use GPU")
    if device.get("cpu_inference_scope") != "submission_runtime_timing_and_parity_only":
        raise ValueError("CPU inference scope must be submission timing/parity only")
    disk = value.get("disk_policy")
    if not isinstance(disk, dict) or disk.get("cleanup_after_every_stage_with_scratch") is not True:
        raise ValueError("mandatory scratch cleanup policy is missing")
    if value["execution_enabled"]:
        floor = disk.get("minimum_free_disk_bytes")
        if type(floor) is not int or floor <= 0:
            raise ValueError("enabled queue requires a frozen positive disk floor")
    task_spec = Path(str(value.get("task_spec", "")))
    if task_spec.is_absolute() or ".." in task_spec.parts or not task_spec.parts:
        raise ValueError("task_spec must be a repository-relative path")


def validate_task_specs(value: Mapping) -> None:
    if value.get("schema") != SPEC_SCHEMA:
        raise ValueError("unsupported task-spec schema")
    if type(value.get("execution_enabled")) is not bool:
        raise ValueError("execution_enabled must be boolean")
    tasks = value.get("tasks")
    if not isinstance(tasks, list) or tuple(task.get("id") for task in tasks) != TASK_IDS:
        raise ValueError("task specs must contain ordered T00-T06")
    output_roots: set[str] = set()
    scratch_roots: set[str] = set()
    for task in tasks:
        output = Path(str(task.get("output_root", "")))
        scratch = Path(str(task.get("scratch_root", "")))
        if output.is_absolute() or scratch.is_absolute() or ".." in output.parts or ".." in scratch.parts:
            raise ValueError("artifact roots must be repository-relative")
        if output.parts[:3] != ("artifacts", "runs", "research_v2"):
            raise ValueError("unexpected durable output root")
        if scratch.parts[:3] != ("artifacts", "scratch", "research_v2"):
            raise ValueError("unexpected scratch root")
        if str(output) in output_roots or str(scratch) in scratch_roots:
            raise ValueError("task artifact roots must be unique")
        output_roots.add(str(output))
        scratch_roots.add(str(scratch))
        stages = task.get("stages")
        if not isinstance(stages, list) or not stages:
            raise ValueError("every task needs stages")
        stage_ids = [stage.get("id") for stage in stages]
        if any(not stage_id for stage_id in stage_ids) or len(stage_ids) != len(set(stage_ids)):
            raise ValueError("task stage ids must be non-empty and unique")
        if stage_ids[-1] != "cleanup":
            raise ValueError("every task must end with an explicit cleanup stage")
        for stage in stages:
            if str(stage.get("id", "")).startswith("fit_") and stage.get("resource_class") != "gpu_fit":
                raise ValueError("every model fit stage must use gpu_fit")


def load_and_validate(queue_path: Path, spec_path: Path) -> tuple[Mapping, Mapping]:
    queue = load_json(queue_path)
    specs = load_json(spec_path)
    validate_queue_policy(queue)
    validate_task_specs(specs)
    return queue, specs

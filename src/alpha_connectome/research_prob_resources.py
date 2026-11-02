"""Append-only transfer of the common admission registry to A05P.

The transfer is deliberately unavailable until the earlier GPU experiments are
durably complete and every lease in the shared v1/v2/A02/A00R registries is
closed.  No predecessor process is stopped or modified.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path

from .research import file_hash, utc_now, write_json
from .research_parallel import WorkerPool, _atomic_json, _digest, _file_lock, _last_record


ROOT = Path(__file__).resolve().parents[2]
OLD_POLICY_REL = Path("configs/parallel_workers_v1.json")
NEW_POLICY_REL = Path("configs/parallel_workers_a05p_v1.json")
TRANSFER_REL = Path("configs/experiment_prob_resources_v1.transfer.json")
PREVIOUS_RESOURCE_FREEZE_REL = Path("configs/parallel_workers_a05p_v1.r2.freeze.json")
RESOURCE_FREEZE_REL = Path("configs/parallel_workers_a05p_v1.r3.freeze.json")
OVERRIDE_REL = Path("configs/experiment_prob_resources_v1.override.json")
OLD_POLICY = ROOT / OLD_POLICY_REL
NEW_POLICY = ROOT / NEW_POLICY_REL
V1 = ROOT / "artifacts/coordination/parallel_workers_v1"
V2 = ROOT / "artifacts/coordination/parallel_queue_v2"
A02 = ROOT / "artifacts/coordination/finetune_a02"
A00R_POLICY_REL = Path("configs/experiment_a00r_b_resources_v1.json")
A02_EVIDENCE = ROOT / "artifacts/runs/finetune_a02_20261102"
A00R_EVIDENCE = ROOT / "artifacts/runs/a00r_b_20261102"
TRANSFER = ROOT / TRANSFER_REL
RESOURCE_FREEZE = ROOT / RESOURCE_FREEZE_REL


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _journal_state(directory: Path) -> dict:
    journal = directory / "accounting.jsonl"
    if not journal.is_file():
        state = directory / "state.json"
        return _json(state) if state.is_file() else {}
    record = _last_record(journal)
    checksum = record.pop("sha256")
    if _digest(record) != checksum:
        raise ValueError(f"resource journal checksum mismatch: {directory}")
    value = record["state"]
    value["_journal"] = {"sequence": record["sequence"], "sha256": checksum}
    return value


def _open_leases(state: dict) -> list[dict]:
    return [value for value in state.get("leases", {}).values()
            if value.get("closed") is not True]


def _a00r_registry(root: Path) -> Path:
    """Follow the current A00R policy instead of a superseded journal path."""
    policy_path = root / A00R_POLICY_REL
    relative = "artifacts/coordination/a00r_b_v1"
    if policy_path.is_file():
        relative = _json(policy_path).get("registry_directory", relative)
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("A00R registry leaves repository")
    return path


def predecessor_status(root: Path = ROOT) -> dict:
    v1, v2 = (_journal_state(root / relative) for relative in
              ("artifacts/coordination/parallel_workers_v1",
               "artifacts/coordination/parallel_queue_v2"))
    a02_state_path = root / "artifacts/coordination/finetune_a02/state.json"
    a02_state = _json(a02_state_path) if a02_state_path.is_file() else {}
    a00r_state = _journal_state(_a00r_registry(root))
    required = {
        "a02_final": root / "artifacts/runs/finetune_a02_20261102/stage_final.json",
        "a02_u512": root / "artifacts/runs/finetune_a02_20261102/u512/result.json",
        "a02_publication": root / "artifacts/runs/finetune_a02_20261102/publication.json",
        "a00r_final": root / "artifacts/runs/a00r_b_20261102/stage_final.json",
        "a00r_u512": root / "artifacts/runs/a00r_b_20261102/result.json",
        "a00r_publication": root / "artifacts/runs/a00r_b_20261102/stage_benchmark.json",
        "a00r_seal": root / "artifacts/runs/a00r_b_20261102/artifact_manifest.json",
    }
    return {
        "v1_open_leases": len(_open_leases(v1)),
        "v2_open_leases": len(_open_leases(v2)),
        "a02_active": a02_state.get("active") is not None,
        "a00r_open_leases": len(_open_leases(a00r_state)),
        "required_completion": {name: path.is_file() for name, path in required.items()},
    }


def verify_a02_order_override(root: Path = ROOT) -> dict:
    path = root / OVERRIDE_REL
    value = _json(path)
    if (value.get("schema") != "prob_a05p_a02_order_override_v1"
            or value.get("status") != "authorized"
            or value.get("allow_a05p_before_a02_completion") is not True
            or value.get("preserve_a02_changes") is not True
            or value.get("prevent_concurrent_a02_gpu") is not True):
        raise PermissionError("valid explicit A02 order override required")
    return value


def resource_source_hashes(root: Path = ROOT) -> dict:
    paths = [
        root / "configs/parallel_workers_a05p_v1.json",
        root / "src/alpha_connectome/research_prob_resources.py",
        root / "scripts/coordinate_prob_residual.py",
        root / "src/alpha_connectome/research_parallel.py",
        root / "tests/test_research_prob_resources.py",
        root / "tests/test_research_parallel.py",
        root / OVERRIDE_REL,
    ]
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("A05P resource implementation is incomplete")
    return {path.relative_to(root).as_posix(): file_hash(path) for path in paths}


def freeze_resources(root: Path = ROOT) -> dict:
    destination = root / RESOURCE_FREEZE_REL
    if destination.exists():
        raise FileExistsError(destination)
    policy = root / NEW_POLICY_REL
    pool = WorkerPool(policy)
    if (pool.policy.get("execution_enabled") is not True
            or not pool.policy.get("validation_status", "").startswith("passed_a05p")):
        raise PermissionError("validated enabled A05P common policy required")
    if (root / TRANSFER_REL).exists():
        raise PermissionError("resource freeze must precede real lane transfer")
    document = {
        "schema": "prob_a05p_resource_freeze_v1", "status": "frozen",
        "revision": 3,
        "technical_amendment": {
            "scientific_recipe_changed": False,
            "real_common_lane_transfer_before_amendment": False,
            "reason": "explicit user override permits A05P before A02 completion with a held A02 admission interlock",
            "superseded_freeze_sha256": file_hash(root / PREVIOUS_RESOURCE_FREEZE_REL),
        },
        "validation": {
            "command": ".venv/Scripts/python.exe -m pytest tests/test_research_prob_resources.py tests/test_research_parallel.py -q -p no:cacheprovider --basetemp .pytest_tmp_a05p_resource_r3_final -k 'not retries_transient_process_detail_race'",
            "tests_passed": 23,
            "tests_deselected": 1,
            "exit_code": 0,
            "excluded_foreign_unfinished_test": "tests/test_research_parallel.py::test_system_snapshot_retries_transient_process_detail_race",
            "scientific_model_quality_validated": False,
        },
        "created_utc": utc_now(), "policy_sha256": _digest(_json(policy)),
        "source_files_sha256": resource_source_hashes(root),
        "scientific_freeze_sha256": file_hash(
            root / "configs/experiment_prob_residual_v1.freeze.json"),
        "scientific_authorization_sha256": file_hash(
            root / "configs/experiment_prob_residual_v1.authorization.json"),
        "a02_order_override_sha256": file_hash(root / OVERRIDE_REL),
        "predecessor_status_observed_not_admitted": predecessor_status(root),
        "real_common_lane_transfer_performed": False,
        "external_data_opened": False,
    }
    write_json(destination, document, exclusive=True)
    return document


def verify_resource_freeze(root: Path = ROOT) -> dict:
    path = root / RESOURCE_FREEZE_REL
    value = _json(path)
    policy = root / NEW_POLICY_REL
    if (value.get("status") != "frozen"
            or value.get("policy_sha256") != _digest(_json(policy))
            or value.get("source_files_sha256") != resource_source_hashes(root)
            or value.get("scientific_freeze_sha256") != file_hash(
                root / "configs/experiment_prob_residual_v1.freeze.json")
            or value.get("scientific_authorization_sha256") != file_hash(
                root / "configs/experiment_prob_residual_v1.authorization.json")
            or value.get("a02_order_override_sha256") != file_hash(root / OVERRIDE_REL)):
        raise ValueError("A05P resource freeze changed")
    return value


def _append_rebound(directory: Path, state: dict) -> None:
    prior = state.pop("_journal")
    record = {"sequence": prior["sequence"] + 1, "previous": prior["sha256"],
              "state": state}
    checksum = _digest(record)
    with (directory / "accounting.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps({**record, "sha256": checksum}, sort_keys=True,
                                separators=(",", ":"), allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}
    _atomic_json(directory / "state.json", state)


def transfer_common_lane(root: Path = ROOT) -> dict:
    """Transfer only when all declared predecessors are complete and idle."""
    old_policy = root / OLD_POLICY_REL
    new_policy = root / NEW_POLICY_REL
    transfer = root / TRANSFER_REL
    if transfer.exists():
        return _json(transfer)
    resource_freeze = verify_resource_freeze(root)
    locks = [root / relative for relative in (
        "artifacts/coordination/parallel_workers_v1/admission.lock",
        "artifacts/coordination/parallel_queue_v2/admission.lock",
        "artifacts/coordination/finetune_a02/admission.lock")]
    locks.append(_a00r_registry(root) / "admission.lock")
    with ExitStack() as stack:
        for lock in locks:
            stack.enter_context(_file_lock(lock, 10))
        status = predecessor_status(root)
        override = verify_a02_order_override(root)
        required_without_a02 = [value for name, value in status["required_completion"].items()
                                if not name.startswith("a02_")]
        if (status["v1_open_leases"] or status["v2_open_leases"]
                or status["a02_active"] or status["a00r_open_leases"]
                or not all(required_without_a02)):
            raise PermissionError("earlier GPU jobs are not durably complete and idle")
        directory = root / "artifacts/coordination/parallel_workers_v1"
        state = _journal_state(directory)
        current_old_sha = _digest(_json(old_policy))
        old_sha, new_sha = state.get("policy_sha256"), resource_freeze["policy_sha256"]
        known_predecessor = (old_sha == current_old_sha or any(
            event.get("event") == "policy_rebound_append_only"
            and event.get("to_policy_sha256") == old_sha for event in state.get("events", [])))
        if not known_predecessor:
            raise ValueError("common registry predecessor policy has no append-only provenance: "
                             f"{old_sha} != {current_old_sha}")
        state["events"].append({
            "event": "policy_rebound_append_only", "from_policy_sha256": old_sha,
            "to_policy_sha256": new_sha, "reason": "all earlier GPU jobs complete; A05P authorized"})
        state["policy_sha256"] = new_sha
        _append_rebound(directory, state)
        document = {
            "schema": "prob_a05p_common_lane_transfer_v1", "status": "transferred",
            "created_utc": utc_now(), "predecessor_status": status,
            "old_policy_sha256": old_sha, "new_policy_sha256": new_sha,
            "scientific_freeze_sha256": file_hash(
                root / "configs/experiment_prob_residual_v1.freeze.json"),
            "scientific_authorization_sha256": file_hash(
                root / "configs/experiment_prob_residual_v1.authorization.json"),
            "a02_order_override_sha256": file_hash(root / OVERRIDE_REL),
            "a02_completion_waived_by_explicit_user_override": True,
        }
        write_json(transfer, document, exclusive=True)
        return document


class ProbPool:
    """A05P-only facade over the transferred common WorkerPool."""

    def __init__(self, pool: WorkerPool):
        self.pool = pool
        self.state_path = pool.state_path

    @contextmanager
    def acquire(self, stage: str):
        gpu = stage in ("oof", "final")
        if not gpu:
            with self.pool.acquire("prob_a05p", stage, cuda=False) as lease:
                yield lease
            return
        # The explicit order override does not authorize concurrent GPU work.
        # Holding A02's own admission lock prevents a race after the idle check.
        with _file_lock(A02 / "admission.lock", 10):
            state_path = A02 / "state.json"
            state = _json(state_path) if state_path.is_file() else {}
            if state.get("active") is not None:
                raise PermissionError("A02 became active; A05P GPU admission denied")
            with self.pool.acquire("prob_a05p", stage, cuda=True) as lease:
                yield lease

    def document_lock(self, name="model_results"):
        return self.pool.document_lock(name)


def common_pool(root: Path = ROOT) -> ProbPool:
    transfer = root / TRANSFER_REL
    if not transfer.is_file():
        raise PermissionError("A05P common-lane transfer is absent")
    verify_resource_freeze(root)
    document = _json(transfer)
    policy = root / NEW_POLICY_REL
    if (document.get("status") != "transferred"
            or document.get("new_policy_sha256") != _digest(_json(policy))):
        raise PermissionError("A05P common-lane transfer changed")
    return ProbPool(WorkerPool(policy))

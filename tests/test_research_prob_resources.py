import json
from pathlib import Path

import pytest

from alpha_connectome import research_prob_resources as resources
from alpha_connectome.research_parallel import _digest


def _write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_predecessor_status_fails_closed_until_every_required_artifact(tmp_path):
    state = {"leases": {"x": {"closed": False}}}
    for directory in ("parallel_workers_v1", "parallel_queue_v2"):
        _write(tmp_path / f"artifacts/coordination/{directory}/state.json", state)
    _write(tmp_path / "configs/experiment_a00r_b_resources_v1.json",
           {"registry_directory": "artifacts/coordination/a00r_b_v1_r2"})
    _write(tmp_path / "artifacts/coordination/a00r_b_v1_r2/state.json", state)
    _write(tmp_path / "artifacts/coordination/finetune_a02/state.json", {"active": {"x": 1}})
    status = resources.predecessor_status(tmp_path)
    assert status["v1_open_leases"] == 1
    assert status["v2_open_leases"] == 1
    assert status["a00r_open_leases"] == 1
    assert status["a02_active"] is True
    assert not any(status["required_completion"].values())


def test_common_pool_requires_transfer(tmp_path):
    with pytest.raises(PermissionError, match="transfer is absent"):
        resources.common_pool(tmp_path)


def test_order_override_is_explicit_and_preserves_a02():
    value = resources.verify_a02_order_override()
    assert value["allow_a05p_before_a02_completion"] is True
    assert value["preserve_a02_changes"] is True
    assert value["prevent_concurrent_a02_gpu"] is True


def test_final_policy_is_valid_extension_of_common_registry():
    pool = resources.WorkerPool(resources.NEW_POLICY)
    assert "prob_a05p" in pool.policy["workers"]
    assert pool.policy["workers"]["prob_a05p"]["allowed_experiments"] == [
        "A05P", "A05P-NOE"]
    assert pool.policy["registry_directory"] == "artifacts/coordination/parallel_workers_v1"
    assert pool.policy["enforce_time_budgets"] is False


def test_transfer_rebinds_same_registry_append_only(tmp_path, monkeypatch):
    source_root = resources.ROOT
    for relative in ("configs/parallel_workers_v1.json",
                     "configs/parallel_workers_a05p_v1.json",
                     "configs/experiment_prob_resources_v1.override.json"):
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_root / relative).read_bytes())
    old = json.loads((tmp_path / "configs/parallel_workers_v1.json").read_text())
    state = {"schema": "parallel_state_v1", "policy_sha256": _digest(old),
             "leases": {"closed": {"closed": True}}, "expenses": {},
             "events": [{"event": "policy_rebound_append_only",
                         "to_policy_sha256": _digest(old)}]}
    record = {"sequence": 1, "previous": "0" * 64, "state": state}
    journal = tmp_path / "artifacts/coordination/parallel_workers_v1/accounting.jsonl"
    journal.parent.mkdir(parents=True)
    journal.write_text(json.dumps({**record, "sha256": _digest(record)}) + "\n")
    for directory in ("parallel_queue_v2", "a00r_b_v1"):
        _write(tmp_path / f"artifacts/coordination/{directory}/state.json", {"leases": {}})
    _write(tmp_path / "artifacts/coordination/finetune_a02/state.json", {"active": None})
    for relative in (
        "artifacts/runs/finetune_a02_20261102/stage_final.json",
        "artifacts/runs/finetune_a02_20261102/u512/result.json",
        "artifacts/runs/finetune_a02_20261102/publication.json",
        "artifacts/runs/a00r_b_20261102/stage_final.json",
        "artifacts/runs/a00r_b_20261102/result.json",
        "artifacts/runs/a00r_b_20261102/stage_benchmark.json",
        "artifacts/runs/a00r_b_20261102/artifact_manifest.json",
        "configs/experiment_prob_residual_v1.freeze.json",
        "configs/experiment_prob_residual_v1.authorization.json",
    ):
        _write(tmp_path / relative, {"status": "complete"})
    resource_freeze = tmp_path / "configs/parallel_workers_a05p_v1.freeze.json"
    _write(resource_freeze, {"status": "frozen"})
    new_policy_sha = _digest(json.loads(
        (tmp_path / "configs/parallel_workers_a05p_v1.json").read_text()))
    monkeypatch.setattr(resources, "verify_resource_freeze", lambda _root: {
        "status": "frozen", "policy_sha256": new_policy_sha})
    assert resources._journal_state(journal.parent)["policy_sha256"] == _digest(old)
    result = resources.transfer_common_lane(tmp_path)
    rebound = resources._journal_state(
        tmp_path / "artifacts/coordination/parallel_workers_v1")
    new = json.loads((tmp_path / "configs/parallel_workers_a05p_v1.json").read_text())
    assert result["status"] == "transferred"
    assert rebound["policy_sha256"] == _digest(new)
    assert rebound["events"][-1]["event"] == "policy_rebound_append_only"

from __future__ import annotations

import copy
import json

import pytest

from alpha_connectome.research_catboost_resources import (
    CatboostBusy, CatboostCpuPool, _digest, verified_a02_policy_hashes,
)
from alpha_connectome.research import canonical_hash, file_hash


GIB = 1024**3


def _pool(tmp_path, monkeypatch):
    root = tmp_path
    policy = copy.deepcopy(__import__(
        "alpha_connectome.research_catboost_resources", fromlist=["x"])._json(
            __import__("alpha_connectome.research_catboost_resources", fromlist=["x"]).POLICY))
    policy["inputs"] = {
        "v1_policy": "configs/v1.json", "v1_registry": "coord/v1",
        "v2_policy": "configs/v2.json", "v2_registry": "coord/v2",
        "a02_policy": "configs/a02.json", "a02_registry": "coord/a02"}
    policy["registry_directory"] = "coord/cat"
    policy["worker"]["output_directory"] = "runs/cat"
    import json
    (root / "configs").mkdir()
    path = root / "configs/policy.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    return CatboostCpuPool(path, validate_freeze=False, pid=100)


def _health(ram=48 * GIB, disk=120 * GIB):
    return {"host_visibility_confirmed": True, "logical_cpus": 20,
            "ram_available_bytes": ram, "disk_free_bytes": disk,
            "processes": [{"pid": 100, "created": "own", "parent_pid": 1, "rss_bytes": GIB}]}


def test_exact_resource_envelope(tmp_path):
    pool = _pool(tmp_path, None)
    assert pool.policy["worker"]["cpu_threads"] == 8
    assert pool.policy["worker"]["max_ram_bytes"] == 36 * GIB
    assert pool.policy["worker"]["max_disk_bytes"] == 52 * GIB
    assert pool.policy["limits"]["max_cpu_threads"] == 16


def test_a07_plus_a02_plus_catboost_is_exactly_cap(tmp_path):
    pool = _pool(tmp_path, None)
    external = [{"pid": 1, "cpu_threads": 4}, {"pid": 2, "cpu_threads": 4}]
    result = pool._validate_health(_health(), external, admission=True)
    assert result["external_cpu_threads"] == 8


def test_additional_eight_thread_worker_is_denied(tmp_path):
    pool = _pool(tmp_path, None)
    external = [{"pid": 1, "cpu_threads": 4}, {"pid": 2, "cpu_threads": 8}]
    with pytest.raises(CatboostBusy, match="CPU-thread"):
        pool._validate_health(_health(), external, admission=True)


def test_ram_and_disk_reserves_fail_closed(tmp_path):
    pool = _pool(tmp_path, None)
    with pytest.raises(CatboostBusy, match="RAM"):
        pool._validate_health(_health(ram=35 * GIB), [], admission=True)
    with pytest.raises(CatboostBusy, match="disk"):
        pool._validate_health(_health(disk=83 * GIB), [], admission=True)


def test_foreign_process_is_telemetry_not_veto(tmp_path):
    pool = _pool(tmp_path, None)
    health = _health()
    health["processes"].append({"pid": 999, "created": "foreign", "parent_pid": 1,
                                "rss_bytes": 2 * GIB})
    assert pool._validate_health(health, [], admission=True)["external_workers"] == 0


def test_authoritative_mirror_accepts_bound_journal_link(tmp_path):
    directory = tmp_path / "registry"; directory.mkdir()
    state = {"schema": "parallel_state_v1", "policy_sha256": "policy", "leases": {}}
    record = {"sequence": 7, "previous": "a" * 64, "state": state}
    checksum = _digest(record)
    (directory / "accounting.jsonl").write_text(
        json.dumps({**record, "sha256": checksum}) + "\n", encoding="utf-8")
    (directory / "state.json").write_text(json.dumps({
        **state, "_journal": {"sequence": 7, "sha256": checksum}}), encoding="utf-8")
    assert CatboostCpuPool._authoritative(directory, "parallel_state_v1", {"old", "policy"}) == state


def test_policy_migration_is_append_only_and_preserves_expenses(tmp_path):
    pool = _pool(tmp_path, None)
    pool.directory.mkdir(parents=True)
    old_sha = "a" * 64
    state = {"schema": "catboost_cpu_bridge_state_v1", "policy_sha256": old_sha,
             "lease": {"closed": True}, "expenses": {"cpu_seconds": 7.0, "wall_seconds": 9.0},
             "events": []}
    record = {"sequence": 1, "previous": "0" * 64, "state": state}
    checksum = _digest(record)
    pool.journal_path.write_text(json.dumps({**record, "sha256": checksum}) + "\n", encoding="utf-8")
    pool.state_path.write_text(json.dumps(state), encoding="utf-8")
    result = pool.migrate_policy(old_sha, "f" * 64)
    assert result["status"] == "migrated"
    migrated = pool._state()
    assert migrated["policy_sha256"] == file_hash(pool.policy_path)
    assert migrated["expenses"] == {"cpu_seconds": 7.0, "wall_seconds": 9.0}
    assert migrated["events"][-1]["event"] == "policy_amended"
    assert pool.migrate_policy(old_sha, "f" * 64)["status"] == "already_current"


def test_a02_policy_discovery_requires_validated_self_hashed_freeze(tmp_path):
    path = tmp_path / "experiment_finetune_resources_v1.r15.freeze.json"
    payload = {"schema": "finetune_a02_resources_freeze_v1", "status": "validated",
               "execution_enabled": True,
               "files_sha256": {"configs/experiment_finetune_resources_v1.json": "a" * 64}}
    path.write_text(json.dumps({**payload, "payload_sha256": canonical_hash(payload)}),
                    encoding="utf-8")
    assert verified_a02_policy_hashes(
        tmp_path, "configs/experiment_finetune_resources_v1.json") == {"a" * 64}
    path.write_text(json.dumps({**payload, "status": "draft",
                                "payload_sha256": canonical_hash(payload)}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid A02 resource freeze"):
        verified_a02_policy_hashes(tmp_path, "configs/experiment_finetune_resources_v1.json")

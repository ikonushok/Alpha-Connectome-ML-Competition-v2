import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone
import os
import time

import pytest
import torch
import numpy as np

from alpha_connectome import research_finetune as ft
from alpha_connectome.research import canonical_hash
from alpha_connectome.research_neural import epoch_order, state_sha256


def test_inspect_binds_original_split_g0_and_exact_u512_without_data():
    inspected = ft.inspect_protocol()
    assert [len(inspected["memberships"][name]) for name in ("base", "meta", "screen")] == [6144, 2048, 256]
    assert [len(part) for part in inspected["folds"]] == [512] * 4
    assert inspected["u512"]["membership_sha256"] == "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    assert not set(sum((inspected["memberships"][name] for name in ("base", "meta", "screen")), [])).intersection(inspected["u512"]["ordered_seq_ix"])
    assert inspected["data_opened"] is False


def test_plan_is_predeclared_and_negative_meta_cannot_prune():
    plan = ft.training_plan()
    assert [item["role"] for item in plan["base"]] == ["E1", "E2", "E3", "E4"]
    assert len(plan["oof"]) == 8
    assert len(plan["final"]) == 2
    assert plan["fit_count"] == 14
    assert plan["negative_meta_does_not_prune"] is True
    assert plan["u512"] == ["A02-FT"]
    assert {item["variant"] for item in plan["oof"]} == {"A02-FT"}
    assert {(item["fold"], item["variant"], item["head"]) for item in plan["oof"]} == {
        (fold, variant, head) for fold in range(4)
        for variant in ("A02-FT",) for head in (0, 1)}


def test_finetune_starts_from_exact_g0_with_fresh_optimizer():
    model, optimizer, binding = ft.initialized_finetune()
    assert state_sha256(model) == binding["state_sha256"]
    assert optimizer.state == {}
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.0001)
    assert optimizer.param_groups[1]["weight_decay"] == 0


def test_fresh_optimizer_does_not_copy_a00_moments():
    saved = torch.load(ft._local(ft._config()["reuse"]["global_checkpoint"]),
                       map_location="cpu", weights_only=True)
    assert len(saved["optimizer"]["state"]) > 0
    _, optimizer, _ = ft.initialized_finetune()
    assert len(optimizer.state) == 0


def test_synthetic_finetune_uses_existing_trainer_and_updates_fresh_optimizer():
    class Store:
        weight_mean = np.ones(2, dtype=np.float32)

        def get(self, seq, representation="X0"):
            rng = np.random.default_rng(seq)
            x = rng.normal(size=(17, 112)).astype(np.float32)
            y = rng.normal(size=(17, 2)).astype(np.float32)
            mask = np.arange(17) >= 3
            return x, y, mask

    model, optimizer, binding = ft.initialized_finetune()
    result = ft.train_epoch(Store(), model, optimizer, [11, 29], device="cpu",
                            batch_sequences=2, chunk_steps=4, expected_steps=17,
                            warmup_steps=3)
    assert result["rows"] == 34
    assert result["scored_rows"] == 28
    assert result["optimizer_steps"] == 5
    assert optimizer.state
    assert state_sha256(model) != binding["state_sha256"]


def test_epoch_order_restarts_at_one_two_three_and_is_deterministic():
    ids = [31, 7, 19, 2]
    orders = [epoch_order(ids, epoch, 17) for epoch in (1, 2, 3)]
    assert all(sorted(order) == sorted(ids) for order in orders)
    assert len({canonical_hash(order) for order in orders}) == 3
    assert orders == [epoch_order(ids, epoch, 17) for epoch in (1, 2, 3)]


def test_specialist_memberships_are_ordered_base_partitions():
    inspected = ft.inspect_protocol()
    parts = [ft._role_ids(inspected, f"E{index}") for index in range(1, 5)]
    assert [len(part) for part in parts] == inspected["base_class_counts"]
    flattened = {seq for part in parts for seq in part}
    assert flattened == set(inspected["memberships"]["base"])
    assert all(part == [seq for seq in inspected["memberships"]["base"] if seq in set(part)]
               for part in parts)
    assert ft._role_ids(inspected, "G+") == inspected["memberships"]["base"]


def test_resource_handoff_is_fail_closed_when_not_issued(monkeypatch, tmp_path):
    monkeypatch.setattr(ft, "ADMISSION", tmp_path / "missing.json")
    with pytest.raises(PermissionError, match="waits for coordinator"):
        ft.verify_admission()


def test_resource_handoff_rejects_impersonated_live_worker(monkeypatch, tmp_path):
    admission = tmp_path / "admission.json"
    admission.write_text(json.dumps({"schema": "finetune_a02_resource_handoff_v1",
                                     "status": "admitted", "worker_id": "zero_a03"}),
                         encoding="utf-8")
    monkeypatch.setattr(ft, "ADMISSION", admission)
    with pytest.raises(PermissionError, match="incomplete or stale"):
        ft.verify_admission()


def test_live_admission_consumes_atomic_reservation_and_health(monkeypatch, tmp_path):
    reservation = tmp_path / "reservation.json"
    health = tmp_path / "health.json"
    lease_id = "lease-a02-test"
    created, boot_id = "created-a02-test", "boot-a02-test"
    reservation_value = {
        "schema": "finetune_a02_atomic_reservation_v1", "status": "held",
        "lease_id": lease_id, "worker_id": "finetune_a02", "pid": os.getpid(),
        "created": created, "boot_id": boot_id,
        "source_lane_queue_completed": True,
        "common_locks_held_during_transfer": [
            "artifacts/coordination/parallel_workers_v1/admission.lock",
            "artifacts/coordination/parallel_queue_v2/admission.lock",
            "artifacts/coordination/finetune_a02/admission.lock"],
    }
    reservation.write_text(json.dumps(reservation_value), encoding="utf-8")
    cfg = ft._config()["resources"]
    health.write_text(json.dumps({
        "schema": "finetune_a02_health_v1", "status": "running",
        "lease_id": lease_id, "pid": os.getpid(), "created": created,
        "boot_id": boot_id, "sequence": 1, "observed_epoch": time.time(),
        "host_visibility_confirmed": True,
        "resource_limits_mode": "admission_headroom_live_telemetry",
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "aggregate": {"workers": 3, "cpu_threads": 16,
                      "worker_ram_bytes": cfg["max_actual_worker_ram_bytes"],
                      "device_used_vram_bytes": cfg["max_device_used_vram_bytes"],
                      "owned_disk_bytes": cfg["max_owned_disk_bytes"]},
        "floors": {"available_ram_bytes": cfg["minimum_available_ram_bytes"],
                   "free_vram_bytes": cfg["minimum_free_vram_bytes"],
                   "free_disk_bytes": cfg["minimum_free_disk_bytes"]},
    }), encoding="utf-8")
    admission_path = tmp_path / "admission.json"
    document = {"lease_id": lease_id, "pid": os.getpid(), "created": created,
                "boot_id": boot_id, "minimum_health_sequence": 1,
                "reservation": {"path": reservation.relative_to(ft.ROOT).as_posix(),
                                "sha256": hashlib.sha256(reservation.read_bytes()).hexdigest()},
                "health_path": health.relative_to(ft.ROOT).as_posix()}
    admission_path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(ft, "ADMISSION", admission_path)
    admission = ft.HandoffAdmission(document, hashlib.sha256(admission_path.read_bytes()).hexdigest())
    admission.check()
    current = json.loads(health.read_text(encoding="utf-8"))
    current["aggregate"]["cpu_threads"] = 17
    health.write_text(json.dumps(current), encoding="utf-8")
    admission.check()


def test_supervisor_resource_freeze_binding_is_accepted_by_consumer(monkeypatch, tmp_path):
    from alpha_connectome import research_finetune_resources as resources
    from alpha_connectome.research import file_hash

    lease_id, created, boot_id = "cross-binding", "created-cross", "boot-cross"
    scientific_freeze = tmp_path / "scientific-freeze.json"
    authorization = tmp_path / "authorization.json"
    resource_freeze = tmp_path / "resource-freeze.json"
    for path in (scientific_freeze, authorization, resource_freeze):
        path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(ft, "FREEZE", scientific_freeze)
    monkeypatch.setattr(ft, "AUTHORIZATION", authorization)
    monkeypatch.setattr(resources, "FREEZE", resource_freeze)
    reservation = tmp_path / "reservation.json"
    health = tmp_path / "health.json"
    reservation_value = {
        "schema": "finetune_a02_atomic_reservation_v1", "status": "held",
        "lease_id": lease_id, "worker_id": "finetune_a02", "pid": os.getpid(),
        "created": created, "boot_id": boot_id, "source_lane_queue_completed": True,
        "common_locks_held_during_transfer": [
            "artifacts/coordination/parallel_workers_v1/admission.lock",
            "artifacts/coordination/parallel_queue_v2/admission.lock",
            "artifacts/coordination/finetune_a02/admission.lock"],
    }
    reservation.write_text(json.dumps(reservation_value), encoding="utf-8")
    cfg = ft._config()["resources"]
    health.write_text(json.dumps({
        "schema": "finetune_a02_health_v1", "status": "running",
        "lease_id": lease_id, "pid": os.getpid(), "created": created,
        "boot_id": boot_id, "sequence": 1, "observed_epoch": time.time(),
        "host_visibility_confirmed": True,
        "resource_limits_mode": "admission_headroom_live_telemetry",
        "aggregate": {"workers": 3, "cpu_threads": 16,
                      "worker_ram_bytes": cfg["max_actual_worker_ram_bytes"],
                      "device_used_vram_bytes": cfg["max_device_used_vram_bytes"],
                      "owned_disk_bytes": cfg["max_owned_disk_bytes"]},
        "floors": {"available_ram_bytes": cfg["minimum_available_ram_bytes"],
                   "free_vram_bytes": cfg["minimum_free_vram_bytes"],
                   "free_disk_bytes": cfg["minimum_free_disk_bytes"]},
    }), encoding="utf-8")
    document = {
        "schema": "finetune_a02_resource_handoff_v1", "status": "admitted",
        "worker_id": "finetune_a02",
        "coordinator_thread_id": "01a19959-9aa9-74e3-8ead-b1a3c4c77451",
        "host_id": "local", "atomic_owner_transfer": True,
        "coordinator_code_review": "approved", "lease_id": lease_id,
        "pid": os.getpid(), "created": created, "boot_id": boot_id,
        "minimum_health_sequence": 1,
        "resource_limits_mode": "admission_headroom_live_telemetry",
        "aggregate_ceiling": {"workers": cfg["max_workers"],
            "cpu_threads": cfg["max_cpu_threads"],
            "worker_ram_bytes": cfg["max_actual_worker_ram_bytes"],
            "device_used_vram_bytes": cfg["max_device_used_vram_bytes"],
            "owned_disk_bytes": cfg["max_owned_disk_bytes"]},
        "queue_policy_sha256": file_hash(ft._local(cfg["source_queue_policy"])),
        "resource_policy_sha256": file_hash(
            ft.ROOT / "configs/experiment_finetune_resources_v1.json"),
        "resource_freeze_sha256": file_hash(resources.FREEZE),
        "scientific_freeze_sha256": file_hash(ft.FREEZE),
        "authorization_sha256": file_hash(ft.AUTHORIZATION),
        "reservation": {"path": reservation.relative_to(ft.ROOT).as_posix(),
                        "sha256": file_hash(reservation)},
        "health_path": health.relative_to(ft.ROOT).as_posix(),
    }
    admission_path = tmp_path / "admission-cross.json"
    expected_health_path = "artifacts/coordination/finetune_a02/health.json"
    original_local = ft._local
    monkeypatch.setattr(
        ft, "_local",
        lambda value: health if str(value).replace("\\", "/") == expected_health_path
        else original_local(value))
    document["health_path"] = expected_health_path
    admission_path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(ft, "ADMISSION", admission_path)
    assert ft.verify_admission().authorized is True


def test_completed_fit_marker_detects_failure_injection(monkeypatch, tmp_path):
    payload = tmp_path / "model.pt"
    payload.write_bytes(b"durable-checkpoint")
    digest = hashlib.sha256(payload.read_bytes()).hexdigest()
    (tmp_path / "complete.json").write_text(json.dumps({
        "status": "complete", "files_sha256": {"model.pt": digest}
    }), encoding="utf-8")
    assert ft._fit_complete(tmp_path)["status"] == "complete"
    payload.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="changed"):
        ft._fit_complete(tmp_path)


def test_residual_marker_retention_detects_tamper(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"residual-final")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (tmp_path / "complete.json").write_text(json.dumps({
        "status": "complete", "files_sha256": {"model.pt": digest}
    }), encoding="utf-8")
    assert ft._residual_complete(tmp_path)["status"] == "complete"
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        ft._residual_complete(tmp_path)


def test_checkpoint_record_is_self_describing_contract():
    required = {"role", "seed", "epoch", "train_ids", "g0_checkpoint_sha256",
                "g0_state_sha256", "initial_state_sha256",
                "fresh_optimizer_initial_state_entries", "final_state_sha256", "history"}
    source = Path(ft.__file__).read_text(encoding="utf-8")
    assert '"record": core' in source
    assert all(name in source for name in required)
    for function in ("generate_meta_predictions", "run_next_oof", "run_next_final",
                     "run_u512", "publish"):
        assert callable(getattr(ft, function))

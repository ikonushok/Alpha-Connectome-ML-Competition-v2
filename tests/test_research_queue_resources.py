import hashlib
import json
from pathlib import Path

import pytest

from alpha_connectome.research_queue_resources import QueueBusy, QueuePool, _stable_system_snapshot


GIB = 1024**3


class Job:
    def __init__(self, _limit):
        self.cpu = 10.0

    def usage(self):
        return {"cpu_seconds": self.cpu, "peak_ram_bytes": GIB,
                "active_processes": 1}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def fixture(tmp_path, v1_leases):
    root = tmp_path
    v1 = {
        "schema": "parallel_workers_v1",
        "registry_directory": "artifacts/coordination/parallel_workers_v1",
        "workers": {
            "shared": {"output_directory": "artifacts/runs/shared"},
            "residual_lgb": {"output_directory": "artifacts/runs/lgb"},
        },
    }
    policy = {
        "schema": "parallel_queue_v2", "execution_enabled": True,
        "timeouts_enabled": False, "evict_existing_workers": False,
        "one_lease_per_process": True, "yield_after_durable_fit": True,
        "v1_policy": "configs/parallel_workers_v1.json",
        "registry_directory": "artifacts/coordination/parallel_queue_v2",
        "worker": {"id": "zero_a03", "allowed_stages": ["preparation", "oof", "final", "benchmark"],
                   "gpu_stages": ["oof", "final"],
                   "cpu_threads": 4, "max_ram_bytes": 6 * GIB,
                   "max_vram_bytes": 4 * GIB, "max_disk_bytes": 12 * GIB,
                   "output_directory": "artifacts/runs/zero"},
        "limits": {"max_workers": 3, "max_cpu_threads": 16,
                   "max_actual_worker_ram_bytes": 40 * GIB,
                   "max_device_used_vram_bytes": 12 * GIB,
                   "max_owned_disk_bytes": 96 * GIB,
                   "minimum_available_ram_bytes": 8 * GIB,
                   "minimum_free_vram_bytes": 2 * GIB,
                   "v1_gpu_reentry_free_bytes": 14 * GIB,
                   "minimum_free_disk_bytes": 32 * GIB,
                   "lock_timeout_seconds": 1},
    }
    write_json(root / "configs/parallel_workers_v1.json", v1)
    write_json(root / "configs/parallel_queue_v2.json", policy)
    state = {"schema": "parallel_state_v1", "policy_sha256": digest(v1),
             "leases": {entry["id"]: entry for entry in v1_leases},
             "expenses": {}, "events": []}
    record = {"sequence": 1, "previous": "0" * 64, "state": state}
    record["sha256"] = digest(record)
    journal = root / v1["registry_directory"] / "accounting.jsonl"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
    return root / "configs/parallel_queue_v2.json", journal


def process(pid, created, rss=GIB):
    return {"pid": pid, "parent_pid": 0, "name": "python.exe", "created": created,
            "rss_bytes": rss}


def snapshot(processes, *, used_vram=2 * GIB):
    total = 16 * GIB
    return {"host_visibility_confirmed": True, "ram_available_bytes": 32 * GIB,
            "disk_free_bytes": 100 * GIB, "gpu_total_bytes": total,
            "gpu_free_bytes": total - used_vram, "gpu_available": True,
            "logical_cpus": 20, "processes": processes}


def lease_entry(identity, pid, created, threads):
    return {"id": identity, "pid": pid, "created": created, "closed": False,
            "cpu_threads": threads, "ram_limit": 16 * GIB, "vram_limit": 0,
            "disk_limit": 32 * GIB, "worker_id": identity, "stage": "work"}


def test_v1_worker_and_extra_worker_share_aggregate_envelope(tmp_path):
    v1 = lease_entry("lgb", 200, "v1", 8)
    policy, _ = fixture(tmp_path, [v1])
    processes = [process(100, "own"), process(200, "v1", 7 * GIB)]
    pool = QueuePool(policy, snapshot=lambda: snapshot(processes),
                     job_factory=Job, pid=100, validate_freeze=False)
    with pool.acquire("oof") as lease:
        usage = lease.check()
        assert usage["aggregate_workers"] == 2
        assert usage["aggregate_cpu_threads"] == 12


def test_two_live_v1_workers_plus_extra_equal_exact_three_and_sixteen(tmp_path):
    leases = [lease_entry("lgb", 200, "v1a", 8),
              lease_entry("shared", 300, "v1b", 4)]
    policy, _ = fixture(tmp_path, leases)
    processes = [process(100, "own"), process(200, "v1a", 7 * GIB),
                 process(300, "v1b", 4 * GIB)]
    with QueuePool(policy, snapshot=lambda: snapshot(processes),
                   job_factory=Job, pid=100, validate_freeze=False).acquire("oof") as lease:
        usage = lease.check()
        assert (usage["aggregate_workers"], usage["aggregate_cpu_threads"]) == (3, 16)


def test_second_extra_reservation_is_rejected(tmp_path):
    policy, _ = fixture(tmp_path, [])
    processes = [process(100, "first"), process(101, "second")]
    first = QueuePool(policy, snapshot=lambda: snapshot(processes), job_factory=Job, pid=100,
                      validate_freeze=False)
    lease = first.acquire("oof")
    second = QueuePool(policy, snapshot=lambda: snapshot(processes), job_factory=Job, pid=101,
                       validate_freeze=False)
    with pytest.raises(QueueBusy, match="already admitted"):
        second.acquire("oof")
    lease.close()


def test_process_must_exit_after_one_durable_fit_to_release_cuda(tmp_path):
    policy, _ = fixture(tmp_path, [])
    processes = [process(100, "same")]
    pool = QueuePool(policy, snapshot=lambda: snapshot(processes), job_factory=Job, pid=100,
                     validate_freeze=False)
    with pool.acquire("oof"):
        pass
    with pytest.raises(QueueBusy, match="exit to release CUDA"):
        pool.acquire("oof")


def test_live_v1_reservation_is_never_reaped_or_rewritten(tmp_path):
    v1 = lease_entry("shared", 200, "v1", 4)
    policy, journal = fixture(tmp_path, [v1])
    before = journal.read_bytes()
    processes = [process(100, "own"), process(200, "v1")]
    with QueuePool(policy, snapshot=lambda: snapshot(processes),
                   job_factory=Job, pid=100, validate_freeze=False).acquire("oof") as lease:
        lease.check()
    assert journal.read_bytes() == before


def test_v1_capacity_failure_waits_without_mutating_v1(tmp_path):
    leases = [lease_entry("a", 200, "a", 8), lease_entry("b", 300, "b", 4),
              lease_entry("c", 400, "c", 4)]
    policy, journal = fixture(tmp_path, leases)
    before = journal.read_bytes()
    processes = [process(100, "own"), process(200, "a"), process(300, "b"), process(400, "c")]
    with pytest.raises(QueueBusy):
        QueuePool(policy, snapshot=lambda: snapshot(processes),
                  job_factory=Job, pid=100, validate_freeze=False).acquire("oof")
    assert journal.read_bytes() == before


def test_transient_exited_process_telemetry_is_retried():
    calls = []
    def probe(_root):
        calls.append(1)
        if len(calls) < 3:
            raise OSError("process telemetry unavailable: 17552")
        return {"ok": True}
    assert _stable_system_snapshot(Path("."), probe=probe, sleep=lambda _seconds: None) == {"ok": True}
    assert len(calls) == 3


def test_next_gpu_fit_waits_sixty_seconds_for_v1_handoff(tmp_path):
    policy, _ = fixture(tmp_path, [])
    processes = [process(100, "first"), process(101, "second"), process(102, "third")]
    first = QueuePool(policy, snapshot=lambda: snapshot(processes), clock=lambda: 0.0,
                      job_factory=Job, pid=100, validate_freeze=False)
    with first.acquire("oof"):
        pass
    waiting = QueuePool(policy, snapshot=lambda: snapshot(processes), clock=lambda: 30.0,
                        job_factory=Job, pid=101, validate_freeze=False)
    with pytest.raises(QueueBusy, match="handoff cooldown"):
        waiting.acquire("oof")
    ready = QueuePool(policy, snapshot=lambda: snapshot(processes), clock=lambda: 61.0,
                      job_factory=Job, pid=102, validate_freeze=False)
    with ready.acquire("oof"):
        pass


def test_gpu_handoff_ignores_previous_boot_monotonic_heartbeat(tmp_path):
    policy, _ = fixture(tmp_path, [])
    processes = [process(100, "previous-boot"), process(101, "current-boot")]
    previous = QueuePool(policy, snapshot=lambda: snapshot(processes), clock=lambda: 422025.0,
                         job_factory=Job, pid=100, validate_freeze=False)
    with previous.acquire("oof"):
        pass
    current = QueuePool(policy, snapshot=lambda: snapshot(processes), clock=lambda: 2076.0,
                        job_factory=Job, pid=101, validate_freeze=False)
    with current.acquire("oof"):
        pass


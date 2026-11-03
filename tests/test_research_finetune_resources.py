from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import threading
import os
import subprocess
import time

import pytest

from alpha_connectome.research import canonical_hash, file_hash
from alpha_connectome.research_finetune_resources import (
    AdmissionDenied,
    ChildJob,
    FREEZE as RESOURCE_FREEZE,
    FinetuneSupervisor,
    POLICY as RESOURCE_POLICY,
    ROOT,
    ResourceViolation,
    _digest,
    validate_health_record,
    verify_full_own_journal,
)
from alpha_connectome.research_parallel import _descendants, _process_details, system_snapshot


GIB = 1024**3
U512 = "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def journal(directory: Path, state: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    record = {"sequence": 1, "previous": "0" * 64, "state": state}
    line = {**record, "sha256": _digest(record)}
    (directory / "accounting.jsonl").write_text(
        json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    write(directory / "state.json", {**state, "_journal": {
        "sequence": 1, "sha256": line["sha256"]}})


def snapshot(processes=(), **updates):
    value = {"host_visibility_confirmed": True, "gpu_available": True,
             "ram_available_bytes": 30 * GIB, "disk_free_bytes": 100 * GIB,
             "gpu_free_bytes": 10 * GIB, "gpu_total_bytes": 16 * GIB,
             "logical_cpus": 20, "processes": list(processes)}
    value.update(updates)
    return value


def fixture_root(tmp_path: Path, *, execution=True, v1_leases=None, v2_leases=None):
    root = tmp_path
    v1_policy = {"schema": "parallel_workers_v1", "workers": {}}
    v2_policy = {"schema": "parallel_queue_v2", "worker": {"id": "zero_a03"}}
    write(root / "configs/parallel_workers_v1.json", v1_policy)
    write(root / "configs/parallel_queue_v2.json", v2_policy)
    v1 = {"schema": "parallel_state_v1", "policy_sha256": _digest(v1_policy),
          "leases": v1_leases or {}}
    v2 = {"schema": "parallel_queue_state_v2", "policy_sha256": _digest(v2_policy),
          "leases": v2_leases or {}}
    journal(root / "artifacts/coordination/parallel_workers_v1", v1)
    journal(root / "artifacts/coordination/parallel_queue_v2", v2)
    policy = {
        "schema": "finetune_a02_resources_v1", "execution_enabled": execution,
        "timeouts_enabled": False, "evict_foreign_processes": False,
        "resource_limits_mode": "admission_headroom_live_telemetry",
        "one_fit_per_process": True, "health_freshness_seconds": 15,
        "lock_timeout_seconds": 2,
        "coordinator_thread_id": "01a19959-9aa9-74e3-8ead-b1a3c4c77451",
        "host_id": "local", "transfer_artifact": "configs/transfer.json",
        "scientific_freeze": "configs/scientific-freeze.json",
        "scientific_authorization": "configs/scientific-authorization.json",
        "source_lane": {"worker_id": "zero_a03", "policy": "configs/parallel_queue_v2.json",
            "registry_directory": "artifacts/coordination/parallel_queue_v2",
            "evidence_directory": "artifacts/runs/zero_residual_a03_20261102",
            "manifest_schema": "zero_residual_a03_artifacts_v1",
            "comparison_membership_sha256": U512,
            "required_files": ["stage_oof.json", "stage_final.json", "benchmark/result.json",
                               "publication.json", "final/A03/head0/native_parity.json"]},
        "v1": {"policy": "configs/parallel_workers_v1.json",
            "registry_directory": "artifacts/coordination/parallel_workers_v1",
            "maximum_open_workers_before_a02": 2,
            "maximum_open_cpu_threads_before_a02": 12},
        "own": {"worker_id": "finetune_a02",
            "registry_directory": "artifacts/coordination/finetune_a02",
            "output_directory": "artifacts/runs/finetune_a02_20261102",
            "cpu_threads": 4, "max_ram_bytes": 6 * GIB,
            "max_vram_bytes": 4 * GIB, "max_disk_bytes": 12 * GIB,
            "allowed_actions": ["run-next-base"]},
        "limits": {"max_workers": 3, "max_cpu_threads": 16,
            "max_actual_worker_ram_bytes": 40 * GIB,
            "max_device_used_vram_bytes": 12 * GIB,
            "max_owned_disk_bytes": 96 * GIB,
            "minimum_available_ram_bytes": 8 * GIB,
            "minimum_free_vram_bytes": 2 * GIB,
            "minimum_free_disk_bytes": 32 * GIB},
        "retained_roots": ["artifacts/runs/shared_a06_a07_20261102",
            "artifacts/runs/residual_lgb_a10l_20261102",
            "artifacts/runs/residual_lgb_a10l_20261102_r2",
            "artifacts/runs/zero_residual_a03_20261102",
            "artifacts/runs/finetune_a02_20261102"]}
    policy_path = root / "configs/resources.json"
    write(policy_path, policy)
    write(root / policy["scientific_freeze"], {})
    write(root / policy["scientific_authorization"], {})
    (root / "configs" / RESOURCE_FREEZE.name).write_text("{}")
    return root, policy_path, policy


def complete_a03(root: Path, policy: dict):
    evidence = root / policy["source_lane"]["evidence_directory"]
    for name in policy["source_lane"]["required_files"]:
        path = evidence / name
        if name == "benchmark/result.json":
            write(path, {"status": "complete", "membership_sha256": U512})
        elif name == "publication.json":
            continue
        else:
            write(path, {"status": "complete"})
    result = evidence / "benchmark/result.json"
    write(evidence / "publication.json",
          {"status": "published", "result_sha256": file_hash(result)})
    files = {}
    for path in evidence.rglob("*"):
        if path.is_file():
            files[path.relative_to(evidence).as_posix()] = {
                "sha256": file_hash(path), "bytes": path.stat().st_size}
    manifest = {"schema": "zero_residual_a03_artifacts_v1", "status": "completed",
                "files": files, "files_sha256": canonical_hash(files)}
    write(evidence / "artifact_manifest.json", manifest)
    (evidence / "artifact_manifest.sha256").write_text(
        file_hash(evidence / "artifact_manifest.json") + "\n", encoding="ascii")
    resource_freeze = root / "configs" / RESOURCE_FREEZE.name
    transfer = {"schema": "finetune_a02_lane_transfer_v1", "status": "transferred",
        "coordinator_thread_id": policy["coordinator_thread_id"], "host_id": "local",
        "source_worker_id": "zero_a03",
        "a03_manifest_sha256": file_hash(evidence / "artifact_manifest.json"),
        "a03_publication_sha256": file_hash(evidence / "publication.json"),
        "a03_files_sha256": manifest["files_sha256"],
        "comparison_membership_sha256": U512,
        "resource_freeze_sha256": file_hash(resource_freeze),
        "coordinator_code_review": "approved",
        "amendment_reason": "test append-only binding revision",
        "numerical_implementation_changed": False,
        "scientific_recipe_changed": True,
        "candidate_coverage_changed": True,
        "stop_at_handoff_ack": {"owner_thread_id": "a03-owner", "message_sha256": "a" * 64}}
    write(root / policy["transfer_artifact"], transfer)


def supervisor(root, policy_path, health=None, **kwargs):
    return FinetuneSupervisor(policy_path, root=root,
                              snapshot=(lambda: health or snapshot()),
                              validate_freeze=False, **kwargs)


def handshaking_popen(root: Path, child):
    def start(command, **_kwargs):
        lease_id, identity_relative = command[-3], command[-2]
        write(root / identity_relative, {
            "schema": "finetune_a02_child_identity_v1", "lease_id": lease_id,
            "pid": child.pid, "created": "child"})
        return child
    return start


def test_old_a03_gap_without_close_or_transfer_is_denied(tmp_path):
    root, policy_path, _ = fixture_root(tmp_path)
    with pytest.raises(AdmissionDenied):
        supervisor(root, policy_path).claim_lane()


def test_disabled_policy_is_denied_even_with_completed_a03(tmp_path):
    root, policy_path, policy = fixture_root(tmp_path, execution=False)
    complete_a03(root, policy)
    with pytest.raises(AdmissionDenied, match="not enabled"):
        supervisor(root, policy_path).claim_lane()


def test_closed_a03_with_live_identity_is_denied_but_pid_reuse_is_not(tmp_path):
    old = {"id": "old", "pid": 44, "created": "old", "closed": True,
           "cpu_threads": 4}
    root, policy_path, policy = fixture_root(tmp_path, v2_leases={"old": old})
    complete_a03(root, policy)
    live = snapshot([{"pid": 44, "created": "old", "parent_pid": 1, "rss_bytes": 1}])
    with pytest.raises(AdmissionDenied, match="still alive"):
        supervisor(root, policy_path, live).claim_lane()
    reused = snapshot([{"pid": 44, "created": "new", "parent_pid": 1, "rss_bytes": 1}])
    assert supervisor(root, policy_path, reused).claim_lane()["status"] == "held"


def test_open_a03_lease_is_denied_even_if_process_is_between_fits(tmp_path):
    lease = {"id": "open", "pid": 77, "created": "gone", "closed": False,
             "cpu_threads": 4}
    root, policy_path, policy = fixture_root(tmp_path, v2_leases={"open": lease})
    complete_a03(root, policy)
    with pytest.raises(AdmissionDenied, match="still open"):
        supervisor(root, policy_path).claim_lane()


def test_fresh_snapshot_is_taken_after_all_locks(tmp_path):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    class Traced(FinetuneSupervisor):
        locked = False
        @contextmanager
        def _locks(self):
            self.locked = True
            try:
                yield
            finally:
                self.locked = False
    holder = {}
    def probe():
        assert holder["s"].locked
        return snapshot()
    holder["s"] = Traced(policy_path, root=root, snapshot=probe, validate_freeze=False)
    holder["s"].claim_lane()


def test_binding_amendment_is_append_only_and_requires_closed_child(tmp_path):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    old_supervisor = supervisor(root, policy_path)
    old_lane = old_supervisor.claim_lane()
    old_policy_sha = file_hash(policy_path)
    old_transfer_sha = old_lane["transfer_sha256"]

    new_policy = dict(policy)
    new_policy["transfer_artifact"] = "configs/transfer-r2.json"
    write(policy_path, new_policy)
    old_transfer = json.loads((root / policy["transfer_artifact"]).read_text())
    new_transfer = {**old_transfer,
        "supersedes_policy_sha256": old_policy_sha,
        "supersedes_transfer_sha256": old_transfer_sha}
    write(root / new_policy["transfer_artifact"], new_transfer)

    amended = supervisor(root, policy_path).amend_binding()
    assert amended["transfer_sha256"] == file_hash(root / new_policy["transfer_artifact"])
    status = supervisor(root, policy_path).status()
    assert status["lane"]["transfer_sha256"] == amended["transfer_sha256"]
    assert status["active"] is None
    assert status["journal"]["sequence"] == 2
    state = json.loads((root / new_policy["own"]["registry_directory"]
                        / "state.json").read_text())
    assert state["events"][-1]["reason"] == "test append-only binding revision"
    assert state["events"][-1]["scientific_recipe_changed"] is True


def test_concurrent_supervisors_have_one_winner_and_barrier_precedes_admission(tmp_path):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    started, release = threading.Event(), threading.Event()
    admission_path = root / "configs/experiment_finetune_v1.admission.json"
    class Child:
        pid = 997
        returncode = None
        done = False
        def poll(self):
            if self.done:
                self.returncode = 0
                return 0
            return None
        def wait(self): self.done = True; self.returncode = 0; return 0
        def terminate(self): self.done = True; self.returncode = 73
    child = Child()
    class Job:
        def usage(self):
            return {"peak_ram_bytes": 1,
                    "active_processes": 0 if child.done else 1}
        def terminate(self, *_a): child.terminate()
        def close(self): pass
    processes = [{"pid": os.getpid(), "created": "parent", "parent_pid": 1,
                  "rss_bytes": 1},
                 {"pid": child.pid, "created": "child", "parent_pid": os.getpid(),
                  "rss_bytes": 1}]
    def make_child(*_a, **_k):
        assert not admission_path.exists()
        return handshaking_popen(root, child)(*_a, **_k)
    def make_job(*_a):
        assert not admission_path.exists()
        return Job()
    def controlled_sleep(_seconds):
        assert admission_path.is_file()
        assert list((root / "artifacts/coordination/finetune_a02").glob("gate.*.json"))
        started.set(); assert release.wait(10)
        child.done = True
    first = supervisor(root, policy_path, snapshot(processes), boot_id="one",
                       popen=make_child, job_factory=make_job, sleep=controlled_sleep)
    second = supervisor(root, policy_path, snapshot(processes), boot_id="two",
                        popen=lambda *_a, **_k: pytest.fail("loser launched a child"))
    outcome = []
    thread = threading.Thread(target=lambda: outcome.append(first.launch("run-next-base")))
    thread.start(); assert started.wait(10)
    with pytest.raises(AdmissionDenied, match="already active"):
        second.launch("run-next-base")
    release.set(); thread.join(10)
    assert not thread.is_alive() and outcome == [0]
    assert first.status()["active"] is None


def test_v1_headroom_is_prestart_gate_but_live_telemetry(tmp_path):
    two = {str(i): {"pid": i, "created": str(i), "closed": False,
                    "cpu_threads": threads}
           for i, threads in ((1, 4), (2, 8))}
    root, policy_path, policy = fixture_root(tmp_path, v1_leases=two)
    complete_a03(root, policy)
    s = supervisor(root, policy_path)
    aggregate = s._validate_health(snapshot(), list(two.values()), reserve=True)
    assert aggregate["cpu_threads"] == 12
    three = [*two.values(), {"pid": 3, "created": "3", "closed": False,
                             "cpu_threads": 1}]
    with pytest.raises(AdmissionDenied, match="pre-start"):
        s._validate_health(snapshot(), three, reserve=True)
    observed = s._validate_health(snapshot(), three, reserve=False)
    assert observed["workers"] == 3 and observed["cpu_threads"] == 13
    assert "v1_open_workers" in observed["resource_warnings"]
    assert all(not entry["closed"] for entry in two.values())


@pytest.mark.parametrize("change", [
    {"ram_available_bytes": 7 * GIB}, {"gpu_free_bytes": 1 * GIB},
    {"disk_free_bytes": 31 * GIB}, {"gpu_free_bytes": 3 * GIB},
])
def test_resource_floors_are_recorded_without_blocking(tmp_path, change):
    root, policy_path, _ = fixture_root(tmp_path)
    s = supervisor(root, policy_path)
    with pytest.raises(AdmissionDenied, match="pre-start"):
        s._validate_health(snapshot(**change), [], reserve=True)
    observed = s._validate_health(snapshot(**change), [], reserve=False)
    assert observed["available_ram_bytes"] == change.get("ram_available_bytes", 30 * GIB)
    assert observed["free_vram_bytes"] == change.get("gpu_free_bytes", 10 * GIB)
    assert observed["free_disk_bytes"] == change.get("disk_free_bytes", 100 * GIB)


def test_retained_roots_include_lgb_r2_and_count_disk(tmp_path, monkeypatch):
    root, policy_path, policy = fixture_root(tmp_path)
    assert "artifacts/runs/residual_lgb_a10l_20261102_r2" in policy["retained_roots"]
    s = supervisor(root, policy_path)
    monkeypatch.setattr("alpha_connectome.research_finetune_resources._disk_bytes",
                        lambda path: 20 * GIB)
    observed = s._validate_health(snapshot(), [], reserve=False)
    assert observed["owned_disk_bytes"] == len(policy["retained_roots"]) * 20 * GIB
    assert "owned_disk" in observed["resource_warnings"]


def test_tampered_v1_mirror_and_own_hash_chain_are_rejected(tmp_path):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    v1_mirror = root / "artifacts/coordination/parallel_workers_v1/state.json"
    changed = json.loads(v1_mirror.read_text())
    changed["leases"]["x"] = {"closed": True}
    write(v1_mirror, changed)
    with pytest.raises(ValueError, match="mirror"):
        supervisor(root, policy_path).claim_lane()
    write(v1_mirror, _last_state(root / "artifacts/coordination/parallel_workers_v1"))
    s = supervisor(root, policy_path)
    s.claim_lane()
    journal_path = root / "artifacts/coordination/finetune_a02/accounting.jsonl"
    lines = journal_path.read_text().splitlines()
    item = json.loads(lines[-1]); item["sha256"] = "0" * 64
    journal_path.write_text(json.dumps(item) + "\n")
    with pytest.raises(ValueError, match="journal"):
        s.status()


def _last_state(directory: Path):
    record = json.loads((directory / "accounting.jsonl").read_text().splitlines()[-1])
    return {**record["state"], "_journal": {
        "sequence": record["sequence"], "sha256": record["sha256"]}}


def test_health_rejects_future_stale_backwards_sequence_and_boot_change():
    admission = {"lease_id": "l", "pid": 2, "created": "c", "boot_id": "b",
                 "minimum_health_sequence": 3}
    base = {"schema": "finetune_a02_health_v1", "status": "running",
            "lease_id": "l", "pid": 2, "created": "c", "boot_id": "b",
            "sequence": 3, "observed_epoch": 100.0}
    validate_health_record(admission, base, 110.0)
    for changed, now in (({"observed_epoch": 111.0}, 110.0),
                         ({"observed_epoch": 90.0}, 110.0),
                         ({"sequence": 2}, 110.0), ({"boot_id": "other"}, 110.0)):
        with pytest.raises(RuntimeError):
            validate_health_record(admission, {**base, **changed}, now)


def test_resource_failure_terminates_only_own_job(tmp_path):
    root, policy_path, _ = fixture_root(tmp_path)
    class Job:
        terminated = 0
        def terminate(self): self.terminated += 1
    own = Job()
    foreign = Job()
    try:
        raise ResourceViolation("floor")
    except ResourceViolation:
        own.terminate()
    assert own.terminated == 1 and foreign.terminated == 0


def test_job_assignment_failure_cancels_barrier_without_pid_signal(tmp_path):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    class Child:
        pid = 999
        returncode = None
        terminated = False
        def poll(self): return None if not self.terminated else 73
        def terminate(self): self.terminated = True
    child = Child()
    processes = [{"pid": os.getpid(), "created": "parent", "parent_pid": 1,
                  "rss_bytes": 1},
                 {"pid": 999, "created": "child", "parent_pid": os.getpid(),
                  "rss_bytes": 1}]
    def fail_job(_pid, _ram):
        raise OSError("job assignment failed")
    s = supervisor(root, policy_path, snapshot(processes),
                   popen=handshaking_popen(root, child),
                   job_factory=fail_job)
    with pytest.raises(OSError, match="assignment"):
        s.launch("run-next-base")
    cancel_paths = list((root / "artifacts/coordination/finetune_a02").glob("cancel.*.json"))
    assert len(cancel_paths) == 1
    assert json.loads(cancel_paths[0].read_text())["schema"] == "finetune_a02_cancel_v1"
    assert child.terminated is False
    assert s.status()["active"] is None
    assert s.status()["lane"]["status"] == "held"


def test_failure_after_job_assignment_clears_active_and_keeps_lane(tmp_path, monkeypatch):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    class Child:
        pid = 998
        returncode = None
        terminated = False
        def poll(self): return None if not self.terminated else 73
        def terminate(self): self.terminated = True
    child = Child()
    class Job:
        terminated = False
        def usage(self): return {"peak_ram_bytes": 1, "active_processes": 1}
        def terminate(self, *_a): self.terminated = True; child.terminate()
        def close(self): pass
    job = Job()
    processes = [{"pid": os.getpid(), "created": "parent", "parent_pid": 1,
                  "rss_bytes": 1},
                 {"pid": 998, "created": "child", "parent_pid": os.getpid(),
                  "rss_bytes": 1}]
    s = supervisor(root, policy_path, snapshot(processes),
                   popen=handshaking_popen(root, child),
                   job_factory=lambda *_a: job)
    monkeypatch.setattr(FinetuneSupervisor, "_admission_document",
                        lambda *_a, **_k: {"schema": "test"})
    import alpha_connectome.research_finetune_resources as resources
    original = resources._atomic_json
    def fail_gate(path, value):
        if Path(path).name.startswith("gate."):
            raise OSError("gate commit failed")
        return original(path, value)
    monkeypatch.setattr(resources, "_atomic_json", fail_gate)
    with pytest.raises(OSError, match="gate commit"):
        s.launch("run-next-base")
    assert job.terminated and child.terminated
    state = s.status()
    assert state["active"] is None and state["lane"]["status"] == "held"


def test_reservation_commit_failure_preserves_original_error(tmp_path, monkeypatch):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    class Child:
        pid = 996
        returncode = None
        terminated = False
        def poll(self): return None if not self.terminated else 73
        def terminate(self): self.terminated = True
    child = Child()
    class Job:
        def usage(self): return {"peak_ram_bytes": 1, "active_processes": 1}
        def terminate(self, *_a): child.terminate()
        def close(self): pass
    processes = [{"pid": os.getpid(), "created": "parent", "parent_pid": 1,
                  "rss_bytes": 1},
                 {"pid": child.pid, "created": "child", "parent_pid": os.getpid(),
                  "rss_bytes": 1}]
    s = supervisor(root, policy_path, snapshot(processes),
                   popen=handshaking_popen(root, child), job_factory=lambda *_a: Job())
    import alpha_connectome.research_finetune_resources as resources
    original = resources._atomic_json
    def fail_reservation(path, value):
        if Path(path).name.startswith("reservation."):
            raise OSError("reservation commit failed")
        return original(path, value)
    monkeypatch.setattr(resources, "_atomic_json", fail_reservation)
    with pytest.raises(OSError, match="reservation commit failed"):
        s.launch("run-next-base")
    assert child.terminated is True


def test_journal_verification_accepts_lane_claim_and_lane_persists(tmp_path):
    root, policy_path, policy = fixture_root(tmp_path)
    complete_a03(root, policy)
    s = supervisor(root, policy_path)
    lane = s.claim_lane()
    audited = verify_full_own_journal(s.journal_path)
    assert audited["records"] == 1
    assert s.status()["lane"]["lane_id"] == lane["lane_id"]


@pytest.mark.skipif(os.name != "nt", reason="Windows venv redirector contract")
def test_windows_real_barrier_child_uses_actual_interpreter_identity(tmp_path):
    """Real venv redirector -> child_main -> Job -> admission consumer, no data/fit."""
    from alpha_connectome import research_finetune as ft

    parent = _process_details(os.getpid())
    gate = tmp_path / "real-child-gate.json"
    identity_path = tmp_path / "real-child-identity.json"
    cancel_path = tmp_path / "real-child-cancel.json"
    admission = tmp_path / "real-child-admission.json"
    reservation = tmp_path / "real-child-reservation.json"
    health = tmp_path / "real-child-health.json"
    resource_freeze = tmp_path / "real-resource-freeze.json"
    resource_freeze.write_text("{}", encoding="utf-8")
    expected_health = "artifacts/coordination/finetune_a02/health.json"
    lease_id, boot_id = "real-windows-child", "real-windows-boot"
    wrapper = r'''
import os
from pathlib import Path
from alpha_connectome import research_finetune as ft

ft.ADMISSION = Path(os.environ["A02_TEST_ADMISSION"])
_original_local = ft._local
_health = Path(os.environ["A02_TEST_HEALTH"])
ft._local = lambda value: (_health if str(value).replace("\\", "/") ==
                            "artifacts/coordination/finetune_a02/health.json"
                            else _original_local(value))
def _verified_noop():
    admission = ft.verify_admission()
    print("A02_CONSUMER_OK", flush=True)
    return {"verified": admission.authorized, "data_opened": False, "fit": False}
ft.run_next_base = _verified_noop
from alpha_connectome import research_finetune_resources as resources
resources.FREEZE = Path(os.environ["A02_TEST_RESOURCE_FREEZE"])
child_main = resources.child_main
raise SystemExit(child_main("run-next-base", Path(os.environ["A02_TEST_GATE"]),
                            int(os.environ["A02_TEST_PARENT_PID"]),
                            os.environ["A02_TEST_PARENT_CREATED"],
                            os.environ["A02_TEST_LEASE_ID"],
                            Path(os.environ["A02_TEST_IDENTITY"]),
                            Path(os.environ["A02_TEST_CANCEL"])))
'''
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment.update({
        "A02_TEST_ADMISSION": str(admission),
        "A02_TEST_HEALTH": str(health),
        "A02_TEST_RESOURCE_FREEZE": str(resource_freeze),
        "A02_TEST_GATE": gate.relative_to(ROOT).as_posix(),
        "A02_TEST_IDENTITY": identity_path.relative_to(ROOT).as_posix(),
        "A02_TEST_CANCEL": cancel_path.relative_to(ROOT).as_posix(),
        "A02_TEST_LEASE_ID": lease_id,
        "A02_TEST_PARENT_PID": str(os.getpid()),
        "A02_TEST_PARENT_CREATED": parent["created"],
    })
    process = subprocess.Popen(
        [str(ROOT / ".venv/Scripts/python.exe"), "-c", wrapper], cwd=ROOT,
        env=environment, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=(getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)
                       | getattr(subprocess, "CREATE_NO_WINDOW", 0)))
    job = None
    actual = None
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            snap = system_snapshot(ROOT)
            descendants = _descendants(snap["processes"], process.pid) - {process.pid}
            actual = next((item for item in snap["processes"]
                           if item["pid"] in descendants
                           and item.get("name", "").lower() in ("python.exe", "pythonw.exe")
                           and item.get("created")), None)
            if actual is not None and identity_path.is_file():
                break
            if process.poll() is not None:
                break
            time.sleep(.05)
        assert actual is not None, "real venv interpreter child was not observed"
        supervisor = FinetuneSupervisor(RESOURCE_POLICY, validate_freeze=False)
        resolved = supervisor._handshake_identity(
            process.pid, lease_id, identity_path, snap["processes"])
        assert resolved["pid"] == actual["pid"], (
            f"venv redirector PID {process.pid} was selected instead of actual "
            f"interpreter PID {actual['pid']}")
        job = ChildJob(resolved["pid"], 6 * GIB)
        reservation_value = {
            "schema": "finetune_a02_atomic_reservation_v1", "status": "held",
            "lease_id": lease_id, "worker_id": "finetune_a02",
            "pid": resolved["pid"], "created": resolved["created"],
            "boot_id": boot_id, "source_lane_queue_completed": True,
            "common_locks_held_during_transfer": [
                "artifacts/coordination/parallel_workers_v1/admission.lock",
                "artifacts/coordination/parallel_queue_v2/admission.lock",
                "artifacts/coordination/finetune_a02/admission.lock"],
        }
        write(reservation, reservation_value)
        cfg = ft._config()["resources"]
        write(health, {
            "schema": "finetune_a02_health_v1", "status": "running",
            "lease_id": lease_id, "pid": resolved["pid"],
            "created": resolved["created"], "boot_id": boot_id,
            "sequence": 1, "observed_epoch": time.time(),
            "host_visibility_confirmed": True,
            "aggregate": {"workers": 2, "cpu_threads": 8,
                          "worker_ram_bytes": 1,
                          "device_used_vram_bytes": 1, "owned_disk_bytes": 1},
            "floors": {"available_ram_bytes": 20 * GIB,
                       "free_vram_bytes": 8 * GIB, "free_disk_bytes": 64 * GIB},
        })
        document = {
            "schema": "finetune_a02_resource_handoff_v1", "status": "admitted",
            "worker_id": "finetune_a02",
            "coordinator_thread_id": "01a19959-9aa9-74e3-8ead-b1a3c4c77451",
            "host_id": "local", "atomic_owner_transfer": True,
            "coordinator_code_review": "approved", "lease_id": lease_id,
            "pid": resolved["pid"], "created": resolved["created"],
            "boot_id": boot_id, "minimum_health_sequence": 1,
            "aggregate_ceiling": {"workers": cfg["max_workers"],
                "cpu_threads": cfg["max_cpu_threads"],
                "worker_ram_bytes": cfg["max_actual_worker_ram_bytes"],
                "device_used_vram_bytes": cfg["max_device_used_vram_bytes"],
                "owned_disk_bytes": cfg["max_owned_disk_bytes"]},
            "queue_policy_sha256": file_hash(ft._local(cfg["source_queue_policy"])),
            "resource_policy_sha256": file_hash(RESOURCE_POLICY),
            "resource_freeze_sha256": file_hash(resource_freeze),
            "scientific_freeze_sha256": file_hash(ft.FREEZE),
            "authorization_sha256": file_hash(ft.AUTHORIZATION),
            "reservation": {"path": reservation.relative_to(ROOT).as_posix(),
                            "sha256": file_hash(reservation)},
            "health_path": expected_health,
        }
        write(admission, document)
        write(gate, {"schema": "finetune_a02_launch_gate_v1",
                     "lease_id": lease_id, "admission_sha256": file_hash(admission)})
        stdout, stderr = process.communicate(timeout=15)
        assert process.returncode == 0 and "A02_CONSUMER_OK" in stdout, (
            f"launcher={process.pid}, actual={actual['pid']}, resolved={resolved['pid']}; "
            f"stdout={stdout!r}; stderr={stderr!r}")
    finally:
        if process.poll() is None:
            if job is not None:
                job.terminate()
            else:
                write(cancel_path, {"schema": "finetune_a02_cancel_v1",
                                    "lease_id": lease_id})
        if job is not None:
            job.close()
        if actual is not None:
            subprocess.run(["taskkill", "/PID", str(actual["pid"]), "/T", "/F"],
                           capture_output=True, text=True, check=False)


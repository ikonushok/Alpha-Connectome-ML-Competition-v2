"""Fail-closed external resource supervisor for A02.

The supervisor owns only the new A02 coordination directory.  Existing v1 and
v2 journals are authoritative read-only inputs.  A source-lane transfer is
accepted only after A03 has a sealed artifact inventory and no A03 process or
lease remains alive.  The lane remains claimed between one-process A02 fits.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from .research import canonical_hash, file_hash, utc_now
from .research_parallel import (
    WorkerBusy,
    _atomic_json,
    _descendants,
    _digest,
    _disk_bytes,
    _file_lock,
    _last_record,
    _matches,
    _owned_path,
    _process_details,
    system_snapshot,
)


ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "configs/experiment_finetune_resources_v1.json"
FREEZE = ROOT / "configs/experiment_finetune_resources_v1.r4.freeze.json"


class AdmissionDenied(WorkerBusy):
    """No A02 child was admitted; existing processes remain untouched."""


class ResourceViolation(RuntimeError):
    """The owned A02 child must stop cooperatively; foreign work is untouched."""


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _finite_nonnegative(value) -> bool:
    return type(value) in (int, float) and value >= 0


def _state_without_journal(state: dict) -> dict:
    return {key: value for key, value in state.items() if key != "_journal"}


class ChildJob:
    """Windows Job assigned to an already-created child, with kill-on-close."""

    def __init__(self, pid: int, ram_bytes: int):
        if os.name != "nt":
            raise OSError("Windows Job accounting required for real A02 workers")
        from ctypes import wintypes as w

        class Basic(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64),
                        ("flags", w.DWORD), ("min_ws", ctypes.c_size_t),
                        ("max_ws", ctypes.c_size_t), ("processes", w.DWORD),
                        ("affinity", ctypes.c_size_t), ("priority", w.DWORD),
                        ("scheduling", w.DWORD)]

        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in
                        ("read_ops", "write_ops", "other_ops", "read_bytes",
                         "write_bytes", "other_bytes")]

        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", IO),
                        ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t),
                        ("peak_process", ctypes.c_size_t),
                        ("peak_job", ctypes.c_size_t)]

        class Accounting(ctypes.Structure):
            _fields_ = [(name, ctypes.c_int64) for name in
                        ("user", "kernel", "period_user", "period_kernel")]
            _fields_ += [(name, w.DWORD) for name in
                         ("faults", "total", "active", "terminated")]

        self.Extended, self.Accounting = Extended, Accounting
        self.kernel = kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        kernel.CreateJobObjectW.restype = w.HANDLE
        kernel.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        kernel.OpenProcess.restype = w.HANDLE
        kernel.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        kernel.AssignProcessToJobObject.restype = w.BOOL
        kernel.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int,
                                                   ctypes.c_void_p, w.DWORD]
        kernel.SetInformationJobObject.restype = w.BOOL
        kernel.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int,
                                                     ctypes.c_void_p, w.DWORD,
                                                     ctypes.POINTER(w.DWORD)]
        kernel.QueryInformationJobObject.restype = w.BOOL
        kernel.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
        kernel.TerminateJobObject.restype = w.BOOL
        kernel.CloseHandle.argtypes = [w.HANDLE]
        self.handle = kernel.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        process = kernel.OpenProcess(0x0100 | 0x0400 | 0x1000, False, int(pid))
        if not process:
            kernel.CloseHandle(self.handle)
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limit = Extended()
            # JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            limit.basic.flags, limit.job_memory = 0x200 | 0x2000, int(ram_bytes)
            if (not kernel.SetInformationJobObject(self.handle, 9, ctypes.byref(limit),
                                                   ctypes.sizeof(limit))
                    or not kernel.AssignProcessToJobObject(self.handle, process)):
                error = ctypes.get_last_error()
                kernel.CloseHandle(self.handle)
                raise ctypes.WinError(error)
        finally:
            kernel.CloseHandle(process)

    def usage(self) -> dict:
        accounting, extended = self.Accounting(), self.Extended()
        for kind, value in ((1, accounting), (9, extended)):
            if not self.kernel.QueryInformationJobObject(
                    self.handle, kind, ctypes.byref(value), ctypes.sizeof(value), None):
                raise ctypes.WinError(ctypes.get_last_error())
        return {"cpu_seconds": (accounting.user + accounting.kernel) / 1e7,
                "peak_ram_bytes": int(extended.peak_job),
                "active_processes": int(accounting.active)}

    def terminate(self, exit_code: int = 73) -> None:
        if not self.kernel.TerminateJobObject(self.handle, exit_code):
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.kernel.CloseHandle(self.handle)
            self.handle = None


class FinetuneSupervisor:
    def __init__(self, policy_path: Path | str = POLICY, *, root: Path | None = None,
                 snapshot=None, popen=None, job_factory=None, clock=None,
                 epoch=None, sleep=None, boot_id=None, validate_freeze=True):
        self.policy_path = Path(policy_path).resolve()
        self.root = Path(root).resolve() if root else self.policy_path.parent.parent
        self.policy = _json(self.policy_path)
        self.snapshot = snapshot or (lambda: system_snapshot(self.root))
        self.popen = popen or subprocess.Popen
        self.job_factory = job_factory or ChildJob
        self.clock = clock or time.monotonic
        self.epoch = epoch or time.time
        self.sleep = sleep or time.sleep
        self.boot_id = boot_id or uuid.uuid4().hex
        self._validate_policy()
        if validate_freeze:
            self._validate_freeze()
        p = self.policy
        self.v1_policy_path = _owned_path(self.root, p["v1"]["policy"])
        self.v2_policy_path = _owned_path(self.root, p["source_lane"]["policy"])
        self.v1_directory = _owned_path(self.root, p["v1"]["registry_directory"])
        self.v2_directory = _owned_path(self.root, p["source_lane"]["registry_directory"])
        self.directory = _owned_path(self.root, p["own"]["registry_directory"])
        self.journal_path = self.directory / "accounting.jsonl"
        self.state_path = self.directory / "state.json"
        self.health_path = self.directory / "health.json"

    def _validate_policy(self) -> None:
        p = self.policy
        if (p.get("schema") != "finetune_a02_resources_v1"
                or p.get("timeouts_enabled") is not False
                or p.get("evict_foreign_processes") is not False
                or p.get("one_fit_per_process") is not True
                or p.get("health_freshness_seconds") != 15):
            raise ValueError("invalid A02 resource policy")
        own, limits = p.get("own", {}), p.get("limits", {})
        expected_own = {"worker_id": "finetune_a02", "cpu_threads": 4,
                        "max_ram_bytes": 6 * 1024**3,
                        "max_vram_bytes": 4 * 1024**3,
                        "max_disk_bytes": 12 * 1024**3}
        expected_limits = {"max_workers": 3, "max_cpu_threads": 16,
                           "max_actual_worker_ram_bytes": 40 * 1024**3,
                           "max_device_used_vram_bytes": 12 * 1024**3,
                           "max_owned_disk_bytes": 96 * 1024**3,
                           "minimum_available_ram_bytes": 8 * 1024**3,
                           "minimum_free_vram_bytes": 2 * 1024**3,
                           "minimum_free_disk_bytes": 32 * 1024**3}
        if (any(own.get(k) != v for k, v in expected_own.items())
                or any(limits.get(k) != v for k, v in expected_limits.items())):
            raise ValueError("A02 resource envelope changed")
        roots = p.get("retained_roots", [])
        if ("artifacts/runs/residual_lgb_a10l_20261102_r2" not in roots
                or len(roots) != len(set(roots))):
            raise ValueError("A02 retained roots incomplete")

    def _validate_freeze(self) -> None:
        freeze = self.root / FREEZE.relative_to(ROOT)
        if not freeze.is_file():
            raise ValueError("A02 resource validation freeze missing")
        value = _json(freeze)
        expected = resource_source_hashes(self.root, self.policy_path)
        if (value.get("schema") != "finetune_a02_resources_freeze_v1"
                or value.get("status") != "validated"
                or value.get("files_sha256") != expected
                or value.get("real_transfer_performed") is not False):
            raise ValueError("A02 resource validation freeze changed")

    @contextmanager
    def _locks(self):
        timeout = self.policy["lock_timeout_seconds"]
        with _file_lock(self.v1_directory / "admission.lock", timeout):
            with _file_lock(self.v2_directory / "admission.lock", timeout):
                with _file_lock(self.directory / "admission.lock", timeout):
                    yield

    @staticmethod
    def _authoritative_state(directory: Path, schema: str, policy_sha: str) -> dict:
        journal, mirror = directory / "accounting.jsonl", directory / "state.json"
        if not journal.is_file() or not mirror.is_file():
            raise AdmissionDenied(f"{schema} authoritative state unavailable")
        record = _last_record(journal)
        checksum = record.pop("sha256")
        if (_digest(record) != checksum or record.get("previous") is None
                or record.get("state", {}).get("schema") != schema
                or record["state"].get("policy_sha256") != policy_sha):
            raise ValueError(f"{schema} journal head invalid")
        mirror_value = _json(mirror)
        journal_link = mirror_value.pop("_journal", None)
        if (mirror_value != record["state"]
                or journal_link != {"sequence": record["sequence"], "sha256": checksum}):
            raise ValueError(f"{schema} journal/mirror mismatch")
        return record["state"]

    def _v1_state(self) -> dict:
        return self._authoritative_state(
            self.v1_directory, "parallel_state_v1", _digest(_json(self.v1_policy_path)))

    def _v2_state(self) -> dict:
        return self._authoritative_state(
            self.v2_directory, "parallel_queue_state_v2", _digest(_json(self.v2_policy_path)))

    def _state(self) -> dict:
        if not self.journal_path.exists():
            if self.state_path.exists():
                raise ValueError("A02 mirror exists without journal")
            return {"schema": "finetune_a02_resource_state_v1",
                    "policy_sha256": file_hash(self.policy_path),
                    "lane": None, "active": None, "events": [],
                    "_journal": {"sequence": 0, "sha256": "0" * 64}}
        record = _last_record(self.journal_path)
        checksum = record.pop("sha256")
        if (_digest(record) != checksum
                or record.get("state", {}).get("schema")
                != "finetune_a02_resource_state_v1"
                or record["state"].get("policy_sha256") != file_hash(self.policy_path)):
            raise ValueError("A02 journal head invalid")
        state = record["state"]
        if not self.state_path.is_file() or _json(self.state_path) != state:
            raise ValueError("A02 journal/mirror mismatch")
        state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}
        return state

    def _commit(self, state: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        prior = state.pop("_journal", {"sequence": 0, "sha256": "0" * 64})
        record = {"sequence": prior["sequence"] + 1, "previous": prior["sha256"],
                  "state": state}
        checksum = _digest(record)
        with self.journal_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({**record, "sha256": checksum}, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        _atomic_json(self.state_path, state)
        state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}

    def _validate_completion_and_transfer(self) -> dict:
        p = self.policy
        if p.get("execution_enabled") is not True:
            raise AdmissionDenied("A02 resource execution is not enabled")
        evidence = _owned_path(self.root, p["source_lane"]["evidence_directory"])
        manifest_path, sidecar = evidence / "artifact_manifest.json", evidence / "artifact_manifest.sha256"
        publication_path = evidence / "publication.json"
        if not (manifest_path.is_file() and sidecar.is_file() and publication_path.is_file()):
            raise AdmissionDenied("A03 has not completed publication and close")
        manifest_sha = file_hash(manifest_path)
        if sidecar.read_text(encoding="ascii").strip() != manifest_sha:
            raise ValueError("A03 manifest sidecar mismatch")
        manifest = _json(manifest_path)
        files = manifest.get("files", {})
        if (manifest.get("schema") != p["source_lane"]["manifest_schema"]
                or manifest.get("status") != "completed"
                or manifest.get("files_sha256") != canonical_hash(files)):
            raise AdmissionDenied("A03 artifact inventory is not completed")
        for relative in p["source_lane"]["required_files"]:
            path = evidence / relative
            item = files.get(relative)
            if (not path.is_file() or not isinstance(item, dict)
                    or item.get("sha256") != file_hash(path)
                    or item.get("bytes") != path.stat().st_size):
                raise AdmissionDenied(f"A03 inventory missing or changed: {relative}")
        publication = _json(publication_path)
        result_path = evidence / "benchmark/result.json"
        result = _json(result_path)
        if (publication.get("status") != "published"
                or publication.get("result_sha256") != file_hash(result_path)
                or result.get("status") != "complete"
                or result.get("membership_sha256")
                != p["source_lane"]["comparison_membership_sha256"]):
            raise AdmissionDenied("A03 publication is not exact U512 completion")
        transfer_path = _owned_path(self.root, p["transfer_artifact"])
        if not transfer_path.is_file():
            raise AdmissionDenied("coordinator transfer artifact is absent")
        transfer = _json(transfer_path)
        required = {
            "schema": "finetune_a02_lane_transfer_v1", "status": "transferred",
            "coordinator_thread_id": p["coordinator_thread_id"],
            "host_id": p["host_id"], "source_worker_id": "zero_a03",
            "a03_manifest_sha256": manifest_sha,
            "a03_publication_sha256": file_hash(publication_path),
            "a03_files_sha256": manifest["files_sha256"],
            "comparison_membership_sha256": p["source_lane"]["comparison_membership_sha256"],
            "resource_freeze_sha256": file_hash(self.root / FREEZE.relative_to(ROOT)),
            "coordinator_code_review": "approved",
        }
        if any(transfer.get(key) != value for key, value in required.items()):
            raise AdmissionDenied("coordinator transfer does not bind completed A03")
        ack = transfer.get("stop_at_handoff_ack", {})
        if (set(ack) != {"owner_thread_id", "message_sha256"}
                or not all(isinstance(value, str) and value for value in ack.values())):
            raise AdmissionDenied("A03 owner stop-at-handoff ACK is not bound")
        return {"transfer_sha256": file_hash(transfer_path),
                "manifest_sha256": manifest_sha,
                "publication_sha256": file_hash(publication_path)}

    @staticmethod
    def _open(state: dict) -> list[dict]:
        return [dict(entry) for entry in state.get("leases", {}).values()
                if not entry.get("closed")]

    def _assert_a03_absent(self, v2: dict, processes: list[dict]) -> None:
        leases = list(v2.get("leases", {}).values())
        if any(not entry.get("closed") for entry in leases):
            raise AdmissionDenied("A03 v2 lease is still open")
        for entry in leases:
            if _matches(processes, entry):
                raise AdmissionDenied("A03 process identity is still alive")
            root = next((p for p in processes if p.get("pid") == entry.get("pid")
                         and p.get("created") == entry.get("created")), None)
            if root and _descendants(processes, root["pid"]):
                raise AdmissionDenied("A03 process tree is still alive")
            for child in entry.get("children", []):
                if _matches(processes, child):
                    raise AdmissionDenied("A03 child is still alive")

    def _validate_health(self, health: dict, v1_open: list[dict], *, child=None,
                         reserve: bool) -> dict:
        required = ("ram_available_bytes", "disk_free_bytes", "gpu_free_bytes",
                    "gpu_total_bytes", "logical_cpus")
        if (health.get("host_visibility_confirmed") is not True
                or health.get("gpu_available") is not True
                or not isinstance(health.get("processes"), list)
                or any(not _finite_nonnegative(health.get(key)) or not health[key]
                       for key in required)):
            raise AdmissionDenied("incomplete host resource telemetry")
        p, own, limits = self.policy, self.policy["own"], self.policy["limits"]
        workers = len(v1_open) + (1 if child else 0)
        threads = sum(int(entry["cpu_threads"]) for entry in v1_open) + (own["cpu_threads"] if child else 0)
        if (len(v1_open) > p["v1"]["maximum_open_workers_before_a02"]
                or sum(int(e["cpu_threads"]) for e in v1_open)
                > p["v1"]["maximum_open_cpu_threads_before_a02"]
                or workers > limits["max_workers"] or threads > limits["max_cpu_threads"]):
            raise AdmissionDenied("aggregate worker or CPU-thread ceiling")
        pids = [int(e["pid"]) for e in v1_open]
        if child:
            pids.append(int(child["pid"]))
        members = set()
        for pid in pids:
            members |= _descendants(health["processes"], pid)
        actual_ram = sum(int(proc.get("rss_bytes", 0)) for proc in health["processes"]
                         if proc.get("pid") in members)
        used_vram = int(health["gpu_total_bytes"]) - int(health["gpu_free_bytes"])
        retained = sum(_disk_bytes(_owned_path(self.root, path)) for path in p["retained_roots"])
        if (actual_ram > limits["max_actual_worker_ram_bytes"]
                or used_vram > limits["max_device_used_vram_bytes"]
                or retained > limits["max_owned_disk_bytes"]
                or health["ram_available_bytes"] < limits["minimum_available_ram_bytes"]
                or health["gpu_free_bytes"] < limits["minimum_free_vram_bytes"]
                or health["disk_free_bytes"] < limits["minimum_free_disk_bytes"]):
            raise ResourceViolation("aggregate resource ceiling/floor violated")
        if reserve:
            if (workers + 1 > limits["max_workers"]
                    or threads + own["cpu_threads"] > limits["max_cpu_threads"]
                    or health["ram_available_bytes"]
                    < limits["minimum_available_ram_bytes"] + own["max_ram_bytes"]
                    or health["gpu_free_bytes"]
                    < limits["minimum_free_vram_bytes"] + own["max_vram_bytes"]
                    or used_vram + own["max_vram_bytes"]
                    > limits["max_device_used_vram_bytes"]
                    or retained + own["max_disk_bytes"] > limits["max_owned_disk_bytes"]
                    or health["disk_free_bytes"]
                    < limits["minimum_free_disk_bytes"] + own["max_disk_bytes"]):
                raise AdmissionDenied("resources cannot cover A02 envelope")
        return {"workers": workers, "cpu_threads": threads,
                "worker_ram_bytes": actual_ram,
                "device_used_vram_bytes": used_vram,
                "owned_disk_bytes": retained,
                "available_ram_bytes": int(health["ram_available_bytes"]),
                "free_vram_bytes": int(health["gpu_free_bytes"]),
                "free_disk_bytes": int(health["disk_free_bytes"])}

    def claim_lane(self) -> dict:
        """Claim completed A03 lane; no process is launched and no data is read."""
        with self._locks():
            binding = self._validate_completion_and_transfer()
            v1, v2, state = self._v1_state(), self._v2_state(), self._state()
            health = self.snapshot()  # deliberately fresh and after all three locks
            self._assert_a03_absent(v2, health.get("processes", []))
            self._validate_health(health, self._open(v1), reserve=False)
            if state.get("active"):
                raise AdmissionDenied("A02 child already active")
            if state.get("lane"):
                if state["lane"].get("transfer_sha256") != binding["transfer_sha256"]:
                    raise AdmissionDenied("A02 lane belongs to another transfer")
                return dict(state["lane"])
            lane = {"status": "held", "lane_id": uuid.uuid4().hex,
                    **binding, "claimed_utc": utc_now(), "boot_id": self.boot_id}
            state["lane"] = lane
            state["events"].append({"event": "lane_claimed", "lane_id": lane["lane_id"]})
            self._commit(state)
            return dict(lane)

    def _child_identity(self, pid: int, processes: list[dict]) -> dict:
        process = next((item for item in processes if item.get("pid") == pid), None)
        if not process or not process.get("created"):
            raise AdmissionDenied("new A02 child identity unavailable")
        return {"pid": int(pid), "created": str(process["created"])}

    def _health_record(self, lease: dict, aggregate: dict, sequence: int,
                       status="running") -> dict:
        return {"schema": "finetune_a02_health_v1", "status": status,
                "lease_id": lease["lease_id"], "pid": lease["pid"],
                "created": lease["created"], "boot_id": lease["boot_id"],
                "sequence": sequence, "observed_epoch": self.epoch(),
                "observed_utc": datetime.now(timezone.utc).isoformat(),
                "host_visibility_confirmed": True,
                "aggregate": {key: aggregate[key] for key in
                              ("workers", "cpu_threads", "worker_ram_bytes",
                               "device_used_vram_bytes", "owned_disk_bytes")},
                "floors": {"available_ram_bytes": aggregate["available_ram_bytes"],
                           "free_vram_bytes": aggregate["free_vram_bytes"],
                           "free_disk_bytes": aggregate["free_disk_bytes"]}}

    def _admission_document(self, lease: dict, reservation_path: Path,
                            reservation_sha: str, health_sequence: int) -> dict:
        from .research_finetune import AUTHORIZATION, FREEZE as SCIENCE_FREEZE
        cfg = self.policy["limits"]
        return {"schema": "finetune_a02_resource_handoff_v1", "status": "admitted",
                "worker_id": "finetune_a02",
                "coordinator_thread_id": self.policy["coordinator_thread_id"],
                "host_id": self.policy["host_id"], "atomic_owner_transfer": True,
                "coordinator_code_review": "approved", "lease_id": lease["lease_id"],
                "pid": lease["pid"], "created": lease["created"],
                "boot_id": lease["boot_id"], "minimum_health_sequence": health_sequence,
                "aggregate_ceiling": {"workers": cfg["max_workers"],
                    "cpu_threads": cfg["max_cpu_threads"],
                    "worker_ram_bytes": cfg["max_actual_worker_ram_bytes"],
                    "device_used_vram_bytes": cfg["max_device_used_vram_bytes"],
                    "owned_disk_bytes": cfg["max_owned_disk_bytes"]},
                "queue_policy_sha256": file_hash(self.v2_policy_path),
                "resource_policy_sha256": file_hash(self.policy_path),
                "resource_freeze_sha256": file_hash(self.root / FREEZE.relative_to(ROOT)),
                "scientific_freeze_sha256": file_hash(SCIENCE_FREEZE),
                "authorization_sha256": file_hash(AUTHORIZATION),
                "reservation": {"path": reservation_path.relative_to(self.root).as_posix(),
                                "sha256": reservation_sha},
                "health_path": self.health_path.relative_to(self.root).as_posix()}

    def launch(self, action: str) -> int:
        """Launch exactly one barriered child and monitor it to process exit."""
        if action not in self.policy["own"]["allowed_actions"]:
            raise ValueError("A02 action outside resource scope")
        lane = self.claim_lane()
        child = job = gate = None
        lease = None
        try:
            with self._locks():
                binding = self._validate_completion_and_transfer()
                v1, v2, state = self._v1_state(), self._v2_state(), self._state()
                if (not state.get("lane") or state["lane"]["lane_id"] != lane["lane_id"]
                        or state["lane"]["transfer_sha256"] != binding["transfer_sha256"]):
                    raise AdmissionDenied("A02 lane claim changed")
                if state.get("active"):
                    raise AdmissionDenied("another A02 supervisor won admission")
                before = self.snapshot()  # after locks
                self._assert_a03_absent(v2, before.get("processes", []))
                self._validate_health(before, self._open(v1), reserve=True)
                supervisor_identity = self._child_identity(os.getpid(), before["processes"])
                lease_id = uuid.uuid4().hex
                gate = self.directory / f"gate.{lease_id}.json"
                command = [str(self.root / ".venv/Scripts/python.exe"),
                           str(self.root / "scripts/supervise_finetune.py"),
                           "child", action, gate.relative_to(self.root).as_posix(),
                           str(supervisor_identity["pid"]), supervisor_identity["created"]]
                child = self.popen(command, cwd=self.root)
                # Child is limited to barrier polling until this parent commits admission.
                after = self.snapshot()
                identity = self._child_identity(child.pid, after["processes"])
                job = self.job_factory(child.pid, self.policy["own"]["max_ram_bytes"])
                lease = {"lease_id": lease_id, **identity, "action": action,
                         "boot_id": self.boot_id, "status": "running",
                         "started_epoch": self.epoch()}
                aggregate = self._validate_health(after, self._open(v1), child=lease,
                                                  reserve=False)
                reservation = {"schema": "finetune_a02_atomic_reservation_v1",
                    "status": "held", "lease_id": lease_id, "worker_id": "finetune_a02",
                    **identity, "action": action, "boot_id": self.boot_id,
                    "lane_id": lane["lane_id"], "source_lane_queue_completed": True,
                    "common_locks_held_during_transfer": [
                        "artifacts/coordination/parallel_workers_v1/admission.lock",
                        "artifacts/coordination/parallel_queue_v2/admission.lock",
                        "artifacts/coordination/finetune_a02/admission.lock"],
                    "transfer_sha256": binding["transfer_sha256"]}
                reservation_path = self.directory / f"reservation.{lease_id}.json"
                _atomic_json(reservation_path, reservation)
                health = self._health_record(lease, aggregate, 1)
                _atomic_json(self.health_path, health)
                admission = self._admission_document(
                    lease, reservation_path, file_hash(reservation_path), 1)
                admission_path = self.root / "configs/experiment_finetune_v1.admission.json"
                _atomic_json(admission_path, admission)
                lease["admission_sha256"] = file_hash(admission_path)
                lease["reservation_path"] = reservation_path.relative_to(self.root).as_posix()
                state["active"] = lease
                state["events"].append({"event": "child_admitted", "lease_id": lease_id,
                                        "action": action})
                self._commit(state)
                _atomic_json(gate, {"schema": "finetune_a02_launch_gate_v1",
                                    "lease_id": lease_id,
                                    "admission_sha256": lease["admission_sha256"]})
            sequence = 1
            while child.poll() is None:
                self.sleep(5)
                with self._locks():
                    v1, v2, state = self._v1_state(), self._v2_state(), self._state()
                    current = state.get("active")
                    if not current or current.get("lease_id") != lease["lease_id"]:
                        raise ResourceViolation("A02 active lease identity changed")
                    health = self.snapshot()
                    self._assert_a03_absent(v2, health.get("processes", []))
                    aggregate = self._validate_health(health, self._open(v1), child=lease,
                                                      reserve=False)
                    usage = job.usage()
                    if (usage["peak_ram_bytes"] > self.policy["own"]["max_ram_bytes"]
                            or usage["active_processes"] < 1):
                        raise ResourceViolation("A02 Job accounting violated")
                    sequence += 1
                    _atomic_json(self.health_path,
                                 self._health_record(lease, aggregate, sequence))
            code = int(child.returncode)
        except BaseException:
            if child is not None and child.poll() is None:
                if job is not None:
                    job.terminate()  # only the handle-bound A02 Job
                else:
                    child.terminate()  # only the just-created barrier child
            raise
        finally:
            if lease is not None:
                with self._locks():
                    state = self._state()
                    if (state.get("active") or {}).get("lease_id") == lease["lease_id"]:
                        state["events"].append({"event": "child_exited",
                                                "lease_id": lease["lease_id"],
                                                "exit_code": child.poll() if child else None})
                        state["active"] = None
                        self._commit(state)
            if job is not None:
                job.close()
        return code

    def status(self) -> dict:
        with self._locks():
            state = self._state()
            return {"execution_enabled": self.policy["execution_enabled"],
                    "transfer_present": _owned_path(
                        self.root, self.policy["transfer_artifact"]).is_file(),
                    "lane": state.get("lane"), "active": state.get("active"),
                    "journal": state.get("_journal")}


def resource_source_hashes(root: Path = ROOT, policy_path: Path = POLICY) -> dict:
    paths = [Path(policy_path), root / "src/alpha_connectome/research_finetune_resources.py",
             root / "scripts/supervise_finetune.py",
             root / "tests/test_research_finetune_resources.py",
             root / "configs/parallel_workers_v1.json",
             root / "configs/parallel_queue_v2.json",
             root / "src/alpha_connectome/research_parallel.py",
             root / "src/alpha_connectome/research_queue_resources.py"]
    paths.append(root / "src/alpha_connectome/research_finetune.py")
    return {path.relative_to(root).as_posix(): file_hash(path) for path in paths}


def freeze_resources() -> dict:
    """Validate and freeze supervisor code; never claims the lane or opens data."""
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    policy = _json(POLICY)
    if policy.get("execution_enabled") is not False:
        raise PermissionError("resource validation freeze must precede execution enablement")
    command = [str(ROOT / ".venv/Scripts/python.exe"), "-m", "pytest",
               "tests/test_research_finetune_resources.py", "-q", "--basetemp",
               ".pytest_tmp_a02_resource_freeze"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                               check=False)
    output = (completed.stdout + completed.stderr).strip()
    if completed.returncode:
        raise RuntimeError(f"A02 resource synthetic validation failed: {output}")
    passed = int(output.split(" passed", 1)[0].split()[-1])
    payload = {"schema": "finetune_a02_resources_freeze_v1",
               "status": "validated", "created_utc": utc_now(),
               "files_sha256": resource_source_hashes(),
               "tests": {"command": " ".join(command), "exit_code": 0,
                         "tests_passed": passed, "output": output},
               "lock_order": [
                   "artifacts/coordination/parallel_workers_v1/admission.lock",
                   "artifacts/coordination/parallel_queue_v2/admission.lock",
                   "artifacts/coordination/finetune_a02/admission.lock"],
               "real_transfer_performed": False, "external_data_opened": False,
               "fit_or_scoring_run": False, "execution_enabled": False,
               "payload_sha256": None}
    payload["payload_sha256"] = canonical_hash(
        {key: value for key, value in payload.items() if key != "payload_sha256"})
    _atomic_json(FREEZE, payload)
    return {"freeze_sha256": file_hash(FREEZE),
            "payload_sha256": payload["payload_sha256"],
            "tests_passed": passed, "real_transfer_performed": False}


def validate_health_record(admission: dict, health: dict, now_epoch: float,
                           freshness: int = 15) -> None:
    if (health.get("schema") != "finetune_a02_health_v1"
            or health.get("status") != "running"
            or health.get("lease_id") != admission.get("lease_id")
            or health.get("pid") != admission.get("pid")
            or health.get("created") != admission.get("created")
            or health.get("boot_id") != admission.get("boot_id")
            or type(health.get("sequence")) is not int
            or health["sequence"] < admission.get("minimum_health_sequence", 1)
            or type(health.get("observed_epoch")) not in (int, float)):
        raise RuntimeError("A02 supervisor health identity is invalid")
    elapsed = now_epoch - health["observed_epoch"]
    if elapsed < 0 or elapsed > freshness:
        raise RuntimeError("A02 supervisor health clock is future or stale")


def child_main(action: str, gate_path: Path | str, parent_pid: int,
               parent_created: str) -> int:
    """Barrier child: no scientific import or data access before committed gate."""
    gate = _owned_path(ROOT, gate_path)
    while not gate.is_file():
        try:
            if _process_details(int(parent_pid))["created"] != str(parent_created):
                raise RuntimeError("A02 supervisor identity changed before launch commit")
        except OSError as error:
            raise RuntimeError("A02 supervisor exited before launch commit") from error
        time.sleep(.05)
    gate_value = _json(gate)
    admission_path = ROOT / "configs/experiment_finetune_v1.admission.json"
    if (gate_value.get("schema") != "finetune_a02_launch_gate_v1"
            or gate_value.get("admission_sha256") != file_hash(admission_path)):
        raise PermissionError("A02 launch barrier/admission mismatch")
    from . import research_finetune as experiment
    actions = {"run-next-base": experiment.run_next_base,
               "generate-meta": experiment.generate_meta,
               "run-next-oof": experiment.run_next_oof,
               "run-next-final": experiment.run_next_final,
               "run-u512": experiment.run_u512,
               "publish": experiment.publish}
    result = actions[action]()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


def verify_full_own_journal(path: Path) -> dict:
    previous, sequence = "0" * 64, 0
    last_state = None
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            checksum = record.pop("sha256")
            if (record.get("sequence") != sequence + 1
                    or record.get("previous") != previous
                    or _digest(record) != checksum
                    or record.get("state", {}).get("schema")
                    != "finetune_a02_resource_state_v1"):
                raise ValueError("A02 resource journal chain mismatch")
            sequence, previous, last_state = record["sequence"], checksum, record["state"]
    if not sequence:
        raise ValueError("empty A02 resource journal")
    return {"records": sequence, "head_sha256": previous, "state": last_state}


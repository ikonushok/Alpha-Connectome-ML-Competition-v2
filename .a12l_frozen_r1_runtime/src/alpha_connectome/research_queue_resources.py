"""Read-only bridge from the existing v1 worker pool to one queue-v2 worker.

The bridge never edits the v1 policy, state, or append-only journal.  Admission
briefly takes the v1 admission lock, reads its authoritative journal head, and
then commits an independent v2 lease.  Later v1 admissions are tolerated only
while the aggregate envelope remains valid; otherwise the v2 worker stops at
its next cooperative check and preserves every already committed fit.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
import uuid

from .research_parallel import (
    WorkerBudgetExceeded,
    WorkerBusy,
    _WindowsJob,
    _atomic_json,
    _descendants,
    _digest,
    _disk_bytes,
    _file_lock,
    _last_record,
    _matches,
    _owned_path,
    system_snapshot,
)
from .research import file_hash


class QueueBusy(WorkerBusy):
    """The extra slot must wait; no existing worker is interrupted."""


class QueueLimitExceeded(WorkerBudgetExceeded):
    """The v2 worker must yield while preserving committed scientific work."""


def _stable_system_snapshot(root, *, probe=system_snapshot, sleep=time.sleep, attempts=3):
    """Retry only transient process-exit races; incomplete telemetry still closes admission."""
    last = None
    for attempt in range(attempts):
        try:
            return probe(root)
        except OSError as error:
            last = error
            if "process telemetry unavailable" not in str(error) or attempt + 1 == attempts:
                raise
            sleep(0.05)
    raise last


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _finite_nonnegative(value) -> bool:
    return type(value) in (int, float) and value >= 0


class QueuePool:
    """One cooperative GPU worker beside the immutable v1 pool."""

    def __init__(self, policy_path, *, snapshot=None, clock=None, job_factory=None, pid=None,
                 validate_freeze=True):
        self.policy_path = Path(policy_path).resolve()
        self.root = self.policy_path.parent.parent
        self.policy = _json(self.policy_path)
        self.policy_sha256 = _digest(self.policy)
        self.snapshot = snapshot or (lambda: _stable_system_snapshot(self.root))
        self.clock = clock or time.monotonic
        self.job_factory = job_factory or _WindowsJob
        self.pid = os.getpid() if pid is None else int(pid)
        self.job = None
        self._validate()
        if validate_freeze:
            self._validate_validation_freeze()
        self.v1_policy_path = _owned_path(self.root, self.policy["v1_policy"])
        self.v1_policy = _json(self.v1_policy_path)
        self.v1_directory = _owned_path(self.root, self.v1_policy["registry_directory"])
        self.directory = _owned_path(self.root, self.policy["registry_directory"])
        self.state_path = self.directory / "state.json"
        self.journal_path = self.directory / "accounting.jsonl"

    def _validate_validation_freeze(self):
        path = self.root / "configs/parallel_queue_v2.r3.freeze.json"
        if not path.is_file():
            raise ValueError("queue-v2 validation freeze missing")
        frozen = _json(path)
        expected = {
            "configs/parallel_queue_v2.json": file_hash(self.policy_path),
            "src/alpha_connectome/research_queue_resources.py": file_hash(Path(__file__)),
            "tests/test_research_queue_resources.py": file_hash(
                self.root / "tests/test_research_queue_resources.py"),
        }
        if (frozen.get("schema") != "parallel_queue_v2_freeze"
                or frozen.get("status") != "validated"
                or frozen.get("files_sha256") != expected
                or frozen.get("tests_passed", 0) < 8
                or frozen.get("v1_journal_read_only") is not True
                or frozen.get("one_fit_per_process") is not True):
            raise ValueError("queue-v2 validation freeze changed")

    def _validate(self) -> None:
        p = self.policy
        if p.get("schema") != "parallel_queue_v2" or p.get("execution_enabled") is not True:
            raise ValueError("queue-v2 policy is not enabled")
        worker, limits = p.get("worker", {}), p.get("limits", {})
        required_worker = {
            "cpu_threads": 4,
            "max_ram_bytes": 6 * 1024**3,
            "max_vram_bytes": 4 * 1024**3,
            "max_disk_bytes": 12 * 1024**3,
        }
        if any(worker.get(key) != value for key, value in required_worker.items()):
            raise ValueError("queue-v2 worker envelope changed")
        required_limits = {
            "max_workers": 3,
            "max_cpu_threads": 16,
            "max_actual_worker_ram_bytes": 40 * 1024**3,
            "max_device_used_vram_bytes": 12 * 1024**3,
            "max_owned_disk_bytes": 96 * 1024**3,
            "minimum_available_ram_bytes": 8 * 1024**3,
            "minimum_free_vram_bytes": 2 * 1024**3,
            "minimum_free_disk_bytes": 32 * 1024**3,
        }
        if any(limits.get(key) != value for key, value in required_limits.items()):
            raise ValueError("queue-v2 aggregate envelope changed")
        if worker.get("id") != "zero_a03" or worker.get("allowed_stages") != [
            "preparation", "oof", "final", "benchmark"
        ]:
            raise ValueError("queue-v2 scientific slot identity changed")
        if worker.get("gpu_stages") != ["oof", "final"]:
            raise ValueError("queue-v2 CUDA stages changed")
        if p.get("timeouts_enabled") is not False or p.get("evict_existing_workers") is not False:
            raise ValueError("queue-v2 must not time out or evict existing workers")
        if (p.get("one_lease_per_process") is not True
                or p.get("yield_after_durable_fit") is not True
                or limits.get("v1_gpu_reentry_free_bytes") != 14 * 1024**3):
            raise ValueError("queue-v2 must release CUDA between durable fits")

    @contextmanager
    def _locks(self):
        """Fixed lock order prevents v1/v2 admission races without writing v1."""
        timeout = self.policy["limits"]["lock_timeout_seconds"]
        with _file_lock(self.v1_directory / "admission.lock", timeout):
            with _file_lock(self.directory / "admission.lock", timeout):
                yield

    def _v1_state(self) -> dict:
        journal = self.v1_directory / "accounting.jsonl"
        if not journal.is_file():
            raise QueueBusy("v1 authoritative journal unavailable")
        record = _last_record(journal)
        checksum = record.pop("sha256")
        if _digest(record) != checksum:
            raise ValueError("v1 resource journal checksum mismatch")
        state = record["state"]
        expected = _digest(self.v1_policy)
        if (state.get("schema") != "parallel_state_v1"
                or state.get("policy_sha256") != expected):
            raise ValueError("v1 policy/state binding changed")
        return state

    def _state(self) -> dict:
        if not self.journal_path.exists():
            return {
                "schema": "parallel_queue_state_v2",
                "policy_sha256": self.policy_sha256,
                "leases": {}, "expenses": {}, "events": [],
                "_journal": {"sequence": 0, "sha256": "0" * 64},
            }
        record = _last_record(self.journal_path)
        checksum = record.pop("sha256")
        if _digest(record) != checksum:
            raise ValueError("queue-v2 journal checksum mismatch")
        state = record["state"]
        if (state.get("schema") != "parallel_queue_state_v2"
                or state.get("policy_sha256") != self.policy_sha256):
            raise ValueError("queue-v2 policy/state binding changed")
        state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}
        return state

    def _commit(self, state: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        prior = state.pop("_journal")
        record = {"sequence": prior["sequence"] + 1, "previous": prior["sha256"],
                  "state": state}
        checksum = _digest(record)
        with self.journal_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({**record, "sha256": checksum}, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}
        _atomic_json(self.state_path, state)

    @contextmanager
    def document_lock(self, name="model_results"):
        """Use the existing v1 document lock shared by every live session."""
        if name != "model_results":
            raise ValueError("unrecognized shared document")
        timeout = self.policy["limits"]["lock_timeout_seconds"]
        with _file_lock(self.v1_directory / "model_results.lock", timeout):
            yield

    def _health(self, health: dict) -> None:
        keys = ("ram_available_bytes", "disk_free_bytes", "gpu_free_bytes",
                "gpu_total_bytes", "logical_cpus")
        if health.get("host_visibility_confirmed") is not True:
            raise QueueBusy("host process visibility unconfirmed")
        if any(not _finite_nonnegative(health.get(key)) or not health[key] for key in keys):
            raise QueueBusy("incomplete host resource telemetry")
        if health.get("gpu_available") is not True or not isinstance(health.get("processes"), list):
            raise QueueBusy("GPU/process inventory unavailable")

    @staticmethod
    def _active_v1(state: dict) -> list[dict]:
        # Open v1 leases are counted conservatively even if their process has just
        # exited.  Only v1 is allowed to reap or rewrite them.
        return [dict(entry) for entry in state.get("leases", {}).values()
                if not entry.get("closed")]

    @staticmethod
    def _active_own(state: dict) -> list[dict]:
        return [entry for entry in state.get("leases", {}).values()
                if not entry.get("closed")]

    def _reap_own(self, state: dict, processes: list[dict]) -> None:
        for entry in self._active_own(state):
            if _matches(processes, entry):
                continue
            # This changes only v2 ownership.  A live v1 reservation is never
            # reclaimed here, regardless of heartbeat age.
            entry["closed"], entry["status"] = True, "abandoned"
            state["events"].append({"event": "own_process_absent", "lease": entry["id"]})

    @staticmethod
    def _tree_rss(processes: list[dict], pids: list[int]) -> int:
        members = set()
        for pid in pids:
            members |= _descendants(processes, pid)
        return sum(int(p.get("rss_bytes", 0)) for p in processes if p["pid"] in members)

    def _owned_disk(self) -> tuple[int, int]:
        v1 = sum(_disk_bytes(_owned_path(self.root, worker["output_directory"]))
                 for worker in self.v1_policy["workers"].values())
        own = _disk_bytes(_owned_path(self.root, self.policy["worker"]["output_directory"]))
        return v1, own

    def _validate_aggregate(self, health: dict, v1_active: list[dict], own_active: list[dict],
                            *, admission: bool, requested_vram: int = 0) -> dict:
        limits, worker = self.policy["limits"], self.policy["worker"]
        all_entries = [*v1_active, *own_active]
        if len(all_entries) > limits["max_workers"]:
            raise QueueLimitExceeded("aggregate worker slots")
        if sum(int(e["cpu_threads"]) for e in all_entries) > limits["max_cpu_threads"]:
            raise QueueLimitExceeded("aggregate CPU-thread reservations")
        pids = list({int(e["pid"]) for e in all_entries})
        actual_ram = self._tree_rss(health["processes"], pids)
        if actual_ram > limits["max_actual_worker_ram_bytes"]:
            raise QueueLimitExceeded("aggregate actual worker RAM")
        used_vram = health["gpu_total_bytes"] - health["gpu_free_bytes"]
        if used_vram > limits["max_device_used_vram_bytes"]:
            raise QueueLimitExceeded("aggregate device-used VRAM")
        if health["ram_available_bytes"] < limits["minimum_available_ram_bytes"]:
            raise QueueLimitExceeded("available RAM floor")
        if health["gpu_free_bytes"] < limits["minimum_free_vram_bytes"]:
            raise QueueLimitExceeded("free VRAM floor")
        if health["disk_free_bytes"] < limits["minimum_free_disk_bytes"]:
            raise QueueLimitExceeded("free disk floor")
        v1_disk, own_disk = self._owned_disk()
        if own_disk > worker["max_disk_bytes"] or v1_disk + own_disk > limits["max_owned_disk_bytes"]:
            raise QueueLimitExceeded("owned disk envelope")
        if admission:
            remaining_ram = max(0, worker["max_ram_bytes"]
                                - self._tree_rss(health["processes"], [self.pid]))
            remaining_disk = max(0, worker["max_disk_bytes"] - own_disk)
            if len(all_entries) + 1 > limits["max_workers"]:
                raise QueueBusy("aggregate worker slots full")
            if sum(int(e["cpu_threads"]) for e in all_entries) + worker["cpu_threads"] \
                    > limits["max_cpu_threads"]:
                raise QueueBusy("aggregate CPU-thread reservations full")
            if health["ram_available_bytes"] < limits["minimum_available_ram_bytes"] + remaining_ram:
                raise QueueBusy("available RAM cannot cover v2 worker")
            required_free = limits["minimum_free_vram_bytes"] + requested_vram
            if (used_vram + requested_vram > limits["max_device_used_vram_bytes"]
                    or health["gpu_free_bytes"] < required_free):
                raise QueueBusy("VRAM cannot cover v2 worker")
            if (v1_disk + own_disk + remaining_disk > limits["max_owned_disk_bytes"]
                    or health["disk_free_bytes"] < limits["minimum_free_disk_bytes"] + remaining_disk):
                raise QueueBusy("disk cannot cover v2 worker")
        return {"aggregate_workers": len(all_entries), "aggregate_cpu_threads": sum(
                    int(e["cpu_threads"]) for e in all_entries),
                "actual_worker_ram_bytes": actual_ram, "device_used_vram_bytes": used_vram,
                "v1_owned_disk_bytes": v1_disk, "v2_owned_disk_bytes": own_disk}

    def acquire(self, stage: str):
        worker = self.policy["worker"]
        if stage not in worker["allowed_stages"]:
            raise ValueError("stage outside the extra-slot scope")
        with self._locks():
            health = self.snapshot(); self._health(health)
            own = next((p for p in health["processes"] if p["pid"] == self.pid), None)
            if own is None or not own.get("created"):
                raise QueueBusy("own process identity unavailable")
            v1, state = self._v1_state(), self._state()
            self._reap_own(state, health["processes"])
            own_active = self._active_own(state)
            if own_active:
                raise QueueBusy("extra queue worker already admitted")
            if any(entry.get("pid") == self.pid and entry.get("created") == own["created"]
                   for entry in state.get("leases", {}).values()):
                raise QueueBusy("one queue lease per process; exit to release CUDA context")
            if stage in worker["gpu_stages"]:
                previous_gpu = [entry for entry in state.get("leases", {}).values()
                                if entry.get("closed") and entry.get("vram_limit", 0) > 0]
                if previous_gpu:
                    released = max(float(entry.get("heartbeat", 0.0)) for entry in previous_gpu)
                    elapsed = self.clock() - released
                    if 0.0 <= elapsed < 60.0:
                        raise QueueBusy("v1 GPU handoff cooldown after durable fit")
            requested_vram = worker["max_vram_bytes"] if stage in worker["gpu_stages"] else 0
            self._validate_aggregate(health, self._active_v1(v1), own_active,
                                     admission=True, requested_vram=requested_vram)
            if self.job is None:
                self.job = self.job_factory(worker["max_ram_bytes"])
            token, started = uuid.uuid4().hex, self.clock()
            usage = self.job.usage()
            entry = {
                "id": token, "worker_id": worker["id"], "stage": stage,
                "pid": self.pid, "created": own["created"], "cpu_threads": worker["cpu_threads"],
                "ram_limit": worker["max_ram_bytes"], "vram_limit": requested_vram,
                "disk_limit": worker["max_disk_bytes"], "started": started,
                "heartbeat": started, "last_cpu": 0.0, "last_wall": 0.0,
                "peak_ram_bytes": int(usage["peak_ram_bytes"]), "closed": False,
                "status": "running",
            }
            state["leases"][token] = entry
            state["events"].append({"event": "admitted", "lease": token, "stage": stage,
                                    "v1_open_leases": len(self._active_v1(v1))})
            self._commit(state)
        return QueueLease(self, token, float(usage["cpu_seconds"]), entry)


class QueueLease:
    def __init__(self, pool: QueuePool, token: str, cpu_baseline: float, entry: dict):
        self.pool, self.token, self.cpu_baseline = pool, token, cpu_baseline
        self.entry, self.closed, self.last_health = dict(entry), False, None
        self.last_probe, self.last_result = float("-inf"), None

    def __enter__(self):
        return self

    def check(self, *, phase=None, force=False):
        if self.closed:
            raise ValueError("queue lease already closed")
        if phase not in (None, "work", "recovery", "completion"):
            raise ValueError("invalid queue phase")
        pool, now, usage = self.pool, self.pool.clock(), self.pool.job.usage()
        if (not force and self.last_result is not None and now - self.last_probe < 5.0):
            if int(usage["peak_ram_bytes"]) > self.entry["ram_limit"]:
                raise QueueLimitExceeded("v2 process-tree RAM")
            return {**self.last_result,
                    "cpu_seconds": float(usage["cpu_seconds"]) - self.cpu_baseline,
                    "wall_seconds": now - self.entry["started"],
                    "peak_ram_bytes": int(usage["peak_ram_bytes"])}
        with pool._locks():
            health = pool.snapshot(); pool._health(health)
            v1, state = pool._v1_state(), pool._state()
            entry = state["leases"][self.token]
            if entry.get("closed"):
                raise ValueError("queue registry lease already closed")
            cpu = float(usage["cpu_seconds"]) - self.cpu_baseline
            wall = now - entry["started"]
            if cpu < entry["last_cpu"] or wall < entry["last_wall"]:
                raise ValueError("regressed queue resource counters")
            expense = state["expenses"].setdefault(entry["stage"], {
                "cpu_seconds": 0.0, "wall_seconds": 0.0, "gpu_seconds": 0.0})
            expense["cpu_seconds"] += cpu - entry["last_cpu"]
            expense["wall_seconds"] += wall - entry["last_wall"]
            expense["gpu_seconds"] += (wall - entry["last_wall"]) if entry["vram_limit"] else 0.0
            entry.update(last_cpu=cpu, last_wall=wall, heartbeat=now,
                         peak_ram_bytes=max(entry["peak_ram_bytes"], int(usage["peak_ram_bytes"])))
            problem = None
            try:
                aggregate = pool._validate_aggregate(
                    health, pool._active_v1(v1), [entry], admission=False,
                    requested_vram=entry["vram_limit"])
                if entry["peak_ram_bytes"] > entry["ram_limit"]:
                    raise QueueLimitExceeded("v2 process-tree RAM")
            except QueueLimitExceeded as error:
                problem, aggregate = error, {}
            state["events"].append({"event": "sample", "lease": self.token,
                                    "v1_open_leases": len(pool._active_v1(v1)), **aggregate})
            pool._commit(state)
            self.entry, self.last_health = dict(entry), dict(health)
        if problem:
            raise problem
        self.last_probe = now
        self.last_result = {"cpu_seconds": cpu, "wall_seconds": wall,
                            "peak_ram_bytes": int(usage["peak_ram_bytes"]), **aggregate}
        return dict(self.last_result)

    def health_snapshot(self):
        self.check(force=True)
        return dict(self.last_health)

    def close(self, *, status="completed"):
        if self.closed:
            return
        pool, now, usage = self.pool, self.pool.clock(), self.pool.job.usage()
        with pool._locks():
            state = pool._state(); entry = state["leases"][self.token]
            cpu, wall = float(usage["cpu_seconds"]) - self.cpu_baseline, now - entry["started"]
            expense = state["expenses"].setdefault(entry["stage"], {
                "cpu_seconds": 0.0, "wall_seconds": 0.0, "gpu_seconds": 0.0})
            expense["cpu_seconds"] += max(0.0, cpu - entry["last_cpu"])
            expense["wall_seconds"] += max(0.0, wall - entry["last_wall"])
            expense["gpu_seconds"] += (max(0.0, wall - entry["last_wall"])
                                       if entry["vram_limit"] else 0.0)
            entry.update(last_cpu=max(entry["last_cpu"], cpu), last_wall=max(entry["last_wall"], wall),
                         closed=True, status=status, heartbeat=now)
            state["events"].append({"event": "released", "lease": self.token,
                                    "status": status, "cpu": cpu, "wall": wall})
            pool._commit(state)
        self.closed = True

    def __exit__(self, error_type, error, traceback):
        self.close(status="failed" if error_type else "completed")
        return False


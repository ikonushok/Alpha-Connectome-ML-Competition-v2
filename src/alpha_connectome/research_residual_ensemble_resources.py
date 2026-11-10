"""CPU-only admission bridge for A14, coordinated with existing registries."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import time
import uuid

from .research_parallel import (_WindowsJob, _atomic_json, _disk_bytes, _file_lock,
                                _matches, system_snapshot, WorkerBusy, WorkerBudgetExceeded)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _owned(root: Path, relative: str) -> Path:
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise ValueError("resource path escaped repository")
    result = (root / value).resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError("resource path escaped repository")
    return result


def _active_reservations(value) -> list[tuple[int, int]]:
    """Extract live declared CPU/RAM reservations without process control."""
    found = []
    if isinstance(value, dict):
        if value.get("closed") is False and isinstance(value.get("cpu_threads"), int):
            found.append((value["cpu_threads"], int(value.get("ram_limit", value.get("max_ram_bytes", 0)))))
        for child in value.values():
            found.extend(_active_reservations(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_active_reservations(child))
    return found


class ResidualEnsembleCpuPool:
    def __init__(self, policy_path, *, snapshot=None, job_factory=None):
        self.policy_path = Path(policy_path).resolve()
        self.root = self.policy_path.parent.parent
        self.policy = _json(self.policy_path)
        self.snapshot = snapshot or (lambda: system_snapshot(self.root))
        self.job_factory = job_factory or _WindowsJob
        self.job = None
        self._host_cache = None
        self._host_cache_at = float("-inf")
        p, worker, limits = self.policy, self.policy.get("worker", {}), self.policy.get("limits", {})
        if (p.get("schema") != "residual_ensemble_cpu_bridge_v1"
                or worker.get("id") != "residual_ensemble" or worker.get("cpu_threads") != 4
                or worker.get("max_ram_bytes") != 8 * 1024**3
                or worker.get("max_disk_bytes") != 10 * 1024**3
                or limits.get("common_cpu_threads") != 16
                or limits.get("common_reserved_ram_bytes") != 48 * 1024**3
                or p.get("contracts", {}).get("no_scientific_timeouts") is not True
                or p.get("contracts", {}).get("bounded_units_hold_all_admission_locks") is not True
                or p.get("contracts", {}).get("never_evict_other_workers") is not True):
            raise ValueError("invalid A14 admission policy")
        self.output = _owned(self.root, worker["output_directory"])
        self.directory = _owned(self.root, p["registry_directory"])
        self.inputs = {name: _owned(self.root, value) for name, value in p["inputs"].items()}
        self.state_path = self.directory / "state.json"

    @contextmanager
    def _locks(self):
        timeout = self.policy["limits"]["lock_timeout_seconds"]
        with ExitStack() as stack:
            for directory in [*self.inputs.values(), self.directory]:
                stack.enter_context(_file_lock(directory / "admission.lock", timeout))
            yield

    def document_lock(self):
        return _file_lock(self.inputs["v1_registry"] / "model_results.lock",
                          self.policy["limits"]["lock_timeout_seconds"])

    def _foreign(self) -> list[tuple[int, int]]:
        # Reuse the already validated bridge: it verifies authoritative journal
        # heads, policy hashes and state-mirror parity for v1/v2/A02.  Its own
        # journal is validated by _state().  Missing required state fails closed.
        from .research_catboost_resources import CatboostCpuPool
        for directory in self.inputs.values():
            if not (directory / "accounting.jsonl").is_file() \
                    or not (directory / "state.json").is_file():
                raise WorkerBusy(f"authoritative coordination state unavailable: {directory.name}")
        bridge = CatboostCpuPool(self.root / "configs/experiment_catboost_resources_v1.json",
                                 snapshot=self.snapshot)
        v1, v2, a02 = bridge._external()
        catboost = bridge._state()
        reservations: list[tuple[int, int]] = []
        for name, state in (("v1_registry", v1), ("v2_registry", v2),
                            ("catboost_registry", catboost), ("a02_registry", a02)):
            if name in ("v1_registry", "v2_registry"):
                reservations.extend((int(value.get("cpu_threads", 0)),
                                     int(value.get("ram_limit", 0)))
                                    for value in state.get("leases", {}).values()
                                    if not value.get("closed"))
            elif name == "catboost_registry":
                value = state.get("lease")
                if value and not value.get("closed"):
                    reservations.append((int(value.get("cpu_threads", 8)),
                                         38 * 1024**3))
            elif name == "a02_registry":
                if state.get("active"):
                    reservations.append((4, 6 * 1024**3))
        return reservations

    def _health(self, *, include_own=True, force_host=False):
        now = time.monotonic()
        if (force_host or self._host_cache is None
                or now - self._host_cache_at >= self.policy["limits"]["health_poll_seconds"]):
            self._host_cache = self.snapshot()
            self._host_cache_at = now
        health = self._host_cache
        limits, worker = self.policy["limits"], self.policy["worker"]
        if health.get("host_visibility_confirmed") is not True:
            raise WorkerBusy("host visibility unavailable")
        foreign = self._foreign()
        own_cpu = worker["cpu_threads"] if include_own else 0
        own_ram = worker["max_ram_bytes"] if include_own else 0
        if sum(cpu for cpu, _ in foreign) + own_cpu > limits["common_cpu_threads"]:
            raise WorkerBusy("common CPU reservations full")
        if sum(ram for _, ram in foreign) + own_ram > limits["common_reserved_ram_bytes"]:
            raise WorkerBusy("common RAM reservations full")
        if health["ram_available_bytes"] < limits["minimum_available_ram_bytes"]:
            raise WorkerBusy("host RAM reserve")
        if health["disk_free_bytes"] < limits["minimum_free_disk_bytes"]:
            raise WorkerBusy("host disk reserve")
        if _disk_bytes(self.output) > worker["max_disk_bytes"]:
            raise WorkerBudgetExceeded("A14 owned disk cap")
        return health

    def preflight(self):
        """Read host telemetry and shared reservations without creating a lease."""
        with self._locks():
            foreign = self._foreign()
            health = self._health(include_own=True, force_host=True)
        return {
            "status": "admissible",
            "host": health,
            "foreign_reservations": {
                "count": len(foreign),
                "cpu_threads": sum(cpu for cpu, _ in foreign),
                "ram_bytes": sum(ram for _, ram in foreign),
            },
            "requested": {
                "cpu_threads": self.policy["worker"]["cpu_threads"],
                "ram_bytes": self.policy["worker"]["max_ram_bytes"],
                "disk_bytes": self.policy["worker"]["max_disk_bytes"],
            },
        }

    def acquire(self, worker_id, stage):
        worker = self.policy["worker"]
        if worker_id != worker["id"] or stage not in worker["allowed_stages"]:
            raise ValueError("stage outside A14 admission scope")
        with self._locks():
            health = self._health(include_own=True, force_host=True)
            prior = _json(self.state_path) if self.state_path.is_file() else {
                "schema": "residual_ensemble_cpu_bridge_state_v1", "lease": None, "history": []}
            active = prior.get("lease")
            if active and active.get("closed") is False:
                if _matches(health.get("processes", []), active):
                    raise WorkerBusy("A14 lease already active")
                active.update(closed=True, status="abandoned")
                prior.setdefault("history", []).append(dict(active))
            if self.job is None:
                self.job = self.job_factory(worker["max_ram_bytes"])
            own = next((value for value in health.get("processes", [])
                        if value.get("pid") == os.getpid()), None)
            if own is None or not own.get("created"):
                raise WorkerBusy("own process identity unavailable")
            token = uuid.uuid4().hex
            state = {"schema": "residual_ensemble_cpu_bridge_state_v1",
                     "lease": {"id": token, "pid": os.getpid(), "created": own["created"], "stage": stage,
                               "cpu_threads": worker["cpu_threads"],
                               "ram_limit": worker["max_ram_bytes"], "closed": False,
                               "started": time.monotonic()}, "history": []}
            state["history"] = prior.get("history", [])
            _atomic_json(self.state_path, state)
        return ResidualEnsembleLease(self, token, stage, health)


class ResidualEnsembleLease:
    def __init__(self, pool, token, stage, health):
        self.pool, self.token, self.stage = pool, token, stage
        self.started, self.closed, self.last_health = time.monotonic(), False, health
        self.cpu0 = pool.job.usage()["cpu_seconds"]

    def __enter__(self):
        return self

    def check(self, *, force=False, phase=None):
        if self.closed:
            raise ValueError("A14 lease closed")
        with self.pool._locks():
            state = _json(self.pool.state_path)
            if state.get("lease", {}).get("id") != self.token or state["lease"].get("closed"):
                raise ValueError("A14 lease changed")
            self.last_health = self.pool._health(include_own=False)
        usage = self.pool.job.usage()
        if usage["peak_ram_bytes"] > self.pool.policy["worker"]["max_ram_bytes"]:
            raise WorkerBudgetExceeded("A14 process-tree RAM cap")
        return {"cpu_seconds": usage["cpu_seconds"] - self.cpu0,
                "wall_seconds": time.monotonic() - self.started,
                "peak_ram_bytes": usage["peak_ram_bytes"]}

    def health_snapshot(self):
        self.check(force=True)
        return dict(self.last_health)

    @contextmanager
    def unit(self):
        """Run one bounded sequence while all foreign admission locks are held.

        Existing workers remain untouched.  New admission cannot race between
        aggregate validation and this short CPU unit; the locks are released
        between sequences so foreign health checks and admissions can proceed.
        """
        if self.closed:
            raise ValueError("A14 lease closed")
        with self.pool._locks():
            state = _json(self.pool.state_path)
            if state.get("lease", {}).get("id") != self.token or state["lease"].get("closed"):
                raise ValueError("A14 lease changed")
            self.last_health = self.pool._health(include_own=True)
            yield

    def close(self, status="completed"):
        if self.closed:
            return
        measured = self.check(force=True)
        with self.pool._locks():
            state = _json(self.pool.state_path)
            if state["lease"]["id"] != self.token:
                raise ValueError("A14 lease changed")
            state["lease"]["closed"] = True
            state["lease"]["status"] = status
            state["lease"]["measured"] = measured
            state["history"].append(dict(state["lease"]))
            _atomic_json(self.pool.state_path, state)
        self.closed = True

    def __exit__(self, error_type, error, traceback):
        self.close("failed" if error_type else "completed")
        return False

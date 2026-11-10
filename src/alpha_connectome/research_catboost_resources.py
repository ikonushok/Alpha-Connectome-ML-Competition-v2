"""Fail-closed CPU admission bridge for the frozen A10C branch.

The bridge writes only its own registry.  Existing v1, v2 and A02 journals are
authoritative read-only inputs.  It takes their admission locks in the same
order used by A02, so the initial reservation is atomic.  Later admissions are
checked cooperatively; no foreign process is signalled or modified.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time
import uuid

from .research import canonical_hash, file_hash, utc_now, write_json
from .research_parallel import (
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
from .research_queue_resources import _stable_system_snapshot


ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "configs/experiment_catboost_resources_v1.json"
FREEZE = ROOT / "configs/experiment_catboost_resources_v1.r12.freeze.json"
PREVIOUS_FREEZE = ROOT / "configs/experiment_catboost_resources_v1.r11.freeze.json"
A02_POLICY_FREEZES = (
    ROOT / "configs/experiment_finetune_resources_v1.r11.freeze.json",
    ROOT / "configs/experiment_finetune_resources_v1.r12.freeze.json",
    ROOT / "configs/experiment_finetune_resources_v1.r13.freeze.json",
)
V1_POLICY_FREEZE = ROOT / "configs/parallel_workers_a05p_v1.freeze.json"


class CatboostBusy(WorkerBusy):
    """No A10C work was admitted, or an admitted fit must yield safely."""


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _finite(value) -> bool:
    return type(value) in (int, float) and value >= 0


def verified_a02_policy_hashes(config_directory: Path, policy_name: str) -> set[str]:
    """Accept only A02 policy digests in validated, self-hashed resource freezes."""
    accepted = set()
    for path in sorted(config_directory.glob("experiment_finetune_resources_v1.r*.freeze.json")):
        revision = path.name.removeprefix("experiment_finetune_resources_v1.r").split(".", 1)[0]
        if not revision.isdigit() or int(revision) < 11:
            continue
        frozen = _json(path)
        digest = frozen.get("files_sha256", {}).get(policy_name)
        payload = {key: value for key, value in frozen.items() if key != "payload_sha256"}
        if (frozen.get("schema") != "finetune_a02_resources_freeze_v1"
                or frozen.get("status") != "validated"
                or frozen.get("execution_enabled") is not True
                or canonical_hash(payload) != frozen.get("payload_sha256")
                or not isinstance(digest, str) or len(digest) != 64):
            raise ValueError(f"invalid A02 resource freeze: {path.name}")
        accepted.add(digest)
    if not accepted:
        raise ValueError("no validated A02 resource freeze")
    return accepted


class CatboostCpuPool:
    def __init__(self, policy_path: Path | str = POLICY, *, snapshot=None,
                 clock=None, job_factory=None, pid=None, validate_freeze=True):
        self.policy_path = Path(policy_path).resolve()
        self.root = self.policy_path.parent.parent
        self.policy = _json(self.policy_path)
        self.snapshot = snapshot or (lambda: _stable_system_snapshot(
            self.root, probe=system_snapshot))
        self.clock = clock or time.monotonic
        self.job_factory = job_factory or _WindowsJob
        self.pid = os.getpid() if pid is None else int(pid)
        self.job = None
        self._validate_policy()
        inputs = self.policy["inputs"]
        self.v1_policy_path = _owned_path(self.root, inputs["v1_policy"])
        self.v2_policy_path = _owned_path(self.root, inputs["v2_policy"])
        self.a02_policy_path = _owned_path(self.root, inputs["a02_policy"])
        self.a02_policy_freezes = tuple(
            _owned_path(self.root, path.relative_to(ROOT)) for path in A02_POLICY_FREEZES)
        self.v1_directory = _owned_path(self.root, inputs["v1_registry"])
        self.v2_directory = _owned_path(self.root, inputs["v2_registry"])
        self.a02_directory = _owned_path(self.root, inputs["a02_registry"])
        self.directory = _owned_path(self.root, self.policy["registry_directory"])
        self.state_path = self.directory / "state.json"
        self.journal_path = self.directory / "accounting.jsonl"
        if validate_freeze:
            self._validate_freeze()

    def _validate_policy(self) -> None:
        p, worker, limits = self.policy, self.policy.get("worker", {}), self.policy.get("limits", {})
        if (p.get("schema") != "catboost_cpu_bridge_v1"
                or p.get("timeouts_enabled") is not False
                or p.get("evict_existing_workers") is not False
                or worker.get("id") != "residual_catboost"
                or worker.get("cpu_threads") != 8
                or worker.get("max_ram_bytes") != 36 * 1024**3
                or worker.get("max_disk_bytes") != 52 * 1024**3
                or worker.get("allowed_stages") != ["oof", "final", "benchmark", "publication"]
                or limits.get("max_cpu_threads") != 16
                or limits.get("max_actual_worker_ram_bytes") != 48 * 1024**3
                or limits.get("minimum_available_ram_bytes") != 8 * 1024**3
                or limits.get("minimum_free_disk_bytes") != 32 * 1024**3
                or p.get("foreign_journal_policy_sha256") != {
                    "v1": "f0de4bbcd7fb54d427449d35a28c84dc65c0e4d4155e81a7e671a22c1c26bff2",
                    "v2": "185a4c13d9b416304844ce87825c0c7d3c3c657d87765b9c122cd7ec50ad3995"}):
            raise ValueError("invalid CatBoost CPU resource policy")

    def _validate_freeze(self) -> None:
        if not FREEZE.is_file():
            raise ValueError("CatBoost resource freeze missing")
        frozen = _json(FREEZE)
        expected = resource_source_hashes(self.root, self.policy_path)
        if (frozen.get("schema") != "catboost_cpu_bridge_freeze_v1"
                or frozen.get("status") != "validated"
                or frozen.get("files_sha256") != expected
                or frozen.get("execution_enabled") is not True):
            raise ValueError("CatBoost resource freeze changed")

    @contextmanager
    def _locks(self):
        timeout = self.policy["limits"]["lock_timeout_seconds"]
        with _file_lock(self.v1_directory / "admission.lock", timeout):
            with _file_lock(self.v2_directory / "admission.lock", timeout):
                with _file_lock(self.a02_directory / "admission.lock", timeout):
                    with _file_lock(self.directory / "admission.lock", timeout):
                        yield

    def document_lock(self, name="model_results"):
        if name != "model_results":
            raise ValueError("unrecognized shared document")
        return _file_lock(self.v1_directory / "model_results.lock",
                          self.policy["limits"]["lock_timeout_seconds"])

    @staticmethod
    def _authoritative(directory: Path, schema: str, policy_sha: str | set[str]) -> dict:
        journal, mirror = directory / "accounting.jsonl", directory / "state.json"
        if not (journal.is_file() and mirror.is_file()):
            raise CatboostBusy(f"{schema} authoritative state unavailable")
        record = _last_record(journal)
        checksum = record.pop("sha256")
        accepted = {policy_sha} if isinstance(policy_sha, str) else set(policy_sha)
        if (_digest(record) != checksum or record.get("state", {}).get("schema") != schema
                or record["state"].get("policy_sha256") not in accepted):
            raise ValueError(f"{schema} journal head invalid")
        mirror_value = _json(mirror)
        journal_link = mirror_value.pop("_journal", None)
        if (mirror_value != record["state"]
                or (journal_link is not None and journal_link != {
                    "sequence": record["sequence"], "sha256": checksum})):
            raise ValueError(f"{schema} journal/mirror mismatch")
        return record["state"]

    def _external(self) -> tuple[dict, dict, dict]:
        v1_policy, v2_policy = _json(self.v1_policy_path), _json(self.v2_policy_path)
        v1_amendment = _json(V1_POLICY_FREEZE)
        if (v1_amendment.get("schema") != "prob_a05p_resource_freeze_v1"
                or v1_amendment.get("status") != "frozen"
                or not isinstance(v1_amendment.get("policy_sha256"), str)):
            raise ValueError("invalid bound A05P resource freeze")
        journal_binding = self.policy["foreign_journal_policy_sha256"]
        v1 = self._authoritative(self.v1_directory, "parallel_state_v1", {
            _digest(v1_policy), v1_amendment["policy_sha256"], journal_binding["v1"]})
        v2 = self._authoritative(self.v2_directory, "parallel_queue_state_v2", {
            _digest(v2_policy), journal_binding["v2"]})
        if not self.a02_directory.joinpath("state.json").is_file():
            a02 = {"active": None, "lane": None}
        else:
            accepted = verified_a02_policy_hashes(
                self.a02_policy_path.parent,
                self.a02_policy_path.relative_to(self.root).as_posix())
            a02 = self._authoritative(
                self.a02_directory, "finetune_a02_resource_state_v1", accepted)
        return v1, v2, a02

    def _state(self) -> dict:
        if not self.journal_path.exists():
            if self.state_path.exists():
                raise ValueError("CatBoost mirror exists without journal")
            return {"schema": "catboost_cpu_bridge_state_v1",
                    "policy_sha256": file_hash(self.policy_path), "lease": None,
                    "expenses": {"cpu_seconds": 0.0, "wall_seconds": 0.0},
                    "events": [], "_journal": {"sequence": 0, "sha256": "0" * 64}}
        record = _last_record(self.journal_path)
        checksum = record.pop("sha256")
        if (_digest(record) != checksum
                or record.get("state", {}).get("schema") != "catboost_cpu_bridge_state_v1"
                or record["state"].get("policy_sha256") != file_hash(self.policy_path)):
            raise ValueError("CatBoost resource journal invalid")
        if not self.state_path.is_file() or _json(self.state_path) != record["state"]:
            raise ValueError("CatBoost journal/mirror mismatch")
        state = record["state"]
        state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}
        return state

    def _commit(self, state: dict) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        prior = state.pop("_journal")
        record = {"sequence": prior["sequence"] + 1, "previous": prior["sha256"], "state": state}
        checksum = _digest(record)
        with self.journal_path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps({**record, "sha256": checksum}, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush(); os.fsync(stream.fileno())
        _atomic_json(self.state_path, state)
        state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}

    def migrate_policy(self, previous_policy_sha256: str, freeze_sha256: str) -> dict:
        """Append one fail-closed resource-policy transition; never rewrites history."""
        current = file_hash(self.policy_path)
        self.directory.mkdir(parents=True, exist_ok=True)
        with _file_lock(self.directory / "admission.lock",
                        self.policy["limits"]["lock_timeout_seconds"]):
            if not self.journal_path.is_file():
                return {"status": "no_existing_registry", "policy_sha256": current}
            record = _last_record(self.journal_path)
            checksum = record.pop("sha256")
            state = record.get("state", {})
            if (_digest(record) != checksum
                    or state.get("schema") != "catboost_cpu_bridge_state_v1"
                    or not self.state_path.is_file() or _json(self.state_path) != state):
                raise ValueError("CatBoost resource journal cannot be migrated")
            if state.get("policy_sha256") == current:
                return {"status": "already_current", "policy_sha256": current}
            if state.get("policy_sha256") != previous_policy_sha256:
                raise ValueError("CatBoost predecessor policy SHA differs")
            lease = state.get("lease")
            if lease and not lease.get("closed"):
                raise CatboostBusy("cannot migrate an active CatBoost lease")
            state["_journal"] = {"sequence": record["sequence"], "sha256": checksum}
            state["policy_sha256"] = current
            state["events"].append({
                "event": "policy_amended", "from_policy_sha256": previous_policy_sha256,
                "to_policy_sha256": current, "resource_freeze_sha256": freeze_sha256,
            })
            self._commit(state)
            return {"status": "migrated", "policy_sha256": current,
                    "journal_sequence": state["_journal"]["sequence"],
                    "expenses": dict(state.get("expenses", {}))}

    @staticmethod
    def _active_leases(state: dict) -> list[dict]:
        return [dict(value) for value in state.get("leases", {}).values() if not value.get("closed")]

    def _active_external(self, v1: dict, v2: dict, a02: dict) -> list[dict]:
        entries = self._active_leases(v1) + self._active_leases(v2)
        if a02.get("active"):
            value = dict(a02["active"])
            value.setdefault("cpu_threads", 4)
            entries.append(value)
        return entries

    def _validate_health(self, health: dict, external: list[dict], *, admission: bool) -> dict:
        if (health.get("host_visibility_confirmed") is not True
                or not isinstance(health.get("processes"), list)
                or any(not _finite(health.get(key)) for key in
                       ("logical_cpus", "ram_available_bytes", "disk_free_bytes"))):
            raise CatboostBusy("incomplete host telemetry")
        worker, limits = self.policy["worker"], self.policy["limits"]
        cpu_threads = sum(int(value.get("cpu_threads", 0)) for value in external)
        if cpu_threads + worker["cpu_threads"] > limits["max_cpu_threads"]:
            raise CatboostBusy("aggregate CPU-thread reservations full")
        pids = [int(value["pid"]) for value in external if value.get("pid")]
        members = set()
        for pid in pids:
            members |= _descendants(health["processes"], pid)
        actual_ram = sum(int(p.get("rss_bytes", 0)) for p in health["processes"]
                         if p.get("pid") in members)
        if actual_ram > limits["max_actual_worker_ram_bytes"]:
            raise CatboostBusy("aggregate worker RAM cap")
        own_disk = _disk_bytes(_owned_path(self.root, worker["output_directory"]))
        if own_disk > worker["max_disk_bytes"]:
            raise CatboostBusy("CatBoost owned disk cap")
        remaining_ram = worker["max_ram_bytes"] if admission else 0
        remaining_disk = max(0, worker["max_disk_bytes"] - own_disk) if admission else 0
        if health["ram_available_bytes"] < limits["minimum_available_ram_bytes"] + remaining_ram:
            raise CatboostBusy("available RAM cannot cover CatBoost reservation")
        if health["disk_free_bytes"] < limits["minimum_free_disk_bytes"] + remaining_disk:
            raise CatboostBusy("free disk cannot cover CatBoost reservation")
        return {"external_workers": len(external), "external_cpu_threads": cpu_threads,
                "external_actual_ram_bytes": actual_ram, "own_disk_bytes": own_disk,
                "ram_available_bytes": health["ram_available_bytes"],
                "disk_free_bytes": health["disk_free_bytes"]}

    def acquire(self, stage: str):
        if self.policy.get("execution_enabled") is not True:
            raise CatboostBusy("CatBoost CPU execution is disabled")
        if stage not in self.policy["worker"]["allowed_stages"]:
            raise ValueError("stage outside A10C scope")
        with self._locks():
            health, state = self.snapshot(), self._state()
            own = next((p for p in health.get("processes", []) if p.get("pid") == self.pid), None)
            if own is None or not own.get("created"):
                raise CatboostBusy("own process identity unavailable")
            lease = state.get("lease")
            if lease and not lease.get("closed"):
                if _matches(health["processes"], lease):
                    raise CatboostBusy("CatBoost worker already admitted")
                lease.update(closed=True, status="abandoned")
            v1, v2, a02 = self._external()
            aggregate = self._validate_health(
                health, self._active_external(v1, v2, a02), admission=True)
            if self.job is None:
                self.job = self.job_factory(self.policy["worker"]["max_ram_bytes"])
            usage, now = self.job.usage(), self.clock()
            lease = {"id": uuid.uuid4().hex, "pid": self.pid, "created": own["created"],
                     "stage": stage, "cpu_threads": 8, "started": now,
                     "last_cpu": 0.0, "last_wall": 0.0,
                     "peak_ram_bytes": int(usage["peak_ram_bytes"]),
                     "closed": False, "status": "running"}
            state["lease"] = lease
            state["events"].append({"event": "admitted", "lease": lease["id"], **aggregate})
            self._commit(state)
        return CatboostLease(self, lease["id"], float(usage["cpu_seconds"]), lease)


class CatboostLease:
    def __init__(self, pool: CatboostCpuPool, token: str, cpu_baseline: float, entry: dict):
        self.pool, self.token, self.cpu_baseline = pool, token, cpu_baseline
        self.entry, self.closed, self.last_probe = dict(entry), False, float("-inf")
        self.last_health, self.last_result = None, None

    def __enter__(self):
        return self

    def check(self, *, phase=None, force=False):
        if self.closed:
            raise ValueError("CatBoost lease closed")
        if phase not in (None, "work", "recovery", "completion"):
            raise ValueError("invalid resource phase")
        pool, now, usage = self.pool, self.pool.clock(), self.pool.job.usage()
        if not force and self.last_result is not None \
                and now - self.last_probe < pool.policy["limits"]["health_poll_seconds"]:
            if int(usage["peak_ram_bytes"]) > pool.policy["worker"]["max_ram_bytes"]:
                raise CatboostBusy("CatBoost process-tree RAM cap")
            return {**self.last_result, "cpu_seconds": float(usage["cpu_seconds"]) - self.cpu_baseline,
                    "wall_seconds": now - self.entry["started"],
                    "peak_ram_bytes": int(usage["peak_ram_bytes"])}
        with pool._locks():
            health, state = pool.snapshot(), pool._state()
            entry = state.get("lease")
            if not entry or entry.get("id") != self.token or entry.get("closed"):
                raise ValueError("CatBoost registry lease changed")
            v1, v2, a02 = pool._external()
            aggregate = pool._validate_health(
                health, pool._active_external(v1, v2, a02), admission=False)
            cpu, wall = float(usage["cpu_seconds"]) - self.cpu_baseline, now - entry["started"]
            if cpu < entry["last_cpu"] or wall < entry["last_wall"]:
                raise ValueError("regressed CatBoost resource counters")
            state["expenses"]["cpu_seconds"] += cpu - entry["last_cpu"]
            state["expenses"]["wall_seconds"] += wall - entry["last_wall"]
            entry.update(last_cpu=cpu, last_wall=wall,
                         peak_ram_bytes=max(entry["peak_ram_bytes"], int(usage["peak_ram_bytes"])))
            if entry["peak_ram_bytes"] > pool.policy["worker"]["max_ram_bytes"]:
                raise CatboostBusy("CatBoost process-tree RAM cap")
            state["events"].append({"event": "sample", "lease": self.token, **aggregate})
            pool._commit(state)
            self.entry, self.last_health = dict(entry), dict(health)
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
            state = pool._state()
            entry = state.get("lease")
            if not entry or entry.get("id") != self.token:
                raise ValueError("CatBoost registry lease changed")
            cpu, wall = float(usage["cpu_seconds"]) - self.cpu_baseline, now - entry["started"]
            state["expenses"]["cpu_seconds"] += max(0.0, cpu - entry["last_cpu"])
            state["expenses"]["wall_seconds"] += max(0.0, wall - entry["last_wall"])
            entry.update(last_cpu=max(entry["last_cpu"], cpu), last_wall=max(entry["last_wall"], wall),
                         closed=True, status=status)
            state["events"].append({"event": "released", "lease": self.token,
                                    "status": status, "cpu": cpu, "wall": wall})
            pool._commit(state)
        self.closed = True

    def __exit__(self, error_type, error, traceback):
        self.close(status="failed" if error_type else "completed")
        return False


def resource_source_hashes(root: Path = ROOT, policy_path: Path = POLICY) -> dict:
    paths = [Path(policy_path), root / "src/alpha_connectome/research_catboost_resources.py",
             root / "src/alpha_connectome/research_queue_resources.py",
             root / "tests/test_research_catboost_resources.py"]
    paths.extend(root / path.relative_to(ROOT) for path in A02_POLICY_FREEZES)
    paths.append(root / V1_POLICY_FREEZE.relative_to(ROOT))
    return {path.relative_to(root).as_posix(): file_hash(path) for path in paths}


def freeze_resources() -> dict:
    """Run synthetic bridge checks and freeze the enabled resource policy."""
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    if _json(POLICY).get("execution_enabled") is not True:
        raise PermissionError("reviewed resource execution enablement required")
    command = [str(ROOT / ".venv/Scripts/python.exe"), "-m", "pytest", "-q",
               "-p", "no:cacheprovider", "--basetemp", ".pytest_tmp_a10c_resource_freeze",
               "tests/test_research_catboost_resources.py",
               "tests/test_research_catboost_residual.py"]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if completed.returncode != 0 or "15 passed" not in completed.stdout:
        raise RuntimeError(f"CatBoost resource validation failed: {completed.stdout}\n{completed.stderr}")
    payload = {"schema": "catboost_cpu_bridge_freeze_v1", "status": "validated",
               "created_utc": utc_now(), "execution_enabled": True,
               "files_sha256": resource_source_hashes(),
               "command": " ".join(command), "exit_code": completed.returncode,
               "tests_passed": 15, "existing_journals_read_only": True,
               "foreign_processes_modified": False, "data_opened": False,
               "fit_or_scoring_run": False}
    payload["payload_sha256"] = canonical_hash(payload)
    write_json(FREEZE, payload, exclusive=True)
    return payload


def migrate_resource_policy() -> dict:
    """Bind the closed registry to the reviewed 36 GiB policy revision."""
    frozen = _json(PREVIOUS_FREEZE)
    previous = frozen.get("files_sha256", {}).get(
        "configs/experiment_catboost_resources_v1.json")
    if not isinstance(previous, str) or len(previous) != 64:
        raise ValueError("previous CatBoost resource policy binding missing")
    pool = CatboostCpuPool()
    return pool.migrate_policy(previous, file_hash(FREEZE))

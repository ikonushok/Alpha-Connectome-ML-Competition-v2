"""Explicitly admitted health guard and owned atomic evidence transactions."""
from __future__ import annotations

import csv
import ctypes
from contextlib import contextmanager
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from .research import canonical_hash, file_hash, write_json
from .research_scale_io import (ArtifactRegistry, Ledger, RunAccounting, cleanup_owned,
                               publish_owned, verify_artifacts, verify_ledger)


_CAPABILITY_KEY = object()


class _ScaleCapability:
    """Internal admission result; never constructed from a boolean in input JSON."""
    def __init__(self, key, freeze_sha256, authorization):
        if key is not _CAPABILITY_KEY:
            raise PermissionError("validated launch capability required")
        self.freeze_sha256 = freeze_sha256
        self.authorization_sha256 = canonical_hash(authorization)


def _admitted_capability(freeze_sha256, authorization):
    # Called only after require_run_authorization verifies all immutable bindings.
    return _ScaleCapability(_CAPABILITY_KEY, freeze_sha256, authorization)


def _process_peak_ram_bytes():
    """Native peak working set of this process, including torch/native allocations."""
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ("peak", "working", "peak_paged", "paged",
                                                "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.peak)


class ScaleRunGuard:
    """Cooperative ownership and machine-health checks; no resource ceilings."""
    def __init__(self, directory, registry, capability, probe, *, accounting=None,
                 clock=time.monotonic, cpu_clock=time.process_time, started=None,
                 cpu_started=None, memory_probe=None):
        if type(capability) is not _ScaleCapability:
            raise PermissionError("validated launch capability required")
        self.directory = Path(directory).resolve()
        self.registry, self.capability, self.probe = registry, capability, probe
        self.accounting, self.clock, self.cpu_clock = accounting, clock, cpu_clock
        self.memory_probe = memory_probe or _process_peak_ram_bytes
        self.started = clock() if started is None else started
        self.cpu_started = cpu_clock() if cpu_started is None else cpu_started
        self.previous = dict(accounting.previous) if accounting else {"cpu_seconds": 0., "wall_seconds": 0.}
        self.active, self.completing, self.stage_name = True, False, None
        self.last_probe, self.last_cpu, self.last_wall = float("-inf"), 0., 0.
        self.sample = None
        self._owned()
        self.check(force=True)

    @property
    def authorized(self):
        return self.active

    def _owned(self):
        name = self.directory.name
        if (not name.startswith(".inflight_scale_") or not self.directory.is_dir()
                or self.directory != self.registry.directory
                or self.directory.is_symlink() or self.directory.is_junction()
                or json.loads((self.directory / "owner.json").read_text(encoding="utf-8")) !=
                {"run_id": name.removeprefix(".inflight_scale_"), "parent": str(self.directory.parent)}):
            raise PermissionError("guard requires exact owned staging directory")

    def usage(self):
        cpu, wall = self.cpu_clock() - self.cpu_started, self.clock() - self.started
        if (not all(type(x) in (int, float) and 0 <= x < float("inf") for x in (cpu, wall))
                or cpu < self.last_cpu or wall < self.last_wall):
            raise ValueError("unknown or regressed resource counters")
        self.last_cpu, self.last_wall = cpu, wall
        return {"cpu_seconds": cpu, "wall_seconds": wall,
                "gpu_proxy_seconds": self.previous["wall_seconds"] + wall}

    def check(self, *, force=False):
        if not self.active:
            raise PermissionError("guard capability is closed")
        usage = self.usage()
        ram = self.memory_probe()
        if type(ram) not in (int, float) or not 0 < ram < float("inf"):
            raise ValueError("process RAM telemetry unavailable")
        if force or usage["wall_seconds"] - self.last_probe >= 5:
            self._owned()
            snapshot = self.probe()
            reason = health_reason(snapshot)
            if reason:
                raise HealthUnavailable(reason, 1)
            disk = 0
            for path in self.directory.rglob("*"):
                if path.is_symlink() or path.is_junction():
                    raise ValueError("linked run artifact")
                if path.is_file():
                    disk += path.stat().st_size
            self.sample = {**usage, "peak_ram_bytes": ram, "run_disk_bytes": disk, "health": snapshot}
            self.last_probe = usage["wall_seconds"]
            if self.accounting:
                self.accounting.record(usage, self.stage_name or "admission")
                self.accounting.ledger.append("gpu_proxy", seconds=usage["gpu_proxy_seconds"],
                                               method="cumulative attempt wall; not measured GPU time")
        return {**(self.sample or {}), **usage, "peak_ram_bytes": ram}

    @contextmanager
    def stage(self, name):
        if self.stage_name is not None or (self.completing and name != "completion"):
            raise PermissionError("invalid stage transition")
        if name == "completion":
            self.completing = True
        self.stage_name = name
        try:
            self.registry.ledger.append("stage_started", stage=name, resources=self.check(force=True))
            yield self
            self.registry.ledger.append("stage_completed", stage=name, resources=self.check(force=True))
        finally:
            self.stage_name = None

    def seal(self, *paths):
        self.check()
        for path in paths:
            path = Path(path).resolve()
            if not path.is_relative_to(self.directory):
                raise ValueError("seal outside owned staging")
            self.registry.seal(path.relative_to(self.directory))
        self.check(force=True)

    def closing_check(self):
        self.completing = True
        return self.check(force=True)

    def close(self):
        self.active = False


class HealthUnavailable(RuntimeError):
    def __init__(self, kind, attempts):
        self.kind, self.attempts = kind, attempts
        super().__init__(f"technical health unavailable: {kind}; attempts={attempts}")


def health_reason(snapshot):
    """Technical availability only. Positive free bytes do NOT prove fit capacity."""
    if not isinstance(snapshot, dict):
        return "telemetry"
    for name in ("ram_available_bytes", "disk_free_bytes", "gpu_free_bytes"):
        value = snapshot.get(name)
        if type(value) not in (int, float) or not (0 <= value < float("inf")):
            return "telemetry"
        if value == 0:
            return "resource_busy"
    if snapshot.get("gpu_available") is not True:
        return "gpu_unavailable"
    if not isinstance(snapshot.get("foreign_processes"), list):
        return "telemetry"
    return None


def recover_health(probe, *, wait_seconds=60., poll_seconds=1., clock=time.monotonic, sleep=time.sleep):
    """Retry missing telemetry or unavailable hardware; foreign work is telemetry only.

    The bounded wait is a technical retry window, not a CPU/GPU expense limit.
    No fit, data reader, model retry or recipe change occurs in this function.
    """
    if not (0 <= wait_seconds <= 3600 and 0 < poll_seconds <= 60):
        raise ValueError("invalid bounded health retry window")
    started, attempts = clock(), 0
    while True:
        attempts += 1
        try:
            snapshot = probe()
            reason = health_reason(snapshot)
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            snapshot, reason = None, "telemetry"
        elapsed = clock() - started
        if reason is None:
            return {"status": "technical_health_ready", "snapshot": snapshot,
                    "attempts": attempts, "recovery_wall_seconds": elapsed,
                    "resource_preflight": False, "fit_permission": False}
        if elapsed >= wait_seconds:
            raise HealthUnavailable(reason, attempts)
        sleep(min(poll_seconds, wait_seconds - elapsed))


def _csv(command):
    result = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True,
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return list(csv.reader(io.StringIO(result.stdout)))


def _windows_processes():
    """Enumerate executable names with Tool Help, without tasklist credentials."""
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD),
                    ("th32ProcessID", wintypes.DWORD), ("th32DefaultHeapID", ctypes.c_size_t),
                    ("th32ModuleID", wintypes.DWORD), ("cntThreads", wintypes.DWORD),
                    ("th32ParentProcessID", wintypes.DWORD), ("pcPriClassBase", wintypes.LONG),
                    ("dwFlags", wintypes.DWORD), ("szExeFile", wintypes.WCHAR * 260)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    for name in ("Process32FirstW", "Process32NextW"):
        function = getattr(kernel, name)
        function.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessEntry)]
        function.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.CreateToolhelp32Snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(entry)
        processes = []
        available = kernel.Process32FirstW(handle, ctypes.byref(entry))
        while available:
            processes.append({"pid": int(entry.th32ProcessID), "name": entry.szExeFile,
                              "parent_pid": int(entry.th32ParentProcessID)})
            available = kernel.Process32NextW(handle, ctypes.byref(entry))
        error = ctypes.get_last_error()
        if error != 18:  # ERROR_NO_MORE_FILES; other errors invalidate the inventory.
            raise ctypes.WinError(error)
        return processes
    finally:
        kernel.CloseHandle(handle)


def windows_health_snapshot(directory):
    """Machine health only; no dataset access and no CUDA allocation."""
    if os.name != "nt":
        raise OSError("Windows health probe required")
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_uint64) for n in ("total", "available", "total_page", "available_page",
                                         "total_virtual", "available_virtual", "extended")]
    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("RAM telemetry unavailable")
    rows = _csv([
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.total,memory.free,driver_model.current",
        "--format=csv,noheader,nounits",
    ])
    gpu = next((row for row in rows if row and row[0].strip() == "0"), None)
    if gpu is None or len(gpu) != 5:
        raise OSError("GPU telemetry unavailable")
    gpu_uuid = gpu[1].strip()
    total, free = (int(value.strip()) * 1024**2 for value in gpu[2:4])
    driver_model = gpu[4].strip().upper()
    if driver_model not in ("WDDM", "TCC"):
        raise ValueError("unknown NVIDIA driver model")
    if not 0 <= free <= total or total <= 0:
        raise ValueError("invalid GPU telemetry")
    foreign, warnings = [], []
    processes = _windows_processes()
    process_names = {process["pid"]: process["name"] for process in processes}
    by_pid = {process["pid"]: process for process in processes}
    current_pid = os.getpid()
    probe_pids, ancestors = {current_pid}, []
    process = by_pid.get(current_pid)
    while process is not None:
        parent = process.get("parent_pid")
        if not parent or parent not in by_pid or parent in probe_pids:
            break
        ancestors.append(parent)
        probe_pids.add(parent)
        process = by_pid[parent]
    apps = _csv(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,process_name", "--format=csv,noheader,nounits"])
    for row in apps:
        if len(row) != 3:
            raise ValueError("unknown GPU process telemetry")
        pid = int(row[0].strip())
        if row[1].strip() == gpu_uuid and pid != current_pid:
            name = row[2].strip()
            if driver_model == "WDDM":
                warnings.append({"pid": pid, "reported_name": name,
                                 "native_name": process_names.get(pid),
                                 "kind": "WDDM GPU client; compute activity unconfirmed",
                                 "compute_activity_confirmed": False})
            elif name.lower() == "[insufficient permissions]":
                warnings.append({"pid": pid, "reported_name": name,
                                 "native_name": process_names.get(pid),
                                 "kind": "GPU process visibility limited",
                                 "compute_activity_confirmed": False})
            elif name:
                if pid not in probe_pids:
                    foreign.append({"pid": pid, "name": name, "kind": "GPU"})
            else:
                raise ValueError("missing GPU process name")
    for process in processes:
        if process["name"].lower() in ("python.exe", "pythonw.exe") and process["pid"] not in probe_pids:
            foreign.append({**process, "kind": "Python worker"})
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("health probe directory must already exist")
    return {"gpu_available": True, "gpu_uuid": gpu_uuid, "gpu_total_bytes": total,
            "gpu_free_bytes": free, "ram_total_bytes": memory.total,
            "ram_available_bytes": memory.available, "disk_free_bytes": shutil.disk_usage(directory).free,
            "foreign_processes": foreign, "telemetry_warnings": warnings,
            "driver_model": driver_model, "process_inventory_backend": "Windows Tool Help API",
            "probe_ancestor_pids": ancestors}


def execute_evidence_transaction(destination, execute, probe, *, wait_seconds=60.,
                                 clock=time.monotonic, sleep=time.sleep, capability=None):
    """Atomic evidence mechanism for an already-authorized operation.

    Admission must already be validated. Without a capability this remains the
    synthetic/general evidence mechanism. An admitted callback receives a guard.
    Failed partial artifacts are removed; cumulative expense accounting survives.
    """
    destination = Path(destination).resolve()
    parent = destination.parent
    if not parent.is_dir() or destination.exists():
        raise FileExistsError("existing evidence parent and an unused destination required")
    if capability is not None and type(capability) is not _ScaleCapability:
        raise PermissionError("validated launch capability required")
    accounting_path = parent / "execution_accounting.jsonl"
    if capability is not None and accounting_path.exists():
        verify_ledger(accounting_path)
        pending = set()
        for line in accounting_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["event"] == "attempt_started":
                pending.add(event["run_id"])
            elif event["event"] == "attempt_finished":
                pending.discard(event["run_id"])
        if pending:
            raise PermissionError("unfinished prior attempt: unknown expenses; no automatic retry")
    run_id = uuid.uuid4().hex
    staging = parent / (".inflight_scale_" + run_id)
    # Exclusive, short-lived transaction lock; never remove someone else's lock.
    lock = parent / ".scale_transaction.lock"
    lock_fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    os.write(lock_fd, run_id.encode("ascii"))
    os.close(lock_fd)
    accounting = local_ledger = guard = None
    started, cpu_started = clock(), time.process_time()
    published = False

    def close_accounting(status, **details):
        if capability is None:
            accounting.close(status, **details)
        else:
            accounting.ledger.append("attempt_finished", run_id=run_id, status=status,
                                     measured=accounting.last, gpu_seconds=None,
                                     gpu_proxy_seconds=accounting.previous["wall_seconds"] + accounting.last["wall_seconds"],
                                     gpu_measurement="cumulative attempt wall proxy; actual GPU time unmeasured", **details)
            accounting.ledger.close()

    try:
        accounting = RunAccounting(parent, run_id)
        health = recover_health(probe, wait_seconds=wait_seconds, clock=clock, sleep=sleep)
        staging.mkdir(exist_ok=False)
        write_json(staging / "owner.json", {"run_id": run_id, "parent": str(parent)}, exclusive=True)
        local_ledger = Ledger(staging)
        registry = ArtifactRegistry(staging, local_ledger)
        write_json(staging / "technical_health.json", health, exclusive=True)
        registry.seal("owner.json")
        registry.seal("technical_health.json")
        if capability is None:
            execute(staging, registry)
        else:
            guard = ScaleRunGuard(staging, registry, capability, probe, accounting=accounting,
                                  clock=clock, started=started, cpu_started=cpu_started)
            execute(staging, registry, guard)
        completion = json.loads((staging / "completion.json").read_text(encoding="utf-8"))
        if completion.get("status") != "complete":
            raise ValueError("operation did not complete")
        registry.finish("completed", closing_check=guard.closing_check if guard else None)
        verify_artifacts(staging)
        if guard:
            guard.closing_check()
        accounting.record({"cpu_seconds": time.process_time() - cpu_started,
                           "wall_seconds": clock() - started}, "operation_and_sealing")
        digest = file_hash(staging / "artifact_manifest.json")
        publish_owned(staging, destination, run_id)
        published = True
        close_accounting("published", manifest_sha256=digest)
        return {"status": "published", "manifest_sha256": digest, "path": str(destination),
                "technical_health": health, "resource_preflight": capability is not None,
                "run_permission": capability is not None, "screen_permission": False, "confirm_permission": False}
    except BaseException as error:
        if local_ledger is not None and not local_ledger.stream.closed:
            local_ledger.close()
        if staging.exists() and not published:
            cleanup_owned(staging, parent, run_id)
        if accounting is not None and not accounting.ledger.stream.closed:
            accounting.record({"cpu_seconds": time.process_time() - cpu_started,
                               "wall_seconds": clock() - started}, "failed_operation_and_cleanup")
            close_accounting("failed", reason=type(error).__name__)
        raise
    finally:
        if guard:
            guard.close()
        if lock.read_text(encoding="ascii") != run_id:
            raise ValueError("transaction lock ownership changed")
        lock.unlink()


def recover_evidence_transaction(destination, execute, probe, recovery, *,
                                 wait_seconds=60., clock=time.monotonic,
                                 sleep=time.sleep, capability=None):
    """Continue one SHA-bound interrupted transaction without replaying sealed folds."""
    destination = Path(destination).resolve()
    parent = destination.parent
    run_id = recovery.get("run_id")
    if (type(capability) is not _ScaleCapability or destination.exists()
            or not isinstance(run_id, str) or len(run_id) != 32 or not run_id.isalnum()):
        raise PermissionError("validated interrupted transaction required")
    staging = parent / (".inflight_scale_" + run_id)
    lock = parent / ".scale_transaction.lock"
    if (not staging.is_dir() or lock.read_text(encoding="ascii") != run_id
            or json.loads((staging / "owner.json").read_text(encoding="utf-8")) !=
            {"run_id": run_id, "parent": str(parent)}):
        raise PermissionError("interrupted transaction ownership mismatch")
    local_verified = verify_ledger(staging / "ledger.jsonl")
    accounting_verified = verify_ledger(parent / "execution_accounting.jsonl")
    if (local_verified["file_sha256"] != recovery.get("staging_ledger_file_sha256")
            or local_verified["last_event_sha256"] != recovery.get("staging_ledger_last_event_sha256")
            or accounting_verified["file_sha256"] != recovery.get("accounting_file_sha256")
            or accounting_verified["last_event_sha256"] != recovery.get("accounting_last_event_sha256")):
        raise PermissionError("interrupted evidence differs from frozen recovery binding")
    ledger = Ledger(staging, append_existing=True)
    registry = ArtifactRegistry(staging, ledger)
    for line in (staging / "ledger.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["event"] == "artifact_sealed":
            entry = {"sha256": record["artifact_sha256"], "bytes": record["bytes"]}
            if record["path"] in registry.files and registry.files[record["path"]] != entry:
                ledger.close()
                raise ValueError("historical artifact seal conflict")
            registry.files[record["path"]] = entry
    accounting = RunAccounting.resume_interrupted(parent, run_id)
    guard = None
    started, cpu_started = clock(), time.process_time()
    try:
        health = recover_health(probe, wait_seconds=wait_seconds, clock=clock, sleep=sleep)
        guard = ScaleRunGuard(staging, registry, capability, probe, accounting=accounting,
                              clock=clock, started=started, cpu_started=cpu_started)
        registry.ledger.append("transaction_recovered", run_id=run_id,
                               recovery_binding=recovery, health=health)
        execute(staging, registry, guard)
        completion = json.loads((staging / "completion.json").read_text(encoding="utf-8"))
        if completion.get("status") != "complete":
            raise ValueError("recovered operation did not complete")
        registry.finish("completed", closing_check=guard.closing_check)
        verify_artifacts(staging)
        accounting.record({"cpu_seconds": time.process_time() - cpu_started,
                           "wall_seconds": clock() - started}, "recovery_operation_and_sealing")
        digest = file_hash(staging / "artifact_manifest.json")
        publish_owned(staging, destination, run_id)
        accounting.ledger.append("attempt_finished", run_id=run_id, status="published_after_recovery",
                                 measured=accounting.last, manifest_sha256=digest,
                                 gpu_seconds=None, gpu_proxy_seconds=accounting.previous["wall_seconds"] + accounting.last["wall_seconds"],
                                 gpu_measurement="cumulative attempt wall proxy; actual GPU time unmeasured")
        accounting.ledger.close()
        lock.unlink()
        return {"status": "published", "manifest_sha256": digest,
                "path": str(destination), "recovered_run_id": run_id,
                "screen_permission": False, "confirm_permission": False}
    except BaseException as error:
        if not registry.ledger.stream.closed:
            registry.ledger.append("transaction_recovery_failed", run_id=run_id,
                                   reason=type(error).__name__)
            registry.ledger.close()
        if not accounting.ledger.stream.closed:
            accounting.record({"cpu_seconds": time.process_time() - cpu_started,
                               "wall_seconds": clock() - started}, "failed_recovery")
            accounting.ledger.append("attempt_recovery_failed", run_id=run_id,
                                     reason=type(error).__name__)
            accounting.ledger.close()
        raise
    finally:
        if guard:
            guard.close()

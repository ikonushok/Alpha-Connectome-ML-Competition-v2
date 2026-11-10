"""Activate the reviewed A11C/A12C worker split at the first zero-lease window."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "configs/parallel_workers_v1.json"
ADMISSION = ROOT / "configs/experiment_catboost_specialists_v1.r4.parallel_admission.json"
REGISTRY = ROOT / "artifacts/coordination/parallel_workers_v1"
EVIDENCE = ROOT / "artifacts/runs/catboost_specialists_a11c_a12c_20261103"
DRIVER = ROOT / "scripts/run_catboost_specialists.py"
GIB = 1024 ** 3
BRANCH_VALIDATION = "passed_catboost_branch_parallel_activation"
BRANCH_COMMAND = (
    "го начать разработку API сейчас, а активировать его при первом `active_leases=0`"
)
A11_STAGES = (
    "preparation", "A11C_base", "A11C_meta", "A11C_oof", "A11C_final",
    "A11C_native", "A11C_u512",
)
A12_STAGES = (
    "A12C_base", "A12C_meta", "A12C_oof", "A12C_final", "A12C_native",
    "A12C_u512",
)
_VALIDATED_TARGET_SHA: str | None = None


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _encoded(value: dict) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
            + "\n").encode("utf-8")


def _replace_bytes(path: Path, payload: bytes) -> None:
    temporary = path.with_suffix(path.suffix + ".branch-activation.tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)


def build_branch_policy(policy: dict) -> dict:
    """Pure transformation used by tests and by the zero-lease activation."""
    if policy.get("schema") != "parallel_workers_v1":
        raise ValueError("unsupported worker policy")
    workers = policy.get("workers", {})
    if "cat_a11" in workers or "cat_a12" in workers:
        if policy.get("validation_status") != BRANCH_VALIDATION:
            raise ValueError("partial CatBoost branch policy")
        return deepcopy(policy)
    combined = workers.get("cat_a11_a12")
    if not combined or set(combined.get("stages", {})) != set(A11_STAGES + A12_STAGES):
        raise ValueError("exact combined CatBoost worker required")

    target = deepcopy(policy)
    combined = target["workers"].pop("cat_a11_a12")
    a11, a12 = deepcopy(combined), deepcopy(combined)
    a11.update({
        "thread_id": "catboost-specialists-a11c",
        "allowed_experiments": ["A11C", "A11C-NOE"],
        "cpu_threads": 8,
        "max_ram_bytes": 8 * GIB,
        "max_vram_bytes": 4 * GIB,
        "max_disk_bytes": 12 * GIB,
        "output_directory": "artifacts/runs/catboost_specialists_a11c_a12c_20261103/A11C",
        "stages": {name: combined["stages"][name] for name in A11_STAGES},
    })
    a12.update({
        "thread_id": "catboost-specialists-a12c",
        "allowed_experiments": ["A12C", "A12C-NOE"],
        "cpu_threads": 8,
        "max_ram_bytes": 24 * GIB,
        "max_vram_bytes": 8 * GIB,
        "max_disk_bytes": 52 * GIB,
        "output_directory": "artifacts/runs/catboost_specialists_a11c_a12c_20261103/A12C",
        "stages": {name: combined["stages"][name] for name in A12_STAGES},
    })
    target["workers"]["cat_a11"] = a11
    target["workers"]["cat_a12"] = a12
    target["limits"]["max_cpu_threads"] = 16
    target["limits"]["max_gpu_workers"] = 1
    target["validation_status"] = BRANCH_VALIDATION
    target["catboost_branch_parallel_amendment"] = {
        "user_command": BRANCH_COMMAND,
        "activation_gate": "first observed active_leases=0",
        "scientific_protocol_unchanged": True,
        "scratch_scope": ["A11C", "A12C"],
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
    }
    return target


def _branch_admission(admission: dict, target: dict, payload: bytes,
                      policy_sha256: str) -> dict:
    result = deepcopy(admission)
    result["branch_parallel"] = {
        "enabled": True,
        "user_command": BRANCH_COMMAND,
        "activation_gate": "first observed active_leases=0",
        "workers": {
            "cat_a11": {"cpu_threads": 8, "max_ram_bytes": 8 * GIB,
                         "max_vram_bytes": 4 * GIB, "max_owned_disk_bytes": 12 * GIB,
                         "stages": list(A11_STAGES)},
            "cat_a12": {"cpu_threads": 8, "max_ram_bytes": 24 * GIB,
                         "max_vram_bytes": 8 * GIB, "max_owned_disk_bytes": 52 * GIB,
                         "stages": list(A12_STAGES)},
        },
        "max_cpu_threads": 16,
        "max_gpu_workers": 1,
        "scientific_protocol_unchanged": True,
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
    }
    result["policy_binding"] = {
        "path": "configs/parallel_workers_v1.json",
        "file_sha256": hashlib.sha256(payload).hexdigest(),
        "canonical_sha256": policy_sha256,
        "registry_policy_sha256": policy_sha256,
    }
    return result


def activate_if_idle() -> dict:
    global _VALIDATED_TARGET_SHA
    sys.path.insert(0, str(ROOT / "src"))
    from alpha_connectome.research_parallel import (
        WorkerPool, _atomic_json, _digest, _file_lock, _last_record,
    )

    current = _read(POLICY)
    target = build_branch_policy(current)
    if current == target:
        pool = WorkerPool(POLICY)
        state = pool._state()
        return {"status": "already_active", "active_leases": sum(
            not item["closed"] for item in state["leases"].values())}
    target_payload = _encoded(target)
    target_sha = _digest(target)

    # Validate schema, disjoint outputs and exact cumulative budgets before commit.
    if _VALIDATED_TARGET_SHA != target_sha:
        validation_path = POLICY.with_suffix(".branch-validation.json")
        _replace_bytes(validation_path, target_payload)
        try:
            WorkerPool(validation_path)
        finally:
            validation_path.unlink(missing_ok=True)
        _VALIDATED_TARGET_SHA = target_sha

    with _file_lock(REGISTRY / "admission.lock",
                    current["limits"]["lock_timeout_seconds"]):
        record = _last_record(REGISTRY / "accounting.jsonl")
        checksum = record.pop("sha256")
        if _digest(record) != checksum:
            raise ValueError("resource journal checksum mismatch")
        state = record["state"]
        active = [item for item in state["leases"].values() if not item["closed"]]
        if active:
            return {"status": "waiting", "active_leases": len(active),
                    "stages": [item["stage"] for item in active]}
        if state.get("policy_sha256") != _digest(current):
            raise ValueError("unexpected predecessor policy SHA")

        admission = _branch_admission(_read(ADMISSION), target,
                                      target_payload, target_sha)
        _replace_bytes(POLICY, target_payload)
        _replace_bytes(ADMISSION, _encoded(admission))
        state["events"].append({
            "event": "policy_rebound_append_only",
            "from_policy_sha256": state["policy_sha256"],
            "to_policy_sha256": target_sha,
            "active_leases": 0,
            "reason": "user-approved A11C/A12C branch parallel activation",
        })
        state["policy_sha256"] = target_sha
        next_record = {"sequence": record["sequence"] + 1,
                       "previous": checksum, "state": state}
        next_checksum = _digest(next_record)
        with (REGISTRY / "accounting.jsonl").open(
                "a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(
                {**next_record, "sha256": next_checksum}, sort_keys=True,
                separators=(",", ":"), ensure_ascii=False, allow_nan=False,
            ) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        state["_journal"] = {"sequence": next_record["sequence"],
                             "sha256": next_checksum}
        _atomic_json(REGISTRY / "state.json", state)
    WorkerPool(POLICY)._state()
    return {"status": "activated", "active_leases": 0,
            "policy_sha256": target_sha,
            "journal_sequence": next_record["sequence"]}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def launch_a12_lane() -> dict:
    status_path = EVIDENCE / "driver_status_a12c.json"
    if status_path.is_file():
        status = _read(status_path)
        if status.get("status") == "complete":
            return {"status": "already_complete"}
        if isinstance(status.get("pid"), int) and _pid_alive(status["pid"]):
            return {"status": "already_running", "pid": status["pid"]}
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    stdout = (EVIDENCE / "driver_a12c_process.stdout.log").open("a", encoding="utf-8")
    stderr = (EVIDENCE / "driver_a12c_process.stderr.log").open("a", encoding="utf-8")
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
        subprocess, "DETACHED_PROCESS", 0)
    process = subprocess.Popen(
        [sys.executable, str(DRIVER), "--lane", "A12C", "--poll-seconds", "30"],
        cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
        creationflags=flags, close_fds=True,
    )
    stdout.close(); stderr.close()
    return {"status": "launched", "pid": process.pid}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=0.05)
    args = parser.parse_args(argv)
    if not 0.02 <= args.poll_seconds <= 5:
        parser.error("poll interval must be 0.02..5 seconds")
    last_report, last_status = 0.0, None
    while True:
        result = activate_if_idle()
        if result["status"] in ("activated", "already_active"):
            result["a12_lane"] = launch_a12_lane()
            print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
            return 0
        now = time.monotonic()
        status_key = (result.get("status"), tuple(result.get("stages", ())))
        if status_key != last_status or now - last_report >= 60:
            print(json.dumps(result, ensure_ascii=False), flush=True)
            last_report, last_status = now, status_key
        if not args.wait:
            return 75
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

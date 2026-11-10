"""Run the authorized frozen A11C->A12C stages, waiting only on WorkerBusy."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PREPARE = ROOT / "scripts/prepare_catboost_specialists.py"
EVIDENCE = ROOT / "artifacts/runs/catboost_specialists_a11c_a12c_20261103"
STAGES = (
    "preparation",
    "A11C_base", "A11C_meta", "A11C_oof", "A11C_final", "A11C_native", "A11C_u512",
    "A12C_base", "A12C_meta", "A12C_oof", "A12C_final", "A12C_native", "A12C_u512",
)
LANE_STAGES = {
    "A11C": ("A11C_oof", "A11C_final", "A11C_native", "A11C_u512"),
    "A12C": ("A12C_base", "A12C_meta", "A12C_oof", "A12C_final",
             "A12C_native", "A12C_u512"),
}
BRANCH_POLICY_STAGES = {
    "A11C": ("preparation", "A11C_base", "A11C_meta", *LANE_STAGES["A11C"]),
    "A12C": LANE_STAGES["A12C"],
}
POLICY = ROOT / "configs/parallel_workers_v1.json"
PARALLEL_VALIDATION = "passed_cat_a11_a12_parallel_profile_31_tests"
BRANCH_VALIDATION = "passed_catboost_branch_parallel_activation"
BRANCH_COMMAND = (
    "го начать разработку API сейчас, а активировать его при первом `active_leases=0`"
)
GIB = 1024 ** 3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def replace_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def append_log(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(text.rstrip() + "\n")
        stream.flush()


def validate_parallel_profile(*, require_branch_workers: bool = False) -> dict:
    policy = json.loads(POLICY.read_text(encoding="utf-8"))
    worker = policy.get("workers", {}).get("cat_a11_a12", {})
    a11 = policy.get("workers", {}).get("cat_a11", {})
    a12 = policy.get("workers", {}).get("cat_a12", {})
    amendment = policy.get("cat_a11_a12_resource_amendment", {})
    branch_amendment = policy.get("catboost_branch_parallel_amendment", {})
    old_profile = (worker.get("max_ram_bytes") == 32 * GIB
                   and worker.get("max_disk_bytes") == 64 * GIB)
    branch_profile = (
        a11.get("cpu_threads") == 4 and a11.get("max_ram_bytes") == 8 * GIB
        and a11.get("max_vram_bytes") == 4 * GIB
        and a11.get("max_disk_bytes") == 12 * GIB
        and set(a11.get("stages", {})) == set(BRANCH_POLICY_STAGES["A11C"])
        and a12.get("cpu_threads") == 8 and a12.get("max_ram_bytes") == 24 * GIB
        and a12.get("max_vram_bytes") == 8 * GIB
        and a12.get("max_disk_bytes") == 52 * GIB
        and set(a12.get("stages", {})) == set(BRANCH_POLICY_STAGES["A12C"])
    )
    expected_validation = BRANCH_VALIDATION if branch_profile else PARALLEL_VALIDATION
    if (policy.get("validation_status") != expected_validation
            or (require_branch_workers and not branch_profile)
            or (not require_branch_workers and not (old_profile or branch_profile))
            or policy.get("limits", {}).get("minimum_available_ram_bytes") != 8 * GIB
            or policy.get("limits", {}).get("minimum_free_disk_bytes") != 32 * GIB
            or amendment.get("user_command")
            != "надо запустить параллельно с выполняемыми задачами - срок неприемлемо большой"
            or (branch_profile and branch_amendment.get("user_command") != BRANCH_COMMAND)):
        raise PermissionError("validated A11C/A12C parallel resource profile required")
    return policy


def reconcile_policy(previous_policy_sha256: str) -> dict:
    """Append-only zero-lease rebind for the explicit parallel-run amendment."""
    validate_parallel_profile()
    sys.path.insert(0, str(ROOT / "src"))
    from alpha_connectome.research_parallel import (
        WorkerPool, _atomic_json, _digest, _file_lock, _last_record,
    )
    pool = WorkerPool(POLICY)
    directory = ROOT / pool.policy["registry_directory"]
    journal, state_path = directory / "accounting.jsonl", directory / "state.json"
    with _file_lock(directory / "admission.lock",
                    pool.policy["limits"]["lock_timeout_seconds"]):
        record = _last_record(journal)
        checksum = record.pop("sha256")
        if _digest(record) != checksum:
            raise ValueError("resource journal checksum mismatch")
        state = record["state"]
        if any(not entry.get("closed") for entry in state.get("leases", {}).values()):
            raise PermissionError("parallel profile rebind requires zero active leases")
        if state.get("policy_sha256") == pool.policy_sha256:
            return {"status": "already_current", "policy_sha256": pool.policy_sha256,
                    "journal_sequence": record["sequence"], "active_leases": 0}
        if state.get("policy_sha256") != previous_policy_sha256:
            raise ValueError("unexpected predecessor policy SHA")
        state["events"].append({
            "event": "policy_rebound_append_only",
            "from_policy_sha256": previous_policy_sha256,
            "to_policy_sha256": pool.policy_sha256,
            "active_leases": 0,
            "reason": "explicit user command to run A11C/A12C in parallel",
        })
        state["policy_sha256"] = pool.policy_sha256
        next_record = {"sequence": record["sequence"] + 1,
                       "previous": checksum, "state": state}
        next_checksum = _digest(next_record)
        with journal.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(
                {**next_record, "sha256": next_checksum}, sort_keys=True,
                separators=(",", ":"), ensure_ascii=False, allow_nan=False,
            ) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        state["_journal"] = {"sequence": next_record["sequence"],
                             "sha256": next_checksum}
        _atomic_json(state_path, state)
    verified = pool._state()
    return {"status": "reconciled", "policy_sha256": pool.policy_sha256,
            "journal_sequence": verified["_journal"]["sequence"],
            "journal_head_sha256": verified["_journal"]["sha256"],
            "active_leases": sum(not entry["closed"]
                                 for entry in verified["leases"].values())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--once", action="store_true",
                        help="Exit 75 instead of waiting when resources are temporarily busy.")
    parser.add_argument("--reconcile-policy-from",
                        help="Append-only rebind from the exact predecessor policy SHA and exit.")
    parser.add_argument("--lane", choices=tuple(LANE_STAGES),
                        help="Run one independent branch lane under the split worker policy.")
    args = parser.parse_args(argv)
    if not 30 <= args.poll_seconds <= 300:
        parser.error("poll interval must be 30..300 seconds")
    if args.reconcile_policy_from:
        print(json.dumps(reconcile_policy(args.reconcile_policy_from),
                         indent=2, ensure_ascii=False))
        return 0
    validate_parallel_profile(require_branch_workers=args.lane is not None)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.lane is None else "_" + args.lane.lower()
    log_path = EVIDENCE / f"driver{suffix}.log"
    status_path = EVIDENCE / f"driver_status{suffix}.json"
    stages = STAGES if args.lane is None else LANE_STAGES[args.lane]
    append_log(log_path, f"{utc_now()} driver_start lane={args.lane or 'sequential'} stages={','.join(stages)}")
    for stage in stages:
        attempts = 0
        while True:
            attempts += 1
            replace_json(status_path, {
                "status": "running", "stage": stage, "attempt": attempts,
                "updated_utc": utc_now(), "pid": __import__("os").getpid(),
            })
            process = subprocess.run(
                [sys.executable, str(PREPARE), "run-stage", "--stage", stage],
                cwd=ROOT, text=True, encoding="utf-8", errors="replace",
                capture_output=True,
            )
            output = (process.stdout + "\n" + process.stderr).strip()
            append_log(log_path, f"{utc_now()} stage={stage} exit={process.returncode}\n{output}")
            if process.returncode == 0:
                break
            if "WorkerBusy:" not in output:
                replace_json(status_path, {
                    "status": "failed", "stage": stage, "attempt": attempts,
                    "exit_code": process.returncode, "updated_utc": utc_now(),
                })
                return process.returncode or 1
            replace_json(status_path, {
                "status": "waiting_resources", "stage": stage, "attempt": attempts,
                "reason": output.split("WorkerBusy:", 1)[1].splitlines()[0].strip(),
                "updated_utc": utc_now(), "pid": __import__("os").getpid(),
            })
            if args.once:
                return 75
            time.sleep(args.poll_seconds)
    replace_json(status_path, {"status": "complete", "updated_utc": utc_now()})
    append_log(log_path, f"{utc_now()} driver_complete lane={args.lane or 'sequential'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

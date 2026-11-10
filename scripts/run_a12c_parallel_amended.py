"""Run A12C with an exclusive base and a reviewed in-memory parallel overlay."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
AMENDMENT = ROOT / (
    "configs/experiment_catboost_specialists_v1.r20.a12c_parallel_amendment.json"
)
EVIDENCE = ROOT / "artifacts/runs/catboost_specialists_a11c_a12c_20261103"
STATUS = EVIDENCE / "driver_status_a12c_overlay.json"
LOG = EVIDENCE / "driver_a12c_overlay.log"
STAGES = (
    "A12C_base", "A12C_meta", "A12C_oof", "A12C_final",
    "A12C_native", "A12C_u512",
)
GIB = 1024 ** 3
sys.path.insert(0, str(SRC))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _replace(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _append(text: str) -> None:
    with LOG.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(text.rstrip() + "\n")
        stream.flush()


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_amendment() -> dict:
    amendment = _read(AMENDMENT)
    expected_limits = {
        "max_workers": 2,
        "max_gpu_workers": 2,
        "max_cpu_threads": 20,
        "max_vram_bytes": 12 * GIB,
        "minimum_free_vram_bytes": 2 * GIB,
    }
    expected_worker = {
        "worker_id": "cat_a11_a12",
        "cpu_threads": 4,
        "max_ram_bytes": 8 * GIB,
        "max_vram_bytes": 4 * GIB,
        "max_disk_bytes": 12 * GIB,
    }
    expected_base = {
        "worker_id": "cat_a11_a12",
        "cpu_threads": 4,
        "max_ram_bytes": 45 * GIB,
        "max_disk_bytes": 68 * GIB,
    }
    expected_base_limits = {
        "minimum_available_ram_bytes": 4 * GIB,
        "minimum_free_disk_bytes": 28 * GIB,
    }
    if (
        amendment.get("schema")
        != "catboost_specialists_a12c_parallel_amendment_v10"
        or amendment.get("status") != "authorized"
        or amendment.get("base_policy_sha256")
        != "bd802f9e23af725ab514774053bc30666883560ad52696af29b40ff337fa7e01"
        or amendment.get("allowed_stages") != list(STAGES)
        or amendment.get("exclusive_stages") != ["A12C_base"]
        or amendment.get("parallel_stages") != list(STAGES[1:])
        or amendment.get("derived_limits") != expected_limits
        or amendment.get("worker_overrides") != expected_worker
        or amendment.get("exclusive_base_overrides") != expected_base
        or amendment.get("exclusive_base_limits") != expected_base_limits
        or amendment.get("constraints", {}).get(
            "do_not_stop_or_signal_existing_processes") is not True
        or amendment.get("constraints", {}).get(
            "preserve_base_policy_identity_for_live_peers") is not True
        or amendment.get("constraints", {}).get(
            "scientific_protocol_unchanged") is not True
    ):
        raise PermissionError("invalid A12C parallel resource amendment")
    freeze = ROOT / amendment["scientific_freeze"]["path"]
    if _sha256(freeze) != amendment["scientific_freeze"]["sha256"]:
        raise PermissionError("A12C scientific freeze changed")
    for relative, expected in amendment["runtime_sources"].items():
        if _sha256(ROOT / relative) != expected:
            raise PermissionError(f"A12C runtime source changed: {relative}")
    return amendment


def install_parallel_overlay(experiment, amendment: dict) -> None:
    base_apply = experiment._apply_concurrent_a11c_profile
    parallel_stages = set(amendment["parallel_stages"])
    exclusive_stages = set(amendment["exclusive_stages"])

    def apply(pool, stage, admission):
        if stage in exclusive_stages:
            if pool.policy_sha256 != amendment["base_policy_sha256"]:
                raise PermissionError("base worker policy identity changed")
            derived = deepcopy(pool.policy)
            override = amendment["exclusive_base_overrides"]
            worker = derived["workers"][override["worker_id"]]
            for key in ("cpu_threads", "max_ram_bytes", "max_disk_bytes"):
                worker[key] = override[key]
            derived["limits"].update(amendment["exclusive_base_limits"])
            pool.policy = derived
            pool._validate()
            return True
        if stage not in parallel_stages:
            return base_apply(pool, stage, admission)
        if pool.policy_sha256 != amendment["base_policy_sha256"]:
            raise PermissionError("base worker policy identity changed")
        from alpha_connectome.research_parallel import _digest
        if _digest(pool.policy) != pool.policy_sha256:
            raise PermissionError("A12C overlay requires the exact base policy")
        derived = deepcopy(pool.policy)
        derived["limits"].update(amendment["derived_limits"])
        worker = derived["workers"][amendment["worker_overrides"]["worker_id"]]
        for key in ("cpu_threads", "max_ram_bytes", "max_vram_bytes", "max_disk_bytes"):
            worker[key] = amendment["worker_overrides"][key]
        pool.policy = derived
        pool._validate()
        return True

    experiment._apply_concurrent_a11c_profile = apply


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poll-seconds", type=float, default=0.1)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    if not 0.05 <= args.poll_seconds <= 60:
        parser.error("poll interval must be 0.05..60 seconds")

    # Required Windows bootstrap order: LightGBM loads the shared CRT before
    # Torch, then CatBoost may import its transitive PyArrow dependencies.
    import lightgbm  # noqa: F401
    import torch  # noqa: F401
    import catboost  # noqa: F401
    from alpha_connectome import research_catboost_specialists as experiment
    from alpha_connectome.research_parallel import WorkerBusy

    amendment = load_amendment()
    install_parallel_overlay(experiment, amendment)
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    _append(f"{_utc()} driver_start pid={os.getpid()} stages={','.join(STAGES)}")

    for stage in STAGES:
        if experiment._completed_stage(stage) is not None:
            _append(f"{_utc()} stage={stage} reused_complete")
            continue
        attempts = 0
        while True:
            attempts += 1
            _replace(STATUS, {
                "status": "running", "stage": stage, "attempt": attempts,
                "pid": os.getpid(), "updated_utc": _utc(),
                "base_policy_sha256": amendment["base_policy_sha256"],
                "parallel_overlay": stage in amendment["parallel_stages"],
            })
            try:
                result = experiment.run_stage(stage)
            except WorkerBusy as error:
                _replace(STATUS, {
                    "status": "waiting_resources", "stage": stage,
                    "attempt": attempts, "pid": os.getpid(),
                    "reason": str(error), "updated_utc": _utc(),
                })
                if attempts == 1 or attempts % max(1, int(60 / args.poll_seconds)) == 0:
                    _append(f"{_utc()} stage={stage} waiting={error}")
                if args.once:
                    return 75
                time.sleep(args.poll_seconds)
                continue
            except BaseException as error:
                _replace(STATUS, {
                    "status": "failed", "stage": stage, "attempt": attempts,
                    "pid": os.getpid(), "error": repr(error),
                    "updated_utc": _utc(),
                })
                _append(f"{_utc()} stage={stage} failed={error!r}")
                raise
            _append(f"{_utc()} stage={stage} complete status={result.get('status')}")
            break

    _replace(STATUS, {"status": "complete", "pid": os.getpid(),
                      "updated_utc": _utc()})
    _append(f"{_utc()} driver_complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

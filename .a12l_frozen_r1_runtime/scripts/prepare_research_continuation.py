"""Freeze/check P4 memberships from the existing census; never read Parquet.

The original generator is SHA-bound to P1-P3 and only supports that manifest.
This continuation excludes its entire reserved Base, including unused prefixes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "artifacts/runs/research_20261101"
MANIFEST = ROOT / "configs/research_wave2_split.json"
NAMESPACE = "research_20261101/P4/confirm"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(",", ":")).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def ranked(ids, seed=17):
    return sorted(ids, key=lambda key: (
        hashlib.sha256(f"{NAMESPACE}\n{seed}\n{key}\n".encode("ascii")).digest(), key))


def build_memberships(parent, census, previous):
    """Pure partition logic, with explicit exclusion of every previous role."""
    if digest({k: v for k, v in parent.items() if k != "payload_sha256"}) != parent["payload_sha256"]:
        raise ValueError("parent manifest checksum differs")
    if digest(census) != parent["source"]["observed"]["census_sha256"]:
        raise ValueError("census differs from the authenticated parent")
    ids = [pair[0] for pair in census]
    if (len(ids) != 10607 or len(set(ids)) != len(ids)
            or any(type(key) is not int for key in ids)
            or [pair[1] for pair in census] != list(range(len(ids)))):
        raise ValueError("expected 10607 distinct sequence keys in source row-group order")
    pools = parent["pool_seq_ix"]
    excluded = [key for values in pools.values() for key in values]
    if len(excluded) != 6144 or len(set(excluded)) != 6144 or not set(excluded) <= set(ids):
        raise ValueError("parent pools must partition 6144 source sequences")
    if set(excluded) != set(parent["base_seq_ix"]):
        raise ValueError("parent Base and pools differ")
    for name, roles in previous.items():
        flat = [key for values in roles.values() for key in values]
        if (len(flat) != len(set(flat)) or any(type(key) is not int for key in flat)
                or not set(flat) <= set(excluded)):
            raise ValueError(f"invalid or previously unaccounted membership: {name}")
    available = sorted(set(ids) - set(excluded))
    if len(available) != 4463:
        raise ValueError("expected 4463 unassigned sequences")
    confirm = ranked(available)[:768]
    members = {role: list(pools[role][:count])
               for role, count in {"fit": 512, "tune": 128, "compare": 256}.items()}
    members["confirm"] = confirm
    flat = [key for values in members.values() for key in values]
    if len(set(flat)) != len(flat):
        raise ValueError("P4 roles overlap")
    for role in ("fit", "tune", "compare"):
        if members[role] != previous["P2"][role]:
            raise ValueError("P4 development must exactly retain P2 order")
    return members


def expected_manifest(code_commit):
    parent_path = ROOT / "configs/pilot_wave1_split.json"
    parent = read(parent_path)
    files = [parent_path, EVIDENCE / "source_index.json", Path(__file__).resolve(),
             ROOT / parent["recipe_config"], ROOT / parent["generator"]]
    if sha(ROOT / parent["recipe_config"]) != parent["recipe_sha256"]:
        raise ValueError("parent recipe changed")
    if sha(ROOT / parent["generator"]) != parent["generator_sha256"]:
        raise ValueError("parent generator changed")
    previous = {}
    for stage in ("P1", "P1_extensions", "P2", "P3"):
        path = EVIDENCE / stage / "protocol.json"
        previous[stage] = read(path)["memberships"]
        files.append(path)
    for stage, seeds in (("P2", (17,)), ("P3", (17, 19))):
        for seed in seeds:
            path = EVIDENCE / stage / f"seed{seed}" / "protocol.json"
            previous[f"{stage}/seed{seed}"] = read(path)["memberships"]
            if previous[f"{stage}/seed{seed}"] != previous[stage]:
                raise ValueError("training view differs from parent stage")
            files.append(path)
    census = read(EVIDENCE / "source_index.json")["census"]
    members = build_memberships(parent, census, previous)
    if not isinstance(code_commit, str) or len(code_commit) != 40:
        raise ValueError("baseline commit must be a full Git SHA")
    subprocess.run(["git", "cat-file", "-e", f"{code_commit}^{{commit}}"], cwd=ROOT, check=True)
    value = {
        "schema": "research_wave2_split_v1", "status": "frozen", "run_permission": True,
        "authorization": "user autonomous research mandate, accepted methodology section 9 and go on 2026-11-01",
        "budget": "open", "baseline_code_commit": code_commit, "seed": 17,
        "algorithm": "sha256_rank_v1", "namespace": NAMESPACE,
        "memberships": members, "membership_sha256": digest(members),
        "previous_pool_count": 6144, "unassigned_before": 4463, "unassigned_after": 3695,
        "source": parent["source"],
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): sha(path) for path in files},
        "previous_membership_sha256": {name: digest(roles) for name, roles in previous.items()},
        "larger_stage_reserved": {role: previous["P3"][role] for role in ("fit", "tune")},
        "confirm_open": False,
        "confirm_rule": "freeze one selected full pipeline and strong LGB/GRU controls before any Confirm values; primary gate for both GRU seeds17/19",
        "stratification": "none; scale labels unavailable",
        "prior_historical_holdout_independence": "unknown",
        "development_is_reused": True, "source_values_read_by_generator": False,
    }
    value["payload_sha256"] = digest(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "check"))
    parser.add_argument("--code-commit")
    args = parser.parse_args()
    if args.action == "freeze":
        value = expected_manifest(args.code_commit)
        with MANIFEST.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    else:
        value = read(MANIFEST)
        if value != expected_manifest(value["baseline_code_commit"]):
            raise ValueError("frozen P4 manifest or its dependencies changed")
    print(json.dumps({"status": "frozen_verified", "counts": {k: len(v) for k, v in value["memberships"].items()},
                      "file_sha256": sha(MANIFEST), "confirm_open": False}))


if __name__ == "__main__":
    main()

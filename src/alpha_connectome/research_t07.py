"""Metadata-only T07 preparation; this module cannot launch scientific work.

The saved A16 Meta predictions are not independent ensemble training data.
Memberships are inherited from existing manifests, never inferred from scores.
Numerical runners must separately validate their exact authority and admission.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .research_t05 import canonical_hash, file_hash


ROOT = Path(__file__).resolve().parents[2]
DRAFT = "configs/research_v2_t07_blend_v1.draft.json"
ROLES = ("selection122", "evaluation146", "u512")
SCORER_CONTRACT = {
    "mask": "need_prediction",
    "dtype": "float32",
    "clip": [-2, 2],
    "weight": "abs(clipped target)",
    "aggregation": "global pooled WP t0/t1 then mean",
    "target_order": ["t0", "t1"],
}


def owned_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("T07 preparation is restricted to this repository")
    return path


def unique_ids(values) -> list[int]:
    if not isinstance(values, list) or not values:
        raise ValueError("a nonempty ordered whole-sequence membership is required")
    if any(type(value) is not int for value in values) or len(values) != len(set(values)):
        raise ValueError("sequence IDs must be unique integers")
    return values


def bound_membership(root: Path, reference: dict) -> list[int]:
    path = owned_path(root, reference["path"])
    if file_hash(path) != reference["file_sha256"]:
        raise ValueError(f"membership file changed: {reference['path']}")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    for key in reference["keys"]:
        value = value[key]
    ids = unique_ids(value)
    if len(ids) != reference["count"] or canonical_hash(ids) != reference["ordered_sha256"]:
        raise ValueError("exact ordered membership binding differs")
    return ids


def audit_memberships(cohorts: dict, used_by_source: dict) -> dict:
    """Return structural overlaps, including selection consumed by upstream fit."""
    if set(cohorts) != set(ROLES) or not used_by_source:
        raise ValueError("selection, evaluation, U512 and source lineage are required")
    cohort_sets = {role: set(unique_ids(ids)) for role, ids in cohorts.items()}
    role_overlap = {
        f"{left}:{right}": len(cohort_sets[left] & cohort_sets[right])
        for i, left in enumerate(ROLES) for right in ROLES[i + 1:]
    }
    source_overlap = {}
    for source, memberships in used_by_source.items():
        if not memberships:
            raise ValueError(f"missing fit/selection lineage: {source}")
        source_overlap[source] = {
            role: {
                name: len(cohort_sets[role] & set(unique_ids(ids)))
                for name, ids in memberships.items()
            }
            for role in ROLES
        }
    clean = not any(role_overlap.values()) and not any(
        count for roles in source_overlap.values() for groups in roles.values()
        for count in groups.values()
    )
    return {"structurally_clean": clean, "role_overlap": role_overlap,
            "source_overlap": source_overlap,
            "independent_holdout_claim": False}


def validate_prediction_contract(value: dict, *, role: str, ids: list[int],
                                 source_binding_sha256: str,
                                 inference_protocol_sha256: str,
                                 target_sha256: str, mask_sha256: str,
                                 scorer_sha256: str) -> None:
    """Validate a producer's receipt, not the contents of its prediction file.

    Import must also hash the actual arrays and check finite values before fit.
    Keeping this check metadata-only avoids inadvertently opening U512 here.
    """
    if role not in ROLES:
        raise ValueError("unknown cohort")
    ids = unique_ids(ids)
    expected = {
        "status": "sealed", "role": role, "ordered_seq_ix": ids,
        "membership_sha256": canonical_hash(ids),
        "source_binding_sha256": source_binding_sha256,
        "inference_protocol_sha256": inference_protocol_sha256,
        "targets_sha256": target_sha256, "mask_sha256": mask_sha256,
        "scorer_sha256": scorer_sha256,
        "prediction_shape": [len(ids), 20_000, 2],
        "processed_rows": len(ids) * 20_000,
        "scored_rows": len(ids) * 19_901,
        "research_inference_device": "gpu", "cpu_fallback": False,
        "all_rows_update_state": True, "reset_at_seq_ix": True,
        "causal_current_and_past_only": True,
        "metric": SCORER_CONTRACT,
    }
    for key, wanted in expected.items():
        # Reject bool-as-int receipts as well as reordered IDs and stale SHA.
        if canonical_hash(value.get(key)) != canonical_hash(wanted):
            raise ValueError(f"prediction contract differs: {key}")
    for key in ("predictions_sha256", "targets_sha256", "mask_sha256",
                "scorer_sha256", "source_binding_sha256", "inference_protocol_sha256"):
        digest = value.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"missing SHA binding: {key}")


def inspect_draft(root: Path = ROOT, relative: str = DRAFT) -> dict:
    draft = json.loads(owned_path(root, relative).read_text(encoding="utf-8-sig"))
    if draft.get("schema") != "research_v2_t07_blend_preparation_v1":
        raise ValueError("unsupported T07 preparation schema")
    if draft.get("execution_enabled") is not False or any(draft["permissions"].values()):
        raise PermissionError("preparation cannot grant numerical execution authority")
    device = draft["recipe_proposal"]["device"]
    if device != {"fit": "cuda:0", "inference": "cuda:0", "cpu_fallback": False}:
        raise ValueError("all learned blend fit/inference must remain on GPU")
    if draft["recipe_proposal"]["maximum_finalists"] > 3:
        raise ValueError("at most three finalists may be proposed")
    if draft["comparison"]["metric"] != SCORER_CONTRACT:
        raise ValueError("scorer contract changed")
    cohorts = {role: bound_membership(root, ref) for role, ref in draft["cohorts"].items()}
    sources = {
        source["id"]: {name: bound_membership(root, ref)
                       for name, ref in source["consumed_memberships"].items()}
        for source in draft["sources"]
    }
    if len(sources) != len(draft["sources"]):
        raise ValueError("duplicate source ID")
    for path, expected in draft["static_bindings"].items():
        if file_hash(owned_path(root, path)) != expected:
            raise ValueError(f"static binding changed: {path}")
    audit = audit_memberships(cohorts, sources)
    if not audit["structurally_clean"]:
        raise ValueError("source/cohort leakage: " + json.dumps(audit))
    return {
        "status": "PREPARATION_VERIFIED_EXECUTION_BLOCKED",
        "draft_sha256": file_hash(owned_path(root, relative)),
        "cohort_counts": {role: len(ids) for role, ids in cohorts.items()},
        "membership_audit": audit,
        "source_status": {source["id"]: source["status"] for source in draft["sources"]},
        "blockers": draft["blockers"],
        "numerical_execution_authorized": False,
        "external_data_or_prediction_values_opened": False,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", default=DRAFT)
    args = parser.parse_args(argv)
    print(json.dumps(inspect_draft(relative=args.draft), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

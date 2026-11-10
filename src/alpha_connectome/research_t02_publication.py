"""Verify the T02 evidence publication in ``docs/model_results_v2.md``.

This is a verify-only revision.  It reuses the independent immutable-evidence
binding already consumed by T04 and never resolves the external dataset.
The original T02 implementation and freezes remain byte-for-byte provenance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

from .research import canonical_hash, file_hash, utc_now
from .research_q_normalized import _t02_binding


ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "T02"
DOCUMENT = ROOT / "docs/model_results_v2.md"
BASE_FREEZE = ROOT / "configs/research_v2_t02_q_lattice_v1.freeze.json"
EVALUATION_FREEZE = ROOT / "configs/research_v2_t02_q_lattice_v1.evaluation.freeze.json"
SELECTION_RESULT = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1/selection/result.json"
EVALUATION_ROOT = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1/evaluation"
EVALUATION_RESULT = EVALUATION_ROOT / "result.json"
EVALUATION_COMPLETE = EVALUATION_ROOT / "complete.json"
DEFAULT_PUBLICATION_FREEZE = (
    ROOT / "configs/research_v2_t02_q_lattice_v1.publication.freeze.json"
)


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def _decimal(value: float, digits: int = 6) -> str:
    return f"{float(value):.{digits}f}".replace("-", "−").replace(".", ",")


def _rows(document: str, identifier: str) -> list[str]:
    prefix = f"| {identifier} |"
    return [line for line in document.splitlines() if line.startswith(prefix)]


def _unique_row(document: str, identifier: str) -> str:
    rows = _rows(document, identifier)
    if len(rows) != 1:
        raise ValueError(f"expected exactly one {identifier} row")
    return rows[0]


def _cells(row: str) -> list[str]:
    if not row.startswith("|") or not row.endswith("|"):
        raise ValueError("invalid Markdown table row")
    return [cell.strip() for cell in row.strip("|").split("|")]


def _expected_t02_row(result: Mapping) -> str:
    shrink = result["predicted_q_metrics"]["predicted_shrink_025"]
    hard = result["predicted_q_metrics"]["predicted_hard"]
    delta = result["delta_to_raw"]["predicted_shrink_025"]["wp"]
    ci = result["paired_to_raw"]["predicted_shrink_025"]["ci95_delta_mean"]
    max_gap = max(value["wp"] for value in result["oracle_minus_predicted"].values())
    alpha = _decimal(result["selected_alpha"], 2)
    gate = str(result["gate"]["escalate_to_t04"]).lower()
    return (
        "| T02 | q-lattice snap / shrink-to-grid | "
        f"Meta2048 выбрал `alpha={alpha}`; exact U512 gate fail | "
        f"{_decimal(shrink['wp_t0'])} | {_decimal(shrink['wp_t1'])} | "
        f"**{_decimal(shrink['wp'])}** | **{_decimal(delta)}** | — | "
        "Лучший working-вариант `predicted_shrink_025`; paired 95% CI mean "
        f"`[{_decimal(ci[0])}; {_decimal(ci[1])}]`; "
        f"hard snap `{_decimal(hard['wp'])}`; max oracle-gap "
        f"`{_decimal(max_gap)}`; `escalate_to_t04={gate}` |"
    )


def _expected_t04_row() -> str:
    return (
        "| T04 | q-normalized / ordinal target model | T02 prerequisite gate failed | "
        "— | — | — | — | — | Закрыт без fit: T02 не дал positive delta и "
        "oracle-gap ниже порога |"
    )


def publication_binding() -> dict:
    """Return the exact semantic binding between sealed T02 evidence and the doc."""
    if not DOCUMENT.is_file():
        raise FileNotFoundError("canonical docs/model_results_v2.md is missing")
    document = DOCUMENT.read_text(encoding="utf-8-sig")
    result = _json(EVALUATION_RESULT)
    evaluation_freeze = _json(EVALUATION_FREEZE)
    evidence = _t02_binding()
    if evidence is None or evidence.get("status") != "fail":
        raise ValueError("sealed negative T02 evidence is required")
    if result.get("gate", {}).get("escalate_to_t04") is not False:
        raise ValueError("T02 publication revision is only for the sealed negative gate")

    table_headers = [
        line for line in document.splitlines()
        if line.startswith("| ID | Направление |")
    ]
    if len(table_headers) != 1:
        raise ValueError("model_results_v2 must contain exactly one results table")
    if result["membership_sha256"] not in document:
        raise ValueError("model_results_v2 omits exact U512 membership SHA")

    control_row = _unique_row(document, "CONTROL")
    control_cells = _cells(control_row)
    control = evaluation_freeze["control"]
    expected_control_cells = [
        "CONTROL",
        control["name"],
        "frozen Meta weights",
        f"**{_decimal(control['wp_t0'])}**",
        f"**{_decimal(control['wp_t1'])}**",
        f"**{_decimal(control['wp'])}**",
        "**0,000000**",
    ]
    if control_cells[:7] != expected_control_cells:
        raise ValueError("model_results_v2 control row differs from the frozen A16 binding")

    expected_t02 = _expected_t02_row(result)
    if _unique_row(document, "T02") != expected_t02:
        raise ValueError("model_results_v2 T02 row differs from sealed evidence")
    expected_t04 = _expected_t04_row()
    if _unique_row(document, "T04") != expected_t04:
        raise ValueError("model_results_v2 T04 closure differs from the T02 gate")

    return {
        "document_path": _relative(DOCUMENT),
        "table_count": 1,
        "evaluation_membership_sha256": result["membership_sha256"],
        "control": {
            "name": control["name"],
            "wp_t0": control["wp_t0"],
            "wp_t1": control["wp_t1"],
            "wp": control["wp"],
            "row_prefix_cells": expected_control_cells,
        },
        "t02": {
            "row": expected_t02,
            "row_sha256": canonical_hash(expected_t02),
            "result_sha256": file_hash(EVALUATION_RESULT),
            "selected_alpha": result["selected_alpha"],
            "best_variant": evidence["best_predicted_variant"],
            "delta_wp": evidence["best_predicted_delta_wp"],
            "max_oracle_gap_wp": evidence["max_oracle_gap_wp"],
            "escalate_to_t04": evidence["escalate_to_t04"],
        },
        "t04": {
            "row": expected_t04,
            "row_sha256": canonical_hash(expected_t04),
            "closed_without_fit": True,
        },
    }


def _immutable_evidence_paths() -> tuple[Path, ...]:
    result = _json(EVALUATION_RESULT)
    paths = [
        BASE_FREEZE,
        EVALUATION_FREEZE,
        SELECTION_RESULT,
        EVALUATION_RESULT,
        EVALUATION_COMPLETE,
        EVALUATION_ROOT / "preflight.json",
        EVALUATION_ROOT / "seal_preflight.json",
    ]
    metrics = {
        "raw": result["raw_metric"],
        **result["predicted_q_metrics"],
        **result["oracle_q_diagnostic_metrics"],
    }
    for name in metrics:
        directory = EVALUATION_ROOT / "variants" / name
        paths.extend((directory / "metrics.json", directory / "moments.npz"))
    return tuple(paths)


def build_publication_freeze() -> dict:
    """Build a non-authorizing publication freeze candidate from sealed evidence."""
    binding = publication_binding()
    source_paths = (
        ROOT / "src/alpha_connectome/research_t02_publication.py",
        ROOT / "scripts/verify_t02_publication.py",
        ROOT / "tests/test_research_t02_publication.py",
        ROOT / "src/alpha_connectome/research_q_normalized.py",
    )
    payload = {
        "schema": "research_v2_t02_publication_freeze_v1",
        "task_id": TASK_ID,
        "status": "frozen_verify_only",
        "transition": {
            "previous_canonical_path": "docs/research_report_v2.md",
            "canonical_path": _relative(DOCUMENT),
            "reason": "canonical v2 results moved after T02 scoring",
            "changes_experiment_recipe_or_result": False,
            "permits_new_data_access_or_scoring": False,
        },
        "publication_binding": binding,
        "document_sha256_at_transition": file_hash(DOCUMENT),
        "evidence_binding": _t02_binding(),
        "immutable_evidence_sha256": {
            _relative(path): file_hash(path) for path in _immutable_evidence_paths()
        },
        "source_files_sha256": {
            _relative(path): file_hash(path) for path in source_paths
        },
        "permissions": {
            "run_permission": False,
            "data_access_permission": False,
            "fit_permission": False,
            "meta_scoring_permission": False,
            "u512_scoring_permission": False,
            "screen_permission": False,
            "confirm_permission": False,
            "submission_permission": False,
            "commit_push_permission": False,
        },
        "created_utc": utc_now(),
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def verify_publication_freeze(path: Path | str = DEFAULT_PUBLICATION_FREEZE) -> dict:
    """Verify the immutable evidence and its semantic publication binding."""
    freeze_path = Path(path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    freeze = _json(freeze_path)
    if (freeze.get("schema") != "research_v2_t02_publication_freeze_v1"
            or freeze.get("task_id") != TASK_ID
            or freeze.get("status") != "frozen_verify_only"):
        raise ValueError("unexpected T02 publication freeze")
    payload = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    if canonical_hash(payload) != freeze.get("payload_sha256"):
        raise ValueError("T02 publication freeze payload SHA mismatch")
    if any(value is not False for value in freeze.get("permissions", {}).values()):
        raise PermissionError("T02 publication freeze cannot grant permissions")
    for relative, digest in freeze["source_files_sha256"].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f"T02 publication verifier source changed: {relative}")
    for relative, digest in freeze["immutable_evidence_sha256"].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f"T02 immutable evidence changed: {relative}")
    evidence = _t02_binding()
    if evidence != freeze["evidence_binding"]:
        raise ValueError("T02 evidence binding differs from publication freeze")
    current = publication_binding()
    if current != freeze["publication_binding"]:
        raise ValueError("T02 canonical publication binding changed")
    return {
        "status": "publication_evidence_pass",
        "task_id": TASK_ID,
        "publication_freeze_sha256": file_hash(freeze_path),
        "document_path": current["document_path"],
        "document_sha256_current": file_hash(DOCUMENT),
        "document_changed_since_transition": (
            file_hash(DOCUMENT) != freeze["document_sha256_at_transition"]
        ),
        "result_sha256": current["t02"]["result_sha256"],
        "escalate_to_t04": current["t02"]["escalate_to_t04"],
        "external_data_read": False,
        "new_scoring": False,
    }


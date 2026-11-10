import json
import subprocess
from pathlib import Path
import sys

import pytest

from alpha_connectome.research_t02_publication import (
    _expected_t02_row,
    _unique_row,
    build_publication_freeze,
    publication_binding,
    verify_publication_freeze,
)


def test_publication_binding_matches_sealed_t02_and_closes_t04():
    binding = publication_binding()
    assert binding["table_count"] == 1
    assert binding["evaluation_membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    )
    assert binding["t02"]["result_sha256"] == (
        "07cd1fe66ba1aa84ebf0c3a950a6b8a5565ac2c0c935ddaae9e5bfa43d6e7608"
    )
    assert binding["t02"]["delta_wp"] == pytest.approx(-0.0013528881220058464)
    assert binding["t02"]["escalate_to_t04"] is False
    assert binding["t04"]["closed_without_fit"] is True


def test_publication_freeze_candidate_is_verify_only():
    freeze = build_publication_freeze()
    assert freeze["status"] == "frozen_verify_only"
    assert freeze["transition"]["canonical_path"] == "docs/model_results_v2.md"
    assert freeze["transition"]["changes_experiment_recipe_or_result"] is False
    assert freeze["transition"]["permits_new_data_access_or_scoring"] is False
    assert set(freeze["permissions"].values()) == {False}
    assert freeze["evidence_binding"]["status"] == "fail"


def test_exact_candidate_round_trips_through_verifier(tmp_path: Path):
    path = tmp_path / "publication.freeze.json"
    path.write_text(
        json.dumps(build_publication_freeze(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    verified = verify_publication_freeze(path)
    assert verified["status"] == "publication_evidence_pass"
    assert verified["external_data_read"] is False
    assert verified["new_scoring"] is False


def test_payload_tamper_fails_closed(tmp_path: Path):
    value = build_publication_freeze()
    value["publication_binding"]["t02"]["delta_wp"] = 0.0
    path = tmp_path / "tampered.freeze.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="payload SHA"):
        verify_publication_freeze(path)


def test_duplicate_publication_row_is_rejected():
    row = "| T02 | one |"
    with pytest.raises(ValueError, match="exactly one T02 row"):
        _unique_row(f"{row}\n{row}\n", "T02")


def test_expected_row_is_derived_from_result():
    result = json.loads(
        Path("artifacts/runs/research_v2/T02/q_lattice_v1/evaluation/result.json")
        .read_text(encoding="utf-8")
    )
    row = _expected_t02_row(result)
    assert "**−0,001353**" in row
    assert "`[−0,001771; −0,000938]`" in row
    assert "`escalate_to_t04=false`" in row


def test_freeze_candidate_cli_emits_utf8_json_on_windows_console():
    completed = subprocess.run(
        [sys.executable, "scripts/verify_t02_publication.py", "freeze-candidate"],
        cwd=Path.cwd(),
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr.decode(errors="replace")
    value = json.loads(completed.stdout.decode("utf-8"))
    assert value["publication_binding"]["t02"]["escalate_to_t04"] is False


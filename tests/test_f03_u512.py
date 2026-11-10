from __future__ import annotations
import json
from pathlib import Path
import pytest
from alpha_connectome.f03_u512 import (RECIPE, _required_authorization,
    inspect_execution_candidate, inspect_recipe, require_authorization)
from alpha_connectome.research import canonical_hash

def test_exact_membership_and_closed_freeze():
    recipe = json.loads(Path(RECIPE).read_text(encoding="utf-8"))
    payload = dict(recipe); digest = payload.pop("payload_sha256")
    assert digest == canonical_hash(payload)
    assert len(recipe["comparison"]["ordered_seq_ix"]) == 512
    assert recipe["comparison"]["membership_sha256"] == "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    assert not set(recipe["comparison"]["ordered_seq_ix"]) & (set(recipe["fit_membership"]) | set(recipe["meta_membership"]))
    assert all(recipe[key] is False for key in ("run_permission", "data_access_permission",
        "inference_permission", "scoring_permission", "u512_permission", "submission_permission"))
    assert inspect_recipe(verify_files=False)["status"] == "PASS"

def test_authorization_is_not_inferred():
    candidate = inspect_execution_candidate(verify_files=False)
    with pytest.raises(PermissionError):
        require_authorization(_required_authorization(candidate), candidate)


def test_gpu_replay_control_is_distinct_from_historical_table_control():
    recipe = json.loads(Path(RECIPE).read_text(encoding="utf-8"))
    comparison = recipe["comparison"]
    assert comparison["replay_control"]["predictions_sha256"] == (
        "8272e1d74a9087091da78066b0169361a18b246803882e4d28d4318cd22148d7"
    )
    assert comparison["replay_control"]["metrics"]["wp"] == 0.4299493412493086
    assert comparison["table_control"]["predictions_sha256"] == (
        "74a98f3e52ef52780eefeb4f03fb4cb8fec5cf8afc616745bd838dcf4e35170b"
    )
    assert comparison["table_control"]["metrics"]["wp"] == 0.429949358224216
    assert comparison["replay_control"]["predictions_sha256"] != (
        comparison["table_control"]["predictions_sha256"]
    )

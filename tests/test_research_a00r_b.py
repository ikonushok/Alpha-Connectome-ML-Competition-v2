import inspect
import json
from pathlib import Path

import pytest

from alpha_connectome import research_a00r_b as a00r
from alpha_connectome.research import canonical_hash
from alpha_connectome.research_parallel import WorkerPool


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def candidate():
    return a00r.inspect_candidate(require_a01=False)


def test_inspection_is_static_and_binds_clean_u512(candidate):
    existed = a00r.EVIDENCE.exists()
    assert candidate["data_opened"] is False
    assert candidate["fit_or_scoring_run"] is False
    assert canonical_hash(candidate["memberships"]) == (
        "e1d32a7b8c87ec6ec4f7afb78ec0ec63c862a40edd2639df669ef5996081c7f8"
    )
    assert candidate["comparison"]["membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    )
    assert not (set(candidate["memberships"]["base"] + candidate["memberships"]["meta"])
                & set(candidate["comparison"]["ordered_seq_ix"]))
    assert a00r.EVIDENCE.exists() is existed


def test_scope_allows_only_missing_final_pair_and_exact_u512(candidate):
    scope = candidate["config"]["scope"]
    assert scope["final_rstd_permission"] is True
    assert scope["u512_scoring_permission"] is True
    assert all(scope[key] is False for key in (
        "screen_permission", "independent_confirm_permission", "seed19_permission",
        "submission_permission", "a04_permission", "a05f_permission",
        "other_recipe_permission",
    ))
    assert candidate["config"]["reuse"]["refit_oof"] is False
    assert candidate["config"]["reuse"]["refit_base_models"] is False
    source = inspect.getsource(a00r._fit_residual_pair_only)
    assert "fit_linear_residual" not in source
    assert "ResidualGRU" in source


def test_resource_policy_uses_existing_validated_worker_pool():
    policy = json.loads(a00r.POLICY.read_text(encoding="utf-8"))
    worker = policy["workers"]["a00r_b"]
    assert policy["execution_enabled"] is True
    assert policy["validation_status"].startswith("passed")
    assert worker["allowed_experiments"] == ["A00R-B"]
    assert set(worker["stages"]) == {"final", "benchmark"}
    assert policy["contracts"]["allowed_new_fits"] == [
        "A00R-B/R0 final Meta", "A00R-B/R1 final Meta"
    ]
    assert WorkerPool(a00r.POLICY).policy["workers"]["a00r_b"] == worker


def test_freeze_remains_blocked_until_complete_a01_prerequisite(candidate):
    if candidate["a01"] is None:
        with pytest.raises((FileNotFoundError, PermissionError)):
            a00r.inspect_candidate(require_a01=True)
    else:
        assert candidate["a01"]["metric"]["membership_sha256"] == (
            "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
        )


from copy import deepcopy

import pytest

from alpha_connectome.research_t05 import canonical_hash
from alpha_connectome.research_t07 import (
    SCORER_CONTRACT, audit_memberships, owned_path, unique_ids,
    validate_prediction_contract,
)


def test_consumed_selection_blocks_source_even_when_base_fit_is_clean():
    cohorts = {"selection122": [1, 2], "evaluation146": [3], "u512": [4]}
    result = audit_memberships(cohorts, {"A16": {"fit": [5], "upstream_weight_selection": [2]}})
    assert result["structurally_clean"] is False
    assert result["source_overlap"]["A16"]["selection122"]["upstream_weight_selection"] == 1


def test_clean_membership_does_not_claim_independent_holdout():
    result = audit_memberships(
        {"selection122": [1], "evaluation146": [2], "u512": [3]},
        {"new_source": {"fit": [4], "tune": [5]}},
    )
    assert result["structurally_clean"] is True
    assert result["independent_holdout_claim"] is False


@pytest.mark.parametrize("ids", [[], [1, 1], [True], [1.0]])
def test_memberships_are_nonempty_unique_integer_sequences(ids):
    with pytest.raises(ValueError):
        unique_ids(ids)


def receipt():
    return {
        "status": "sealed", "role": "selection122", "ordered_seq_ix": [7, 9],
        "membership_sha256": canonical_hash([7, 9]),
        "source_binding_sha256": "1" * 64,
        "inference_protocol_sha256": "2" * 64,
        "targets_sha256": "3" * 64, "mask_sha256": "4" * 64,
        "scorer_sha256": "5" * 64, "predictions_sha256": "6" * 64,
        "prediction_shape": [2, 20_000, 2], "processed_rows": 40_000,
        "scored_rows": 39_802, "research_inference_device": "gpu",
        "cpu_fallback": False, "all_rows_update_state": True,
        "reset_at_seq_ix": True, "causal_current_and_past_only": True,
        "metric": deepcopy(SCORER_CONTRACT),
    }


def check(value):
    validate_prediction_contract(
        value, role="selection122", ids=[7, 9], source_binding_sha256="1" * 64,
        inference_protocol_sha256="2" * 64, target_sha256="3" * 64,
        mask_sha256="4" * 64, scorer_sha256="5" * 64,
    )


def test_aligned_producer_receipt_is_accepted_as_metadata_only():
    check(receipt())


@pytest.mark.parametrize("key,value", [
    ("ordered_seq_ix", [9, 7]), ("research_inference_device", "cpu"),
    ("cpu_fallback", True), ("mask_sha256", "0" * 64),
    ("source_binding_sha256", "0" * 64), ("prediction_shape", [2, 19_901, 2]),
    ("scored_rows", 40_000), ("all_rows_update_state", 1),
    ("causal_current_and_past_only", False),
    ("predictions_sha256", ""), ("status", "running"),
])
def test_incompatible_prediction_receipt_is_rejected(key, value):
    data = receipt()
    data[key] = value
    with pytest.raises(ValueError):
        check(data)


def test_preparation_cannot_read_outside_repo(tmp_path):
    with pytest.raises(ValueError, match="restricted"):
        owned_path(tmp_path, "../legacy/data.json")

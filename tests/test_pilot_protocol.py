"""Synthetic-only checks of split reproducibility and isolation; no dataset I/O."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "pilot_protocol", ROOT / "scripts" / "prepare_pilot_split.py"
)
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


def template() -> dict:
    return json.loads(
        (ROOT / "configs" / "pilot_wave1_split.json").read_text(encoding="utf-8")
    )


def census() -> list[list[int]]:
    # Deliberately non-contiguous IDs: a row-group index is not a seq_ix.
    return [[100_000 + 3 * i, i] for i in range(10_607)]


def evidence() -> dict:
    return {
        "kind": "synthetic_test_fixture_not_real_data",
        "row_groups": 10_607,
        "rows": 212_140_000,
        "footer_sha256": "0" * 64,
        "feature_or_target_values_read": False,
        "valid_or_valid_mask_opened": False,
    }


@pytest.fixture
def prepared() -> dict:
    return protocol.materialize(template(), census(), evidence())


def test_recipe_contract_and_current_manifest() -> None:
    result = protocol.check_protocol(template())
    assert len(result["recipes"]) == 6
    assert result["active_counts"] == {"fit": 128, "tune": 64, "compare": 128}
    assert result["fit_authorized"] is False


def test_split_is_deterministic_with_correct_nested_sizes(prepared) -> None:
    repeat = protocol.materialize(template(), census(), evidence())
    assert repeat == prepared
    assert all(seq_ix >= 100_000 for seq_ix in prepared["base_seq_ix"])
    assert len(prepared["base_seq_ix"]) == 6144
    assert prepared["unassigned_train_count"] == 4463
    for name, count in prepared["active_counts"].items():
        assert prepared["active_seq_ix"][name] == prepared["pool_seq_ix"][name][:count]
    assert len({value for ids in prepared["pool_seq_ix"].values() for value in ids}) == 6144


def test_membership_does_not_depend_on_source_row_group_order(prepared) -> None:
    reordered = [[seq_ix, i] for i, seq_ix in enumerate(reversed([p[0] for p in census()]))]
    changed = protocol.materialize(template(), reordered, evidence())
    assert changed["pool_seq_ix"] == prepared["pool_seq_ix"]
    assert changed["active_membership_sha256"] == prepared["active_membership_sha256"]
    assert changed["source"]["observed"]["census_sha256"] != prepared["source"]["observed"]["census_sha256"]


def test_duplicate_source_id_is_rejected() -> None:
    duplicate = census()
    duplicate[1][0] = duplicate[0][0]
    with pytest.raises(ValueError, match="unique IDs"):
        protocol.materialize(template(), duplicate, evidence())


def test_overlapping_pools_are_rejected(prepared) -> None:
    changed = deepcopy(prepared)
    changed["pool_seq_ix"]["tune"][0] = changed["pool_seq_ix"]["fit"][0]
    with pytest.raises(ValueError, match="overlap"):
        protocol.validate_manifest(changed)


def test_active_membership_must_preserve_prefix_order(prepared) -> None:
    changed = deepcopy(prepared)
    changed["active_seq_ix"]["fit"].reverse()
    with pytest.raises(ValueError, match="ordered prefix"):
        protocol.validate_manifest(changed)


def test_payload_tampering_is_rejected(prepared) -> None:
    changed = deepcopy(prepared)
    changed["seed"] = 999
    with pytest.raises(ValueError, match="payload checksum"):
        protocol.validate_manifest(changed)


def test_preparation_never_opens_fit_gate(prepared) -> None:
    changed = deepcopy(prepared)
    changed["run_permission"] = True
    with pytest.raises(ValueError, match="cannot approve"):
        protocol.validate_manifest(changed)

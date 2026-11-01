"""The new Confirm must exclude even unused old reservations, without data reads."""
from copy import deepcopy
import importlib.util
from pathlib import Path

import pytest

_path = Path(__file__).resolve().parents[1] / "scripts/prepare_research_continuation.py"
_spec = importlib.util.spec_from_file_location("prepare_continuation", _path)
continuation = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(continuation)


@pytest.fixture
def source():
    census = [[2 * i + 100, i] for i in range(10607)]
    base = [row[0] for row in census[:6144]]
    pools = {"fit": base[:4096], "tune": base[4096:4352],
             "compare": base[4352:4864], "meta": base[4864:5376], "confirm": base[5376:]}
    parent = {"base_seq_ix": base, "pool_seq_ix": pools,
              "source": {"observed": {"census_sha256": continuation.digest(census)}}}
    parent["payload_sha256"] = continuation.digest(parent)
    previous = {"P2": {role: pools[role][:count] for role, count in
                       {"fit": 512, "tune": 128, "compare": 256}.items()}}
    return parent, census, previous


def test_reserves_disjoint_whole_keys_in_reproducible_order(source):
    parent, census, previous = source
    result = continuation.build_memberships(*source)
    assert result == continuation.build_memberships(*deepcopy(source))
    assert {k: len(v) for k, v in result.items()} == {"fit": 512, "tune": 128, "compare": 256, "confirm": 768}
    assert not set(result["confirm"]) & set(parent["base_seq_ix"])
    assert result["compare"] == previous["P2"]["compare"]
    assert result["confirm"] == continuation.ranked([row[0] for row in census[6144:]])[:768]


def test_rejects_previously_used_sequence_outside_base(source):
    source[2]["unaccounted"] = {"fit": [source[1][-1][0]]}
    with pytest.raises(ValueError, match="unaccounted membership"):
        continuation.build_memberships(*source)


def test_rejects_changed_development_order(source):
    source[2]["P2"]["fit"].reverse()
    with pytest.raises(ValueError, match="retain P2 order"):
        continuation.build_memberships(*source)


def test_rejects_tampered_parent(source):
    source[0]["pool_seq_ix"]["fit"][0] = 1
    with pytest.raises(ValueError, match="parent manifest checksum"):
        continuation.build_memberships(*source)


def test_rejects_tampered_census(source):
    source[1][0][0] = 1
    with pytest.raises(ValueError, match="census differs"):
        continuation.build_memberships(*source)

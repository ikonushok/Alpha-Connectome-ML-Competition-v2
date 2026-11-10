import numpy as np
import pytest

from alpha_connectome import research_a16_pair_blend as a16


def test_pair_prediction_uses_target_wise_float32_weights():
    left = np.asarray([[1.0, -1.0], [3.0, -3.0]], np.float32)
    right = np.asarray([[-1.0, 1.0], [0.0, 0.0]], np.float32)
    actual = a16.pair_prediction(left, right, [0.25, 0.75])
    expected = np.asarray([[0.5, 0.5], [1.5, -0.5]], np.float32)
    assert actual.dtype == np.float32
    assert np.array_equal(actual, expected)


def test_grid_endpoints_and_tie_order_are_frozen():
    left = np.asarray([[0.25, 0.5], [-0.25, -0.5]], np.float32)
    right = np.asarray([[0.75, 1.0], [-0.75, -1.0]], np.float32)
    grid = a16._grid(left, right, 0)
    assert grid.shape == (2, 101)
    assert np.array_equal(grid[:, 0], left[:, 0])
    assert np.array_equal(grid[:, -1], right[:, 0])
    assert np.array_equal(a16.WEIGHTS, np.arange(101, dtype=np.float32) / np.float32(100))


def test_recipe_forbids_u512_tuning_and_new_fit():
    recipe = a16.recipe_contract()
    assert recipe["selection"]["membership"] == "exact ordered Meta2048"
    assert recipe["u512"].startswith("one frozen leader")
    assert recipe["tie_break"].endswith("smaller A11L weight")


def test_a02_absence_is_allowed_but_partial_state_fails_closed(tmp_path):
    assert a16._a02_absence_allowed(tmp_path) is True
    (tmp_path / "state.json").write_text("{}", encoding="utf-8")
    with pytest.raises(Exception, match="partial finetune_a02"):
        a16._a02_absence_allowed(tmp_path)
    (tmp_path / "accounting.jsonl").write_text("{}\n", encoding="utf-8")
    assert a16._a02_absence_allowed(tmp_path) is False


def test_u512_prediction_bindings_are_deferred(monkeypatch):
    hashed = []
    monkeypatch.setattr(a16, "file_hash", lambda path: hashed.append(path) or "0" * 64)
    bindings = a16._bindings()
    for name in ("a14_u512_predictions", "a11_u512_predictions"):
        assert "sha256" not in bindings[name]
        assert bindings[name]["verification"] == "deferred_until_after_meta_leader_freeze"
    assert a16.A14_U512 not in hashed
    assert a16.A11_U512 not in hashed


def test_reader_protocol_is_exactly_bound_to_r16_authorization(monkeypatch):
    source_binding = {"bytes": 1, "footer_sha256": "x"}
    authorization = {"data_access_permission": True,
                     "comparison_membership_sha256": "u512-sha",
                     "source_binding": source_binding}
    monkeypatch.setattr(a16, "_json", lambda path: authorization)
    inspected = {"u512": [7, 9], "u512_membership_sha256": "u512-sha"}
    assert a16._reader_protocol(inspected, include_u512=False) == {
        "source_binding": source_binding, "evaluation": {"seq_ix": []}}
    assert a16._reader_protocol(inspected, include_u512=True) == {
        "source_binding": source_binding, "evaluation": {"seq_ix": [7, 9]}}


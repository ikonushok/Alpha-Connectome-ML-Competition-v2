"""Follow-up membership isolation and disk-policy parity, without real data."""
import numpy as np
import pytest

from alpha_connectome.research import PopulationMoments, expanded_features
from alpha_connectome.research_stages import StageStore, memberships_for


def test_reserved_stage_memberships_are_disjoint_and_nested():
    p2, p3 = memberships_for("P2"), memberships_for("P3")
    assert {k: len(v) for k, v in p2.items()} == {
        "fit": 512, "tune": 128, "compare": 256, "meta_fit": 384, "meta_tune": 128}
    assert {k: len(v) for k, v in p3.items()} == {
        "fit": 2048, "tune": 256, "confirm": 768, "meta_fit": 384, "meta_tune": 128}
    assert p2["fit"] == p3["fit"][:512]
    assert p2["tune"] == p3["tune"][:128]
    assert not set(p2["compare"]) & set(p3["confirm"])
    for membership in (p2, p3):
        all_ids = [seq_ix for ids in membership.values() for seq_ix in ids]
        assert len(all_ids) == len(set(all_ids))


def test_opening_one_evaluation_role_does_not_open_other_roles(tmp_path):
    import json
    from alpha_connectome.research import file_hash
    store = object.__new__(StageStore)
    store.root = tmp_path
    store._roles = {1: "fit", 2: "tune", 3: "compare", 4: "meta_fit", 5: "meta_tune", 6: "confirm"}
    store._check_access(1)
    store._check_access(2)
    for seq_ix in (3, 4, 5, 6):
        with pytest.raises(PermissionError):
            store._check_access(seq_ix)
    (tmp_path / "selections").mkdir()
    selection = tmp_path / "selections/G.json"
    selection.write_text(json.dumps({"family": "gru"}))
    digest = file_hash(selection)
    meta = tmp_path / "meta_protocol.json"
    meta.write_text(json.dumps({"base_selection_sha256": {"gru": digest}}))
    (tmp_path / "meta_open.json").write_text(json.dumps({
        "selection_sha256": {"G": digest}, "base_selection_sha256": {"gru": digest},
        "meta_protocol_sha256": file_hash(meta)}))
    store._check_access(4)
    store._check_access(5)
    for seq_ix in (3, 6):
        with pytest.raises(PermissionError):
            store._check_access(seq_ix)
    with pytest.raises(ValueError):
        store._check_access(7)


def test_cached_and_on_demand_history_have_identical_float32_values(tmp_path):
    rng = np.random.default_rng(39)
    raw = rng.normal(size=(1031, 112)).astype(np.float32)
    targets = rng.normal(size=(len(raw), 2)).astype(np.float32)
    mask = np.arange(len(raw)) >= 99
    fit = PopulationMoments(448)
    fit.update(expanded_features(raw[:617], "X1"))
    store = object.__new__(StageStore)
    store.root = store.cache = tmp_path
    store._roles = {1: "fit"}
    store.scalers = {"X1": fit.scaler()}
    store._raw = lambda seq_ix: (raw, targets, mask)
    store.protocol = {"cache_X1": True}
    cached, _, _ = store.get(1, "X1")
    store.protocol["cache_X1"] = False
    computed, y, m = store.get(1, "X1")
    assert computed.dtype == np.float32
    np.testing.assert_array_equal(computed, cached)
    np.testing.assert_array_equal(y, targets)
    np.testing.assert_array_equal(m, mask)


def test_preparation_never_fits_tune_or_reads_closed_roles(tmp_path, monkeypatch):
    import json
    import alpha_connectome.research_stages as stages
    evidence = tmp_path / "evidence"
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/pilot_wave1_split.json").write_text("{}")
    (evidence / "P1").mkdir(parents=True)
    (evidence / "P1/protocol.json").write_text("{}")
    (evidence / "P1_extensions").mkdir()
    (evidence / "P1_extensions/compare_open.json").write_text("{}")
    root = evidence / "P2"
    root.mkdir()
    recipe_path = root / "recipes.json"
    recipe_path.write_text(json.dumps({"protocol": {"split_manifest": "evidence/P2/split.json"}}))
    members = {"fit": [1, 2], "tune": [3], "compare": [4], "meta_fit": [5], "meta_tune": [6]}
    rng = np.random.default_rng(9)
    raw = {i: rng.normal(loc=(i if i != 3 else 1000), size=(103, 112)).astype(np.float32) for i in (1, 2, 3)}
    y = {i: np.full((103, 2), i, np.float32) for i in raw}
    mask = np.arange(103) >= 99
    opened = []
    class SyntheticStore:
        def __init__(self, stage, preparing=False):
            self.root = root
        def ids(self, role):
            return members[role]
        def _raw(self, seq_ix):
            opened.append(seq_ix)
            assert seq_ix in (1, 2, 3), "a closed evaluation role was read"
            return raw[seq_ix], y[seq_ix], mask
        def _load_scalers(self):
            self.scalers = {}
            for rep in ("X0", "X1"):
                with np.load(root / f"scaler_{rep}.npz") as a:
                    self.scalers[rep] = (a["mean"], a["scale"])
        def get(self, seq_ix, rep):
            x, target, selected = self._raw(seq_ix)
            mean, scale = self.scalers[rep]
            return (expanded_features(x, rep) - mean) / scale, target, selected
        def raw_hash(self, seq_ix):
            return {"synthetic_sequence": seq_ix}
    monkeypatch.setattr(stages, "ROOT", tmp_path)
    monkeypatch.setattr(stages, "EVIDENCE", evidence)
    monkeypatch.setattr(stages, "_load_source_manifest", lambda: {})
    monkeypatch.setattr(stages, "memberships_for", lambda stage: members)
    monkeypatch.setattr(stages, "StageStore", SyntheticStore)
    result = stages.prepare_stage("P2", recipe_path)
    assert set(opened) == {1, 2, 3}
    assert result["fit_input_rows"] == 206
    assert result["fit_scored_rows"] == 8
    np.testing.assert_array_equal(np.load(root / "weight_mean.npy"), [1.5, 1.5])
    with np.load(root / "scaler_X0.npz") as fitted:
        expected = np.concatenate((raw[1], raw[2])).astype(np.float64)
        np.testing.assert_allclose(fitted["mean"], expected.mean(0).astype(np.float32), rtol=1e-7)
        np.testing.assert_allclose(fitted["scale"], expected.std(0).astype(np.float32), rtol=1e-7)
    assert result["evaluation_values_read"] is False

"""Meta-only synthetic contracts; never construct a real StageStore."""
import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research, research_blend, research_meta as meta
from alpha_connectome.metric import GlobalWeightedPearson


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    research.write_json(path, value)


def ref(path):
    return {"path": str(Path(path).resolve()), "sha256": research.file_hash(path)}


class Store:
    stage = "P2"

    def __init__(self, root, members, arrays):
        self.root, self.members, self.arrays = root, members, arrays
        self.visited, self.calls = [], []
        self.require_prefit = None

    def ids(self, role):
        return self.members[role].copy()

    def iter_sequences(self, role, representation):
        assert role in ("meta_fit", "meta_tune", "compare") and representation == "X0"
        if self.require_prefit is not None:
            binding = read(self.require_prefit / "binding.json")
            assert binding["spec"] == meta.SPEC
            assert binding["base_evaluations"][0]["sha256"]["predictions.npy"]
        self.calls.append(role)
        for seq in self.ids(role):
            self.visited.append((role, seq))
            yield seq, *self.arrays[seq]


@pytest.fixture
def case(tmp_path, monkeypatch):
    length = 127
    for module in (research, research_blend, meta):
        monkeypatch.setattr(module, "SEQUENCE_LENGTH", length)
    counts = {"fit": 2, "tune": 1, "compare": 2, "meta_fit": 3, "meta_tune": 2}
    monkeypatch.setattr(meta, "EXPECTED_COUNTS", counts)
    source = tmp_path / "source_manifest.json"
    monkeypatch.setattr(meta, "SOURCE_MANIFEST", source)
    pool = {"fit": [701, 4], "tune": [39], "compare": [88, 12], "meta": [805, 7, 21, 23, 198]}
    manifest = {"pool_seq_ix": pool}
    manifest["payload_sha256"] = research.canonical_hash(manifest)
    write(source, manifest)
    members = {role: pool[role] for role in ("fit", "tune", "compare")}
    members.update(meta_fit=pool["meta"][:3], meta_tune=pool["meta"][3:])
    arrays, predictions = {}, {"ridge_x1": {}, "gru": {}}
    rng = np.random.default_rng(621)
    for role in ("meta_fit", "meta_tune", "compare"):
        for seq in members[role]:
            x = rng.normal(size=(length, 112)).astype(np.float32)
            x[:99] += 8  # Scaler must include warmup, unlike the loss.
            r, g = (rng.normal(size=(length, 2)).astype(np.float32) for _ in range(2))
            r[::9] *= 6
            g[::13] *= 4
            y = (0.35 * np.clip(r, -2, 2) + 0.45 * np.clip(g, -2, 2) + 0.2 * x[:, :2]).astype(np.float32)
            y[100:105, 0], g[100:105, 0] = 2, -2
            mask = np.arange(length) >= 99
            y[~mask] = np.nan
            arrays[seq] = x, y, mask
            predictions["ridge_x1"][seq], predictions["gru"][seq] = r, g
    store = Store(tmp_path / "P2", members, arrays)
    store.root.mkdir()
    store.protocol = {"status": "frozen", "run_permission": True, "memberships": members}
    write(store.root / "protocol.json", store.protocol)
    np.savez(store.root / "scaler_X0.npz", mean=np.zeros(112, np.float32), scale=np.ones(112, np.float32))
    stage_sha = research.file_hash(store.root / "protocol.json")
    write(store.root / "ready.json", {"protocol_sha256": stage_sha,
          "scaler_sha256": {"X0": research.file_hash(store.root / "scaler_X0.npz")}})
    roots = []
    selection_shas, lineage_shas = {}, {}
    for family in meta.SPEC["base_order"]:
        root = tmp_path / family
        root.mkdir()
        roots.append(root)
        np.savez(root / "selected_weights.npz", synthetic=np.array([1], np.float32))
        training = {"stage": "P2", "family": family, "seed": 17, "fit_seq_ix": members["fit"],
                    "tune_seq_ix": members["tune"], "protocol_sha256": stage_sha,
                    "started_utc": "2026-01-01T00:00:00+00:00"}
        write(root / "base_fit_binding.json", training)
        checkpoint = ref(root / "selected_weights.npz")
        selection = {"stage": "P2", "family": family, "seed": 17, "selection_role": "tune",
                     "fit_binding_sha256": research.file_hash(root / "base_fit_binding.json"),
                     "checkpoint": checkpoint, "locked_utc": "2026-01-01T00:01:00+00:00"}
        write(root / "base_selection.json", selection)
        lineage = {"schema": "research_meta_base_v1", "stage": "P2", "family": family, "seed": 17,
                   "fit_seq_ix": members["fit"], "tune_seq_ix": members["tune"], "stage_protocol_sha256": stage_sha,
                   "fit_binding": ref(root / "base_fit_binding.json"), "selection": ref(root / "base_selection.json"), "checkpoint": checkpoint}
        write(root / "lineage.json", lineage)
        lineage_shas[family] = research.file_hash(root / "lineage.json")
        selection_shas[family] = research.file_hash(root / "base_selection.json")
        for role in ("meta_fit", "meta_tune", "compare"):
            cursor = iter(members[role])
            metrics = research.evaluate(store, role, lambda x: predictions[family][next(cursor)], root / role)
            write(root / role / "provenance.json", {"role": role, "seq_ix": members[role],
                  "lineage_sha256": lineage_shas[family], "selection_sha256": selection_shas[family],
                  "checkpoint_sha256": checkpoint["sha256"], "predictions_sha256": metrics["predictions_sha256"],
                  "moments_sha256": metrics["moments_sha256"], "created_utc": research.utc_now()})
    protocol = {"schema": "research_meta_protocol_v1", "status": "frozen", "run_permission": True, "stage": "P2",
                "source_manifest_sha256": research.file_hash(source), "stage_protocol_sha256": stage_sha,
                "stage_ready_sha256": research.file_hash(store.root / "ready.json"),
                "spec_sha256": research.canonical_hash(meta.SPEC), "code_sha256": meta.source_hashes(),
                "memberships": members, "base_lineage_sha256": lineage_shas}
    write(store.root / "meta_protocol.json", protocol)
    write(store.root / "meta_open.json", {"meta_protocol_sha256": research.file_hash(store.root / "meta_protocol.json"),
          "base_selection_sha256": selection_shas, "opened_utc": "2026-01-01T00:02:00+00:00"})
    store.visited.clear()
    store.calls.clear()
    return store, roots, predictions


def rebind_metadata(store, roots):
    protocol = read(store.root / "meta_protocol.json")
    gate = read(store.root / "meta_open.json")
    for family, root in zip(meta.SPEC["base_order"], roots):
        lineage = read(root / "lineage.json")
        lineage["selection"] = ref(root / "base_selection.json")
        write(root / "lineage.json", lineage)
        protocol["base_lineage_sha256"][family] = research.file_hash(root / "lineage.json")
        gate["base_selection_sha256"][family] = lineage["selection"]["sha256"]
    write(store.root / "meta_protocol.json", protocol)
    gate["meta_protocol_sha256"] = research.file_hash(store.root / "meta_protocol.json")
    write(store.root / "meta_open.json", gate)


def test_unclipped_residual_original_weights_and_independent_ridge_solution():
    rng = np.random.default_rng(312)
    x = rng.normal(size=(59, 5)).astype(np.float32)
    x[:, 0] = 1.7
    y = rng.normal(size=(59, 2)).astype(np.float32) * 3
    g = -np.sign(y).astype(np.float32) * 2
    mask = np.arange(59) % 7 != 0
    y[~mask] = np.nan
    response, weights = meta.training_response("C3-RESIDUAL", y, g, mask)
    assert np.max(np.abs(response[mask])) == 4
    np.testing.assert_array_equal(weights[mask], np.abs(np.clip(y[mask], -2, 2)))
    moments = meta.ExplicitWeightedMoments(5)
    for offset in range(0, 59, 8):
        rows = slice(offset, offset + 8)
        moments.update(x[rows], response[rows], weights[rows], mask[rows])
    coef, intercept = moments.solve(0.001)
    design = np.column_stack([np.ones(mask.sum()), x[mask].astype(np.float64)])
    penalty = np.column_stack([np.zeros(5), np.eye(5) * np.sqrt(0.001)])
    for target in range(2):
        w = weights[mask, target].astype(np.float64)
        sqrt_w = np.sqrt(w / w.sum())
        expected = np.linalg.lstsq(np.vstack([design * sqrt_w[:, None], penalty]),
                                  np.r_[response[mask, target] * sqrt_w, np.zeros(5)], rcond=None)[0]
        np.testing.assert_allclose(np.r_[intercept[target], coef[:, target]], expected, atol=3e-11)
    np.testing.assert_allclose(coef[0], 0, atol=3e-11)
    np.testing.assert_allclose(moments.sum_w, weights[mask].sum(axis=0, dtype=np.float64))
    # The legacy accumulator would clip and reweight this response; explicit
    # statistics retain the original weights and >2 residual contributions.
    np.testing.assert_allclose(moments.sum_wyy, (weights[mask].astype(np.float64) * response[mask].astype(np.float64)**2).sum(0))


@pytest.mark.parametrize("kind", ["C2-STACK", "C3-RESIDUAL"])
def test_fit_scaler_all_rows_meta_only_roundtrip_and_shared_evaluation(case, tmp_path, kind):
    store, roots, predictions = case
    output = tmp_path / kind
    store.require_prefit = output
    model = meta.fit_meta(store, roots, output, kind)
    assert store.calls == ["meta_fit", "meta_fit"]
    assert store.visited == [("meta_fit", seq) for seq in store.ids("meta_fit")] * 2
    features = np.concatenate([meta.meta_features(kind, store.arrays[seq][0], predictions["ridge_x1"][seq], predictions["gru"][seq])
                               for seq in store.ids("meta_fit")])
    np.testing.assert_allclose(model.mean, features.astype(np.float64).mean(0).astype(np.float32), rtol=2e-7, atol=2e-7)
    np.testing.assert_allclose(model.scale, features.astype(np.float64).std(0).astype(np.float32), rtol=2e-7, atol=2e-7)
    manifest = read(output / "manifest.json")
    assert manifest["scaler_rows"] == 3 * 127
    assert manifest["loss_rows"] == 3 * (127 - 99)
    before = research.file_hash(output / "scaler.npz")
    restored = meta.load_meta(output)
    ys, ps, masks = [], [], []
    for seq in store.ids("meta_tune"):
        x, y, mask = store.arrays[seq]
        r, g = predictions["ridge_x1"][seq], predictions["gru"][seq]
        p = model.predict_sequence(x, r, g)
        np.testing.assert_array_equal(restored.predict_sequence(x, r, g), p)
        np.testing.assert_array_equal(p[:105], model.predict_sequence(x[:105], r[:105], g[:105]))
        ys.append(y); ps.append(p); masks.append(mask)
    expected = GlobalWeightedPearson()
    expected.update(np.concatenate(ys), np.concatenate(ps), np.concatenate(masks))
    actual = meta.evaluate_meta(store, "meta_tune", roots, model, tmp_path / (kind + "_eval"))
    assert actual["wp"] == pytest.approx(expected.result()["wp"], abs=2e-15)
    assert research.file_hash(output / "scaler.npz") == before
    assert read(output / "selection.json")["MetaTune_read"] is False
    with pytest.raises(FileExistsError):
        meta.fit_meta(store, roots, output, kind)
    with (output / "weights.npz").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="SHA"):
        meta.load_meta(output)


def test_feature_order_dtype_and_correction_is_not_clipped(tmp_path):
    x = np.full((3, 112), 9, np.float32)
    r = np.array([[8, -9]] * 3, np.float32)
    g = np.array([[-2, 2]] * 3, np.float32)
    np.testing.assert_array_equal(meta.meta_features("C2-STACK", x, r, g), [[2, -2, -2, 2]] * 3)
    f = meta.meta_features("C3-RESIDUAL", x, r, g)
    np.testing.assert_array_equal(f[:, :112], x)
    np.testing.assert_array_equal(f[:, 112:], [[-2, 2, 2, -2]] * 3)
    model = meta.MetaModel("C3-RESIDUAL", np.zeros(116, np.float32), np.ones(116, np.float32),
                           np.zeros((116, 2), np.float32), np.array([3.5, -3.5], np.float32), tmp_path)
    result = model.predict_sequence(x, r, g)
    np.testing.assert_array_equal(result, [[1.5, -1.5]] * 3)
    assert result.dtype == np.float32
    with pytest.raises(ValueError, match="float32"):
        meta.meta_features("C3-RESIDUAL", x.astype(np.float64), r, g)


@pytest.mark.parametrize("change", ["in_sample", "seed", "checkpoint", "selection_role", "late_selection", "prediction_sha", "prediction_checkpoint", "code", "scaler"])
def test_invalid_provenance_stops_before_meta_values(case, tmp_path, change):
    store, roots, _ = case
    root = roots[0]
    if change in ("in_sample", "seed"):
        value = read(root / "lineage.json")
        value["fit_seq_ix" if change == "in_sample" else "seed"] = store.ids("meta_fit") if change == "in_sample" else 19
        write(root / "lineage.json", value)
        rebind_metadata(store, roots)
    elif change in ("checkpoint", "selection_role", "late_selection"):
        value = read(root / "base_selection.json")
        if change == "checkpoint":
            value["checkpoint"]["sha256"] = "0" * 64
        elif change == "selection_role":
            value["selection_role"] = "meta_tune"
        else:
            value["locked_utc"] = "2099-01-01T00:00:00+00:00"
        write(root / "base_selection.json", value)
        rebind_metadata(store, roots)
    elif change == "prediction_sha":
        with (root / "meta_fit/predictions.npy").open("ab") as stream:
            stream.write(b"tampered")
    elif change == "prediction_checkpoint":
        value = read(root / "meta_fit/provenance.json")
        value["checkpoint_sha256"] = "f" * 64
        write(root / "meta_fit/provenance.json", value)
    elif change == "code":
        value = read(store.root / "meta_protocol.json")
        value["code_sha256"] = {}
        write(store.root / "meta_protocol.json", value)
        rebind_metadata(store, roots)
    else:
        with (store.root / "scaler_X0.npz").open("ab") as stream:
            stream.write(b"tampered")
    with pytest.raises(ValueError):
        meta.fit_meta(store, roots, tmp_path / "rejected", "C2-STACK")
    assert store.visited == []
    assert not (tmp_path / "rejected").exists()


def test_closed_meta_and_compare_before_fit_read(case, tmp_path):
    store, roots, _ = case
    # A missing gate is represented by moving our synthetic fixture only.
    (store.root / "meta_open.json").rename(store.root / "closed_meta.json")
    with pytest.raises(PermissionError, match="Meta is closed"):
        meta.fit_meta(store, roots, tmp_path / "closed", "C2-STACK")
    (store.root / "closed_meta.json").rename(store.root / "meta_open.json")
    write(store.root / "compare_open.json", {})
    with pytest.raises(PermissionError, match="after opening Compare"):
        meta.fit_meta(store, roots, tmp_path / "too_late", "C2-STACK")
    assert store.visited == []


def test_wrong_sequence_order_fails_without_selection(case, tmp_path):
    store, roots, _ = case
    original = store.iter_sequences

    def reordered(role, representation):
        yield from reversed(list(original(role, representation)))

    store.iter_sequences = reordered
    with pytest.raises(ValueError, match="order/length"):
        meta.fit_meta(store, roots, tmp_path / "bad_order", "C3-RESIDUAL")
    assert not (tmp_path / "bad_order/selection.json").exists()


def test_explicit_moments_ignore_unscored_response_but_validate_inputs():
    x = np.ones((4, 2), np.float32)
    response = np.array([[np.nan, np.nan], [4, -4], [3, -3], [0, 0]], np.float32)
    weights = np.array([[np.nan, np.nan], [2, 1], [0, 2], [1, 0]], np.float32)
    mask = np.array([False, True, True, True])
    acc = meta.ExplicitWeightedMoments(2)
    acc.update(x, response, weights, mask)
    np.testing.assert_array_equal(acc.sum_w, [3, 3])
    np.testing.assert_array_equal(acc.sum_wy, [8, -10])
    with pytest.raises(ValueError, match="nonnegative"):
        acc.update(x, response, -weights, mask)
    x[0, 0] = np.inf
    with pytest.raises(ValueError, match="every row"):
        acc.update(x, response, weights, mask)


def test_compare_requires_bound_meta_selection_and_reloads_fixed_parameters(case, tmp_path):
    store, roots, predictions = case
    model = meta.fit_meta(store, roots, tmp_path / "fit", "C2-STACK")
    store.visited.clear()
    with pytest.raises(PermissionError, match="Compare is closed"):
        meta.evaluate_meta(store, "compare", roots, model, tmp_path / "closed")
    assert store.visited == []
    write(store.root / "compare_open.json", {"meta_selection_sha256": {model.kind: "bad"}})
    with pytest.raises(ValueError, match="selection barrier"):
        meta.evaluate_meta(store, "compare", roots, model, tmp_path / "bad_gate")
    assert store.visited == []
    write(store.root / "compare_open.json", {"meta_selection_sha256": {model.kind: research.file_hash(model.directory / "selection.json")}})
    model.coefficients[:] = 1234  # evaluate must reload saved parameters.
    result = meta.evaluate_meta(store, "compare", roots, model, tmp_path / "compared")
    restored = meta.load_meta(model.directory)
    expected = GlobalWeightedPearson()
    for seq in store.ids("compare"):
        x, y, mask = store.arrays[seq]
        p = restored.predict_sequence(x, predictions["ridge_x1"][seq], predictions["gru"][seq])
        expected.update(y, p, mask)
    assert result["wp"] == expected.result()["wp"]


def test_metatune_cannot_change_base_checkpoint(case, tmp_path):
    store, roots, _ = case
    model = meta.fit_meta(store, roots, tmp_path / "fit", "C3-RESIDUAL")
    store.visited.clear()
    path = roots[1] / "meta_tune/provenance.json"
    provenance = read(path)
    provenance["checkpoint_sha256"] = "0" * 64
    write(path, provenance)
    with pytest.raises(ValueError, match="prediction provenance"):
        meta.evaluate_meta(store, "meta_tune", roots, model, tmp_path / "wrong_base")
    assert store.visited == []


def test_target_moments_mismatch_blocks_fit_selection(case, tmp_path):
    store, roots, _ = case
    store.arrays[store.ids("meta_fit")[0]][1][125, 1] += 0.5
    with pytest.raises(ValueError, match="moments disagree"):
        meta.fit_meta(store, roots, tmp_path / "bad_targets", "C2-STACK")
    assert not (tmp_path / "bad_targets/selection.json").exists()

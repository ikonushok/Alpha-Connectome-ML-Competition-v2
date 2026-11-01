"""Synthetic Q-PREFIX4 contracts; never instantiate a real data store."""

import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.research import PopulationMoments, expanded_features
from alpha_connectome.research_regimes import (
    RegimeModel, _binding, _digest, _file_hash, fit_regimes,
    load_regimes, make_binding, prefix_score, spec_sha256,
)
from alpha_connectome.research_ridge import RidgeModel


@pytest.fixture(scope="module", autouse=True)
def thread_environment():
    with pytest.MonkeyPatch.context() as patch:
        for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            patch.setenv(name, "4")
        yield


class SyntheticStore:
    stage = "synthetic-contract-test"

    def __init__(self):
        self.scalers = {rep: (np.zeros(n, np.float32), np.ones(n, np.float32))
                        for rep, n in (("X0", 112), ("X1", 448))}
        rng = np.random.default_rng(731)
        self.sequences, self.visits = [], []
        self.ids_override, self.change_on_pass = None, None
        for index, amplitude in enumerate(np.geomspace(.1, 12.8, 8)):
            raw = np.zeros((139 + index, 112), np.float32)
            raw[:, :5] = rng.normal(size=(len(raw), 5)) * amplitude
            x = expanded_features(raw, "X1")
            y = np.column_stack((.7 + .5 * x[:, 0] - .3 * x[:, 114],
                                 -.4 + .9 * x[:, 1] + .6 * x[:, 337])).astype(np.float32)
            y[::11, 0], y[::13, 1] = 0, 0
            mask = (np.arange(len(x)) >= 99) & (np.arange(len(x)) % 7 != 0)
            y[~mask] = np.nan
            self.sequences.append((1_003 - 17 * index, x, y, mask))
        self.update_weight_mean()

    def update_weight_mean(self):
        y = np.concatenate([y[mask] for _, _, y, mask in self.sequences])
        self.weight_mean = np.abs(np.clip(y, -2, 2).astype(np.float64)).mean(0).astype(np.float32)

    def ids(self, role):
        assert role == "fit", "No Tune/Compare/Meta/Confirm/valid access"
        return [s[0] for s in self.sequences] if self.ids_override is None else self.ids_override

    def iter_sequences(self, role, representation):
        assert role == "fit" and representation == "X1"
        self.visits.append((role, representation))
        if self.change_on_pass == len(self.visits):
            self.sequences[0][1][-1, 447] += 1
        yield from self.sequences


def global_model():
    rng = np.random.default_rng(29)
    return RidgeModel("X1", rng.normal(0, .01, (448, 2)).astype(np.float32),
                      np.array([.4, -.7], np.float32))


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    store = SyntheticStore()
    directory = tmp_path_factory.mktemp("regimes_fit")
    global_ridge = global_model()
    model = fit_regimes(store, directory, global_ridge)
    return store, directory, global_ridge, model


def test_shared_feature_expansion_and_scaler_first_block_equivalence():
    rng = np.random.default_rng(8)
    accumulators = {rep: PopulationMoments(n) for rep, n in (("X0", 112), ("X1", 448))}
    for length in (137, 211):
        raw = rng.normal(size=(length, 112)).astype(np.float32)
        for rep, moments in accumulators.items():
            moments.update(expanded_features(raw, rep))
    mean0, scale0 = accumulators["X0"].scaler()
    mean1, scale1 = accumulators["X1"].scaler()
    np.testing.assert_array_equal(mean0, mean1[:112])
    np.testing.assert_array_equal(scale0, scale1[:112])
    np.testing.assert_array_equal((raw - mean0) / scale0,
                                  ((expanded_features(raw, "X1") - mean1) / scale1)[:, :112])


def test_prefix_formula_only_first99_and_raw_block():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(160, 448)).astype(np.float32)
    expected = np.log(np.sqrt(np.var(x[:99, :112].astype(np.float64), axis=0, ddof=0).mean()))
    assert prefix_score(x) == expected
    x[99:] = np.nan
    x[:99, 112:] = np.inf
    assert prefix_score(x) == expected  # Future and history columns never inspected.
    assert prefix_score(np.zeros((99, 112), np.float32)) == np.log(1e-6)
    with pytest.raises(ValueError, match="at least99"):
        prefix_score(x[:98])


def test_fit_thresholds_groups_and_whole_sequence_counts(fitted):
    store, directory, _, model = fitted
    assert store.visits == [("fit", "X1")] * 2
    scores = np.array([prefix_score(s[1]) for s in store.sequences], np.float64)
    np.testing.assert_array_equal(model.thresholds, np.quantile(scores, [.25, .5, .75], method="linear"))
    groups = json.loads((directory / "groups.json").read_text())
    assert groups["fit_group_counts"] == [2, 2, 2, 2]
    assert groups["group_seq_ix"] == [store.ids("fit")[i:i + 2] for i in range(0, 8, 2)]
    assert len(set(v for group in groups["group_seq_ix"] for v in group)) == 8
    assert groups["group_membership_sha256"] == [_digest(group) for group in groups["group_seq_ix"]]
    assert groups["fit_membership_sha256"] == _digest(store.ids("fit"))
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["input_rows"] == sum(len(s[1]) for s in store.sequences)
    assert manifest["fit_rows"] == sum(s[3].sum() for s in store.sequences)
    assert manifest["spec_sha256"] == spec_sha256()
    assert model.thresholds.dtype == np.float64
    assert model.coefficients.dtype == model.intercept.dtype == np.float32


def test_group_ridge_matches_independent_weighted_augmented_least_squares(fitted):
    store, directory, _, model = fitted
    with np.load(directory / "weights.npz") as arrays:
        for group in range(4):
            samples = [s for s in store.sequences if model.route_sequence(s[1]) == group]
            x = np.concatenate([s[1][s[3]] for s in samples]).astype(np.float64)
            y = np.clip(np.concatenate([s[2][s[3]] for s in samples]).astype(np.float32), -2, 2).astype(np.float64)
            # Exactly zero synthetic columns have an independently known optimum0.
            active = np.flatnonzero(np.any(x != 0, axis=0))
            design = np.column_stack((np.ones(len(x)), x[:, active]))
            penalty = np.zeros((len(active), 1 + len(active)))
            penalty[:, 1:] = np.sqrt(.001) * np.eye(len(active))
            for target in range(2):
                weights = np.abs(y[:, target])
                sw = np.sqrt(weights / weights.sum())
                expected = np.linalg.lstsq(np.vstack((design * sw[:, None], penalty)),
                    np.concatenate((y[:, target] * sw, np.zeros(len(active)))), rcond=None)[0]
                expected_coefficients = np.zeros(448)
                expected_coefficients[active] = expected[1:]
                np.testing.assert_allclose(arrays["coefficients_float64"][group, :, target], expected_coefficients,
                                           rtol=2e-7, atol=3e-9)
                np.testing.assert_allclose(arrays["intercept_float64"][group, target], expected[0], rtol=2e-7, atol=3e-9)
    with np.load(directory / "moments.npz") as arrays:
        for group in range(4):
            rows = [s for s in store.sequences if model.route_sequence(s[1]) == group]
            y = np.concatenate([s[2][s[3]] for s in rows])
            expected_w = np.abs(np.clip(y.astype(np.float32), -2, 2).astype(np.float64)).sum(axis=0)
            np.testing.assert_allclose(arrays[f"group{group}_sum_w"], expected_w, rtol=1e-14)


@pytest.mark.parametrize("cuts", [(1, 98, 99, 100), (13, 46, 98, 102), (99,), (100,)])
def test_warmup_selected_readout_full_chunk_parity_and_reset(fitted, cuts):
    store, _, common, model = fitted
    for _, x, _, _ in (store.sequences[0], store.sequences[-1], store.sequences[0]):
        full = model.predict_sequence(x)
        assert full.dtype == np.float32
        np.testing.assert_allclose(full[:99], common.predict_sequence(x[:99]), atol=1e-6)
        route = model.route_sequence(x)
        np.testing.assert_allclose(full[99:], x[99:] @ model.coefficients[route] + model.intercept[route], atol=1e-6)
        state = model.new_state()
        pieces = []
        for begin, end in zip((0, *cuts), (*cuts, len(x))):
            pieces.append(model.predict_chunk(x[begin:end], state))
            assert state.rows == end
            assert state.route == (None if end < 99 else route)
        np.testing.assert_allclose(np.concatenate(pieces), full, rtol=3e-6, atol=3e-6)
        assert state.route == route


def test_no_future_relabeling_no_cross_sequence_history(fitted):
    store, _, _, model = fitted
    x = store.sequences[0][1]
    original = model.predict_sequence(x)
    changed = x.copy()
    changed[110:] *= np.float32(100)
    np.testing.assert_array_equal(model.predict_sequence(changed)[:110], original[:110])
    assert model.route_sequence(changed) == model.route_sequence(x)
    thresholds = model.thresholds.copy()
    # Evaluation prefixes can have arbitrary dispersion; no threshold update.
    model.predict_sequence(store.sequences[-1][1] * np.float32(100))
    np.testing.assert_array_equal(model.thresholds, thresholds)
    np.testing.assert_array_equal(model.predict_sequence(x), original)


def test_right_side_ties_and_constant_prefix(fitted):
    store, _, _, model = fitted
    x = store.sequences[0][1]
    tied = RegimeModel(np.full(3, prefix_score(x), np.float64), model.coefficients,
                       model.intercept, model.global_coefficients, model.global_intercept)
    assert tied.route_sequence(x) == 3


def test_full_20000_synthetic_sequence_chunk_parity(fitted):
    model = fitted[3]
    raw = np.zeros((20_000, 112), np.float32)
    raw[:, :5] = np.sin(np.arange(20_000)[:, None] * np.linspace(.01, .7, 5))
    x = expanded_features(raw, "X1")
    state = model.new_state()
    chunked = np.concatenate([model.predict_chunk(x[start:start + 137], state)
                              for start in range(0, len(x), 137)])
    assert state.rows == 20_000
    np.testing.assert_allclose(chunked, model.predict_sequence(x), rtol=3e-6, atol=3e-6)


def test_save_load_and_readonly_parameters(fitted):
    store, directory, _, model = fitted
    loaded = load_regimes(directory)
    for _, x, _, _ in store.sequences:
        np.testing.assert_array_equal(model.predict_sequence(x), loaded.predict_sequence(x))
    with pytest.raises(ValueError):
        loaded.thresholds[0] = 0
    with pytest.raises(FileExistsError):
        fit_regimes(store, directory, global_model())


def test_fit_chunk_invariance(fitted, tmp_path, monkeypatch):
    import alpha_connectome.research_regimes as module
    monkeypatch.setattr(module, "_CHUNK", 37)
    model = fit_regimes(SyntheticStore(), tmp_path / "chunked", global_model())
    np.testing.assert_allclose(model.coefficients, fitted[3].coefficients, rtol=3e-6, atol=2e-7)
    np.testing.assert_allclose(model.intercept, fitted[3].intercept, rtol=3e-6, atol=2e-7)


@pytest.mark.parametrize("fault", ["duplicate", "noninteger", "reorder", "missing", "extra"])
def test_bad_membership_never_completes(tmp_path, fault):
    store = SyntheticStore()
    ids = store.ids("fit")
    store.ids_override = {
        "duplicate": ids + ids[:1], "noninteger": [float(ids[0]), *ids[1:]],
        "reorder": ids[::-1], "missing": ids + [-1], "extra": ids[:-1],
    }[fault]
    with pytest.raises(ValueError, match="membership"):
        fit_regimes(store, tmp_path / "bad", global_model())
    assert not (tmp_path / "bad/manifest.json").exists()


@pytest.mark.parametrize("fault", ["input_nan", "target_inf", "mask", "short", "changed", "weights", "scaler", "empty_group", "zero_group_weight"])
def test_invalid_fit_fails_without_completed_model(tmp_path, fault):
    store = SyntheticStore()
    seq, x, y, mask = store.sequences[0]
    if fault == "input_nan":
        x[0, 447] = np.nan
    elif fault == "target_inf":
        y[100, 0] = np.inf
    elif fault == "mask":
        mask[0] = True
    elif fault == "short":
        store.sequences[0] = (seq, x[:99], y[:99], mask[:99])
    elif fault == "changed":
        store.change_on_pass = 2
    elif fault == "weights":
        store.weight_mean *= 2
    elif fault == "scaler":
        store.scalers["X1"][0][0] = 1
    elif fault == "empty_group":
        for _, values, _, _ in store.sequences:
            values[:99, :112] = 0
    elif fault == "zero_group_weight":
        for _, _, targets, scored in store.sequences[:2]:
            targets[scored, 0] = 0
        store.update_weight_mean()
    with pytest.raises(ValueError):
        fit_regimes(store, tmp_path / fault, global_model())
    assert not (tmp_path / fault / "manifest.json").exists()


def test_nonfinite_prediction_prefix_and_parameters_fail(fitted):
    store, _, _, model = fitted
    x = store.sequences[0][1].copy()
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="prefix contains"):
        prefix_score(x)
    for index in (0, 120):
        x = store.sequences[0][1].copy()
        x[index, 447] = np.inf
        with pytest.raises(ValueError, match="inputs contain"):
            model.predict_sequence(x)
    with pytest.raises(ValueError, match="thresholds"):
        RegimeModel(np.full(3, np.nan), model.coefficients, model.intercept,
                    model.global_coefficients, model.global_intercept)


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def bound_metadata(tmp_path):
    """Fabricate research_followup.py's P2 artifact schema, without fitting."""
    store = SyntheticStore()
    store.stage, store.root = "P2", tmp_path / "P2"
    store.root.mkdir()
    members = {"fit": list(range(512)), "tune": list(range(512, 640)), "compare": list(range(640, 896))}
    store.ids_override = members["fit"]
    module = Path(__file__).resolve().parents[1] / "src/alpha_connectome"
    project = module.parents[1]
    entry = {"family": "R1", "seed": 17, "representation": "X1", "ridge_lambda": .001,
             "fit_intercept": True, "intercept_penalty": 0,
             "solver": "existing WeightedMoments float64 weighted centered Cholesky",
             "prediction_dtype": "float32",
             "code_sha256": {name: _file_hash(project / name) for name in (
                 "scripts/research_followup.py", "src/alpha_connectome/research_ridge.py",
                 "src/alpha_connectome/research.py", "src/alpha_connectome/research_stages.py")}}
    _json(store.root / "recipes.json", {"protocol": {"stage": "P2", "status": "frozen", "run_permission": True},
                                       "recipes": {"P2-R1": entry}})
    store.protocol = {
        "status": "frozen", "run_permission": True, "memberships": members,
        "membership_sha256": _digest(members), "source": {"synthetic": True},
        "source_recipe_sha256": _file_hash(store.root / "recipes.json"),
        "preprocessing_code_sha256": _file_hash(module / "research.py"),
        "stage_preprocessing_code_sha256": _file_hash(module / "research_stages.py"),
    }
    _json(store.root / "protocol.json", store.protocol)
    for rep, (mean, scale) in store.scalers.items():
        np.savez(store.root / f"scaler_{rep}.npz", mean=mean, scale=scale)
    np.save(store.root / "weight_mean.npy", store.weight_mean)
    files = {name: _file_hash(store.root / name) for name in
             ("protocol.json", "scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy")}
    _json(store.root / "ready.json", {
        "status": "ready", "stage": "P2", "protocol_sha256": files["protocol.json"],
        "weight_mean_sha256": files["weight_mean.npy"],
        "scaler_sha256": {rep: files[f"scaler_{rep}.npz"] for rep in store.scalers},
        "source_array_hashes": {str(seq): {"synthetic": "no real values"} for seq in members["fit"]},
    })
    control = global_model()
    # Non-first attempt proves that paths come from selection, not a fixed guess.
    attempt_dir = store.root / "seed17/P2-R1/attempt_07"
    control_dir = attempt_dir / "fit"
    control_dir.mkdir(parents=True)
    np.savez(control_dir / "weights.npz", coefficients=control.coefficients, intercept=control.intercept,
             coefficients_float64=control.coefficients.astype(np.float64), intercept_float64=control.intercept.astype(np.float64))
    np.savez(control_dir / "moments.npz", synthetic=True)
    _json(control_dir / "manifest.json", {
        "recipe_id": "P2-R1", "entry": entry, "fit_seq_ix": members["fit"],
        "input_rows": 512 * 20_000, "fit_rows": 512 * (20_000 - 99),
        "weights_sha256": _file_hash(control_dir / "weights.npz"),
    })
    _json(attempt_dir / "binding.json", {
        "recipe_id": "P2-R1", "entry": entry, "code_sha256": entry["code_sha256"],
        "protocol_sha256": files["protocol.json"], "recipes_sha256": _file_hash(store.root / "recipes.json"),
        "created_utc": "synthetic-test-before-fit",
    })
    (store.root / "selections").mkdir()
    _json(store.root / "selections/P2-R1.json", {
        "recipe_id": "P2-R1", "entry": entry, "choice": {"rule": "single predeclared weighted closed-form solution"},
        "locked_utc": "synthetic-test-after-fit", "attempt_dir": attempt_dir.relative_to(tmp_path).as_posix(),
        "model_dir": control_dir.relative_to(tmp_path).as_posix(),
        "tune_dir": (attempt_dir / "tune").relative_to(tmp_path).as_posix(),
        "artifacts": {(control_dir / name).relative_to(tmp_path).as_posix(): _file_hash(control_dir / name)
                      for name in ("weights.npz", "manifest.json")},
    })
    return store, control, control_dir


def test_real_fit_rejects_missing_binding_before_read_or_write(tmp_path):
    store, common, _ = bound_metadata(tmp_path)
    with pytest.raises(ValueError, match="freeze binding"):
        fit_regimes(store, tmp_path / "unbound", common)
    assert store.visits == []
    assert not (tmp_path / "unbound").exists()


def test_initial_binding_and_whole_real_sequence_gate(tmp_path):
    store, common, control_dir = bound_metadata(tmp_path)
    binding = make_binding(store, common, control_dir)
    assert not (control_dir / "fit_manifest.json").exists()
    assert binding["global_model_binding"]["path"] == str(control_dir.parent / "binding.json")
    assert binding["global_model_selection"]["path"] == str(store.root / "selections/P2-R1.json")
    assert set(binding["global_model_files"]) == {"weights.npz", "moments.npz", "manifest.json"}
    directory = tmp_path / "bound"
    directory.mkdir()
    _json(directory / "binding.json", binding)
    assert not _binding(store, directory, common)["synthetic_only"]
    assert store.visits == []
    # Valid initial binding cannot authorize a partial sequence from a bad adapter.
    store.iter_sequences = lambda *args: iter([(0, *store.sequences[0][1:])])
    with pytest.raises(ValueError, match="20000 real rows"):
        fit_regimes(store, directory, common)


@pytest.mark.parametrize("fault", ["split_overlap", "counts", "loaded_scaler", "code", "control", "binding", "compare_open"])
def test_binding_fails_on_provenance_mismatch(tmp_path, fault):
    store, common, control_dir = bound_metadata(tmp_path)
    binding = make_binding(store, common, control_dir)
    directory = tmp_path / "bound"
    directory.mkdir()
    if fault == "split_overlap":
        store.protocol["memberships"]["tune"][0] = 0
    elif fault == "counts":
        store.protocol["memberships"]["compare"].pop()
    elif fault == "loaded_scaler":
        store.scalers["X1"][0][447] = 1
    elif fault == "code":
        store.protocol["preprocessing_code_sha256"] = "changed"
    elif fault == "control":
        common.coefficients[0, 0] += 1
    elif fault == "binding":
        binding["spec_sha256"] = "changed"
    elif fault == "compare_open":
        _json(store.root / "compare_open.json", {"open": True})
    _json(directory / "binding.json", binding)
    with pytest.raises(ValueError):
        fit_regimes(store, directory, common)
    assert store.visits == []
    assert not (directory / "fit_manifest.json").exists()


@pytest.mark.parametrize("fault", ["selection_entry", "selection_path", "outside_stage", "selection_artifact", "outer_protocol",
                                   "outer_recipe", "manifest_membership", "manifest_rows", "manifest_weights", "source_hash"])
def test_p2_control_metadata_mismatch_fails_before_fit(tmp_path, fault):
    store, common, control_dir = bound_metadata(tmp_path)
    selection_path = store.root / "selections/P2-R1.json"
    selection = json.loads(selection_path.read_text())
    outer_path = control_dir.parent / "binding.json"
    outer = json.loads(outer_path.read_text())
    manifest_path = control_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if fault == "selection_entry":
        selection["entry"]["ridge_lambda"] = .01
    elif fault == "selection_path":
        selection["model_dir"] = selection["model_dir"].replace("attempt_07", "attempt_01")
    elif fault == "outside_stage":
        selection["model_dir"] = "../foreign/fit"
        selection["attempt_dir"] = "../foreign"
    elif fault == "selection_artifact":
        selection["artifacts"][next(iter(selection["artifacts"]))] = "changed"
    elif fault == "outer_protocol":
        outer["protocol_sha256"] = "changed"
    elif fault == "outer_recipe":
        outer["entry"]["representation"] = "X0"
    elif fault == "manifest_membership":
        manifest["fit_seq_ix"] = manifest["fit_seq_ix"][::-1]
    elif fault == "manifest_rows":
        manifest["input_rows"] -= 1
    elif fault == "manifest_weights":
        manifest["weights_sha256"] = "changed"
    elif fault == "source_hash":
        recipes_path = store.root / "recipes.json"
        recipes = json.loads(recipes_path.read_text())
        recipes["recipes"]["P2-R1"]["code_sha256"]["scripts/research_followup.py"] = "changed"
        _json(recipes_path, recipes)
        store.protocol["source_recipe_sha256"] = _file_hash(recipes_path)
        _json(store.root / "protocol.json", store.protocol)
        ready_path = store.root / "ready.json"
        ready = json.loads(ready_path.read_text())
        ready["protocol_sha256"] = _file_hash(store.root / "protocol.json")
        _json(ready_path, ready)
    _json(manifest_path, manifest)
    if fault.startswith("manifest_"):
        selection["artifacts"][manifest_path.relative_to(tmp_path).as_posix()] = _file_hash(manifest_path)
    _json(selection_path, selection)
    _json(outer_path, outer)
    with pytest.raises(ValueError):
        make_binding(store, common, control_dir)
    assert store.visits == []


@pytest.mark.parametrize("field,value", [("family", "R0"), ("representation", "X0"), ("ridge_lambda", .01),
                                        ("fit_intercept", False), ("intercept_penalty", .1), ("prediction_dtype", "float64")])
def test_p2_control_entry_must_match_ridge_contract(tmp_path, field, value):
    store, common, control_dir = bound_metadata(tmp_path)
    recipes_path = store.root / "recipes.json"
    recipes = json.loads(recipes_path.read_text())
    recipes["recipes"]["P2-R1"][field] = value
    _json(recipes_path, recipes)
    store.protocol["source_recipe_sha256"] = _file_hash(recipes_path)
    _json(store.root / "protocol.json", store.protocol)
    ready_path = store.root / "ready.json"
    ready = json.loads(ready_path.read_text())
    ready["protocol_sha256"] = _file_hash(store.root / "protocol.json")
    _json(ready_path, ready)
    with pytest.raises(ValueError, match="frozen control entry"):
        make_binding(store, common, control_dir)
    assert store.visits == []


def test_load_rejects_corrupted_artifact(fitted, tmp_path):
    _, directory, _, _ = fitted
    for path in directory.iterdir():
        (tmp_path / path.name).write_bytes(path.read_bytes())
    with (tmp_path / "weights.npz").open("ab") as handle:
        handle.write(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        load_regimes(tmp_path)

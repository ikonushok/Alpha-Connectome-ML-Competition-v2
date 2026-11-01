"""Synthetic P1/P2/P3 LGB contracts; never open competition data or holdouts."""

import json
import hashlib
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

from alpha_connectome.metric import global_weighted_pearson
from alpha_connectome import research_lgb as adapter


class Labels:
    def __init__(self, y):
        self.y = y

    def get_label(self):
        return self.y

    def get_weight(self):
        raise AssertionError("scorer must use abs(clipped target)")


class SyntheticStore:
    stage = "P1"

    def __init__(self, sequences):
        self.sequences = sequences
        self.accesses = []
        selected = np.concatenate([np.clip(y[mask], -2, 2) for _, _, y, mask in sequences["fit"]])
        self.weight_mean = np.abs(selected).mean(axis=0, dtype=np.float64).astype(np.float32)

    def ids(self, role):
        assert role in ("fit", "tune"), "Compare must stay closed"
        self.accesses.append(("ids", role))
        return [row[0] for row in self.sequences[role]]

    def iter_sequences(self, role, representation):
        assert role in ("fit", "tune"), "Compare must stay closed"
        assert representation == "X1"
        self.accesses.append(("read", role))
        yield from self.sequences[role]


def test_custom_wp_matches_canonical_pooled_clipped_float32_metric():
    rng = np.random.default_rng(17)
    # Cross the callback's chunk boundary, with different segment distributions.
    y = rng.normal(size=70_001).astype(np.float32)
    p = (0.4 * y + rng.normal(size=len(y))).astype(np.float64)
    y[65_536:] += 1.7
    p[65_536:] -= 3
    expected = global_weighted_pearson(
        np.column_stack((y, y)), np.column_stack((p, p)), np.ones(len(y), dtype=bool)
    )["wp_t0"]
    name, score, maximize = adapter._GlobalWP()(p, Labels(y))
    assert name == "global_clipped_wp" and maximize is True
    assert score == pytest.approx(expected, abs=1e-12)


def _training_store():
    sequences = {}
    rng = np.random.default_rng(17)
    for role, seq_ix, n in (("fit", 71, 6_099), ("tune", 13, 2_099)):
        x = np.zeros((n, 448), dtype=np.float32)
        x[:, :2] = rng.choice(np.array([-1, 1], dtype=np.float32), size=(n, 2))
        y = np.column_stack((
            x[:, 0] * np.where(x[:, 1] > 0, 1.0, 3.0),
            x[:, 1] * np.where(x[:, 0] > 0, -0.5, -1.5),
        )).astype(np.float32)
        mask = np.arange(n) >= 99
        y[~mask] = np.nan
        sequences[role] = [(seq_ix, x, y, mask)]
    return SyntheticStore(sequences)


def test_exact_recipe_fit_reference_weights_selection_reload_and_cleanup(tmp_path, monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    store = _training_store()
    observed = []
    original_train = lgb.train

    def inspect_train(params, train_set, **kwargs):
        tune = kwargs["valid_sets"][0]
        target = len(observed)
        assert tune.reference is train_set
        assert train_set.data is None and tune.data is None
        assert params["metric"] == "None"
        assert params["max_bin"] == 63 and params["num_threads"] == 4
        assert params["min_data_in_leaf"] == 1000
        assert kwargs["num_boost_round"] == 300
        assert kwargs["valid_names"] == ["tune"]
        for role, dataset in (("fit", train_set), ("tune", tune)):
            _, _, y, mask = store.sequences[role][0]
            clipped = np.clip(y[mask, target], -2, 2)
            np.testing.assert_array_equal(dataset.get_label(), clipped)
            actual = dataset.get_weight()
            # LightGBM represents uniform unit weights by None.
            if actual is None:
                actual = np.ones(len(clipped), dtype=np.float32)
            np.testing.assert_allclose(actual, np.abs(clipped) / store.weight_mean[target])
        observed.append((id(train_set), id(tune)))
        assert not list(tmp_path.glob(".lgb-scratch-*/*.float32"))
        return original_train(params, train_set, **kwargs)

    monkeypatch.setattr(lgb, "train", inspect_train)
    model = adapter.fit_lgb(store, tmp_path)
    assert len(observed) == 2 and observed[0] == observed[1]
    assert store.accesses == [("ids", "fit"), ("ids", "tune"), ("read", "fit"), ("read", "tune")]
    loaded = adapter.load_lgb(tmp_path)
    x = store.sequences["tune"][0][1]
    predictions = model.predict_sequence(x)
    assert predictions.shape == (len(x), 2) and predictions.dtype == np.float32
    np.testing.assert_array_equal(loaded.predict_sequence(x), predictions)
    np.testing.assert_array_equal(loaded.predict_sequence(x[:100]), predictions[:100])
    chunks = np.concatenate([loaded.predict_sequence(chunk) for chunk in np.array_split(x, 7)])
    np.testing.assert_array_equal(chunks, predictions)
    np.testing.assert_array_equal(loaded.predict_sequence(x), predictions)
    manifest = json.loads((tmp_path / "lgb_model.json").read_text())
    assert manifest["selected_on"] == "tune" and manifest["compare_opened"] is False
    _, _, tune_y, tune_mask = store.sequences["tune"][0]
    pooled = global_weighted_pearson(tune_y, predictions, tune_mask)
    for target, entry in enumerate(manifest["targets"]):
        history = json.loads((tmp_path / f"lgb_t{target}_history.json").read_text())
        assert entry["best_iteration"] == int(np.argmax(history["tune_global_clipped_wp"])) + 1
        assert 1 <= entry["best_iteration"] <= entry["rounds_evaluated"] <= 300
        assert entry["stored_tree_count"] == loaded.boosters[target].num_trees()
        assert entry["best_tune_wp"] == pytest.approx(pooled[f"wp_t{target}"], abs=1e-12)
        assert entry["best_tune_wp"] > 0.9
    assert not list(tmp_path.glob(".lgb-scratch-*"))
    with pytest.raises(FileExistsError, match="preserve"):
        adapter.fit_lgb(store, tmp_path)
    with (tmp_path / "lgb_t0.txt").open("a") as stream:
        stream.write("\ntampered\n")
    with pytest.raises(ValueError, match="checksum"):
        adapter.load_lgb(tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows MSVC runtime import-order regression")
def test_native_runtime_import_order_is_safe_in_a_fresh_process(tmp_path):
    order = 'arrow-first'
    pytest.importorskip("lightgbm")
    pytest.importorskip("pyarrow")
    root = Path(__file__).resolve().parents[1]
    code = r'''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
if sys.argv[3] == "arrow-first":
    import pyarrow.parquet
    import lightgbm as lgb
else:
    import lightgbm as lgb
    import pyarrow.parquet
import numpy as np
from alpha_connectome import research_lgb as adapter
path = Path(sys.argv[2]) / "native-input.float32"
x = np.arange(32 * 448, dtype=np.float32).reshape(32, 448)
y = np.column_stack((np.linspace(-1, 1, 32), np.linspace(1, -1, 32))).astype(np.float32)
x.tofile(path)
rows = adapter._Rows(path, y, [], "synthetic", 448)
params = adapter._settings()[1]
try:
    dataset = adapter._dataset(lgb, rows, np.ones_like(y), params)
except RuntimeError as error:
    assert sys.argv[3] == "arrow-first"
    assert "MSVCP140" in str(error) and "before" in str(error)
    print("incompatible runtime rejected before native construction")
else:
    assert sys.argv[3] == "lightgbm-first"
    assert dataset.num_data() == 32 and dataset.num_feature() == 448
    np.testing.assert_array_equal(dataset.get_label(), y[:, 0])
    print("compatible runtime constructed dataset after PyArrow import")
'''
    completed = subprocess.run(
        [sys.executable, "-B", "-c", code, str(root / "src"), str(tmp_path), order],
        capture_output=True, text=True, timeout=30,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def _json_file(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _frozen_stage_store(tmp_path, monkeypatch, stage="P2", store=None):
    """A complete synthetic stage binding, isolated from actual evidence."""
    if store is None:
        store = _training_store()
        _, x, y, mask = store.sequences["fit"][0]
        store.sequences["fit"].append((72, x, y, mask))
    store.stage = stage
    project = tmp_path / "synthetic-project"
    store.root = project / "artifacts/runs/research_20261101" / stage
    store.root.mkdir(parents=True)
    monkeypatch.setattr(adapter, "ROOT", project)
    store.scalers = {"X1": (np.zeros(448, np.float32), np.ones(448, np.float32))}
    np.savez(store.root / "scaler_X1.npz", mean=store.scalers["X1"][0], scale=store.scalers["X1"][1])
    np.save(store.root / "weight_mean.npy", store.weight_mean)
    memberships = {"fit": [71, 72], "tune": [13], "confirm" if stage == "P3" else "compare": [999]}
    digest = hashlib.sha256(json.dumps(memberships, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode()).hexdigest()
    _json_file(store.root / "split.json", {
        "status": "frozen", "run_permission": True, "memberships": memberships,
        "membership_sha256": digest,
    })
    recipes = {
        "protocol": {"stage": stage, "status": "frozen", "run_permission": True,
                     "split_manifest": (store.root / "split.json").relative_to(project).as_posix()},
        "recipes": {f"{stage}-LGB": {"family": "lgb", "seed": 17, "representation": "X1"}},
    }
    if stage == "P3":
        execution = {"num_threads": 8, "minimum_available_ram_gib": 44,
                     "minimum_commit_headroom_gib": 44, "minimum_free_disk_gib": 100, "serial": True,
                     "dataset_backend": "sequence_float32_blocks_v1", "sequence_batch_rows": 65536}
        plan = {"families": ["gru", "lgb"], "seeds": [17, 19], "epochs": 10,
                "linear_controls": ["R0", "R1"], "secondary_comparisons": [],
                "execution": {"lgb": execution}}
        decision = store.root.parent / "P2/decision.json"
        decision.parent.mkdir(parents=True, exist_ok=True)
        _json_file(decision, {"status": "frozen", "p3_plan": plan})
        recipes["protocol"].update(p2_decision_sha256=adapter._sha256(decision), p3_plan=plan)
        recipes["recipes"]["P3-LGB"].update(original_recipe=adapter._settings()[0], execution=execution)
    _json_file(store.root / "recipes.json", recipes)
    store.protocol = {
        "id": f"research_20261101/{stage}", "status": "frozen", "run_permission": True,
        "memberships": memberships, "membership_sha256": digest,
        "source_recipe_sha256": adapter._sha256(store.root / "recipes.json"),
        "source_manifest_sha256": adapter._sha256(store.root / "split.json"),
    }
    if stage == "P3":
        store.protocol.update(p2_decision_sha256=recipes["protocol"]["p2_decision_sha256"],
                              p3_plan=recipes["protocol"]["p3_plan"])
    _json_file(store.root / "protocol.json", store.protocol)
    _json_file(store.root / "ready.json", {
        "status": "ready", "stage": stage, "protocol_sha256": adapter._sha256(store.root / "protocol.json"),
        "scaler_sha256": {"X1": adapter._sha256(store.root / "scaler_X1.npz")},
        "weight_mean_sha256": adapter._sha256(store.root / "weight_mean.npy"),
    })
    return store


@pytest.fixture
def p3_store(tmp_path, monkeypatch):
    return _frozen_stage_store(tmp_path, monkeypatch, "P3")


@pytest.mark.parametrize("stage_fixture, changed_file, message", [("p3_store", "ready", "binding changed during materialization"), ("p3_store", "decision", "decision SHA mismatch")])
def test_followup_binding_is_rechecked_after_materialization(request, stage_fixture, changed_file, message, tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    store = request.getfixturevalue(stage_fixture)
    materialize = adapter._materialize
    def changed_after_read(*args):
        rows = materialize(*args)
        if args[1] == "tune":
            # Valid JSON remains, but the frozen binding changed during data access.
            path = store.root / "ready.json" if changed_file == "ready" else store.root.parent / "P2/decision.json"
            with path.open("a") as stream:
                stream.write("\n")
        return rows
    monkeypatch.setattr(adapter, "_materialize", changed_after_read)
    def no_bins(*args, **kwargs):
        pytest.fail("native binning must not begin after the stage binding changed")
    monkeypatch.setattr(adapter, "_dataset", no_bins)
    output = tmp_path / "changed-during-read"
    with pytest.raises(ValueError, match=message):
        adapter.fit_lgb(store, output, recipe_id=f"{store.stage}-LGB")
    assert list(output.iterdir()) == []


def _sequence_execution():
    return {"num_threads": 8, "dataset_backend": "sequence_float32_blocks_v1",
            "sequence_batch_rows": 65536}


def test_bounded_reader_validates_size_short_reads_and_large_offsets(tmp_path, monkeypatch):
    path = tmp_path / "rows.float32"
    np.ones((20, 4), np.float32).tofile(path)
    with pytest.raises(ValueError, match="file size"):
        adapter._Float32FileRows(path, 21, 4, 10)
    with adapter._Float32FileRows(path, 20, 4, 10) as reader:
        with pytest.raises(ValueError, match="batch size"):
            reader[:11]
        with path.open("wb") as stream:
            stream.write(np.ones(4, np.float32).tobytes())
        with pytest.raises(EOFError, match="ended"):
            reader[10]
    assert reader._stream.closed
    # Exercise Python-int offset arithmetic beyond 2 GiB without a huge file.
    class OffsetStream:
        closed = False
        def seek(self, offset):
            self.offset = offset
    reader = adapter._Float32FileRows.__new__(adapter._Float32FileRows)
    reader.nrows, reader.width, reader.batch_size = 40757248, 448, 65536
    reader._stream = OffsetStream()
    def fromfile(stream, dtype, count):
        assert stream.offset == 40757247 * 448 * 4
        assert dtype == np.float32 and count == 448
        return np.zeros(count, np.float32)
    monkeypatch.setattr(np, "fromfile", fromfile)
    assert reader[np.int32(40757247)].dtype == np.float64


def test_sequence_descriptor_closes_on_native_construction_failure(tmp_path, monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    path = tmp_path / "rows.float32"
    np.zeros((32, 448), np.float32).tofile(path)
    rows = adapter._Rows(path, np.zeros((32, 2), np.float32), [], "synthetic", 448)
    observed = []
    def fail_construct(dataset):
        observed.append(dataset.data)
        assert not dataset.data._stream.closed
        raise RuntimeError("synthetic native failure")
    monkeypatch.setattr(lgb.Dataset, "construct", fail_construct)
    with pytest.raises(RuntimeError, match="synthetic native failure"):
        adapter._dataset(lgb, rows, np.ones_like(rows.targets),
                         {**adapter._settings()[1], "num_threads": 8}, execution=_sequence_execution())
    assert len(observed) == 1 and observed[0]._stream.closed


def test_sequence_matches_memmap_sample_indices_and_binary_datasets(tmp_path, monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    adapter._native_runtime_binding(lgb)
    params = {**adapter._settings()[1], "num_threads": 8}
    rng = np.random.default_rng(81937)
    inputs = {}
    for role, nrows in [("fit", 200137), ("tune", 65573)]:
        values = rng.standard_normal((nrows, 448), dtype=np.float32)
        # Include signed zero, near-zero values and sparse columns in otherwise dense data.
        values[::5, ::7] = 0
        values[:5, 0] = [0, -0.0, 1e-36, 1e-35, np.nextafter(np.float32(1e-35), np.float32(1))]
        path = tmp_path / f"{role}.float32"
        values.tofile(path)
        labels = rng.uniform(-2, 2, (nrows, 2)).astype(np.float32)
        inputs[role] = adapter._Rows(path, labels, [], "synthetic", 448)
        del values
    weights = {role: np.abs(rows.targets) + np.float32(0.01) for role, rows in inputs.items()}
    dense_fit = adapter._dataset(lgb, inputs["fit"], weights["fit"], params)
    dense_tune = adapter._dataset(lgb, inputs["tune"], weights["tune"], params, reference=dense_fit)
    # Native sampling with the full ndarray parameters is the independent reference.
    expected_indices = np.empty(200000, np.int32)
    sample_length = ctypes.c_int32()
    sample_api = lgb.basic._LIB.LGBM_SampleIndices
    parameter_bytes = lgb.basic._param_dict_to_str(params).encode()
    lgb.basic._safe_call(sample_api(ctypes.c_int32(200137), ctypes.c_char_p(parameter_bytes),
        expected_indices.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ctypes.byref(sample_length)))
    assert sample_length.value == 200000
    api_samples, sample_params, push_calls, reader_samples, reader_ranges = [], [], [], [], []
    create_api = lgb.basic._LIB.LGBM_DatasetCreateFromSampledColumn
    push_api = lgb.basic._LIB.LGBM_DatasetPushRows
    original_read = adapter._Float32FileRows.__getitem__
    def sample_spy(total, parameters, output, length):
        code = sample_api(total, parameters, output, length)
        actual_count = ctypes.cast(length, ctypes.POINTER(ctypes.c_int32))[0]
        actual = np.ctypeslib.as_array(ctypes.cast(output, ctypes.POINTER(ctypes.c_int32)),
                                     shape=(actual_count,)).copy()
        api_samples.append(actual)
        assert parameters.value == parameter_bytes
        return code
    def create_spy(*args):
        sample_params.append(args[7].value.decode())
        assert args[7].value == parameter_bytes  # Actual C API string, not only Python params.
        return create_api(*args)
    def push_spy(*args):
        push_calls.append((args[3].value, args[4].value, args[5].value))
        assert args[2] == lgb.basic._C_API_DTYPE_FLOAT32
        return push_api(*args)
    def read_spy(reader, index):
        result = original_read(reader, index)
        if isinstance(index, slice):
            assert result.dtype == np.float32 and result.flags.c_contiguous
            reader_ranges.append((reader.nrows, index.start, index.stop, result.nbytes))
            assert len(result) <= 65536
        else:
            assert result.dtype == np.float64
            reader_samples.append(int(index))
        return result
    def forbidden_memmap(*args, **kwargs):
        pytest.fail("bounded Sequence must not create a memmap")
    with monkeypatch.context() as patch:
        patch.setattr(lgb.basic._LIB, "LGBM_SampleIndices", sample_spy)
        patch.setattr(lgb.basic._LIB, "LGBM_DatasetCreateFromSampledColumn", create_spy)
        patch.setattr(lgb.basic._LIB, "LGBM_DatasetPushRows", push_spy)
        patch.setattr(adapter._Float32FileRows, "__getitem__", read_spy)
        patch.setattr(np, "memmap", forbidden_memmap)
        bounded_fit = adapter._dataset(lgb, inputs["fit"], weights["fit"], params,
                                      execution=_sequence_execution())
        bounded_tune = adapter._dataset(lgb, inputs["tune"], weights["tune"], params,
                                       reference=bounded_fit, execution=_sequence_execution())
    assert len(api_samples) == len(sample_params) == 1  # Tune never samples or creates new bin mappers.
    np.testing.assert_array_equal(api_samples[0], expected_indices)
    np.testing.assert_array_equal(reader_samples, expected_indices)
    assert bounded_tune.reference is bounded_fit
    expected_pushes = [(min(65536, n - i), 448, i) for n in (200137, 65573)
                       for i in range(0, n, 65536)]
    assert push_calls == expected_pushes
    binary_hashes = {}
    for role, dense, bounded in [("fit", dense_fit, bounded_fit), ("tune", dense_tune, bounded_tune)]:
        assert dense.data is bounded.data is None
        np.testing.assert_array_equal(dense.get_label(), bounded.get_label())
        np.testing.assert_array_equal(dense.get_weight(), bounded.get_weight())
        paths = [tmp_path / f"{role}-{backend}.bin" for backend in ("memmap", "sequence")]
        for dataset, path in zip((dense, bounded), paths):
            dataset.save_binary(path)
        hashes = [adapter._sha256(path) for path in paths]
        assert hashes[0] == hashes[1], f"{role} binary Dataset differs; do not waive bin parity"
        binary_hashes[role] = hashes[0]
    print("P3_SEQUENCE_DATASET_EQUIVALENCE " + json.dumps({
        "synthetic_only": True, "fit_rows": 200137, "tune_rows": 65573, "features": 448,
        "sample_count": 200000, "sample_indices_exact": True,
        "sample_indices_sha256": hashlib.sha256(expected_indices.tobytes()).hexdigest(),
        "c_api_sampled_column_parameters": sample_params[0], "binary_dataset_sha256": binary_hashes,
        "row_push_calls": push_calls, "max_push_buffer_bytes": max(x[3] for x in reader_ranges),
        "tune_reference_only": True, "no_memmap": True,
    }, sort_keys=True))


def test_sequence_exact_models_against_eight_thread_memmap(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(4817)
    sequences = {"fit": [], "tune": []}
    for role, seq_ix, n in (("fit", 71, 6099), ("fit", 72, 6099), ("tune", 13, 4099)):
        x = np.zeros((n, 448), np.float32)
        x[:, :16] = rng.normal(size=(n, 16)).astype(np.float32)
        y = np.column_stack((
            0.7*x[:, 0] - 0.4*x[:, 1] + 0.3*x[:, 2]*x[:, 3] + np.sin(x[:, 4]),
            -0.6*x[:, 5] + 0.3*x[:, 6]*x[:, 7] + 0.5*np.cos(x[:, 8]),
        )).astype(np.float32) + rng.normal(0, 0.15, size=(n, 2)).astype(np.float32)
        mask = np.arange(n) >= 99
        y[~mask] = np.nan
        sequences[role].append((seq_ix, x, y, mask))
    store = _frozen_stage_store(tmp_path, monkeypatch, "P3", SyntheticStore(sequences))
    dense_dir, bounded_dir = tmp_path / "memmap8", tmp_path / "sequence8"
    native_dataset = adapter._dataset
    dense_calls = []
    def dense_control(*args, **kwargs):
        # Test-only reference: exact previous Dataset construction, still 8 threads.
        assert kwargs.pop("execution") == store.protocol["p3_plan"]["execution"]["lgb"]
        assert args[3]["num_threads"] == 8
        dense_calls.append(True)
        return native_dataset(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "_dataset", dense_control)
        dense = adapter.fit_lgb(store, dense_dir, recipe_id="P3-LGB")
    assert len(dense_calls) == 2
    def forbidden_memmap(*args, **kwargs):
        pytest.fail("P3 production path fell back to memmap")
    with monkeypatch.context() as patch:
        patch.setattr(np, "memmap", forbidden_memmap)
        bounded = adapter.fit_lgb(store, bounded_dir, recipe_id="P3-LGB")
    loaded = adapter.load_lgb(bounded_dir)
    manifests = [json.loads((d / "lgb_fit.json").read_text()) for d in (dense_dir, bounded_dir)]
    assert manifests[0]["lightgbm_parameters"] == manifests[1]["lightgbm_parameters"]
    assert manifests[0]["recipe"] == manifests[1]["recipe"]
    assert manifests[0]["fit_scaled_data_sha256"] == manifests[1]["fit_scaled_data_sha256"]
    assert manifests[0]["tune_scaled_data_sha256"] == manifests[1]["tune_scaled_data_sha256"]
    assert dense.best_iterations == bounded.best_iterations == loaded.best_iterations
    x = sequences["tune"][0][1]
    predictions = dense.predict_sequence(x)
    np.testing.assert_array_equal(predictions, bounded.predict_sequence(x))
    np.testing.assert_array_equal(predictions, loaded.predict_sequence(x))
    np.testing.assert_array_equal(predictions, np.concatenate([
        loaded.predict_sequence(chunk) for chunk in np.array_split(x, 7)]))
    evidence = {"synthetic_only": True, "num_threads": 8, "fit_rows": 12000, "tune_rows": 4000,
                "trees_curves_predictions_reload_exact": True,
                "predictions_sha256": hashlib.sha256(predictions.tobytes()).hexdigest(), "targets": []}
    for target in range(2):
        histories = [json.loads((d / f"lgb_t{target}_history.json").read_text()) for d in (dense_dir, bounded_dir)]
        curves = [h["tune_global_clipped_wp"] for h in histories]
        np.testing.assert_array_equal(curves[0], curves[1])
        trees = dense.boosters[target].dump_model()["tree_info"]
        assert trees == bounded.boosters[target].dump_model()["tree_info"]
        assert histories[0]["best_iteration"] == histories[1]["best_iteration"] > 1
        assert any(tree["num_leaves"] > 2 for tree in trees)
        evidence["targets"].append({"target": f"t{target}", "best_iteration": histories[0]["best_iteration"],
            "rounds_evaluated": len(curves[0]), "best_wp": histories[0]["best_tune_wp"],
            "curve_sha256": hashlib.sha256(np.asarray(curves[0], np.float64).tobytes()).hexdigest(),
            "trees_sha256": hashlib.sha256(json.dumps(trees, sort_keys=True, separators=(",", ":")).encode()).hexdigest()})
    assert not list(dense_dir.glob(".lgb-scratch-*")) and not list(bounded_dir.glob(".lgb-scratch-*"))
    print("P3_SEQUENCE_MODEL_EQUIVALENCE " + json.dumps(evidence, sort_keys=True))

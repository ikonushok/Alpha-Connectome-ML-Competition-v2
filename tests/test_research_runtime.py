"""Synthetic runtime contracts, independent of experiment weights and datasets."""
from copy import deepcopy

# Required DLL load order, including when pytest is launched directly.
import lightgbm
import torch
import numpy as np
import pytest

from alpha_connectome import research_runtime as rt
from alpha_connectome.research_lgb import LGBModel


@pytest.fixture(scope="module", autouse=True)
def no_datasets():
    """Any accidental raw reader use is a hard test failure."""
    patch = pytest.MonkeyPatch()
    patch.setattr(rt.DevelopmentReader, "__init__", lambda *a, **k: pytest.fail("synthetic tests must not open datasets"))
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)
    patch.undo()


def scalers():
    rng = np.random.default_rng(901)
    return {name: (rng.normal(0, .2, width).astype(np.float32),
                   rng.uniform(.5, 2, width).astype(np.float32)) for name, width in (("X0", 112), ("X1", 448))}


@pytest.fixture(scope="module")
def synthetic_lgb():
    rng = np.random.default_rng(905)
    x = rng.normal(size=(128, 448)).astype(np.float32)
    boosters = tuple(lightgbm.train(
        {"objective": "regression", "num_leaves": 4, "min_data_in_leaf": 4,
         "num_threads": 1, "verbosity": -1, "seed": 17},
        lightgbm.Dataset(x, label=x[:, k] - .3 * x[:, k + 2]), num_boost_round=3,
    ) for k in range(2))
    return LGBModel(boosters, (3, 3), 448, num_threads=8)


@pytest.fixture
def synthetic_runtime_binding(tmp_path, monkeypatch, synthetic_lgb):
    """Exercise the real pipeline loader without archived P3 artifacts.

    LightGBM file/checksum roundtrips are covered in test_research_lgb; here its
    loader double checks the selected path. Ridge, GRU and scalers use real files.
    """
    assert not any("research_neural" in path.name or "ablation" in path.name or "continuation" in path.name
                   for path in rt.code_paths())
    evidence = tmp_path / "evidence"
    stage = evidence / "P3"
    stage.mkdir(parents=True)
    for name, (mean, scale) in scalers().items():
        np.savez(stage / f"scaler_{name}.npz", mean=mean, scale=scale)
    ridge_dir = stage / "R1"
    ridge_dir.mkdir()
    rng = np.random.default_rng(906)
    np.savez(ridge_dir / "weights.npz", coefficients=rng.normal(0, .02, (448, 2)).astype(np.float32),
             intercept=np.array([.1, -.1], np.float32))
    # Deliberately differs from seed 17, so bypassing checkpoint load fails SHA.
    model = rt.build_model(seed=19)
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"model_state": model.state_dict()}, checkpoint)
    selection = {"checkpoint": {"path": checkpoint.name},
                 "choice": {"predictor_provenance": {
                     "parameter_sha256": rt.hashlib.sha256(rt._parameters(model).tobytes()).hexdigest()}}}
    def load_selected_lgb(path):
        assert path == stage / "LGB"
        return synthetic_lgb
    monkeypatch.setattr(rt, "ROOT", tmp_path)
    monkeypatch.setattr(rt, "EVIDENCE", evidence)
    monkeypatch.setattr(rt, "load_lgb", load_selected_lgb)
    return {"selections": {"P3-LGB": {"model_dir": "P3/LGB"},
                           "P3-R1": {"model_dir": "P3/R1"}, "P3-GRU-S17": selection}}


@pytest.mark.parametrize("base_kind", ["LGB", "R1"])
def test_native_pipeline_full_synthetic20k_mixtures(synthetic_runtime_binding, base_kind):
    rng = np.random.default_rng(903)
    pipeline, model = rt.load_pipeline(synthetic_runtime_binding, f"{base_kind}-S17")
    assert isinstance(pipeline.base, rt.FastLGB if base_kind == "LGB" else rt.RowRidge)
    mean, scale = pipeline.features.scalers["X0"]
    raw = (rng.normal(0, .5, (20000, 112)).astype(np.float32) * scale + mean).astype(np.float32)
    other = raw[:257][::-1].copy()
    try:
        record, arrays = rt.parity_sequence(pipeline, model, raw, 1, base_kind, other)
        assert record["full_row_chunk_complete"] and record["rows"] == 20000
        assert all(item["passed"] for item in record["checks"])
        assert arrays["row"].shape == (20000, 2)
        assert len(record["checks"]) > 100
    finally:
        pipeline.close()


def test_fast_lgb_reinit_after_batch_close_and_input_validation(synthetic_lgb):
    base = rt.FastLGB(synthetic_lgb)
    x = np.random.default_rng(904).normal(size=(29, 448)).astype(np.float32)
    try:
        reference = base.predict_sequence(x)
        rt.compare_arrays("native_fast", np.stack([base.predict_row(row) for row in x]), reference)
        # An eight-thread batch call must not leave fast-row running at eight.
        rt.compare_arrays("batch_again", base.predict_sequence(x), reference)
        rt.compare_arrays("row_again", base.predict_row(x[0]), reference[0])
        for bad in (x[0].astype(np.float64), x[0, :-1], np.full(448, np.nan, np.float32)):
            with pytest.raises(ValueError):
                base.predict_row(bad)
    finally:
        base.close()
    base.close()
    with pytest.raises(RuntimeError, match="closed"):
        base.predict_row(x[0])


class TinyPipeline:
    """Test double for callback ordering and timing; not a GRU implementation."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.total = 0

    def forward_row(self, raw):
        self.total += 1
        return np.array([self.total / 10000, -.2], np.float32)


def test_callback_strict_order_reset_and_unscored_updates():
    pipeline = TinyPipeline()
    callback = rt.Callback(pipeline)
    row = np.zeros(112, np.float32)
    with pytest.raises(ValueError, match="zero"):
        callback.predict(rt.DataPoint(1, 1, False, row))
    assert callback.predict(rt.DataPoint(1, 0, False, row)) is None
    with pytest.raises(ValueError, match="ordered"):
        callback.predict(rt.DataPoint(1, 2, True, row))
    result = callback.predict(rt.DataPoint(1, 1, True, row))
    assert result[0] == np.float32(2 / 10000)
    callback.predict(rt.DataPoint(2, 0, False, row))
    assert pipeline.total == 1


def review_for(protocol, digest):
    return {"schema": "research_runtime_review_v1", "verdict": "PASS_WITH_RISKS",
            "reviewer": "synthetic external reviewer", "independent": True, "run_permission": True,
            "protocol_sha256": digest, "spec_sha256": protocol["spec_sha256"],
            "code_sha256": protocol["code_sha256"], "artifact_sha256": protocol["artifact_sha256"],
            "scope": "P4 runtime real development parity and benchmark",
            "checks": {"synthetic_tests": True, "causality": True, "provenance": True,
                       "confirm_closed": True, "no_trainer_dependency": True}}


@pytest.fixture
def frozen(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "OUTPUT", tmp_path)
    binding = {"code_sha256": {"module": "a" * 64}, "artifact_sha256": {"weights": "b" * 64}}
    monkeypatch.setattr(rt, "historical_binding", lambda: deepcopy(binding))
    receipt = rt.freeze(tmp_path)
    path = tmp_path / "protocol.json"
    protocol = rt.read(path)
    review = review_for(protocol, receipt["protocol_sha256"])
    review_path = tmp_path / "review.json"
    rt.write_json(review_path, review, exclusive=True)
    return path, review_path, binding


def test_review_mismatch_blocks_before_raw(frozen):
    path, review_path, _ = frozen
    review = rt.read(review_path)
    review["independent"] = False
    rt.write_json(review_path, review)
    with pytest.raises(PermissionError, match="independent"):
        rt.admit(path, review_path)


def test_changed_code_and_artifacts_block_after_review(frozen, monkeypatch):
    path, review, original = frozen
    for field in ("code_sha256", "artifact_sha256"):
        changed = deepcopy(original)
        changed[field]["unexpected"] = "d" * 64
        monkeypatch.setattr(rt, "historical_binding", lambda: changed)
        with pytest.raises(ValueError, match="binding changed"):
            rt.admit(path, review)


def test_reader_only_requests_features_and_frozen_ids():
    import pyarrow as pa
    from alpha_connectome.features import FEATURE_NAMES
    seq = rt.SPEC["seq_ix"][0]
    raw = np.zeros((20000, 112), np.float32)
    steps = np.arange(20000)
    mask = steps >= 99
    hashes = {"x": rt.npy_hash(raw), "mask": rt.npy_hash(mask)}
    requested = []

    class ParquetDouble:
        def read_row_group(self, group, *, columns, use_threads):
            requested.extend(columns)
            assert group == 7 and use_threads is False
            assert "t0" not in columns and "t1" not in columns and "is_scored" not in columns
            values = {"seq_ix": np.full(20000, seq), "step_in_seq": steps, "need_prediction": mask}
            values.update({name: raw[:, j] for j, name in enumerate(FEATURE_NAMES)})
            return pa.table(values)

    reader = object.__new__(rt.DevelopmentReader)
    reader.index, reader.parquet = {seq: 7}, ParquetDouble()
    reader.protocol = {"raw_array_sha256": {str(seq): hashes}}
    with pytest.raises(PermissionError):
        reader.get(-1)
    assert not requested
    np.testing.assert_array_equal(reader.get(seq), raw)
    assert len(requested) == 115


def test_actual_confirm_gate_blocks_even_if_split_file_still_says_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(rt, "EVIDENCE", tmp_path)
    rt.write_json(tmp_path / "P4/confirm_open.json", {"opened": True}, exclusive=True)
    with pytest.raises(PermissionError, match="Confirm is already open"):
        rt.historical_binding()

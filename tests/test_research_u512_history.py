import numpy as np
import pytest

from scripts import research_u512_history as history


def test_history_stage_catalogue_is_explicit_and_complete():
    assert history.STAGES == ("p1", "p2", "p3", "p4", "r4")
    assert set(history.P3_BASE) == {"P3-R1", "P3-LGB", "P3-GRU-S17", "P3-GRU-S19"}
    assert set(history.P4_BASE) == set(history.ablation.RECIPES)
    assert set(history.R4_BASE) == set(history.r4.RECIPES)


def test_blend_clips_components_before_float32_mix():
    left = np.array([[3.0, -3.0], [0.25, 0.5]], dtype=np.float64)
    right = np.array([[-3.0, 3.0], [0.75, -0.5]], dtype=np.float64)
    actual = history.blend(left, right)
    expected = np.array([[0.0, 0.0], [0.5, 0.0]], dtype=np.float32)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == np.float32


def test_p3_derived_variants_are_predeclared_only():
    shape = (3, 2)
    base = {name: np.full(shape, index, dtype=np.float32)
            for index, name in enumerate(history.P3_BASE)}
    result = history.derived("p3", base, {"X0": np.empty((3, 112), np.float32)})
    assert set(result) == set(history.P3_BASE) | {
        "C0-LGB-S17", "C0-LGB-S19", "C0-R1-S17", "C0-R1-S19"
    }


def test_p1_derived_contains_frozen_and_equal_weight_blends():
    base = {name: np.zeros((2, 2), dtype=np.float32)
            for name in history.P1_BASE | history.P1_EXT}
    result = history.derived("p1", base, {"X0": np.empty((2, 112), np.float32)})
    assert {"C0", "C1"} <= set(result)
    assert "W1-R1+W1-GRU-50/50" in result


def test_run_accepts_published_control_schema_and_releases_memmaps_on_failure(tmp_path, monkeypatch):
    class FakeSource:
        ids = [7]

        def sequence(self, seq_ix):
            targets = np.array([
                [-1.0, -0.5], [-0.5, -1.0], [0.5, 1.0], [1.0, 0.5],
            ], dtype=np.float32)
            return np.zeros((4, 112), dtype=np.float32), targets, np.ones(4, dtype=np.bool_)

        def features(self, raw, stage):
            return {"X0": raw}

        def close(self):
            pass

    prediction = np.array([
        [-0.8, -0.4], [-0.4, -0.8], [0.4, 0.8], [0.8, 0.4],
    ], dtype=np.float32)
    config = {
        "membership_sha256": "test-membership",
        "processed_rows": 4,
        "scored_rows": 4,
    }
    control_document = {
        "models": {"control_lgb_gru17": {"metrics": {"wp": 0.4}}},
    }

    monkeypatch.setattr(history, "OUTPUT", tmp_path / "successful")
    monkeypatch.setattr(history, "SEQUENCE_LENGTH", 4)
    monkeypatch.setattr(history, "Source", FakeSource)
    monkeypatch.setattr(history, "validate_freeze", lambda stage: config)
    monkeypatch.setattr(
        history,
        "stage_predictors",
        lambda stage, evidence: ({"candidate": lambda features: prediction}, {}),
    )
    monkeypatch.setattr(history, "parity_check", lambda *args: {})
    monkeypatch.setattr(history, "derived", lambda stage, base, features: base)
    monkeypatch.setattr(history, "read_json", lambda path: control_document)

    result = history.run("p3")
    assert result["models"]["candidate"]["delta_mean_to_control"] == pytest.approx(0.6)
    assert (history.OUTPUT / "p3/result.json").is_file()
    assert not (history.OUTPUT / "p3.tmp").exists()

    class ExpectedFailure(RuntimeError):
        pass

    monkeypatch.setattr(history, "OUTPUT", tmp_path / "failed")
    monkeypatch.setattr(
        history,
        "read_json",
        lambda path: (_ for _ in ()).throw(ExpectedFailure("control read failed")),
    )
    with pytest.raises(ExpectedFailure, match="control read failed"):
        history.run("p3")
    assert not (history.OUTPUT / "p3.tmp").exists()


def test_q_prefix4_parity_uses_x1_features(tmp_path, monkeypatch):
    class FakeSource:
        def sequence(self, seq_ix):
            assert seq_ix == 7
            return np.zeros((4, 112), np.float32), None, None

        def features(self, raw, stage):
            assert stage == "p2"
            return {
                "X0": np.zeros((4, 112), np.float32),
                "X1": np.zeros((4, 448), np.float32),
            }

    expected = np.zeros((4, 2), np.float32)
    saved = tmp_path / "Q-PREFIX4"
    saved.mkdir()
    np.save(saved / "predictions.npy", expected[None])
    observed = {}

    def predictor(values):
        observed["shape"] = values.shape
        if values.shape != (4, 448):
            raise ValueError("Q-PREFIX4 requires X1")
        return expected

    monkeypatch.setattr(
        history,
        "read_json",
        lambda path: {"memberships": {"compare": [7]}},
    )
    result = history.parity_check(
        "p2",
        FakeSource(),
        {"Q-PREFIX4": predictor},
        {"Q-PREFIX4": saved},
    )

    assert observed["shape"] == (4, 448)
    assert result["Q-PREFIX4"]["max_abs"] == 0.0

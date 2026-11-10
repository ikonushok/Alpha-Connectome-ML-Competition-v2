from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome.features import FEATURE_NAMES
from alpha_connectome import research_t01_prediction_only as t01


def test_feature_projection_is_service_plus_112_only():
    columns = t01.feature_columns()
    assert columns[:3] == ("seq_ix", "step_in_seq", "need_prediction")
    assert columns[3:] == FEATURE_NAMES
    assert len(columns) == 115
    assert "t0" not in columns and "t1" not in columns and "is_scored" not in columns


def test_module_has_no_fit_or_score_entrypoint():
    source = Path(t01.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    public = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    assert "fit" not in public
    assert "score" not in public
    assert "select_weights" not in public


def test_mg14_replay_updates_warmup_and_returns_finite_float32():
    class Model:
        def __init__(self):
            self.rows = 0

        def predict(self, point):
            self.rows += 1
            if not point.need_prediction:
                return None
            return np.asarray([point.state[0], point.state[1]], np.float32)

    raw = np.zeros((t01.SEQUENCE_LENGTH, len(FEATURE_NAMES)), np.float32)
    raw[:, 0] = np.arange(t01.SEQUENCE_LENGTH, dtype=np.float32)
    raw[:, 1] = np.float32(1)
    need = np.arange(t01.SEQUENCE_LENGTH) >= t01.WARMUP_STEPS
    model = Model()
    prediction = t01.predict_mg14_sequence(model, raw, 17, need)
    assert model.rows == t01.SEQUENCE_LENGTH
    assert prediction.shape == (t01.SEQUENCE_LENGTH, 2)
    assert prediction.dtype == np.float32
    assert np.all(prediction[:t01.WARMUP_STEPS] == 0)
    assert prediction[t01.WARMUP_STEPS, 0] == t01.WARMUP_STEPS


def test_mg14_replay_rejects_prediction_during_warmup():
    class BadModel:
        def predict(self, point):
            return np.zeros(2, np.float32)

    raw = np.zeros((t01.SEQUENCE_LENGTH, len(FEATURE_NAMES)), np.float32)
    need = np.arange(t01.SEQUENCE_LENGTH) >= t01.WARMUP_STEPS
    with pytest.raises(ValueError, match="warmup"):
        t01.predict_mg14_sequence(BadModel(), raw, 17, need)


def test_authorization_is_exact_and_disjoint():
    memberships, authorization = t01.verify_authorization()
    assert authorization["permission"]["generate_aligned_predictions"] is True
    assert authorization["permission"]["open_target_columns"] is False
    assert not (set(memberships["selection"]["ordered_seq_ix"])
                & set(memberships["evaluation"]["ordered_seq_ix"]))
    assert memberships["membership_binding_sha256"] == t01.EXPECTED_BINDING_SHA


def test_mg14_runtime_binding_rejects_non_digest():
    with pytest.raises(ValueError, match="runtime identity"):
        t01.bind_mg14_runtime(
            image_name="local", image_id="not-a-digest", python_version="3.11",
            numpy_version="2", pyarrow_version="18", platform_string="linux",
            machine="x86_64",
        )

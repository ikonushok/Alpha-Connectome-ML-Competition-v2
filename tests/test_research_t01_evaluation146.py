import numpy as np

from alpha_connectome import research_t01_evaluation146 as task


def test_confirmation_binding_matches_sealed_prediction_manifest():
    memberships = task._read(task.prior.MEMBERSHIPS)
    manifest = task._read(task.prior.PREDICTION_MANIFEST)
    evaluation = memberships["evaluation"]
    assert evaluation["membership_sha256"] == task.EXPECTED_MEMBERSHIP
    assert evaluation["sequence_count"] == task.EXPECTED_COUNT == 146
    assert evaluation["scored_rows"] == task.EXPECTED_ROWS
    assert manifest["predictions"]["evaluation"]["MG14"]["sha256"]
    assert manifest["predictions"]["evaluation"]["A16"]["sha256"]


def test_selected_blend_is_frozen_and_float32():
    selection = task._read(task.prior.SELECTION)
    weights = np.asarray(selection["selected_alpha_mg14"], np.float32)
    assert weights.tolist() == [np.float32(0.8), np.float32(0.9)]
    left = np.array([[3.0, -3.0]], np.float32)
    right = np.array([[0.0, 0.0]], np.float32)
    result = task.prior.blend_predictions(left, right, weights)
    assert result.dtype == np.float32
    assert np.allclose(result, [[1.6, -1.8]])

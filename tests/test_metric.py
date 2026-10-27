import numpy as np
import pytest

from alpha_connectome.metric import GlobalWeightedPearson, global_weighted_pearson


def test_perfect_global_prediction() -> None:
    targets = np.array([[-2, 1], [-1, 2], [1, -2], [2, -1]], dtype=np.float32)
    result = global_weighted_pearson(
        targets, targets.copy(), np.ones(len(targets), dtype=bool)
    )
    assert result["wp_t0"] == pytest.approx(1)
    assert result["wp_t1"] == pytest.approx(1)
    assert result["wp"] == pytest.approx(1)


def test_chunks_are_pooled_globally() -> None:
    targets = np.repeat([[-2], [-1], [1], [2]], 2, axis=1)
    predictions = np.repeat([[1], [2], [-2], [-1]], 2, axis=1)
    metric = GlobalWeightedPearson()
    metric.update(targets[:2], predictions[:2], np.ones(2, dtype=bool))
    metric.update(targets[2:], predictions[2:], np.ones(2, dtype=bool))
    assert metric.result()["wp"] == pytest.approx(-np.sqrt(2 / 3))


def test_combined_mask_excludes_unselected_nonfinite_rows() -> None:
    targets = np.array([[-1, -2], [1, 2], [np.nan, np.nan]], dtype=np.float32)
    predictions = targets.copy()
    result = global_weighted_pearson(
        targets,
        predictions,
        np.array([True, True, False]),
        np.array([True, True, True]),
    )
    assert result["rows"] == 2
    assert result["wp"] == pytest.approx(1)


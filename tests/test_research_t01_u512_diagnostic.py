from __future__ import annotations

import numpy as np

from alpha_connectome import research_t01_u512_diagnostic as task


def test_blend_endpoints_and_dtype():
    mg14 = np.asarray([[2.5, -3], [.25, .5]], np.float32)
    a16 = np.asarray([[-2.5, 3], [-.25, -.5]], np.float32)
    assert np.array_equal(task.blend_predictions(mg14, a16, np.float32(1)),
                          np.clip(mg14, -2, 2))
    assert np.array_equal(task.blend_predictions(mg14, a16, np.float32(0)),
                          np.clip(a16, -2, 2))
    assert task.blend_predictions(mg14, a16, [.25, .75]).dtype == np.float32


def test_selection_is_per_target_and_smaller_alpha_breaks_ties():
    grid = []
    for index, alpha in enumerate(task.ALPHAS):
        grid.append({"alpha_mg14": float(alpha), "metrics": {
            "wp_t0": 1.0 if index in (3, 4) else 0.0,
            "wp_t1": 2.0 if index in (10, 11) else 0.0,
        }})
    weights, metrics = task._selected_weights(grid)
    assert weights == [float(task.ALPHAS[3]), float(task.ALPHAS[10])]
    assert metrics == {"wp_t0": 1.0, "wp_t1": 2.0, "wp": 1.5}


def test_u512_is_explicitly_non_comparable():
    protocol = task._read(task.CANDIDATE_PROTOCOL)
    assert protocol["u512_policy"]["comparable"] is False
    assert protocol["u512_policy"]["mg14_fit8485_overlap_count"] == 418
    assert task.OVERLAP_FIT8485 == 418

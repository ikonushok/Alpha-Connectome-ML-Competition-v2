import numpy as np

from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome.research_residual_ensemble import (
    ALPHAS, SIMPLEX, BlendStats, GridStats, TargetStats, alpha_prediction, convex_prediction,
    _load_grid_checkpoint, _metric_from_sequence_moments, _moments, _save_grid_checkpoint,
    select_alpha, select_simplex,
)


def test_alpha_uses_raw_correction_before_clip():
    baseline = np.array([[1.9, -1.8], [0.2, 0.4]], np.float32)
    correction = np.array([[0.4, -0.5], [0.3, -0.8]], np.float32)
    prediction = alpha_prediction(baseline, correction, [0.5, 1.5])
    expected = np.clip(np.clip(baseline, -2, 2) + np.float32([0.5, 1.5]) * correction,
                       -2, 2).astype(np.float32)
    np.testing.assert_array_equal(prediction, expected)
    assert prediction[0, 0] != np.clip(baseline[0, 0] + correction[0, 0], -2, 2) - baseline[0, 0]


def test_convex_and_sufficient_stats_match_canonical_metric():
    rng = np.random.default_rng(17)
    target = rng.normal(size=(257, 2)).astype(np.float32)
    sources = [rng.normal(size=(257, 2)).astype(np.float32) for _ in range(3)]
    mask = rng.random(257) > .2
    weights = np.array([[.2, .3, .5], [.6, .1, .3]], np.float32)
    prediction = convex_prediction(sources, weights)
    metric = GlobalWeightedPearson(); metric.update(target, prediction, mask)
    result = metric.result()
    for k, name in enumerate(("wp_t0", "wp_t1")):
        stats = BlendStats()
        stats.update(target[:, k], np.column_stack([p[:, k] for p in sources]), mask)
        assert abs(stats.score(weights[k]) - result[name]) < 5e-9


def test_grid_selection_has_stable_ties():
    rng = np.random.default_rng(4)
    target = rng.normal(size=1000).astype(np.float32)
    mask = np.ones(1000, np.bool_)
    base = rng.normal(size=(1000, 2)).astype(np.float32)
    correction = np.zeros_like(base)
    stats = []
    for alpha in ALPHAS:
        one = TargetStats()
        one.update(target, alpha_prediction(base, correction, [alpha, alpha])[:, 0], mask)
        stats.append(one)
    selected, _ = select_alpha(stats)
    assert selected == 0.0
    blend = BlendStats()
    first = rng.normal(size=1000).astype(np.float32)
    second = rng.normal(size=1000).astype(np.float32)
    identical = target.copy()
    blend.update(target, np.column_stack([first, second, identical]), mask)
    weights, _ = select_simplex(blend)
    assert weights == [0.0, 0.0, 1.0]


def test_simplex_search_and_final_inference_have_exact_float32_parity():
    rng = np.random.default_rng(91)
    sources = [rng.normal(size=(173, 2)).astype(np.float32) for _ in range(3)]
    for target in (0, 1):
        from alpha_connectome.research_residual_ensemble import _grid_for_simplex
        search = _grid_for_simplex(np.column_stack([p[:, target] for p in sources]))
        for index, weights in enumerate(SIMPLEX):
            final = convex_prediction(sources, np.asarray([weights, weights], np.float32))[:, target]
            np.testing.assert_array_equal(search[:, index], final)


def test_grid_stats_matches_canonical_target_score():
    rng = np.random.default_rng(7)
    target = rng.normal(size=(311, 2)).astype(np.float32)
    candidates = rng.normal(size=(311, 5)).astype(np.float32)
    mask = rng.random(311) > .1
    stats = GridStats(5); stats.update(target[:, 0], candidates, mask)
    for index in range(5):
        prediction = np.column_stack([candidates[:, index], np.ones(311, np.float32)])
        metric = GlobalWeightedPearson(); metric.update(target, prediction, mask)
        assert abs(stats.scores()[index] - metric.result()["wp_t0"]) < 1e-15


def test_grid_checkpoint_round_trip(tmp_path):
    rng = np.random.default_rng(8)
    stats = GridStats(3)
    stats.update(rng.normal(size=31).astype(np.float32),
                 rng.normal(size=(31, 3)).astype(np.float32),
                 np.ones(31, np.bool_))
    path = tmp_path / "checkpoint.npz"
    _save_grid_checkpoint(path, {"fold": 2}, {"x": stats})
    loaded = _load_grid_checkpoint(path, {"fold": 2}, {"x": 3})["x"]
    np.testing.assert_array_equal(loaded.scores(), stats.scores())
    assert loaded.rows == stats.rows


def test_sequence_moment_merge_matches_streaming_metric():
    rng = np.random.default_rng(9)
    total = GlobalWeightedPearson()
    moments, rows = [], []
    for _ in range(5):
        target = rng.normal(size=(37, 2)).astype(np.float32)
        prediction = rng.normal(size=(37, 2)).astype(np.float32)
        mask = rng.random(37) > .2
        total.update(target, prediction, mask)
        one = GlobalWeightedPearson(); one.update(target, prediction, mask)
        moments.append(_moments(one)); rows.append(one.rows)
    merged = _metric_from_sequence_moments(np.stack(moments), np.asarray(rows))
    assert merged.result() == total.result()

"""Durable causal-feature and Fit-only population-moment contracts."""
import numpy as np

from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome.research import MOMENT_NAMES, PopulationMoments, bootstrap_scores, expanded_features


def test_causal_features_prefix_reset_and_initialization():
    rng = np.random.default_rng(43)
    x = rng.normal(size=(287, 112)).astype(np.float32)
    full = expanded_features(x, "X1")
    np.testing.assert_array_equal(full[0, 112:224], 0)
    np.testing.assert_array_equal(full[0, 224:336], x[0])
    np.testing.assert_array_equal(full[0, 336:], x[0])
    np.testing.assert_array_equal(full[:103], expanded_features(x[:103], "X1"))
    x[103:] += 100
    np.testing.assert_array_equal(full[:103], expanded_features(x, "X1")[:103])
    for block, period in enumerate((16, 128), 2):
        state = x[0].copy()
        alpha = np.float32(2 / (period + 1))
        for row in range(1, 103):
            state = alpha * x[row] + (np.float32(1) - alpha) * state
        np.testing.assert_allclose(full[102, block * 112:(block + 1) * 112], state,
                                   rtol=2e-6, atol=2e-7)


def test_population_scaler_merge_and_constant_feature():
    rng = np.random.default_rng(47)
    x = rng.normal(size=(113, 4)).astype(np.float32)
    x[:, 3] = 7
    moments = PopulationMoments(4)
    for chunk in np.array_split(x, 7):
        moments.update(chunk)
    mean, scale = moments.scaler()
    np.testing.assert_array_equal(mean, x.astype(np.float64).mean(0).astype(np.float32))
    expected = x.astype(np.float64).std(0).astype(np.float32)
    expected[3] = 1
    np.testing.assert_allclose(scale, expected, rtol=1e-7)


def test_bootstrap_merges_moments_instead_of_averaging_correlations():
    rng = np.random.default_rng(39)
    moments, ys, ps = [], [], []
    for size in (17, 61, 83):
        y = rng.normal(size=(size, 2)).astype(np.float32)
        p = y + rng.normal(size=y.shape).astype(np.float32)
        scorer = GlobalWeightedPearson()
        scorer.update(y, p, np.ones(size, dtype=bool))
        moments.append(np.stack([getattr(scorer, name) for name in MOMENT_NAMES]))
        ys.append(y)
        ps.append(p)
    indices = np.array([[2, 0, 2], [1, 0, 2]])
    actual = bootstrap_scores(np.stack(moments), indices)
    for row, selected in enumerate(indices):
        scorer = GlobalWeightedPearson()
        y, p = np.concatenate([ys[i] for i in selected]), np.concatenate([ps[i] for i in selected])
        scorer.update(y, p, np.ones(len(y), dtype=bool))
        expected = scorer.result()
        np.testing.assert_allclose(actual[row], [expected["wp_t0"], expected["wp_t1"]], atol=1e-14)

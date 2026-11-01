"""Small CPU-only reservoir contracts; no real data or shared evidence is read."""

from io import BytesIO

import numpy as np
import pytest

from alpha_connectome.research_reservoir import (
    LINEAR_CONTROL_SPEC,
    SPEC,
    ReservoirModel,
    build_reservoir,
    fit_reservoir,
)


@pytest.fixture(scope="module")
def reservoir():
    return build_reservoir()


def waveform(rows):
    t = np.arange(rows, dtype=np.float32)
    x = np.zeros((rows, 112), dtype=np.float32)
    x[:, 0] = np.sin(t * np.float32(0.19))
    x[:, 7] = np.cos(t * np.float32(0.031))
    x[:, 111] = np.float32(0.25) * (t % 11 - 5)
    x[::97, 52] = 2
    return x


def independent_features(reservoir, x):
    """Direct rowwise equation, independent of chunk projection and sgemv."""
    h = np.zeros(128, dtype=np.float32)
    features = np.empty((len(x), 240), dtype=np.float32)
    features[:, :112] = x
    for row, value in enumerate(x):
        preactivation = reservoir.input_matrix @ value + reservoir.recurrent_matrix @ h
        response = preactivation if reservoir.linear else np.tanh(preactivation)
        h = np.float32(0.8) * h + np.float32(0.2) * response
        features[row, 112:] = h
    return features


def test_fixed_recipe_rng_radius_and_separate_linear_identity(reservoir):
    global_state = np.random.get_state()
    second = build_reservoir()
    after = np.random.get_state()
    assert global_state[0] == after[0]
    np.testing.assert_array_equal(global_state[1], after[1])
    assert global_state[2:] == after[2:]
    rng = np.random.Generator(np.random.PCG64(17))
    expected_input = (rng.uniform(-1, 1, (128, 112)) * 0.1).astype(np.float32)
    recurrent = rng.standard_normal((128, 128))
    recurrent *= 0.9 / np.max(np.abs(np.linalg.eigvals(recurrent)))
    np.testing.assert_array_equal(reservoir.input_matrix, expected_input)
    np.testing.assert_array_equal(reservoir.recurrent_matrix, recurrent.astype(np.float32))
    np.testing.assert_array_equal(second.recurrent_matrix, reservoir.recurrent_matrix)
    assert abs(np.max(np.abs(np.linalg.eigvals(reservoir.recurrent_matrix.astype(np.float64)))) - 0.9) < 2e-7
    assert not reservoir.recurrent_matrix.flags.writeable
    assert reservoir.recurrent_matrix.flags.f_contiguous
    linear = build_reservoir(linear=True)
    np.testing.assert_array_equal(linear.input_matrix, reservoir.input_matrix)
    np.testing.assert_array_equal(linear.recurrent_matrix, reservoir.recurrent_matrix)
    assert reservoir.recipe_id == SPEC["recipe_id"] == "W2-ESN128"
    assert linear.recipe_id == LINEAR_CONTROL_SPEC["recipe_id"] == "W2-LINRES128"
    assert "not_F08" in LINEAR_CONTROL_SPEC["family"]
    # This is a linear stability property, not an echo-state theorem for tanh.
    effective = 0.8 * np.eye(128) + 0.2 * linear.recurrent_matrix.astype(np.float64)
    assert np.max(np.abs(np.linalg.eigvals(effective))) < 1


@pytest.mark.parametrize("linear", [False, True])
def test_all_20000_rows_full_chunk_parity_and_state_ownership(linear):
    reservoir = build_reservoir(linear=linear)
    x = waveform(20_000)
    original = x.copy()
    full, final = reservoir.forward_chunk(x)
    pieces = []
    state = reservoir.initial_state()
    start = 0
    for size in [1, 98, 1, 17, 4096, 255, 8192, 7240, 100]:
        old_state = state.copy()
        stop = min(start + size, len(x))
        part, next_state = reservoir.forward_chunk(x[start:stop], state)
        np.testing.assert_array_equal(state, old_state)
        pieces.append(part)
        state = next_state
        start = stop
    assert start == len(x)
    chunked = np.concatenate(pieces)
    np.testing.assert_allclose(chunked, full, rtol=2e-5, atol=3e-7)
    np.testing.assert_allclose(state, final, rtol=2e-5, atol=3e-7)
    np.testing.assert_array_equal(x, original)
    assert full.shape == (20_000, 240)
    assert full.dtype == final.dtype == np.float32
    assert np.isfinite(full).all()
    if not linear:
        assert np.max(np.abs(full[:, 112:])) <= 1
    bounded = list(reservoir.iter_features(x))
    assert [begin for begin, _ in bounded] == [0, 4096, 8192, 12288, 16384]
    assert max(len(part) for _, part in bounded) <= SPEC["chunk_rows"]
    np.testing.assert_allclose(np.concatenate([part for _, part in bounded]), full,
                               rtol=2e-5, atol=3e-7)


@pytest.mark.parametrize("linear", [False, True])
def test_recurrence_matches_independent_equation_and_future_is_causal(linear):
    reservoir = build_reservoir(linear=linear)
    x = waveform(239) * np.float32(4)
    full, _ = reservoir.forward_chunk(x)
    np.testing.assert_allclose(full, independent_features(reservoir, x), rtol=2e-5, atol=3e-7)
    changed = x.copy()
    changed[121:] += 12
    future, _ = reservoir.forward_chunk(changed)
    np.testing.assert_array_equal(future[:121], full[:121])
    changed = x.copy()
    changed[98] += 3
    warmup, _ = reservoir.forward_chunk(changed)
    assert np.max(np.abs(warmup[99, 112:] - full[99, 112:])) > 1e-3
    changed = x.copy()
    changed[110] += 3
    unscored, _ = reservoir.forward_chunk(changed)
    assert np.max(np.abs(unscored[111, 112:] - full[111, 112:])) > 1e-3


def test_prediction_resets_unclipped_float32_and_numeric_roundtrip(reservoir):
    rng = np.random.default_rng(42)
    coefficients = rng.normal(size=(240, 2)).astype(np.float32)
    intercept = np.array([4, -4], dtype=np.float32)
    model = ReservoirModel(reservoir, coefficients, intercept)
    x = waveform(157)
    predicted = model.predict_sequence(x)
    features, _ = reservoir.forward_chunk(x)
    np.testing.assert_array_equal(predicted, features @ coefficients + intercept)
    model.predict_sequence(waveform(103) * np.float32(3))
    np.testing.assert_array_equal(model.predict_sequence(x), predicted)
    assert not np.allclose(model.predict_sequence(x[99:])[0], predicted[99])
    assert predicted.dtype == np.float32
    assert np.max(np.abs(predicted)) > 2  # Shared scorer performs clipping later.
    assert model.predict_sequence(x[:0]).shape == (0, 2)
    with BytesIO() as memory:
        np.savez(memory, **model.arrays())
        memory.seek(0)
        with np.load(memory, allow_pickle=False) as arrays:
            restored = ReservoirModel.from_arrays(arrays)
    np.testing.assert_array_equal(restored.predict_sequence(x), predicted)
    assert restored.recipe_id == model.recipe_id


class SyntheticStore:
    def __init__(self):
        rng = np.random.default_rng(123)
        self.sequences = []
        for seq_ix, rows in ((100_007, 157), (8, 139)):
            x = rng.normal(size=(rows, 112)).astype(np.float32)
            y = np.column_stack((x[:, 2] + 0.5, 2 * x[:, 3] - 1)).astype(np.float32)
            mask = (np.arange(rows) >= 99) & (np.arange(rows) % 7 != 0)
            y[~mask] = np.nan
            self.sequences.append((seq_ix, x, y, mask))
        y = np.concatenate([y[mask] for _, _, y, mask in self.sequences])
        self.weight_mean = np.abs(np.clip(y, -2, 2).astype(np.float64)).mean(0).astype(np.float32)
        self.iter_calls = 0
        self.ids_override = None

    def ids(self, role):
        assert role == "fit", "No Tune, Compare, Meta or Confirm access"
        return [100_007, 8] if self.ids_override is None else self.ids_override

    def iter_sequences(self, role, representation):
        assert role == "fit" and representation == "X0"
        self.iter_calls += 1
        assert self.iter_calls == 1, "Fit readout must use a single pass"
        yield from self.sequences


@pytest.mark.parametrize("linear", [False, True])
def test_fit_only_weighted_ridge_matches_independent_augmented_least_squares(linear):
    store = SyntheticStore()
    result = fit_reservoir(store, linear=linear)
    assert result.fit_seq_ix == (100_007, 8)
    assert store.iter_calls == 1
    xs, ys = [], []
    for _, x, y, mask in store.sequences:
        features, _ = result.model.reservoir.forward_chunk(x)
        xs.append(features[mask])
        ys.append(y[mask])
    x = np.concatenate(xs).astype(np.float64)
    y = np.clip(np.concatenate(ys), -2, 2).astype(np.float64)
    design = np.column_stack((np.ones(len(x)), x))
    penalty = np.column_stack((np.zeros(240), np.sqrt(0.001) * np.eye(240)))
    for target in range(2):
        weights = np.abs(y[:, target])
        sqrt_w = np.sqrt(weights / weights.sum())
        expected = np.linalg.lstsq(np.vstack((design * sqrt_w[:, None], penalty)),
                                   np.r_[y[:, target] * sqrt_w, np.zeros(240)], rcond=None)[0]
        np.testing.assert_allclose(result.coefficients_float64[:, target], expected[1:],
                                   rtol=2e-9, atol=2e-11)
        np.testing.assert_allclose(result.intercept_float64[target], expected[0],
                                   rtol=2e-9, atol=2e-11)
    assert result.moments.rows == len(x)
    assert result.moments.input_rows == 157 + 139
    np.testing.assert_allclose(result.moments.sum_w, np.abs(y).sum(0), rtol=1e-14)
    np.testing.assert_array_equal(result.model.coefficients, result.coefficients_float64.astype(np.float32))


@pytest.mark.parametrize("problem,match", [
    ("order", "order differs"), ("missing", "complete ordered"),
    ("duplicate", "unique integer"), ("weights", "weights disagree"),
    ("warmup", "warmup"), ("mask", "boolean"), ("targets", "raw targets"),
    ("nan_input", "inputs contain"), ("nan_target", "scored targets"),
])
def test_fit_rejects_bad_membership_masks_weights_and_nonfinite_values(problem, match):
    store = SyntheticStore()
    if problem == "order":
        store.ids_override = [8, 100_007]
    elif problem == "missing":
        store.sequences.pop()
    elif problem == "duplicate":
        store.ids_override = [8, 8]
    elif problem == "weights":
        store.weight_mean *= np.float32(1.1)
    else:
        key, x, y, mask = store.sequences[0]
        if problem == "warmup":
            mask[98] = True
        elif problem == "mask":
            mask = mask.astype(np.int32)
        elif problem == "targets":
            y = y.astype(np.float64)
        elif problem == "nan_input":
            x[0, 0] = np.nan
        elif problem == "nan_target":
            y[99, 0] = np.nan
        store.sequences[0] = (key, x, y, mask)
    with pytest.raises(ValueError, match=match):
        fit_reservoir(store)


def test_invalid_inputs_states_and_empty_state_are_explicit(reservoir):
    x = waveform(5)
    state = np.ones(128, dtype=np.float32)
    empty, copied = reservoir.forward_chunk(x[:0], state)
    assert empty.shape == (0, 240)
    np.testing.assert_array_equal(copied, state)
    assert not np.shares_memory(copied, state)
    with pytest.raises(ValueError, match="scaled float32"):
        reservoir.forward_chunk(x.astype(np.float64))
    with pytest.raises(ValueError, match="state must"):
        reservoir.forward_chunk(x, np.zeros(128, dtype=np.float64))
    with pytest.raises(ValueError, match="state must"):
        reservoir.forward_chunk(x, np.full(128, np.inf, dtype=np.float32))
    with pytest.raises(ValueError, match="scaled float32"):
        reservoir.forward_chunk(x[:, :111])

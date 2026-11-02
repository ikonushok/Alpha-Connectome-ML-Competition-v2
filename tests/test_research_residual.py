import numpy as np
import torch
import pytest

from alpha_connectome.research_residual import (
    LinearResidualGRU, ResidualGRU, corrected_prediction, residual_features, residual_target,
    residual_loss, train_residual_epoch, predict_residual,
    fit_linear_residual, predict_linear_residual,
    linear_residual_features, linear_residual_from_eight, predict_linear_residual_correction,
    train_linear_residual_epoch,
)


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def test_residual_features_hide_route_and_specialist_during_warmup():
    rng = np.random.default_rng(19)
    raw = rng.normal(size=(257, 112)).astype(np.float32)
    global_predictions = rng.normal(size=(257, 2)).astype(np.float32)
    specialist_predictions = rng.normal(size=(257, 2)).astype(np.float32)
    values = residual_features(raw, 2, global_predictions, specialist_predictions)
    assert values.shape == (257, 120)
    np.testing.assert_array_equal(values[:99, 112:116], 0)
    np.testing.assert_array_equal(values[:99, -2:], 0)
    np.testing.assert_array_equal(values[99:, 114], 1)


def test_residual_target_and_correction_use_clipped_global_baseline():
    targets = np.array([[3, -3], [1, -1]], np.float32)
    baseline = np.array([[-3, 3], [0.5, -0.5]], np.float32)
    np.testing.assert_array_equal(residual_target(targets, baseline, 0), [4, 0.5])
    corrected = corrected_prediction(baseline, np.array([4, 0.5], np.float32), 0)
    np.testing.assert_array_equal(corrected[:, 0], [2, 1])


def test_residual_gru_is_chunk_causal_and_heads_are_separate():
    x = torch.from_numpy(np.random.default_rng(23).normal(size=(1, 257, 120)).astype(np.float32))
    r0, r1 = ResidualGRU(0, 17), ResidualGRU(1, 17)
    with torch.inference_mode():
        full, full_state = r0(x)
        first, state = r0(x[:, :99])
        second, state = r0(x[:, 99:], state)
    torch.testing.assert_close(torch.cat((first, second), dim=1), full, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(state, full_state, rtol=2e-5, atol=2e-6)
    assert r0.target_index == 0 and r1.target_index == 1
    assert r0 is not r1


def test_residual_loss_uses_original_weights_and_does_not_clip_residual():
    p = torch.tensor([[[0.5], [1.5], [float("nan")]]], requires_grad=True)
    y = torch.tensor([[[3., 0.], [-1., 0.], [float("nan"), 0.]]])
    g = torch.tensor([[[-3., 0.], [0.25, 0.], [float("nan"), 0.]]])
    mask = torch.tensor([[True, True, False]])
    loss = residual_loss(p, y, g, mask, torch.tensor([.5, 1.]), 0)
    expected = (4 * (.5 - 4) ** 2 + 2 * (1.5 + 1.25) ** 2) / 2
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    np.testing.assert_allclose(p.grad.numpy().reshape(-1), [-14, 5.5, 0])
    assert residual_loss(p, y, g, ~torch.ones_like(mask), [1., 1.], 0) is None


def test_residual_epoch_full_rows_warmup_empty_skip_reset_and_last32():
    from alpha_connectome.research_neural import make_optimizer

    class Probe(torch.nn.Module):
        target_index = 0

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(.1))
            self.calls, self.resets = [], []

        def initial_state(self, batch, device):
            self.resets.append(batch)
            return torch.zeros(batch, 1, 1, device=device)

        def forward_chunk(self, x, state):
            self.calls.append((x.shape[1], state.detach().clone(), state.grad_fn))
            value = state + torch.cumsum(x[:, :, :1], dim=1) * self.weight
            return value, value[:, -1:]

    class Store:
        weight_mean = np.ones(2, np.float32)

        def get(self, seq):
            x = np.zeros((20000, 120), np.float32)
            x[:, 0] = 1
            y = np.full((20000, 2), np.nan, np.float32)
            mask = np.zeros(20000, bool)
            return x, y, mask

    model = Probe()
    optimizer = make_optimizer(model)
    before = model.weight.detach().clone()
    result = train_residual_epoch(Store(), model, optimizer, list(range(9)), device="cpu")
    assert model.resets == [8, 1]
    assert result["rows"] == 180000 and result["optimizer_steps"] == 0
    assert result["empty_chunks"] == 158
    assert model.calls[78][0] == model.calls[-1][0] == 32
    assert model.calls[1][1][0].item() == pytest.approx(25.6)
    assert torch.count_nonzero(model.calls[79][1]) == 0
    assert all(call[2] is None for call in model.calls)
    torch.testing.assert_close(model.weight, before)
    assert not optimizer.state


def test_residual_epoch_cpu_and_offline_prediction_causality():
    from alpha_connectome.research_neural import make_optimizer, state_sha256
    rng = np.random.default_rng(89)
    x = rng.normal(size=(257, 120)).astype(np.float32)
    y = rng.normal(size=(257, 2)).astype(np.float32)
    mask = np.arange(257) >= 99
    y[~mask] = np.nan

    class Store:
        weight_mean = np.ones(2, np.float32)

        def get(self, seq):
            assert seq == 1
            return x, y, mask

    model = ResidualGRU(1, 17)
    before = state_sha256(model)
    result = train_residual_epoch(Store(), model, make_optimizer(model), [1], device="cpu", expected_steps=257)
    assert result["optimizer_steps"] == 2 and state_sha256(model) != before
    expected = predict_residual(model, x)
    np.testing.assert_allclose(predict_residual(model, x, chunk_steps=37), expected, atol=2e-6, rtol=2e-5)
    mutated = x.copy()
    mutated[151:] *= 100
    np.testing.assert_array_equal(predict_residual(model, mutated)[:151], expected[:151])
    np.testing.assert_array_equal(predict_residual(model, x), expected)


def test_linear_control_training_only_scaler_and_original_weighted_solution():
    rng = np.random.default_rng(45)
    x = rng.normal(size=(257, 120)).astype(np.float32)
    x[:, 116:118] = np.clip(x[:, 116:118], -2, 2)
    y = rng.normal(size=(257, 2)).astype(np.float32) * 3
    mask = np.arange(257) >= 99

    class Store:
        def get(self, seq):
            assert seq == 7, "validation must never enter scaler or solver"
            return x, y, mask

    params = fit_linear_residual(Store(), [7], ridge_lambda=.001)
    transformed = (x[:, 112:] - params["mean"]) / params["scale"]
    z = transformed[mask].astype(np.float64)
    for head in (0, 1):
        clipped = np.clip(y[mask, head], -2, 2).astype(np.float64)
        response = clipped - x[mask, 116 + head]
        weight = np.abs(clipped)
        design = np.column_stack([z, np.ones(len(z))])
        gram = design.T @ (weight[:, None] * design)
        gram += np.diag([.001 * weight.sum()] * 8 + [0.])
        expected = np.linalg.solve(gram, design.T @ (weight * response))
        np.testing.assert_allclose(params["coefficients"][:, head], expected[:8], rtol=1e-5, atol=1e-6)
        assert params["intercept"][head] == pytest.approx(expected[-1], abs=1e-6)
    prediction = predict_linear_residual(params, x)
    assert prediction.dtype == np.float32 and np.max(np.abs(prediction)) <= 2


def test_linear_residual_gru_uses_only_standardized_lin_inputs_and_starts_at_lin():
    rng = np.random.default_rng(71)
    values = rng.normal(size=(257, 120)).astype(np.float32)
    values[:, 116:120] = np.clip(values[:, 116:120], -2, 2)
    params = {
        "mean": rng.normal(size=8).astype(np.float32),
        "scale": rng.uniform(.5, 2, size=8).astype(np.float32),
        "coefficients": rng.normal(size=(8, 2)).astype(np.float32) * .05,
        "intercept": rng.normal(size=2).astype(np.float32) * .05,
    }
    features, baseline = linear_residual_features(params, values)
    compact_features, compact_baseline = linear_residual_from_eight(params, values[:, 112:])
    np.testing.assert_array_equal(compact_features, features)
    np.testing.assert_array_equal(compact_baseline, baseline)
    np.testing.assert_allclose(features, (values[:, 112:] - params["mean"]) / params["scale"])

    changed_raw = values.copy()
    changed_raw[:, :112] += 100
    changed_features, changed_baseline = linear_residual_features(params, changed_raw)
    np.testing.assert_array_equal(changed_features, features)
    np.testing.assert_array_equal(changed_baseline, baseline)

    model = LinearResidualGRU(0, 17)
    assert sum(parameter.numel() for parameter in model.parameters()) == 441
    correction = predict_linear_residual_correction(model, params, values, chunk_steps=37)
    np.testing.assert_array_equal(correction, np.zeros(len(values), np.float32))
    np.testing.assert_array_equal(corrected_prediction(baseline, correction, 0), baseline)


def test_linear_residual_epoch_targets_lin_and_preserves_causality():
    from alpha_connectome.research_neural import make_optimizer, state_sha256

    rng = np.random.default_rng(73)
    values = rng.normal(size=(257, 120)).astype(np.float32)
    values[:, 116:120] = np.clip(values[:, 116:120], -2, 2)
    targets = rng.normal(size=(257, 2)).astype(np.float32)
    mask = np.arange(257) >= 99
    params = {
        "mean": np.zeros(8, np.float32),
        "scale": np.ones(8, np.float32),
        "coefficients": np.zeros((8, 2), np.float32),
        "intercept": np.zeros(2, np.float32),
    }

    class Store:
        weight_mean = np.ones(2, np.float32)

        def get(self, seq):
            assert seq == 1
            return values, targets, mask

    model = LinearResidualGRU(1, 17)
    before = state_sha256(model)
    result = train_linear_residual_epoch(
        Store(), model, make_optimizer(model), [1], linear_parameters=params,
        device="cpu", expected_steps=257,
    )
    assert result["optimizer_steps"] == 2 and state_sha256(model) != before
    expected = predict_linear_residual_correction(model, params, values)
    np.testing.assert_allclose(
        predict_linear_residual_correction(model, params, values, chunk_steps=37),
        expected,
        atol=2e-6,
        rtol=2e-5,
    )
    mutated = values.copy()
    mutated[151:, 112:] *= 100
    np.testing.assert_array_equal(
        predict_linear_residual_correction(model, params, mutated)[:151], expected[:151]
    )

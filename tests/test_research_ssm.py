"""Durable synthetic DSSM contracts; no datasets, holdouts or fit artifacts."""

from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alpha_connectome.research_ssm import (
    PARAMETER_COUNT, PARITY_ATOL, PARITY_RTOL, SPEC,
    build_model, check_synthetic_parity, make_predictor,
)


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def inputs(steps=256, batch=2):
    generator = torch.Generator(device="cpu").manual_seed(419)
    return torch.randn(batch, steps, 112, generator=generator, dtype=torch.float32)


def reference(network, x, initial):
    """Independent per-row oracle, including inter-block same-row ordering."""
    states = list(initial.unbind(0))
    predictions = []
    for row in x.unbind(1):
        z = network.input(row)
        for layer, block in enumerate(network.blocks):
            a = 0.95 + 0.049 * torch.sigmoid(block.theta)
            u = torch.tanh(block.drive(z))
            gate = torch.sigmoid(block.gate(z))
            states[layer] = a * states[layer] + (1 - a) * u
            z = z + block.output(gate * states[layer])
        predictions.append(network.head(z))
    return torch.stack(predictions, dim=1), torch.stack(states)


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=PARITY_ATOL, rtol=PARITY_RTOL)


def test_recipe_size_seed_and_rng_isolation():
    before = torch.random.get_rng_state().clone()
    model = build_model()
    assert torch.equal(before, torch.random.get_rng_state())
    assert sum(p.numel() for p in model.parameters()) == PARAMETER_COUNT == 32450
    assert model.context_steps == 0
    assert model.initial_state(8, "cpu").shape == (2, 8, 64)
    assert SPEC["training"]["chunk_steps"] == 256
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.parameters())
    assert all(torch.count_nonzero(p) == 0 for n, p in model.named_parameters() if n.endswith("bias"))
    for left, right in zip(model.parameters(), build_model(seed=17).parameters(), strict=True):
        assert torch.equal(left, right)
    assert not torch.equal(model.input.weight, build_model(seed=19).input.weight)
    expected = .95 + .049 * (torch.arange(64, dtype=torch.float32) + .5) / 64
    for block in model.blocks:
        torch.testing.assert_close(block.decay(), expected, atol=1e-7, rtol=0)


def test_scan_matches_independent_recursion_and_gradients_with_nonzero_state():
    from alpha_connectome.research_neural import weighted_mse

    model = build_model()
    other = deepcopy(model)
    x = inputs().requires_grad_()
    other_x = x.detach().clone().requires_grad_()
    state = (torch.arange(256, dtype=torch.float32).reshape(2, 2, 64) / 256).requires_grad_()
    other_state = state.detach().clone().requires_grad_()
    predicted, final = model.forward_chunk(x, state)
    expected, expected_final = reference(other, other_x, other_state)
    close(predicted, expected)
    close(final, expected_final)
    targets = x.detach()[..., :2] * 3
    mask = torch.ones(x.shape[:2], dtype=torch.bool)
    mask[:, :99] = False
    means = torch.tensor([.8, .9], dtype=torch.float32)
    loss = weighted_mse(predicted, targets, mask, means) + .01 * final.square().sum()
    oracle_loss = weighted_mse(expected, targets, mask, means) + .01 * expected_final.square().sum()
    loss.backward()
    oracle_loss.backward()
    close(x.grad, other_x.grad)
    close(state.grad, other_state.grad)
    for left, right in zip(model.parameters(), other.parameters(), strict=True):
        assert left.grad is not None and torch.isfinite(left.grad).all()
        torch.testing.assert_close(left.grad, right.grad,
                                   atol=SPEC["parity"]["gradient_atol"],
                                   rtol=SPEC["parity"]["gradient_rtol"])
    assert all(block.theta.grad.abs().sum() > 0 for block in model.blocks)


@pytest.mark.parametrize("checkpoint", [False, True], ids=["init", "synthetic_update"])
def test_full_20000_rows_scan_serial_stream_and_reset(checkpoint):
    model = build_model()
    if checkpoint:
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, foreach=False, fused=False)
        prediction, _ = model.forward_chunk(inputs())
        prediction.square().mean().backward()
        optimizer.step()
    result = check_synthetic_parity(model)
    assert result["steps"] == 20000 and result["device"] == "cpu"
    assert result["output_max_abs_error"] < PARITY_ATOL


@pytest.mark.parametrize("length", [1, 99, 256, 257, 611])
def test_arbitrary_chunks_nonzero_state_and_bounded_storage(length):
    model = build_model()
    x = inputs(length)
    initial = model.initial_state(2) + .3
    saved = initial.clone()
    with torch.no_grad():
        full, final = model.forward_chunk(x, initial)
        pieces, state = [], initial
        cuts = sorted({0, *[n for n in (1, 98, 99, 100, 255, 256, 257) if n < length], length})
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            p, state = model.forward_chunk(x[:, lo:hi], state)
            pieces.append(p)
    close(torch.cat(pieces, 1), full)
    close(state, final)
    assert torch.equal(initial, saved)
    assert state.untyped_storage().nbytes() == state.numel() * 4


def test_future_warmup_unscored_rows_and_batch_isolation():
    model = build_model()
    x = inputs(400)
    future = x.clone()
    future[:, 173:] = future[:, 173:] * -3 + 8
    with torch.no_grad():
        original, _ = model.forward_chunk(x)
        changed, _ = model.forward_chunk(future)
        close(original[:, :173], changed[:, :173])
        for batch in range(2):
            solo, _ = model.forward_chunk(x[batch:batch + 1])
            close(solo, original[batch:batch + 1])
        # Ensure carry from masked history can influence an otherwise zero row.
        for name, p in model.named_parameters():
            if name.endswith("weight"):
                p.fill_(.02)
            elif name.endswith("bias"):
                p.zero_()
        baseline = torch.zeros(1, 200, 112, dtype=torch.float32)
        warmup = baseline.clone()
        warmup[:, 98] = 1
        unscored = baseline.clone()
        unscored[:, 150] = 1
        base = model(baseline)
        assert (model(warmup)[:, 99] - base[:, 99]).abs().min() > 1e-5
        assert (model(unscored)[:, 151] - base[:, 151]).abs().min() > 1e-5


def test_decay_limits_stability_and_serial_parity():
    model = build_model()
    with torch.no_grad():
        model.blocks[0].theta.fill_(-100)
        model.blocks[1].theta.fill_(100)
        for block in model.blocks:
            assert torch.all((block.decay() >= .95) & (block.decay() <= .999))
        x = inputs(611) * 10000
        actual, final = model.forward_chunk(x)
        # Keep projection batch sizes identical to isolate recurrence rounding.
        # At this deliberately extreme amplitude, GEMV vs GEMM cancellation
        # alone exceeds our absolute output tolerance near zero. The independent
        # whole-model row oracle is tested at the fixed standard-scale fixture.
        states = list(model.initial_state(2).unbind(0))
        predictions = []
        for start in range(0, x.shape[1], 256):
            z = model.input(x[:, start:start + 256])
            for index, block in enumerate(model.blocks):
                drive = torch.tanh(block.drive(z))
                gate = torch.sigmoid(block.gate(z))
                a = .95 + .049 * torch.sigmoid(block.theta)
                history = []
                for row in drive.unbind(1):
                    states[index] = a * states[index] + (1-a) * row
                    history.append(states[index])
                z = z + block.output(gate * torch.stack(history, 1))
            predictions.append(model.head(z))
        expected, reference_final = torch.cat(predictions, 1), torch.stack(states)
        close(actual, expected)
        close(final, reference_final)
        assert torch.isfinite(actual).all() and final.abs().max() <= 1


def test_common_synthetic_train_epoch_counts_rows_and_skips_empty_chunk():
    from alpha_connectome.research_neural import make_optimizer, train_epoch

    class SyntheticStore:
        weight_mean = np.array([.8, .9], dtype=np.float32)

        def get(self, seq_ix, representation):
            assert representation == "X0" and seq_ix in (31, 77)
            x = np.random.default_rng(seq_ix).normal(size=(600, 112)).astype(np.float32)
            y = x[:, :2].copy()
            mask = np.arange(600) >= 256
            y[~mask] = np.nan
            return x, y, mask

    model = build_model()
    before = model.head.weight.detach().clone()
    result = train_epoch(SyntheticStore(), model, make_optimizer(model), [31, 77],
                         device="cpu", batch_sequences=2, expected_steps=600)
    assert result["rows"] == 1200 and result["scored_rows"] == 688
    assert result["empty_chunks"] == 1 and result["optimizer_steps"] == 2
    assert np.isfinite(result["weighted_mse"])
    assert not torch.equal(before, model.head.weight)


def test_predictor_preserves_mode_accepts_readonly_and_resets():
    model = build_model().train()
    predictor = make_predictor(model, "cpu")
    values = inputs(513, 1)[0].numpy()
    values.flags.writeable = False
    first = predictor(values)
    predictor(np.zeros_like(values))
    np.testing.assert_array_equal(first, predictor(values))
    assert model.training and first.dtype == np.float32 and first.shape == (513, 2)
    assert predictor(values[:0]).shape == (0, 2)


def test_invalid_input_state_dtype_and_autocast_fail():
    model = build_model()
    x = inputs(3)
    with pytest.raises(ValueError, match="112"):
        model.forward_chunk(x[..., :-1])
    with pytest.raises(TypeError, match="float32"):
        model.forward_chunk(x.double())
    with pytest.raises(ValueError, match="shape"):
        model.forward_chunk(x, torch.zeros(2, 3, 64))
    with pytest.raises(ValueError, match="dtype"):
        model.forward_chunk(x, model.initial_state(2).double())
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        with pytest.raises(TypeError, match="autocast"):
            model.forward_chunk(x)
    predictor = make_predictor(model)
    with pytest.raises(TypeError, match="float32"):
        predictor(np.zeros((3, 112), dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        predictor(np.full((3, 112), np.nan, dtype=np.float32))
    with pytest.raises(ValueError, match="device"):
        make_predictor(model, "cuda")
    prediction, state = model.forward_chunk(x[:, :0])
    assert prediction.shape == (2, 0, 2) and not torch.count_nonzero(state)

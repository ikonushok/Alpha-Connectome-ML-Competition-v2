"""Permanent F07 P0 contracts. Synthetic CPU only; no real store or GPU access."""

from itertools import cycle
import json

import pytest
import torch  # Load before any shared module can import PyArrow.
import numpy as np
from torch import nn

from alpha_connectome.research_attention import (
    CONTEXT_STEPS, HEADS, HEAD_DIM, KVState, PARAMETER_COUNT, PARAMETER_NAMES,
    PARITY_ATOL, PARITY_RTOL, SPEC, WINDOW, build_model, make_predictor,
)
from alpha_connectome.research_neural import weighted_mse


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def inputs(steps=611, batch=2):
    generator = torch.Generator(device="cpu").manual_seed(104729)
    return torch.randn(batch, steps, 112, dtype=torch.float32, generator=generator)


@pytest.fixture
def model():
    network = build_model().eval()
    # Nonzero biases/LN scales cover a checkpoint-like state, not just zero init.
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            if name.endswith("bias"):
                parameter.fill_(0.025)
        network.norm1.weight.copy_(torch.linspace(0.8, 1.2, 128))
        network.norm2.weight.copy_(torch.linspace(0.7, 1.3, 128))
    return network


def close(actual, expected):
    torch.testing.assert_close(actual, expected, atol=PARITY_ATOL, rtol=PARITY_RTOL)


def dense_reference(model, x):
    """Independent full T x T masked attention oracle, small synthetic tensors only."""
    z = model.input(x)
    norm = model.norm1(z)
    q, k, v = (layer(norm).reshape(x.shape[0], x.shape[1], 4, 32)
               for layer in (model.query, model.key, model.value))
    score = torch.einsum("bthd,bshd->bhts", q, k) / np.sqrt(32)
    size = x.shape[1]
    allowed = torch.tril(torch.ones(size, size, dtype=torch.bool))
    allowed &= torch.triu(torch.ones(size, size, dtype=torch.bool), diagonal=-255)
    weight = torch.softmax(score.masked_fill(~allowed, -torch.inf), dim=-1)
    attended = torch.einsum("bhts,bshd->bthd", weight, v).reshape(*x.shape[:2], 128)
    hidden = z + model.attention_out(attended)
    hidden = hidden + model.ff_out(torch.relu(model.ff_in(model.norm2(hidden))))
    return model.head(hidden)


def stream(model, x, sizes):
    result, state, start = [], None, 0
    for count in cycle(sizes):
        if start == x.shape[1]:
            break
        stop = min(start + count, x.shape[1])
        original = tuple(value.clone() for value in state) if state is not None else None
        previous_state = state
        output, state = model.forward_stream(x[:, start:stop], state)
        if original is not None:
            for before, after in zip(original, previous_state):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        assert state.keys.shape == (x.shape[0], HEADS, min(stop, 255), HEAD_DIM)
        for value in state:
            assert value.dtype == torch.float32 and value.grad_fn is None
            assert value.untyped_storage().nbytes() == value.numel() * 4
        result.append(output)
        start = stop
    return torch.cat(result, dim=1), state


def test_recipe_and_initialization_are_explicit_reproducible_and_rng_local():
    ambient = torch.random.get_rng_state().clone()
    model = build_model(seed=17)
    assert torch.equal(ambient, torch.random.get_rng_state())
    assert sum(p.numel() for p in model.parameters()) == PARAMETER_COUNT == 114306
    assert tuple(dict(model.named_parameters())) == PARAMETER_NAMES
    assert model.context_steps == 255 and model.receptive_field == 256
    assert model.initial_state(8, "cpu") is None
    assert json.loads(json.dumps(SPEC))["architecture"]["parameter_count"] == PARAMETER_COUNT
    generator = torch.Generator(device="cpu").manual_seed(17)
    for name in SPEC["initialization"]["draw_order"]:
        parameter = dict(model.named_parameters())[name]
        expected = torch.empty_like(parameter)
        if name == "ff_in.weight":
            nn.init.kaiming_uniform_(expected, mode="fan_in", nonlinearity="relu",
                                    generator=generator)
        else:
            nn.init.xavier_uniform_(expected, gain=1, generator=generator)
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        assert parameter.dtype == torch.float32 and parameter.device.type == "cpu"
        if name.endswith("bias"):
            assert torch.count_nonzero(parameter) == 0
    for norm in (model.norm1, model.norm2):
        torch.testing.assert_close(norm.weight, torch.ones(128), rtol=0, atol=0)
        assert norm.normalized_shape == (128,) and norm.eps == 1e-5
    repeat = build_model()
    changed = build_model(seed=19)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, repeat.state_dict()[name], rtol=0, atol=0)
    assert not torch.equal(model.input.weight, changed.input.weight)


def test_full_matches_independent_dense_window_reference(model):
    x = inputs()
    with torch.no_grad():
        actual = model(x)
        close(actual, dense_reference(model, x))
        for i in range(len(x)):
            close(actual[i:i + 1], model(x[i:i + 1]))


@pytest.mark.parametrize("sizes", [(1,), (17,), (256,), (3, 99, 1, 255, 32), (513,)])
def test_kv_matches_full_across_window_and_chunk_boundaries(model, sizes):
    x = inputs()
    with torch.no_grad():
        expected = dense_reference(model, x)
        actual, state = stream(model, x, sizes)
        close(actual, expected)
        # K/V retain actual projected rows, not outputs with hidden older history.
        norm = model.norm1(model.input(x[:, -255:]))
        for layer, cached in ((model.key, state.keys), (model.value, state.values)):
            reference = layer(norm).reshape(len(x), 255, 4, 32).transpose(1, 2)
            close(cached, reference)


def test_recomputed_chunks_match_full_outputs_loss_and_gradients(model):
    x = inputs(521, batch=1)
    y = inputs(521, batch=1)[:, :, :2].contiguous()
    mask = torch.arange(521)[None] >= 99
    mask[:, 103:112] = False
    y[~mask] = torch.nan
    means = torch.tensor([0.75, 1.25], dtype=torch.float32)
    full, state = model.forward_chunk(x)
    assert state is None
    full_loss = weighted_mse(full, y, mask, means)
    full_loss.backward()
    expected_gradients = {name: parameter.grad.clone()
                          for name, parameter in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    outputs = []
    boundaries = [0, 99, 256, 512, 521]
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        left = max(0, start - CONTEXT_STEPS)
        output, _ = model.forward_chunk(x[:, left:stop])
        outputs.append(output[:, start - left:])  # Never repeat context in loss.
    recomputed = torch.cat(outputs, dim=1)
    close(recomputed, full)
    recomputed_loss = weighted_mse(recomputed, y, mask, means)
    close(recomputed_loss, full_loss)
    recomputed_loss.backward()
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter.grad).all()
        close(parameter.grad, expected_gradients[name])
    assert sum(float(p.grad.abs().sum()) for p in model.parameters()) > 0


def test_shared_train_epoch_recomputes_255_rows_after_updates_and_scores_only_new(monkeypatch):
    from alpha_connectome import research_neural as neural

    x = inputs(520).numpy()
    y = x[:, :, :2].copy()
    mask = np.broadcast_to(np.arange(520) >= 99, (2, 520)).copy()
    mask[:, 103:112] = False
    y[~mask] = np.nan

    class SyntheticStore:
        weight_mean = np.array([0.75, 1.25], dtype=np.float32)

        def get(self, seq_ix, representation):
            assert representation == "X0"
            index = [42, 3].index(seq_ix)
            return x[index], y[index], mask[index]

    network = build_model()
    optimizer = neural.make_optimizer(network, config=SPEC["training"])
    calls, losses = [], []
    original_forward, original_loss = network.forward_chunk, neural.weighted_mse

    def record_forward(value, state):
        assert state is None
        calls.append((value.clone(), network.head.weight.detach().clone()))
        return original_forward(value, state)

    def record_loss(prediction, target, scored, means):
        losses.append((prediction.shape, target.clone(), scored.clone()))
        return original_loss(prediction, target, scored, means)

    monkeypatch.setattr(network, "forward_chunk", record_forward)
    monkeypatch.setattr(neural, "weighted_mse", record_loss)
    result = neural.train_epoch(
        SyntheticStore(), network, optimizer, [42, 3], device="cpu",
        batch_sequences=2, chunk_steps=256, expected_steps=520, warmup_steps=99,
    )
    assert result["rows"] == 1040 and result["scored_rows"] == 824
    assert result["optimizer_steps"] == 3 and np.isfinite(result["weighted_mse"])
    for index, (start, stop) in enumerate(((0, 256), (256, 512), (512, 520))):
        left = max(0, start - 255)
        torch.testing.assert_close(calls[index][0], torch.from_numpy(x[:, left:stop]),
                                   rtol=0, atol=0)
        shape, target, scored = losses[index]
        assert shape == (2, stop - start, 2)
        torch.testing.assert_close(target, torch.from_numpy(y[:, start:stop]), equal_nan=True)
        torch.testing.assert_close(scored, torch.from_numpy(mask[:, start:stop]))
        if index:
            assert not torch.equal(calls[index][1], calls[index - 1][1])


def test_future_rows_do_not_change_past_or_other_batch_members(model):
    x = inputs(390)
    changed = x.clone()
    changed[0, 257:] = inputs(133, 1)[0] * 12
    with torch.no_grad():
        original = model(x)
        altered = model(changed)
        close(altered[0, :257], original[0, :257])
        close(altered[1], original[1])
        streamed, _ = stream(model, changed, (99, 1, 256))
        close(streamed[0, :257], original[0, :257])


def test_exact_window_eviction_current_row_and_no_block_reset(model):
    x = inputs(520, 1)
    changed = x.clone()
    changed[:, 0] *= -9
    with torch.no_grad():
        original = model(x)
        altered = model(changed)
        assert (altered[:, 255] - original[:, 255]).abs().max() > 1e-4
        close(altered[:, 256:], original[:, 256:])
        # Row255 MUST affect row256 across an internal query-chunk boundary.
        changed = x.clone()
        changed[:, 255] *= -9
        altered = model(changed)
        assert (altered[:, 256] - original[:, 256]).abs().max() > 1e-4
        close(altered[:, 511:], original[:, 511:])
        # Current input is inside the window and reaches its own output.
        changed = x.clone()
        changed[:, 256] *= -9
        assert (model(changed)[:, 256] - original[:, 256]).abs().max() > 1e-4


def test_warmup_and_unscored_rows_are_retained_and_reset_is_explicit(model):
    x = inputs(390, 1)
    with torch.no_grad():
        full = model(x)
        _, state = model.forward_stream(x[:, :99])
        following, _ = model.forward_stream(x[:, 99:], state)
        close(following, full[:, 99:])
        # Dropping warmup is observably wrong; it is never inferred from a mask.
        reset, _ = model.forward_stream(x[:, 99:])
        assert (reset[:, 0] - following[:, 0]).abs().max() > 1e-4
        close(reset[:, 255:], following[:, 255:])
        changed = x.clone()
        changed[:, :99] *= -9
        altered = model(changed)
        assert (altered[:, 99] - full[:, 99]).abs().max() > 1e-4
        close(altered[:, 354:], full[:, 354:])


def test_predictor_snapshot_reset_readonly_input_and_raw_float32(model):
    model.train()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    predictor = make_predictor(model, "cpu")
    assert model.training
    x = inputs(520, 1)[0].numpy()
    x.setflags(write=False)
    first = predictor(x)
    assert first.shape == (520, 2) and first.dtype == np.float32
    with torch.no_grad():
        expected = model(torch.tensor(x)[None])[0].numpy()
    np.testing.assert_allclose(first, expected, atol=PARITY_ATOL, rtol=PARITY_RTOL)
    predictor(np.zeros((17, 112), np.float32))
    np.testing.assert_array_equal(first, predictor(x))
    output, state = predictor.forward_chunk(x[:99])
    output2, _ = predictor.forward_chunk(x[99:], state)
    np.testing.assert_allclose(np.concatenate([output, output2]), first,
                               atol=PARITY_ATOL, rtol=PARITY_RTOL)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    with torch.no_grad():
        model.head.bias.add_(100)
    np.testing.assert_array_equal(first, predictor(x))  # Frozen checkpoint snapshot.
    raw = make_predictor(model)(x[:1])
    assert (raw > 2).all()  # Clipping belongs to the common evaluator.


def test_empty_inputs_and_invalid_contracts(model):
    empty = torch.empty(2, 0, 112)
    assert model(empty).shape == (2, 0, 2)
    out, state = model.forward_stream(empty)
    assert out.shape == (2, 0, 2) and state.keys.shape == (2, 4, 0, 32)
    assert make_predictor(model)(np.empty((0, 112), np.float32)).shape == (0, 2)
    with pytest.raises(ValueError, match="state=None"):
        model.forward_chunk(inputs(2), state)
    with pytest.raises(TypeError, match="float32"):
        model(inputs(2).double())
    with pytest.raises(ValueError, match="112"):
        model(torch.zeros(1, 2, 111))
    with pytest.raises(ValueError, match="K/V"):
        model.forward_stream(inputs(2), KVState(torch.zeros(2, 4, 256, 32),
                                               torch.zeros(2, 4, 256, 32)))
    with pytest.raises(ValueError, match="match"):
        model.forward_stream(inputs(2), KVState(torch.zeros(2, 4, 1, 32),
                                               torch.zeros(2, 4, 2, 32)))
    with pytest.raises(TypeError, match="autocast"):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            model(inputs(2))
    predictor = make_predictor(model)
    with pytest.raises(TypeError, match="float32"):
        predictor(np.zeros((1, 112), np.float64))
    with pytest.raises(ValueError, match="finite"):
        predictor(np.full((1, 112), np.nan, np.float32))

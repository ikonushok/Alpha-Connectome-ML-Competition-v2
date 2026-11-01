"""Small CPU-only F11 contracts; no datasets, CUDA, Compare or fit admission."""

import json

import numpy as np
import pytest
import torch
from torch import nn

from alpha_connectome.features import FEATURE_NAMES, TARGET_NAMES
from alpha_connectome.research_groups import (
    A_SLICE, GROUP_NAMES, I0_SLICE, I1_SLICE, SPEC, build_model, make_predictor,
)
from alpha_connectome.research_mlp import build_model as build_control


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def sample(batch=2, steps=17):
    return torch.randn(batch, steps, 112, generator=torch.Generator().manual_seed(41))


def test_spec_initialization_parameter_counts_and_rng_isolation():
    # Replay each named RNG draw, including its order and exact gains.
    before = torch.get_rng_state().clone()
    model = build_model()
    assert torch.equal(before, torch.get_rng_state())
    generator = torch.Generator(device="cpu").manual_seed(17)
    for layer in (model.encoder, model.hidden):
        expected = torch.empty_like(layer.weight)
        nn.init.kaiming_uniform_(expected, a=0, mode="fan_in", nonlinearity="relu",
                                generator=generator)
        assert torch.equal(layer.weight, expected)
        assert torch.count_nonzero(layer.bias) == 0
    expected = torch.empty_like(model.head.weight)
    nn.init.xavier_uniform_(expected, gain=1, generator=generator)
    assert torch.equal(model.head.weight, expected)
    assert torch.count_nonzero(model.head.bias) == 0
    assert all(p.dtype == torch.float32 and p.device.type == "cpu" for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == SPEC["parameters"] == 21_186
    control_count = sum(p.numel() for p in build_control().parameters())
    assert control_count == SPEC["control_parameters"] == 31_234
    assert SPEC["parameters"] - control_count == SPEC["parameter_difference"] == -10_048
    assert SPEC["feature_names"] == FEATURE_NAMES and SPEC["target_names"] == TARGET_NAMES
    assert json.loads(json.dumps(SPEC))["recipe_id"] == "F11-GROUPS"
    for name, value in model.state_dict().items():
        assert torch.equal(value, build_model(seed=17).state_dict()[name])
    assert not torch.equal(model.encoder.weight, build_model(seed=18).encoder.weight)


def test_canonical_numeric_order_and_actual_head_concatenation():
    assert sum(GROUP_NAMES, ()) == FEATURE_NAMES
    assert tuple(map(len, GROUP_NAMES)) == (52, 52, 8)
    assert GROUP_NAMES[0][9:12] == ("i0_p9", "i0_p10", "i0_p11")
    assert GROUP_NAMES[0][22] == "i0_v0"
    assert GROUP_NAMES[0][44:49] == ("i0_dp0", "i0_dp1", "i0_dp2", "i0_dp3", "i0_dv0")
    model = build_model()
    x = torch.arange(112, dtype=torch.float32).view(1, 1, 112)
    seen_encoder, seen_head = [], []
    encoder_hook = model.encoder.register_forward_pre_hook(
        lambda _, args: seen_encoder.append(args[0].detach().clone())
    )
    head_hook = model.hidden.register_forward_pre_hook(
        lambda _, args: seen_head.append(args[0].detach().clone())
    )
    try:
        model(x)
    finally:
        encoder_hook.remove()
        head_hook.remove()
    assert len(seen_encoder) == 2 and len(seen_head) == 1
    torch.testing.assert_close(seen_encoder[0], x[..., :52], rtol=0, atol=0)
    torch.testing.assert_close(seen_encoder[1], x[..., 52:104], rtol=0, atol=0)
    expected = torch.cat((torch.relu(model.encoder(x[..., I0_SLICE])),
                          torch.relu(model.encoder(x[..., I1_SLICE])), x[..., A_SLICE]), -1)
    torch.testing.assert_close(seen_head[0], expected, rtol=0, atol=0)


def test_one_encoder_accumulates_both_group_gradients():
    model = build_model()
    x = sample()
    actual_loss = model(x).square().mean()
    actual = torch.autograd.grad(actual_loss, (model.encoder.weight, model.encoder.bias))
    # Independent leaf encodings expose the two branch contributions. The single
    # shared parameter gradient must equal their sum through the ordered head.
    h0 = torch.relu(model.encoder(x[..., I0_SLICE])).detach().requires_grad_()
    h1 = torch.relu(model.encoder(x[..., I1_SLICE])).detach().requires_grad_()
    separate = model.head(torch.relu(model.hidden(torch.cat((h0, h1, x[..., A_SLICE]), -1))))
    upstream = torch.autograd.grad(separate.square().mean(), (h0, h1))
    branch = []
    for block, gradient in zip((I0_SLICE, I1_SLICE), upstream):
        encoded = torch.relu(model.encoder(x[..., block]))
        branch.append(torch.autograd.grad(encoded, (model.encoder.weight, model.encoder.bias), gradient))
    assert all(torch.count_nonzero(part[0]) > 0 for part in branch)
    for index, gradient in enumerate(actual):
        torch.testing.assert_close(gradient, branch[0][index] + branch[1][index])
    assert len([m for m in model.modules() if isinstance(m, nn.Linear)]) == 3
    assert len(model.state_dict()) == 6  # One encoder weight/bias pair, no duplicate branch.


def test_swap_exchanges_embeddings_but_does_not_impose_output_symmetry():
    model = build_model()
    # An explicit asymmetric head gives a deterministic counterexample, without
    # assuming the meaning of either target or relying on random inequality.
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.encoder.weight[0, 0] = 1
        model.hidden.weight[0, 0] = 1
        model.hidden.weight[0, 64] = 2
        model.head.weight[0, 0] = 1
        model.head.weight[1, 0] = -1
    x = torch.zeros(1, 1, 112)
    x[..., 0], x[..., 52] = 1, 3
    swapped = torch.cat((x[..., I1_SLICE], x[..., I0_SLICE], x[..., A_SLICE]), -1)
    torch.testing.assert_close(model.encoder(swapped[..., I0_SLICE]), model.encoder(x[..., I1_SLICE]))
    torch.testing.assert_close(model.encoder(swapped[..., I1_SLICE]), model.encoder(x[..., I0_SLICE]))
    torch.testing.assert_close(model(x), torch.tensor([[[7., -7.]]]))
    torch.testing.assert_close(model(swapped), torch.tensor([[[5., -5.]]]))


def test_chunks_reset_row_independence_and_future_perturbation():
    model = build_model().eval()
    x = sample(2, 513)
    with torch.inference_mode():
        full, state = model.forward_chunk(x, model.initial_state(2, "cpu"))
        assert state is None and model.context_steps == 0
        outputs = []
        for start, stop in ((0, 1), (1, 98), (98, 99), (99, 256), (256, 512), (512, 513)):
            chunk, state = model.forward_chunk(x[:, start:stop], state)
            assert state is None
            outputs.append(chunk)
        torch.testing.assert_close(torch.cat(outputs, 1), full, rtol=2e-5, atol=2e-6)
        changed = x.clone()
        changed[:, 200:] += 100
        torch.testing.assert_close(model(changed)[:, :200], full[:, :200], rtol=0, atol=0)
        changed = x.clone()
        changed[:, :99] -= 100  # Rowwise model intentionally has no warmup memory.
        torch.testing.assert_close(model(changed)[:, 99:], full[:, 99:], rtol=0, atol=0)
        model(sample(3, 5))
        reset, _ = model.forward_chunk(x, model.initial_state(2, "cpu"))
        torch.testing.assert_close(reset, full, rtol=0, atol=0)
        for batch in range(2):
            torch.testing.assert_close(model(x[batch:batch + 1]), full[batch:batch + 1],
                                       rtol=2e-5, atol=2e-6)


def test_predictor_all_20000_rows_tail_reset_no_grad_or_mutation():
    model = build_model().train()
    snapshot = {name: value.clone() for name, value in model.state_dict().items()}
    predictor = make_predictor(model, "cpu")
    x = np.random.default_rng(17).normal(size=(20_000, 112)).astype(np.float32)
    x.flags.writeable = False
    chunk_lengths = []
    hook = model.head.register_forward_hook(lambda _, args, result: chunk_lengths.append(result.shape[1]))
    try:
        prediction = predictor(x)
    finally:
        hook.remove()
    assert chunk_lengths == [256] * 78 + [32]
    assert prediction.shape == (20_000, 2) and prediction.dtype == np.float32
    assert model.training and np.isfinite(prediction).all()
    selected = np.array([0, 98, 99, 255, 256, 19_999])
    with torch.inference_mode():
        reference = model(torch.tensor(x[selected])[None])[0].numpy()
    np.testing.assert_allclose(prediction[selected], reference, rtol=2e-5, atol=2e-6)
    other = np.zeros((17, 112), dtype=np.float32)
    other_first = predictor(other)
    predictor(x[:257])
    np.testing.assert_array_equal(predictor(other), other_first)
    assert predictor(np.empty((0, 112), dtype=np.float32)).shape == (0, 2)
    assert all(p.grad is None for p in model.parameters())
    for name, value in model.state_dict().items():
        assert torch.equal(value, snapshot[name])


def test_shared_predictor_returns_raw_unclipped_outputs():
    model = build_model()
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(torch.tensor([3.0, -4.0]))
    np.testing.assert_array_equal(make_predictor(model, "cpu")(np.zeros((1, 112), np.float32)),
                                  np.array([[3.0, -4.0]], np.float32))


def test_reject_incompatible_inputs_state_and_predictor_device():
    model = build_model()
    with pytest.raises(ValueError, match="temporal state"):
        model.forward_chunk(sample(), torch.zeros(1))
    for x in (torch.zeros(1, 112), torch.zeros(1, 2, 113)):
        with pytest.raises(ValueError, match="shape"):
            model.forward_chunk(x)
    with pytest.raises(ValueError, match="float32"):
        model.forward_chunk(sample().double())
    with pytest.raises(ValueError, match="device"):
        make_predictor(model, "cuda:0")  # Rejected before any CUDA allocation.
    predictor = make_predictor(model, "cpu")
    for x in (np.zeros((3, 112), np.float64), np.zeros((3, 113), np.float32)):
        with pytest.raises(ValueError, match="float32"):
            predictor(x)
    for value in (np.nan, np.inf):
        with pytest.raises(ValueError, match="NaN or Inf"):
            predictor(np.full((3, 112), value, np.float32))
    with torch.no_grad():
        model.head.bias[0] = float("nan")
    with pytest.raises(FloatingPointError, match="NaN or Inf"):
        predictor(np.zeros((3, 112), np.float32))
    assert model.training  # Also restored when invalid model outputs are rejected.


def test_generic_training_api_on_small_synthetic_store():
    from alpha_connectome.research_neural import make_optimizer, train_epoch

    class SyntheticStore:
        def __init__(self):
            self.reads = []
            self.x = sample(2, 103).numpy()
            self.y = np.tile(np.array([0.5, -1.5], np.float32), (103, 1))
            self.mask = np.arange(103) >= 99
            self.weight_mean = np.abs(self.y[self.mask]).mean(axis=0, dtype=np.float32)

        def get(self, seq_ix, representation):
            assert representation == "X0" and seq_ix in (0, 1)
            self.reads.append(seq_ix)
            return self.x[seq_ix], self.y, self.mask

    store = SyntheticStore()
    model = build_model()
    before = {name: p.clone() for name, p in model.named_parameters()}
    result = train_epoch(store, model, make_optimizer(model, SPEC["training"]), [0, 1],
                         device="cpu", batch_sequences=2, chunk_steps=64, expected_steps=103)
    assert store.reads == [0, 1]
    assert result["rows"] == 206 and result["scored_rows"] == 8
    assert result["empty_chunks"] == 1 and result["optimizer_steps"] == 1
    assert np.isfinite(result["weighted_mse"])
    for name, parameter in model.named_parameters():
        assert torch.isfinite(parameter).all()
        assert not torch.equal(parameter, before[name])

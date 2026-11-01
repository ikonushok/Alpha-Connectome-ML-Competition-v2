"""Synthetic W1-TCN contracts; no data reads, optimizer steps or artifacts."""

from itertools import cycle
from pathlib import Path
import tomllib

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from alpha_connectome.research_tcn import build_model, make_predictor


ROOT = Path(__file__).resolve().parents[1]
ATOL = 5e-5
RTOL = 2e-5


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def model():
    network = build_model().eval()
    # Trained biases need not be zero. Per-convolution zero history must remain
    # correct even when evaluating zero raw inputs produces nonzero activations.
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            if name.endswith("bias"):
                parameter.fill_(0.025)
    return network


def inputs(length: int = 611, batch: int = 2) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(117)
    return torch.randn(batch, length, 112, generator=generator, dtype=torch.float32)


def streamed(model, x, sizes):
    chunks = []
    state = None
    start = 0
    for size in cycle(sizes):
        if start == x.shape[1]:
            break
        stop = min(start + size, x.shape[1])
        output, state = model.forward_stream(x[:, start:stop], state)
        chunks.append(output)
        start = stop
    return torch.cat(chunks, dim=1), state


def test_architecture_matches_specified_recipe_dimensions() -> None:
    protocol = tomllib.loads((ROOT / "configs/pilot_wave1.toml").read_text("utf-8"))
    recipe = protocol["recipes"]["W1-TCN"]
    network = build_model()
    assert len(network.blocks) == recipe["blocks"] == 6
    assert network.context_steps == 252
    assert network.receptive_field == recipe["receptive_field"] == 253
    assert network.initial_state() is None
    assert network.initial_state(8, "cpu") is None
    assert sum(p.numel() for p in network.parameters()) == 164802
    for i, (block, dilation) in enumerate(zip(network.blocks, recipe["dilations"])):
        for conv in (block.conv1, block.conv2):
            assert conv.kernel_size == (recipe["kernel_size"],)
            assert conv.dilation == (dilation,)
            assert conv.stride == (1,)
            assert conv.padding == (0,)
            assert conv.out_channels == recipe["channels"] == 64
            assert conv.bias is not None
        assert block.conv1.in_channels == (112 if i == 0 else 64)
        assert block.conv2.in_channels == 64
        assert block.left_context == 2 * dilation
        if i == 0:
            assert block.residual.weight.shape == (64, 112, 1)
        else:
            assert isinstance(block.residual, nn.Identity)
    assert network.head.weight.shape == (2, 64)
    assert all(p.dtype == torch.float32 and p.device.type == "cpu"
               for p in network.parameters())


def test_initialization_uses_recipe_order_and_private_seed() -> None:
    global_rng = torch.random.get_rng_state().clone()
    network = build_model(seed=17)
    assert torch.equal(global_rng, torch.random.get_rng_state())
    # Independently enumerate the protocol's weight order and exact dimensions.
    shapes = [("blocks.0.conv1.weight", (64, 112, 3)),
              ("blocks.0.conv2.weight", (64, 64, 3)),
              ("blocks.0.residual.weight", (64, 112, 1))]
    shapes.extend((f"blocks.{i}.conv{j}.weight", (64, 64, 3))
                  for i in range(1, 6) for j in (1, 2))
    parameters = dict(network.named_parameters())
    generator = torch.Generator(device="cpu").manual_seed(17)
    for name, shape in shapes:
        expected = torch.empty(shape, dtype=torch.float32)
        nn.init.kaiming_uniform_(expected, a=0, mode="fan_in",
                               nonlinearity="relu", generator=generator)
        torch.testing.assert_close(parameters[name], expected, rtol=0, atol=0)
    expected_head = torch.empty((2, 64), dtype=torch.float32)
    nn.init.xavier_uniform_(expected_head, gain=1, generator=generator)
    torch.testing.assert_close(network.head.weight, expected_head, rtol=0, atol=0)
    assert all(torch.count_nonzero(p) == 0 for name, p in parameters.items()
               if name.endswith("bias"))
    # Ambient RNG changes do not change recipe initialization.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9999)
        repeat = build_model(seed=17)
    for name, expected in network.state_dict().items():
        torch.testing.assert_close(repeat.state_dict()[name], expected, rtol=0, atol=0)


@pytest.mark.parametrize("sizes", [(1,), (17,), (256,), (3, 99, 1, 252, 32)])
def test_full_equals_streaming_for_arbitrary_chunk_boundaries(model, sizes) -> None:
    x = inputs()
    with torch.no_grad():
        expected = model(x)
    actual, state = streamed(model, x, sizes)
    torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
    assert not actual.requires_grad
    assert len(state) == 6
    for block, pair in zip(model.blocks, state):
        assert pair[0].shape == (2, block.conv1.in_channels, block.left_context)
        assert pair[1].shape == (2, 64, block.left_context)
        for buffer in pair:
            assert not buffer.requires_grad
            assert buffer.untyped_storage().nbytes() == buffer.numel() * 4


def test_future_changes_do_not_change_prefix(model) -> None:
    x = inputs(length=387)
    changed = x.clone()
    changed[:, 173:] = changed[:, 173:] * -4 + 8
    with torch.no_grad():
        original = model(x)
        altered = model(changed)
    torch.testing.assert_close(original[:, :173], altered[:, :173], rtol=0, atol=0)
    stream_changed, _ = streamed(model, changed, (41, 1, 111))
    torch.testing.assert_close(original[:, :173], stream_changed[:, :173],
                               rtol=RTOL, atol=ATOL)


def test_receptive_field_includes_lag252_and_excludes_lag253() -> None:
    network = build_model().eval()
    # Positive paths make the longest dependency observable through every ReLU.
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            parameter.fill_(0.01 if name.endswith("weight") else 0.001)
        baseline = torch.zeros(1, 254, 112, dtype=torch.float32)
        perturbed = baseline.clone()
        perturbed[:, 0] = 1
        difference = network(perturbed) - network(baseline)
    assert torch.all(difference[:, 252] > 1e-5)
    assert torch.count_nonzero(difference[:, 253:]) == 0


def test_training_context_recomputed_from_real_preceding_inputs(model) -> None:
    x = inputs(length=800)
    pieces = []
    with torch.no_grad():
        expected = model(x)
        for start in range(0, x.shape[1], 256):
            stop = min(start + 256, x.shape[1])
            context_start = max(0, start - model.context_steps)
            output, state = model.forward_chunk(x[:, context_start:stop])
            assert state is None
            pieces.append(output[:, start - context_start:])
    torch.testing.assert_close(torch.cat(pieces, dim=1), expected, rtol=RTOL, atol=ATOL)


def test_training_chunk_has_finite_gradients_without_optimizer_step() -> None:
    network = build_model()
    x = inputs(length=37).requires_grad_()
    prediction, state = network.forward_chunk(x, network.initial_state())
    prediction.square().mean().backward()
    assert state is None
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in network.parameters())


def test_predictor_resets_between_sequences_and_keeps_warmup(model) -> None:
    x = inputs(length=371, batch=1).squeeze(0).numpy()
    predictor = make_predictor(model, device="cpu")
    actual = predictor(x)
    predictor(-x * 3)
    np.testing.assert_array_equal(predictor(x), actual)
    with torch.no_grad():
        expected = model(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)
    assert actual.dtype == np.float32 and actual.shape == (371, 2)
    # Masking belongs to the scorer, never to state updates.
    mask = np.ones(len(x), dtype=bool)
    mask[:99] = False
    mask[109::5] = False
    np.testing.assert_allclose(actual[mask], expected[mask], rtol=RTOL, atol=ATOL)
    without_warmup = predictor(x[99:])
    assert not np.allclose(actual[99:120], without_warmup[:21], rtol=RTOL, atol=ATOL)
    without_unscored = predictor(x[mask])
    assert not np.allclose(actual[mask], without_unscored, rtol=RTOL, atol=ATOL)


def test_stream_state_reset_empty_chunks_and_previous_state_ownership(model) -> None:
    x = inputs(length=73)
    _, state = model.forward_stream(x[:, :41])
    saved = tuple(tuple(b.clone() for b in pair) for pair in state)
    empty, unchanged = model.forward_stream(x[:, :0], state)
    assert empty.shape == (2, 0, 2) and unchanged is state
    continued, _ = model.forward_stream(x[:, 41:], state)
    for old, snapshot in zip(state, saved):
        for buffer, original in zip(old, snapshot):
            torch.testing.assert_close(buffer, original, rtol=0, atol=0)
    reset, _ = model.forward_stream(x[:, 41:], None)
    with torch.no_grad():
        expected_reset = model(x[:, 41:])
    torch.testing.assert_close(reset, expected_reset, rtol=RTOL, atol=ATOL)
    assert not torch.allclose(continued, reset, rtol=RTOL, atol=ATOL)
    assert model.forward_chunk(x[:, :0])[0].shape == (2, 0, 2)
    assert make_predictor(model)(np.empty((0, 112), dtype=np.float32)).shape == (0, 2)


def test_invalid_shape_dtype_state_and_nonfinite_predictor_inputs(model) -> None:
    x = inputs(length=5)
    with pytest.raises(TypeError, match="float32"):
        model(x.double())
    with pytest.raises(ValueError, match="Expected"):
        model(x[:, :, :111])
    with pytest.raises(ValueError, match="state=None"):
        model.forward_chunk(x, ())
    _, state = model.forward_stream(x)
    with pytest.raises(ValueError, match="shape"):
        model.forward_stream(x[:1], state)
    predictor = make_predictor(model)
    with pytest.raises(TypeError, match="float32"):
        predictor(np.zeros((5, 112), dtype=np.float64))
    invalid = np.zeros((5, 112), dtype=np.float32)
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        predictor(invalid)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_full_streaming_parity_float32(model, monkeypatch) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    previous_matmul = torch.backends.cuda.matmul.allow_tf32
    previous_cudnn = torch.backends.cudnn.allow_tf32
    previous_benchmark = torch.backends.cudnn.benchmark
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        model = model.to("cuda")
        x = inputs(length=545).to("cuda")
        with torch.no_grad():
            expected = model(x)
        actual, _ = streamed(model, x, (1, 17, 256, 32))
        torch.testing.assert_close(actual, expected, rtol=RTOL, atol=ATOL)
        predicted = make_predictor(model)(x[0].cpu().numpy())
        np.testing.assert_allclose(predicted, expected[0].cpu().numpy(),
                                   rtol=RTOL, atol=ATOL)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous_matmul
        torch.backends.cudnn.allow_tf32 = previous_cudnn
        torch.backends.cudnn.benchmark = previous_benchmark
        torch.use_deterministic_algorithms(previous_deterministic,
                                           warn_only=previous_warn_only)

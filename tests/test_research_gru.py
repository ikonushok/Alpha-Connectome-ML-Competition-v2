"""Permanent synthetic W1-GRU contracts; no dataset or ResearchStore access."""

import json
import platform

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alpha_connectome.research_gru import (
    DEFAULT_LIBRARY, HIDDEN_SIZE, PARAMETER_COUNT, PARAMETER_NAMES,
    PARITY_ATOL, PARITY_RTOL, NativeGRUPredictor,
    build_model, check_synthetic_parity, make_predictor,
)


@pytest.fixture(scope="module", autouse=True)
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def native_model():
    if platform.system() != "Windows":
        pytest.skip("explicit native backend is MSVC Windows x64")
    if not DEFAULT_LIBRARY.is_file():
        pytest.fail("Build native GRU first: python scripts/build_research_gru.py")
    return build_model()


def test_exact_initialization_order_and_global_rng_isolation():
    before = torch.random.get_rng_state().clone()
    model = build_model()
    assert torch.equal(before, torch.random.get_rng_state())
    assert tuple(dict(model.named_parameters())) == PARAMETER_NAMES
    assert sum(p.numel() for p in model.parameters()) == PARAMETER_COUNT
    generator = torch.Generator(device="cpu").manual_seed(17)
    bound = HIDDEN_SIZE ** -0.5
    for name, parameter in model.named_parameters():
        expected = torch.empty_like(parameter)
        if name.startswith("gru."):
            expected.uniform_(-bound, bound, generator=generator)
        elif name == "head.weight":
            torch.nn.init.xavier_uniform_(expected, gain=1.0, generator=generator)
        else:
            expected.zero_()
        torch.testing.assert_close(parameter, expected, rtol=0, atol=0)
    assert model.context_steps == 0
    assert model.gru.dropout == 0 and not model.gru.bidirectional
    assert not torch.equal(build_model(seed=19).gru.weight_ih_l0, model.gru.weight_ih_l0)


def test_torch_batch_chunks_nonzero_state_gradient_and_empty_chunk():
    model = build_model()
    gen = torch.Generator().manual_seed(31)
    x = torch.randn(3, 577, 112, generator=gen)
    initial = torch.randn(2, 3, 64, generator=gen) * 0.1
    full, final = model.forward_chunk(x, initial)
    pieces, state = [], initial
    for lo, hi in ((0, 99), (99, 256), (256, 512), (512, 577)):
        part, state = model.forward_chunk(x[:, lo:hi], state)
        pieces.append(part)
    torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(state, final, rtol=2e-5, atol=2e-6)
    empty, unchanged = model.forward_chunk(x[:, :0], state)
    assert empty.shape == (3, 0, 2) and unchanged is state
    # Loss on scored rows must still backpropagate through warmup in this chunk.
    warmup = x[:, :101].clone().requires_grad_(True)
    pred, _ = model.forward_chunk(warmup)
    pred[:, 99:].square().mean().backward()
    assert torch.count_nonzero(warmup.grad[:, 98]) > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_shared_trainer_accepts_gru_and_preserves_chunk_contract():
    from alpha_connectome.research_neural import make_optimizer, state_sha256, train_epoch

    rng = np.random.default_rng(109)
    x = rng.normal(size=(288, 112)).astype(np.float32)
    y = rng.normal(size=(288, 2)).astype(np.float32)
    mask = np.arange(288) >= 99
    y[~mask] = np.nan

    class SyntheticStore:
        weight_mean = np.array([0.8, 0.9], np.float32)

        def get(self, seq_ix, representation="X0"):
            assert seq_ix in (13, 91) and representation == "X0"
            return x, y, mask

    model = build_model()
    before = state_sha256(model)
    result = train_epoch(SyntheticStore(), model, make_optimizer(model), [13, 91],
                         device="cpu", expected_steps=288)
    assert result["rows"] == 576 and result["scored_rows"] == 378
    assert result["optimizer_steps"] == 2 and result["empty_chunks"] == 0
    assert state_sha256(model) != before and np.isfinite(result["weighted_mse"])


@pytest.mark.parametrize("checkpoint", [False, True], ids=["initial", "synthetic_checkpoint"])
def test_native_full_20000_steps_init_and_checkpoint(native_model, checkpoint, tmp_path):
    model = native_model
    if checkpoint:
        # One synthetic optimizer update exercises real saved/reloaded weights,
        # not only the generator's initial distribution. This is not a data fit.
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, foreach=False, fused=False)
        gen = torch.Generator().manual_seed(53)
        x = torch.randn(2, 256, 112, generator=gen)
        y = torch.randn(2, 256, 2, generator=gen)
        prediction, _ = model.forward_chunk(x)
        (prediction[:, 99:] - y[:, 99:]).square().mean().backward()
        optimizer.step()
        path = tmp_path / "synthetic_checkpoint.pt"
        torch.save(model.state_dict(), path)
        reloaded = build_model()
        reloaded.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        model = reloaded
    evidence = check_synthetic_parity(model)
    assert evidence["steps"] == 20000
    assert evidence["full_chunk_warmup_reset_causal"] == "pass"
    print(json.dumps({k: v for k, v in evidence.items() if k != "native_build"}))


def test_native_chunks_nonzero_state_warmup_snapshot_reset(native_model):
    model = native_model
    rng = np.random.default_rng(73)
    x = rng.normal(size=(513, 112)).astype(np.float32)
    initial = rng.normal(0, 0.2, (2, 64)).astype(np.float32)
    with torch.inference_mode():
        reference, final = model.forward_chunk(torch.from_numpy(x[None]), torch.from_numpy(initial[:, None]))
    predictor = NativeGRUPredictor(model)
    try:
        preserved = initial.copy()
        full, state = predictor.forward_chunk(x, initial)
        np.testing.assert_array_equal(initial, preserved)
        np.testing.assert_allclose(full, reference[0].numpy(), atol=PARITY_ATOL, rtol=PARITY_RTOL)
        np.testing.assert_allclose(state, final[:, 0].numpy(), atol=PARITY_ATOL, rtol=PARITY_RTOL)
        before, warm = predictor.forward_chunk(x[:99], initial)
        after, carried = predictor.forward_chunk(x[99:], warm)
        np.testing.assert_array_equal(np.concatenate([before, after]), full)
        np.testing.assert_array_equal(carried, state)
        # Skipping warmup produces a detectably different first scored state.
        assert np.max(np.abs(predictor(x[99:])[0] - after[0])) > 1e-4
        original = predictor(x)
        predictor(x * np.float32(4))
        np.testing.assert_array_equal(predictor(x), original)
        # Weight snapshot remains fixed if the training model is later updated.
        with torch.no_grad():
            model.head.bias.add_(1)
        np.testing.assert_array_equal(predictor(x), original)
        empty, carry = predictor.forward_chunk(x[:0], state)
        assert empty.shape == (0, 2)
        np.testing.assert_array_equal(carry, state)
    finally:
        predictor.close()
    with pytest.raises(RuntimeError, match="closed"):
        predictor(x)


def test_native_rejects_dtype_shape_nonfinite_and_bad_state(native_model):
    predictor = NativeGRUPredictor(native_model)
    try:
        for x in (np.zeros((2, 112), np.float64), np.zeros((2, 111), np.float32),
                  np.full((2, 112), np.nan, np.float32)):
            with pytest.raises(ValueError):
                predictor(x)
        x = np.zeros((2, 112), np.float32)
        for state in (np.zeros((2, 1, 64), np.float32), np.zeros((2, 64), np.float64),
                      np.full((2, 64), np.inf, np.float32)):
            with pytest.raises(ValueError):
                predictor.forward_chunk(x, state)
    finally:
        predictor.close()
    with pytest.raises(ValueError, match="float32"):
        NativeGRUPredictor(native_model.double())


def test_factory_gates_and_records_checkpoint_before_inference(native_model, tmp_path, monkeypatch):
    import alpha_connectome.research_gru as module
    monkeypatch.setattr(module, "PARITY_EVIDENCE_DIR", tmp_path / "parity")
    predictor = make_predictor(native_model, device="cpu")
    try:
        path = predictor.provenance["parity_evidence"]
        with open(path, encoding="utf-8") as stream:
            evidence = json.load(stream)
        assert evidence["parameter_sha256"] == predictor.provenance["parameter_sha256"]
        assert evidence["steps"] == 20000
        assert evidence["atol"] == PARITY_ATOL and evidence["rtol"] == PARITY_RTOL
        assert native_model.training
    finally:
        predictor.close()
    monkeypatch.setattr(module, "_check_synthetic_parity",
                        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("parity failed")))
    with pytest.raises(AssertionError, match="parity failed"):
        make_predictor(native_model)

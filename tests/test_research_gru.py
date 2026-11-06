"""Permanent synthetic W1-GRU contracts; no dataset or ResearchStore access."""

import json
import platform

import pytest

torch = pytest.importorskip("torch")

from alpha_connectome.research_gru import DEFAULT_LIBRARY, PARITY_ATOL, PARITY_RTOL, build_model, check_synthetic_parity, make_predictor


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


def test_native_checkpoint_full_20000_steps(native_model, tmp_path):
    model = native_model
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


def test_generic_factory_reuses_identical_evidence(native_model, tmp_path, monkeypatch):
    import alpha_connectome.research_gru as module

    if not module.GENERIC_LIBRARY.is_file():
        pytest.fail("Build native GRU v2 before testing generic evidence reuse")
    monkeypatch.setattr(module, "GENERIC_PARITY_EVIDENCE_DIR", tmp_path / "generic_parity")
    first = module.make_generic_predictor(
        native_model, library=module.GENERIC_LIBRARY, parity_steps=257,
    )
    try:
        evidence_path = first.provenance["parity_evidence"]
        evidence_sha256 = first.provenance["parity_evidence_sha256"]
    finally:
        first.close()
    second = module.make_generic_predictor(
        native_model, library=module.GENERIC_LIBRARY, parity_steps=257,
    )
    try:
        assert second.provenance["parity_evidence"] == evidence_path
        assert second.provenance["parity_evidence_sha256"] == evidence_sha256
    finally:
        second.close()


def test_generic_factory_reuses_passing_evidence_with_measurement_jitter(
        native_model, tmp_path, monkeypatch):
    import alpha_connectome.research_gru as module

    if not module.GENERIC_LIBRARY.is_file():
        pytest.fail("Build native GRU v2 before testing generic evidence reuse")
    monkeypatch.setattr(module, "GENERIC_PARITY_EVIDENCE_DIR", tmp_path / "generic_parity")
    template = {
        "status": "passed",
        "kind": "synthetic_native_v2_parity",
        "shape": [112, 64, 2, 2],
        "steps": 257,
        "atol": module.PARITY_ATOL,
        "rtol": module.PARITY_RTOL,
        "output_max_abs_error": 1.0e-7,
        "state_max_abs_error": 1.0e-7,
        "chunked_output_max_abs_error": 1.0e-7,
        "chunked_state_max_abs_error": 1.0e-7,
        "full_chunk_warmup_reset_causal": "pass",
        "native_seconds": 0.1,
        "reference_device": "cpu",
        "torch_version": module.torch.__version__,
        "numpy_version": module.np.__version__,
        "parameter_sha256": "a" * 64,
        "library_sha256": "b" * 64,
        "python_source_sha256": "c" * 64,
        "native_build": {"library_sha256": "b" * 64},
    }
    measurements = [
        template,
        {
            **template,
            "output_max_abs_error": 1.1e-7,
            "state_max_abs_error": 1.2e-7,
            "chunked_output_max_abs_error": 1.1e-7,
            "chunked_state_max_abs_error": 1.3e-7,
            "native_seconds": 0.2,
        },
    ]
    monkeypatch.setattr(
        module,
        "_check_generic_synthetic_parity",
        lambda *args, **kwargs: measurements.pop(0),
    )

    first = module.make_generic_predictor(
        native_model, library=module.GENERIC_LIBRARY, parity_steps=257,
    )
    try:
        evidence_path = first.provenance["parity_evidence"]
        evidence_sha256 = first.provenance["parity_evidence_sha256"]
    finally:
        first.close()
    second = module.make_generic_predictor(
        native_model, library=module.GENERIC_LIBRARY, parity_steps=257,
    )
    try:
        assert second.provenance["parity_evidence"] == evidence_path
        assert second.provenance["parity_evidence_sha256"] == evidence_sha256
    finally:
        second.close()

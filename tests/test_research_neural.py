"""Synthetic contracts only: no datasets, real fits, Compare or CUDA allocation."""

import json
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch
from torch import nn

from alpha_connectome import research_neural as neural
from alpha_connectome.research_mlp import build_model, make_predictor


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


class SyntheticStore:
    def __init__(self, sequences):
        self.sequences = sequences
        self.weight_mean = np.array([0.75, 1.25], dtype=np.float32)
        self.reads = []

    def get(self, seq_ix, representation="X0"):
        assert representation == "X0"
        self.reads.append(seq_ix)
        return self.sequences[seq_ix]


def sequence(length, value=1.0, warmup=99, *, empty=False):
    x = np.full((length, 112), value, dtype=np.float32)
    y = np.tile(np.array([0.5, -1.5], dtype=np.float32), (length, 1))
    mask = np.arange(length) >= warmup
    if empty:
        mask[:] = False
    y[~mask] = np.nan
    return x, y, mask


class StatefulProbe(nn.Module):
    context_steps = 0

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.1, -0.1]))
        self.calls = []
        self.resets = []

    def initial_state(self, batch, device):
        self.resets.append(batch)
        return torch.zeros(batch, 1, 1, device=device)

    def forward_chunk(self, x, state):
        self.calls.append({
            "shape": tuple(x.shape), "state": state.detach().clone(),
            "state_has_graph": state.grad_fn is not None,
            "grad_enabled": torch.is_grad_enabled(),
        })
        accumulated = state + torch.cumsum(x[:, :, :1], dim=1)
        prediction = accumulated * self.weight
        # The carry contains a parameter-dependent graph before trainer detach.
        return prediction, accumulated[:, -1:] + self.weight.sum()


def test_weighted_loss_uses_fit_means_clips_targets_not_predictions():
    p = torch.tensor([[[4.0, -3.0], [0.5, 0.25], [99.0, 99.0]]], requires_grad=True)
    y = torch.tensor([[[5.0, -4.0], [0.5, -1.0], [float("nan"), float("nan")]]])
    mask = torch.tensor([[True, True, False]])
    mean = torch.tensor([0.75, 1.25])
    loss = neural.weighted_mse(p, y, mask, mean)
    clipped = np.array([[2.0, -2.0], [0.5, -1.0]], np.float32)
    pred = p.detach().numpy()[0, :2]
    expected = np.sum(np.abs(clipped) / mean.numpy() * (pred - clipped) ** 2) / 4
    assert loss.item() == pytest.approx(float(expected), rel=1e-6)
    loss.backward()
    expected_grad = 2 * np.abs(clipped) / mean.numpy() * (pred - clipped) / 4
    np.testing.assert_allclose(p.grad.numpy()[0, :2], expected_grad, rtol=1e-6)
    assert p.grad[0, 0, 0].item() > 0  # output outside clip still receives gradient
    assert torch.equal(p.grad[0, 2], torch.zeros(2))


def test_empty_chunks_advance_state_without_adamw_update_or_decay():
    model = StatefulProbe()
    store = SyntheticStore({1: sequence(300, empty=True)})
    optimizer = neural.make_optimizer(model)
    before = neural.state_sha256(model)
    result = neural.train_epoch(store, model, optimizer, [1], device="cpu", expected_steps=300)
    assert result["optimizer_steps"] == 0 and result["empty_chunks"] == 2
    assert result["rows"] == 300 and result["scored_rows"] == 0
    assert result["weighted_mse"] is None
    assert not optimizer.state
    assert neural.state_sha256(model) == before
    assert model.calls[1]["state"].item() == 256
    assert all(not call["grad_enabled"] for call in model.calls)


def test_full_sequence_batching_warmup_last32_reset_and_detach():
    # Nine sequences exercise a full batch of eight and one unpadded remainder.
    model = StatefulProbe()
    template = sequence(20_000)
    store = SyntheticStore({seq_ix: template for seq_ix in range(9)})
    order = [8, 1, 6, 0, 2, 7, 4, 5, 3]
    result = neural.train_epoch(store, model, neural.make_optimizer(model), order, device="cpu")
    assert store.reads == order
    assert model.resets == [8, 1]
    assert len(model.calls) == 2 * 79
    assert model.calls[78]["shape"] == (8, 32, 112)
    assert model.calls[-1]["shape"] == (1, 32, 112)
    assert result["rows"] == 9 * 20_000
    assert result["scored_rows"] == 9 * (20_000 - 99)
    assert result["optimizer_steps"] == 158
    assert not any(call["state_has_graph"] for call in model.calls)
    assert torch.equal(model.calls[79]["state"], torch.zeros(1, 1, 1))
    assert torch.all(model.calls[1]["state"] == 256)


def test_adamw_groups_and_one_step_match_independent_formula():
    model = build_model()
    optimizer = neural.make_optimizer(model)
    assert optimizer.defaults["betas"] == (0.9, 0.999)
    assert optimizer.defaults["eps"] == 1e-8
    assert optimizer.defaults["lr"] == 0.001
    assert optimizer.defaults["foreach"] is False
    assert optimizer.defaults["fused"] is False
    assert optimizer.defaults["amsgrad"] is False
    originals = {id(p): p.detach().clone() for p in model.parameters()}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            assert (group["weight_decay"] == 0.0001) == (parameter.ndim >= 2)
            parameter.grad = torch.full_like(parameter, 0.25)
    optimizer.step()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            expected = originals[id(parameter)] * (1 - 0.001 * group["weight_decay"])
            expected = expected - 0.001 * 0.25 / (0.25 + 1e-8)
            torch.testing.assert_close(parameter, expected, atol=2e-8, rtol=1e-6)
            assert optimizer.state[parameter]["step"].item() == 1


def test_stable_gradient_clip_handles_finite_float32_norm_overflow():
    parameters = [nn.Parameter(torch.zeros(4)), nn.Parameter(torch.zeros(4))]
    for index, parameter in enumerate(parameters):
        parameter.grad = torch.full_like(parameter, (-1.0 if index else 1.0) * 1e23)
    assert torch.isinf(torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(parameter.grad) for parameter in parameters])
    ))

    norm = neural.clip_grad_norm_stable_(parameters, 1.0, norm_type=2.0)

    assert norm == pytest.approx(8 ** 0.5 * 1e23, rel=1e-7)
    clipped = torch.cat([parameter.grad.double() for parameter in parameters])
    assert torch.linalg.vector_norm(clipped).item() == pytest.approx(1.0, rel=1e-6)


def test_stable_gradient_clip_remains_fail_closed_for_nonfinite_gradient():
    parameter = nn.Parameter(torch.zeros(2))
    parameter.grad = torch.tensor([1.0, float("inf")])
    with pytest.raises(RuntimeError, match="non-finite"):
        neural.clip_grad_norm_stable_([parameter], 1.0, norm_type=2.0)


def test_scaled_gradient_clip_matches_original_unscaled_clipping():
    unscaled = nn.Parameter(torch.zeros(4))
    scaled = nn.Parameter(torch.zeros(4))
    unscaled.grad = torch.tensor([3.0, -4.0, 12.0, -5.0])
    backward_scale = 2.0 ** -16
    scaled.grad = unscaled.grad * backward_scale

    expected_norm = neural.clip_grad_norm_stable_([unscaled], 2.0)
    actual_norm = neural.clip_grad_norm_stable_(
        [scaled], 2.0, gradient_scale=backward_scale,
    )

    assert actual_norm == pytest.approx(expected_norm)
    torch.testing.assert_close(scaled.grad, unscaled.grad)


def test_train_epoch_retries_nonfinite_backward_with_power_of_two_scale(monkeypatch):
    store = SyntheticStore({7: sequence(4, warmup=0)})
    model = build_model()
    optimizer = neural.make_optimizer(model)
    original_clip = neural.clip_grad_norm_stable_
    calls = []

    def fail_first_clip(parameters, max_norm, *, norm_type=2.0, gradient_scale=1.0):
        calls.append(gradient_scale)
        if gradient_scale == 1.0:
            raise RuntimeError("L2 gradient norm is non-finite")
        return original_clip(
            parameters, max_norm, norm_type=norm_type, gradient_scale=gradient_scale,
        )

    monkeypatch.setattr(neural, "clip_grad_norm_stable_", fail_first_clip)
    result = neural.train_epoch(
        store, model, optimizer, [7], device="cpu", batch_sequences=1,
        chunk_steps=4, expected_steps=4, warmup_steps=0,
    )

    assert calls == [1.0, 2.0 ** -16]
    assert result["optimizer_steps"] == 1
    assert result["backward_nonfinite_attempts"] == 1
    assert result["backward_recovered_steps"] == 1
    assert result["minimum_backward_scale"] == 2.0 ** -16
    assert result["backward_scale_counts"][str(2.0 ** -16)] == 1


def test_store_provenance_rejects_scaler_drift_and_open_compare():
    with tempfile.TemporaryDirectory(prefix=".neural-test-", dir=neural.ROOT) as scratch:
        root = Path(scratch).resolve()
        assert root.is_relative_to(neural.ROOT)
        store = SyntheticStore({})
        store.root = root
        memberships = {"fit": [7], "tune": [9]}
        store.ids = lambda role: memberships[role]
        protocol = {"status": "frozen", "run_permission": True, "memberships": memberships}
        (root / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
        np.save(root / "weight_mean.npy", store.weight_mean)
        np.savez(root / "scaler_X0.npz", mean=np.zeros(112, np.float32), scale=np.ones(112, np.float32))
        ready = {"protocol_sha256": neural._sha_file(root / "protocol.json"),
                 "scaler_sha256": {"X0": neural._sha_file(root / "scaler_X0.npz")}}
        (root / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
        binding = neural._store_binding(store)
        assert set(binding["file_sha256"]) == {"protocol.json", "ready.json", "weight_mean.npy", "scaler_X0.npz"}
        with (root / "scaler_X0.npz").open("ab") as stream:
            stream.write(b"changed")
        with pytest.raises(ValueError, match="scaler changed"):
            neural._store_binding(store)
        (root / "compare_open.json").write_text("{}", encoding="utf-8")
        with pytest.raises(PermissionError, match="Compare"):
            neural._store_binding(store)


def test_checkpoint_flow_tune_only_earliest_tie_and_selected_reload(monkeypatch):
    """Exercise orchestration using synthetic CPU stubs, never a real fit."""
    layout = 'child'
    model = build_model()
    store = SyntheticStore({})
    store.ids = lambda role: [1, 2] if role == "fit" else [3] if role == "tune" else pytest.fail("forbidden role")
    monkeypatch.setattr(neural, "configure_runtime", lambda device: {"synthetic_cpu_stub": True})
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 0)
    epoch_calls, evaluations, closed = [], [], []
    expected_selected = {}

    def fake_epoch(store, trained, optimizer, ids, **kwargs):
        epoch_calls.append(list(ids))
        with torch.no_grad():
            trained.head.bias.add_(0.1)
        if len(epoch_calls) == 1:
            expected_selected["sha"] = neural.state_sha256(trained)
        return {"synthetic": True}

    def fake_evaluate(store, role, predict, directory):
        assert role == "tune"
        assert not torch.is_grad_enabled()
        assert predict(np.ones((5, 112), np.float32)).shape == (5, 2)
        evaluations.append(Path(directory).name)
        return {"wp": 0.25, "wp_t0": 0.2, "wp_t1": 0.3, "rows": 5, "undefined_targets": []}

    class SyntheticPredictor:
        provenance = {"kind": "synthetic_predictor"}

        def __init__(self, fixed_model):
            self.predict = make_predictor(fixed_model, "cpu")

        def __call__(self, x):
            return self.predict(x)

        def close(self):
            closed.append(True)

    monkeypatch.setattr(neural, "train_epoch", fake_epoch)
    with tempfile.TemporaryDirectory(prefix=".neural-test-", dir=neural.ROOT) as scratch:
        assert Path(scratch).resolve().is_relative_to(neural.ROOT)
        attempt = Path(scratch) / "W1-MLP"
        attempt.mkdir()
        output = attempt if layout == "direct" else attempt / "fit"
        (attempt / "binding.json").write_text(json.dumps({
            "recipe_id": "W1-MLP", "code_sha256": {
                "src/alpha_connectome/research_neural.py": neural._sha_file(Path(neural.__file__)),
            },
        }), encoding="utf-8")
        selected = neural.train_neural(store, "W1-MLP", model, output,
            SyntheticPredictor, device="cpu", evaluate_callback=fake_evaluate)
        assert selected["epoch"] == 1 and selected["compare_opened"] is False
        assert neural.state_sha256(model) == expected_selected["sha"]
        assert len(epoch_calls) == 3
        assert evaluations == ["tune_epoch_01", "tune_epoch_03"]
        assert closed == [True, True]
        assert selected["predictor_provenance"] == {"kind": "synthetic_predictor"}
        assert (output / "initial.pt").is_file()
        assert (output / "epoch_01.pt").is_file() and (output / "epoch_03.pt").is_file()
        assert not (output / "epoch_02.pt").exists()
        recorded = json.loads((output / "selected.json").read_text())
        assert recorded == selected
        assert len(json.loads((output / "history.json").read_text())) == 3
        events = [json.loads(line)["event"] for line in (output / "ledger.jsonl").read_text().splitlines()]
        assert events[-1] == "completed"
        initial = neural.state_sha256(build_model())
        prefit = json.loads((output / "prefit.json").read_text())
        assert prefit["initial_state_sha256"] == initial
        assert prefit["protocol_path"] == str(neural.PROTOCOL_PATH.resolve())
        assert prefit["protocol_sha256"] == neural._sha_file(neural.PROTOCOL_PATH)

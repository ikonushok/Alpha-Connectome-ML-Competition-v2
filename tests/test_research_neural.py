"""Synthetic contracts only: no datasets, real fits, Compare or CUDA allocation."""

import hashlib
from copy import deepcopy
import inspect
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


class ContextProbe(nn.Module):
    context_steps = 252

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.1, -0.1]))
        self.calls = []

    def initial_state(self):
        raise AssertionError("context model must recompute with state=None")

    def forward_chunk(self, x, state=None):
        assert state is None
        self.calls.append((x[0, :, 0].detach().clone(), self.weight.detach().clone()))
        return x[:, :, :1] * self.weight, None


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


@pytest.mark.parametrize("means", [[0.0, 1.0], [-1.0, 1.0], [1.0, float("nan")]])
def test_zero_or_nonfinite_fit_weight_is_rejected(means):
    with pytest.raises(ValueError, match="finite positive"):
        neural.weighted_mse(torch.zeros(1, 1, 2), torch.ones(1, 1, 2),
                            torch.ones(1, 1, dtype=torch.bool), torch.tensor(means))


def test_nonfinite_scored_target_is_rejected_before_clipping():
    with pytest.raises(FloatingPointError, match="scored"):
        neural.weighted_mse(torch.zeros(1, 1, 2), torch.full((1, 1, 2), float("inf")),
                            torch.ones(1, 1, dtype=torch.bool), torch.ones(2))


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


def test_warmup_is_processed_when_first_chunk_is_entirely_unscored():
    model = StatefulProbe()
    store = SyntheticStore({4: sequence(300)})
    result = neural.train_epoch(store, model, neural.make_optimizer(model), [4],
                                device="cpu", expected_steps=300, chunk_steps=64)
    assert result["empty_chunks"] == 1
    assert result["optimizer_steps"] == 4
    assert model.calls[1]["state"].item() == 64
    assert result["scored_rows"] == 201


def test_tcn_context_is_recomputed_and_only_new_rows_receive_loss():
    model = ContextProbe()
    x, y, mask = sequence(700)
    x[:, 0] = np.arange(700, dtype=np.float32) / 700
    store = SyntheticStore({2: (x, y, mask)})
    result = neural.train_epoch(store, model, neural.make_optimizer(model), [2],
                                device="cpu", expected_steps=700)
    assert [len(call[0]) for call in model.calls] == [256, 508, 440]
    torch.testing.assert_close(model.calls[1][0], torch.from_numpy(x[4:512, 0]))
    torch.testing.assert_close(model.calls[2][0], torch.from_numpy(x[260:700, 0]))
    assert not torch.equal(model.calls[0][1], model.calls[1][1])
    assert not torch.equal(model.calls[1][1], model.calls[2][1])
    assert result["scored_rows"] == 601
    assert result["rows"] == 700 and result["optimizer_steps"] == 3


def test_bad_warmup_mask_fails_before_any_model_forward():
    model = StatefulProbe()
    store = SyntheticStore({1: sequence(300, warmup=0)})
    with pytest.raises(ValueError, match="warmup"):
        neural.train_epoch(store, model, neural.make_optimizer(model), [1], device="cpu", expected_steps=300)
    assert not model.calls


def test_nonfinite_gradient_fails_without_optimizer_step():
    model = StatefulProbe()
    store = SyntheticStore({1: sequence(300)})
    optimizer = neural.make_optimizer(model)
    before = neural.state_sha256(model)
    handle = model.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
    try:
        with pytest.raises(RuntimeError, match="non-finite"):
            neural.train_epoch(store, model, optimizer, [1], device="cpu", expected_steps=300)
    finally:
        handle.remove()
    assert not optimizer.state and neural.state_sha256(model) == before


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


def test_epoch_order_is_sha256_newline_and_independent_of_input_order():
    ids = [124, -2, 17, 9]
    independent = sorted(ids, key=lambda i: (hashlib.sha256(
        ("pilot_wave1_v1/epoch\n17\n2\n" + str(i) + "\n").encode("ascii")
    ).hexdigest(), i))
    assert neural.epoch_order(ids, 2) == independent
    assert neural.epoch_order(list(reversed(ids)), 2) == independent
    with pytest.raises(ValueError, match="unique"):
        neural.epoch_order([1, 1], 1)


def test_mlp_initialization_matches_recipe_and_preserves_global_rng():
    before = torch.get_rng_state().clone()
    model = build_model(seed=17)
    assert torch.equal(before, torch.get_rng_state())
    generator = torch.Generator(device="cpu").manual_seed(17)
    for layer in (model.hidden1, model.hidden2):
        expected = torch.empty_like(layer.weight)
        nn.init.kaiming_uniform_(expected, a=0, mode="fan_in", nonlinearity="relu", generator=generator)
        assert torch.equal(layer.weight, expected)
        assert torch.count_nonzero(layer.bias) == 0
    expected = torch.empty_like(model.head.weight)
    nn.init.xavier_uniform_(expected, gain=1, generator=generator)
    assert torch.equal(model.head.weight, expected)
    assert torch.count_nonzero(model.head.bias) == 0
    assert sum(p.numel() for p in model.parameters()) == 31_234
    assert neural.state_sha256(model) == neural.state_sha256(build_model(seed=17))
    assert neural.state_sha256(model) != neural.state_sha256(build_model(seed=18))


def test_mlp_predictor_is_rowwise_causal_chunk_invariant_and_resets():
    model = build_model()
    model.train()
    predictor = make_predictor(model, "cpu")
    x = np.random.default_rng(17).normal(size=(513, 112)).astype(np.float32)
    full = predictor(x)
    assert model.training  # predictor restores caller's mode
    assert full.shape == (513, 2) and full.dtype == np.float32
    torch_prediction = model(torch.from_numpy(x)[None])[0].detach().numpy()
    np.testing.assert_allclose(full, torch_prediction, rtol=2e-5, atol=2e-6)
    altered = x.copy()
    altered[200:] *= 5
    np.testing.assert_array_equal(predictor(altered)[:200], full[:200])
    np.testing.assert_array_equal(predictor(x), full)
    assert all(parameter.grad is None for parameter in model.parameters())


def test_real_fit_rejects_cpu_without_cuda_probe():
    with pytest.raises(ValueError, match="CUDA"):
        neural.configure_runtime("cpu")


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


@pytest.mark.parametrize("layout", ["direct", "child"])
def test_checkpoint_flow_tune_only_earliest_tie_and_selected_reload(monkeypatch, layout):
    """Exercise orchestration using synthetic CPU stubs, never a real fit."""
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


def _toml_fixture(document):
    """Small test-only encoder for the scalar/list/dict protocol schema."""
    lines = []

    def table(value, path):
        if path:
            lines.append("[" + ".".join(json.dumps(key) for key in path) + "]")
        for key, item in value.items():
            if not isinstance(item, dict):
                lines.append(json.dumps(key) + " = " + json.dumps(item))
        lines.append("")
        for key, item in value.items():
            if isinstance(item, dict):
                table(item, [*path, key])

    table(document, [])
    return "\n".join(lines)


def _write_explicit_fixture(fixture):
    path = fixture["path"]
    payload = (_toml_fixture(fixture["protocol"]) if path.suffix == ".toml"
               else json.dumps(fixture["protocol"], indent=2))
    path.write_text(payload, encoding="utf-8")
    stage = fixture["store"].root
    frozen = {
        "status": "frozen", "run_permission": True,
        "memberships": fixture["memberships"],
        "source_recipe_sha256": neural._sha_file(path),
        "source_manifest_sha256": neural._sha_file(fixture["split"]),
    }
    (stage / "protocol.json").write_text(json.dumps(frozen), encoding="utf-8")
    (stage / "ready.json").write_text(json.dumps({
        "status": "ready", "protocol_sha256": neural._sha_file(stage / "protocol.json"),
        "scaler_sha256": {"X0": neural._sha_file(stage / "scaler_X0.npz")},
    }), encoding="utf-8")


@pytest.fixture
def explicit_protocol():
    # Scratch remains below the actual evidence boundary; no production gate or
    # protocol allowlist is monkeypatched. This fixture never reads real data.
    with tempfile.TemporaryDirectory(prefix=".neural-protocol-test-", dir=neural.EVIDENCE_ROOT) as scratch:
        root = Path(scratch).resolve()
        assert root.is_relative_to(neural.EVIDENCE_ROOT.resolve())
        stage = root / "synthetic_store"
        stage.mkdir()
        model = build_model(seed=17)
        store = SyntheticStore({})
        store.root = stage
        memberships = {"fit": [7, 11], "tune": [33], "compare": [44]}
        store.ids = lambda role: memberships[role] if role in ("fit", "tune") else pytest.fail("forbidden role access")
        np.save(stage / "weight_mean.npy", store.weight_mean)
        np.savez(stage / "scaler_X0.npz", mean=np.zeros(112, np.float32), scale=np.ones(112, np.float32))
        split = root / "memberships.json"
        split.write_text(json.dumps({"active_seq_ix": memberships}), encoding="utf-8")
        recipe_id = "SYNTHETIC-ROW-EXPLICIT"
        protocol = deepcopy(neural.load_protocol())
        protocol["protocol"].update({
            "id": "synthetic-explicit-neural", "status": "frozen", "run_permission": True,
            "split_manifest": str(split), "recipe_order": [recipe_id],
        })
        protocol["recipes"] = {recipe_id: {
            "model_module": type(model).__module__, "model_class": type(model).__qualname__,
            "context_steps": 0, "representation": "X0",
            "model_source_sha256": neural._sha_file(Path(inspect.getfile(type(model)))),
            "initial_state_sha256": neural.state_sha256(model),
        }}
        attempt = stage / recipe_id / "attempt_01"
        attempt.mkdir(parents=True)
        (attempt / "binding.json").write_text(json.dumps({
            "recipe_id": recipe_id, "code_sha256": {
                "src/alpha_connectome/research_neural.py": neural._sha_file(Path(neural.__file__)),
            },
        }), encoding="utf-8")
        fixture = {"path": root / "recipe.json", "split": split, "protocol": protocol,
                   "store": store, "model": model, "recipe_id": recipe_id,
                   "memberships": memberships, "output": attempt / "fit"}
        _write_explicit_fixture(fixture)
        yield fixture


def _call_explicit(fixture, **kwargs):
    return neural.train_neural(
        fixture["store"], fixture["recipe_id"], fixture["model"], fixture["output"],
        lambda model: make_predictor(model, "cpu"), device="cpu",
        evaluate_callback=lambda *args: pytest.fail("unexpected evaluation"),
        protocol_path=fixture["path"], **kwargs,
    )


@pytest.mark.parametrize("suffix", [".json", ".toml"])
@pytest.mark.parametrize("seed,epochs,checkpoints", [(17, 3, [1, 3]), (19, 10, [1, 3, 10])])
def test_explicit_duration_seed_and_actual_protocol_provenance(explicit_protocol, monkeypatch, suffix, seed, epochs, checkpoints):
    fixture = explicit_protocol
    fixture["path"] = fixture["path"].with_suffix(suffix)
    fixture["model"] = build_model(seed=seed)
    protocol = fixture["protocol"]
    protocol["protocol"]["seed"] = seed
    protocol["neural_common"].update({
        "epochs": epochs, "checkpoint_epochs": checkpoints,
        "initialization_rng": f"new CPU torch.Generator with manual_seed({seed}) per recipe",
    })
    protocol["data"]["neural_epoch_order"] = protocol["data"]["neural_epoch_order"].replace("\\n17\\n", f"\\n{seed}\\n")
    protocol["recipes"][fixture["recipe_id"]]["initial_state_sha256"] = neural.state_sha256(fixture["model"])
    _write_explicit_fixture(fixture)
    assert neural.load_protocol(fixture["path"]) == protocol
    calls, evaluated = [], []
    monkeypatch.setattr(neural, "configure_runtime", lambda device: {"synthetic_cpu_stub": True})
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 0)

    def fake_epoch(store, model, optimizer, ids, **kwargs):
        calls.append(list(ids))
        assert kwargs["batch_sequences"] == 8 and kwargs["chunk_steps"] == 256
        assert kwargs["expected_steps"] == 20_000 and kwargs["warmup_steps"] == 99
        assert optimizer.defaults["lr"] == 0.001
        with torch.no_grad():
            model.head.bias.add_(0.01)
        return {"synthetic": True}

    def fake_evaluate(store, role, predictor, directory):
        assert role == "tune"
        assert not torch.is_grad_enabled()
        assert predictor(np.zeros((5, 112), np.float32)).shape == (5, 2)
        evaluated.append(len(calls))
        return {"wp": len(calls) / 100, "undefined_targets": []}

    monkeypatch.setattr(neural, "train_epoch", fake_epoch)
    selected = neural.train_neural(
        fixture["store"], fixture["recipe_id"], fixture["model"], fixture["output"],
        lambda model: make_predictor(model, "cpu"), device="cpu",
        evaluate_callback=fake_evaluate, protocol_path=fixture["path"],
    )
    assert len(calls) == epochs and evaluated == checkpoints
    assert selected["epoch"] == checkpoints[-1]
    assert selected["recipe_id"] == fixture["recipe_id"]
    assert selected["compare_opened"] is False
    assert fixture["store"].reads == []
    assert {p.name for p in fixture["output"].glob("epoch_*.pt")} == {f"epoch_{epoch:02d}.pt" for epoch in checkpoints}
    for epoch, ids in enumerate(calls, 1):
        expected = sorted(fixture["memberships"]["fit"], key=lambda seq_ix: (
            hashlib.sha256(f"pilot_wave1_v1/epoch\n{seed}\n{epoch}\n{seq_ix}\n".encode()).digest(), seq_ix))
        assert ids == expected
    prefit = json.loads((fixture["output"] / "prefit.json").read_text())
    assert prefit["protocol"] == protocol
    assert prefit["protocol_path"] == str(fixture["path"].resolve())
    assert prefit["protocol_sha256"] == neural._sha_file(fixture["path"])
    assert prefit["protocol_sha256"] != neural._sha_file(neural.PROTOCOL_PATH)
    assert prefit["split_manifest_sha256"] == neural._sha_file(fixture["split"])
    assert prefit["initial_state_sha256"] == protocol["recipes"][fixture["recipe_id"]]["initial_state_sha256"]


@pytest.mark.parametrize("field,value,match", [
    (("protocol", "status"), "draft", "frozen"),
    (("protocol", "run_permission"), False, "run_permission"),
    (("protocol", "seed"), None, "seed"),
    (("protocol", "seed"), 18, "seed"),
    (("protocol", "seed"), True, "seed"),
    (("protocol", "split_manifest"), None, "split_manifest"),
    (("neural_common", "epochs"), None, "epochs"),
    (("neural_common", "epochs"), 4, "epochs"),
    (("neural_common", "checkpoint_epochs"), None, "checkpoint_epochs"),
    (("neural_common", "checkpoint_epochs"), [], "checkpoint_epochs"),
    (("neural_common", "checkpoint_epochs"), [3, 1], "checkpoint_epochs"),
    (("neural_common", "checkpoint_epochs"), [1, 1], "checkpoint_epochs"),
    (("neural_common", "checkpoint_epochs"), [1, 4], "checkpoint_epochs"),
    (("neural_common", "checkpoint_epochs"), [True, 3], "checkpoint_epochs"),
    (("neural_common", "learning_rate"), 0.01, "learning_rate"),
    (("neural_common", "mixed_precision"), True, "mixed_precision"),
    (("neural_common", "tf32"), 0, "tf32"),
    (("neural_common", "batch_sequences"), 4, "batch_sequences"),
    (("neural_common", "chunk_steps"), 128, "chunk_steps"),
    (("neural_common", "initialization_rng"), None, "initialization_rng"),
    (("loss", "prediction_clipped_during_gradient"), True, "prediction_clipped"),
    (("loss", "neural"), None, "loss.neural"),
    (("data", "process_all_rows"), False, "process_all_rows"),
    (("data", "sequence_id_as_feature"), True, "sequence_id_as_feature"),
    (("scaler", "refit_on_tune_or_compare"), True, "refit_on_tune"),
    (("evaluation", "selection_part"), "compare", "selection_part"),
])
def test_incomplete_or_changed_explicit_contract_fails_before_runtime(explicit_protocol, monkeypatch, field, value, match):
    fixture = explicit_protocol
    target = fixture["protocol"][field[0]]
    if value is None:
        del target[field[1]]
    else:
        target[field[1]] = value
    _write_explicit_fixture(fixture)
    monkeypatch.setattr(neural, "configure_runtime", lambda *args: pytest.fail("must reject before CUDA"))
    with pytest.raises(ValueError, match=match):
        _call_explicit(fixture)
    assert not fixture["output"].exists()


@pytest.mark.parametrize("field,value", [
    ("model_module", "alpha_connectome.research_gru"),
    ("model_class", "AnotherModel"),
    ("representation", "X1"),
    ("context_steps", 252),
    ("context_steps", True),
    ("model_source_sha256", "0" * 64),
    ("initial_state_sha256", "0" * 64),
    ("model_module", None),
    ("initial_state_sha256", None),
])
def test_new_recipe_requires_matching_explicit_model_spec(explicit_protocol, field, value):
    fixture = explicit_protocol
    spec = fixture["protocol"]["recipes"][fixture["recipe_id"]]
    if value is None:
        del spec[field]
    else:
        spec[field] = value
    _write_explicit_fixture(fixture)
    with pytest.raises(ValueError):
        _call_explicit(fixture)
    assert not fixture["output"].exists()


def test_new_id_is_never_aliased_to_w1_or_admitted_without_spec(explicit_protocol):
    fixture = explicit_protocol
    with pytest.raises(ValueError, match="unsupported P1"):
        neural.train_neural(fixture["store"], fixture["recipe_id"], fixture["model"], fixture["output"], lambda model: None)
    fixture["protocol"]["recipes"] = {}
    _write_explicit_fixture(fixture)
    with pytest.raises(ValueError, match="complete recipes entry"):
        _call_explicit(fixture)


def test_explicit_protocol_boundary_and_existing_split_are_required(explicit_protocol):
    fixture = explicit_protocol
    with pytest.raises(ValueError, match="absolute"):
        neural.load_protocol(str(fixture["path"].relative_to(neural.ROOT)))
    with pytest.raises(ValueError, match="inside research evidence"):
        neural.load_protocol(neural.PROTOCOL_PATH.resolve())
    fixture["protocol"]["protocol"]["split_manifest"] = str(fixture["split"].with_name("missing.json"))
    _write_explicit_fixture(fixture)
    with pytest.raises(ValueError, match="split_manifest must exist"):
        _call_explicit(fixture)


@pytest.mark.parametrize("field", ["source_recipe_sha256", "source_manifest_sha256"])
def test_explicit_store_must_bind_actual_recipe_and_split(explicit_protocol, field):
    fixture = explicit_protocol
    stage = fixture["store"].root
    frozen = json.loads((stage / "protocol.json").read_text())
    frozen[field] = "0" * 64
    (stage / "protocol.json").write_text(json.dumps(frozen), encoding="utf-8")
    ready = json.loads((stage / "ready.json").read_text())
    ready["protocol_sha256"] = neural._sha_file(stage / "protocol.json")
    (stage / "ready.json").write_text(json.dumps(ready), encoding="utf-8")
    with pytest.raises(ValueError, match="not bound to the explicit"):
        _call_explicit(fixture)


def test_explicit_store_keeps_compare_barrier_and_its_own_output_root(explicit_protocol):
    fixture = explicit_protocol
    own_output = fixture["output"]
    fixture["output"] = fixture["store"].root.parent / "outside_store"
    with pytest.raises(ValueError, match="own store root"):
        _call_explicit(fixture)
    fixture["output"] = own_output
    (fixture["store"].root / "compare_open.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError, match="Compare"):
        _call_explicit(fixture)
    assert not own_output.exists()


def test_explicit_split_rejects_overlap_and_store_membership_mismatch(explicit_protocol):
    fixture = explicit_protocol
    manifest = json.loads(fixture["split"].read_text())
    manifest["active_seq_ix"]["compare"] = [7]
    fixture["split"].write_text(json.dumps(manifest), encoding="utf-8")
    _write_explicit_fixture(fixture)
    with pytest.raises(ValueError, match="disjoint"):
        _call_explicit(fixture)
    manifest["active_seq_ix"]["compare"] = [44]
    manifest["active_seq_ix"]["fit"] = [7, 12]
    fixture["split"].write_text(json.dumps(manifest), encoding="utf-8")
    _write_explicit_fixture(fixture)
    with pytest.raises(ValueError, match="differs from the store"):
        _call_explicit(fixture)


def test_protocol_mutation_after_read_does_not_get_a_misleading_prefit_sha(explicit_protocol, monkeypatch):
    fixture = explicit_protocol

    def mutate_after_read(device):
        with fixture["path"].open("a", encoding="utf-8") as stream:
            stream.write("\n")
        return {"synthetic_cpu_stub": True}

    monkeypatch.setattr(neural, "configure_runtime", mutate_after_read)
    with pytest.raises(ValueError, match="protocol or split changed"):
        _call_explicit(fixture)
    assert not (fixture["output"] / "prefit.json").exists()
    assert not (fixture["output"] / "initial.pt").exists()

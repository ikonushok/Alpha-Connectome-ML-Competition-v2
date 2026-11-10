from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json

import numpy as np
import pytest
import torch
from torch import nn

from alpha_connectome import research_x1_specialists as x1
from alpha_connectome.research_parallel import _digest
from alpha_connectome.research_neural import make_optimizer, train_epoch
from alpha_connectome.research_x1_specialists import (
    HIDDEN_SIZE,
    INPUT_SIZE,
    NUM_LAYERS,
    X1GRU,
    X1SequenceView,
    base_training_ids,
    fit_x1_scaler,
    generate_noe_predictions,
    inspect_candidate,
    routed_x1_specialist_predictions,
    s4_loss_mask,
    s4_phase,
)


def _complete_sequence(value=0.0):
    raw = np.full((20_000, 112), value, np.float32)
    target = np.ones((20_000, 2), np.float32)
    mask = np.arange(20_000) >= 99
    return raw, target, mask


def test_s4_phase_and_exact_coverage():
    assert [s4_phase(value) for value in (0, 1, 17, 123456789)] == [1, 2, 0, 2]
    mask = np.arange(20_000) >= 99
    selected = s4_loss_mask(17, mask)
    assert selected.dtype == np.bool_
    assert not selected[:99].any()
    assert int(selected.sum()) == 4976
    assert np.array_equal(np.flatnonzero(selected)[:4], np.array([99, 103, 107, 111]))
    digest = hashlib.sha256(np.packbits(selected).tobytes()).hexdigest()
    assert digest == "1c8860da7e49f4aaa324f1878608df6a3b77f7518e53ca833c822ee5514c7383"


def test_x1_gru_initialization_and_shapes_are_exact_and_deterministic():
    first, second = X1GRU(17), X1GRU(17)
    assert first.gru.input_size == INPUT_SIZE == 448
    assert first.gru.hidden_size == HIDDEN_SIZE == 64
    assert first.gru.num_layers == NUM_LAYERS == 2
    assert first.head.in_features == 64 and first.head.out_features == 2
    assert all(torch.equal(first.state_dict()[name], second.state_dict()[name])
               for name in first.state_dict())
    x = torch.zeros(2, 3, INPUT_SIZE, dtype=torch.float32)
    prediction, state = first.forward_chunk(x)
    assert prediction.shape == (2, 3, 2)
    assert state.shape == (2, 2, 64)
    assert prediction.dtype == state.dtype == torch.float32


def test_base_native_parity_uses_cpu_reference_after_cuda_fit(tmp_path, monkeypatch):
    from alpha_connectome import research_gru

    evidence = tmp_path / "evidence"
    scaler_root = evidence / "shared_scaler"
    scaler_root.mkdir(parents=True)
    (scaler_root / "complete.json").write_text("{}\n", encoding="utf-8")
    base = [10, 11, 12, 13]
    candidate = {
        "memberships": {"base": base},
        "labels": {"10": 0, "11": 1, "12": 2, "13": 3},
    }
    binding = {
        "base_membership_sha256": x1.canonical_hash(base),
        "feature_engine_sha256": x1.file_hash(
            x1.ROOT / "src/alpha_connectome/research.py"
        ),
    }

    class FakeWeight:
        device = torch.device("cuda")

    class FakeHead:
        weight = FakeWeight()

    class FakeCudaModel:
        head = FakeHead()

        def cpu(self):
            result = FakeCudaModel()
            result.head = FakeHead()
            result.head.weight = FakeWeight()
            result.head.weight.device = torch.device("cpu")
            return result

    class Lease:
        check = staticmethod(lambda: None)

        @staticmethod
        def health_snapshot():
            return {}

    def fake_fit(*args, native_parity, **kwargs):
        assert kwargs["device"] == "cuda"
        assert native_parity(FakeCudaModel())["status"] == "passed"

    def parity(model, **kwargs):
        assert model.head.weight.device.type == "cpu"
        return {"status": "passed"}

    monkeypatch.setattr(x1, "EVIDENCE", evidence)
    monkeypatch.setattr(
        x1, "_completed_stage",
        lambda stage: {"status": "complete"} if stage == "preparation" else None,
    )
    monkeypatch.setattr(
        x1, "load_shared_x1_scaler",
        lambda *args, **kwargs: (
            (np.zeros(448, np.float32), np.ones(448, np.float32)),
            np.ones(2, np.float32), binding,
        ),
    )
    monkeypatch.setattr(x1, "X1SequenceView", lambda *args, **kwargs: object())
    monkeypatch.setattr(x1, "fit_or_load_base_model", fake_fit)
    monkeypatch.setattr(x1, "_write_stage_marker", lambda *args, **kwargs: kwargs)
    monkeypatch.setattr(research_gru, "check_generic_synthetic_parity", parity)

    result = x1._stage_base(candidate, object(), Lease(), recipe="A09")
    assert result["model_count"] == 5


def test_residual_config_translates_frozen_optimizer_schema():
    config = x1.load_config()
    neural = config["neural"]
    assert x1._residual_config(config) == {
        "neural_training": {
            "learning_rate": neural["learning_rate"],
            "betas": neural["betas"],
            "epsilon": neural["epsilon"],
            "weight_decay": neural["weight_decay_ndim_ge_2"],
            "amsgrad": neural["amsgrad"],
            "foreach": neural["foreach"],
            "fused": neural["fused"],
        },
        "linear_control": {
            "ridge_lambda": float(config["residual"]["ridge_lambda"]),
        },
    }


def test_base_memberships_keep_order_and_labels_are_training_metadata_only():
    base = [8, 3, 5, 1]
    labels = {"8": 2, "3": 0, "5": 2, "1": 3}
    assert base_training_ids(base, labels, "G") == base
    assert base_training_ids(base, labels, "E1") == [3]
    assert base_training_ids(base, labels, "E3") == [8, 5]
    with pytest.raises(ValueError, match="empty specialist"):
        base_training_ids(base, labels, "E2")


def test_shared_all_row_x1_scaler_but_recipe_specific_weight_means():
    sequences = {7: _complete_sequence(0.0)}
    scaler, weights, rows = fit_x1_scaler(sequences.__getitem__, [7])
    mean, scale = scaler
    assert mean.shape == scale.shape == (448,)
    assert mean.dtype == scale.dtype == np.float32
    assert np.array_equal(mean, np.zeros(448, np.float32))
    assert np.array_equal(scale, np.ones(448, np.float32))
    assert rows == {"A09": 19901, "A09S": int(s4_loss_mask(7, sequences[7][2]).sum())}
    assert np.array_equal(weights["A09"], np.ones(2, np.float32))
    assert np.array_equal(weights["A09S"], np.ones(2, np.float32))


class _CountingModel(nn.Module):
    context_steps = 0
    input_size = 448
    representation = "X1"

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(2, dtype=torch.float32))
        self.steps_seen = 0

    def initial_state(self, batch, device=None):
        return torch.zeros(1, batch, 1, dtype=torch.float32, device=device)

    def forward_chunk(self, x, state=None):
        self.steps_seen += x.shape[1]
        prediction = self.bias.view(1, 1, 2).expand(x.shape[0], x.shape[1], 2)
        return prediction, state


def test_a09s_masks_loss_only_and_train_epoch_advances_all_rows():
    sequences = {17: _complete_sequence(0.0)}
    view = X1SequenceView(
        sequences.__getitem__, [17],
        (np.zeros(448, np.float32), np.ones(448, np.float32)),
        np.ones(2, np.float32), recipe="A09S", supervised=True,
    )
    model = _CountingModel()
    optimizer = make_optimizer(model)
    result = train_epoch(
        view, model, optimizer, [17], device="cpu", batch_sequences=1,
        chunk_steps=256, expected_steps=20_000, warmup_steps=99,
        representation="X1",
    )
    assert model.steps_seen == 20_000
    assert result["rows"] == 20_000
    assert result["scored_rows"] == 4976
    assert result["optimizer_steps"] == 79
    assert result["empty_chunks"] == 0


def test_static_candidate_binds_clean_split_and_u512_without_data_read():
    candidate = inspect_candidate()
    assert candidate["training_u512_overlap"] == 0
    assert candidate["data_opened"] is False
    assert candidate["pending_policy_status"] == "matching_non_executable_draft"
    assert candidate["config"]["sources"]["membership_sha256"] == (
        "e1d32a7b8c87ec6ec4f7afb78ec0ec63c862a40edd2639df669ef5996081c7f8"
    )
    assert candidate["comparison"]["membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    )
    assert candidate["policy_status"] in {"missing", "incompatible", "registered"}
    assert candidate["native_status"] in {"missing_x1_abi", "x1_abi_declared"}


def test_common_policy_activation_rebinds_idle_registry_atomically(tmp_path, monkeypatch):
    source_root = x1.ROOT
    configs = tmp_path / "configs"
    registry = tmp_path / "artifacts/coordination/parallel_workers_v1"
    configs.mkdir(parents=True)
    registry.mkdir(parents=True)
    active = configs / "parallel_workers_v1.json"
    pending = configs / "parallel_workers_a08_a09.pending.json"
    active.write_bytes((source_root / "configs/parallel_workers_v1.json").read_bytes())
    pending.write_bytes(
        (source_root / "configs/parallel_workers_a08_a09.pending.json").read_bytes()
    )
    old_policy = json.loads(active.read_text(encoding="utf-8"))
    state = {
        "schema": "parallel_state_v1", "policy_sha256": _digest(old_policy),
        "leases": {}, "expenses": {}, "events": [],
    }
    record = {"sequence": 1, "previous": "0" * 64, "state": state}
    (registry / "accounting.jsonl").write_text(
        json.dumps({**record, "sha256": _digest(record)}) + "\n", encoding="utf-8",
    )
    config = configs / "experiment.toml"
    config.write_text(
        '[resources]\npolicy = "configs/parallel_workers_v1.json"\n'
        'pending_policy_review = "configs/parallel_workers_a08_a09.pending.json"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(x1, "ROOT", tmp_path)
    result = x1.activate_common_policy(
        config,
        expected_active_sha256=hashlib.sha256(active.read_bytes()).hexdigest(),
        expected_pending_sha256=hashlib.sha256(pending.read_bytes()).hexdigest(),
    )
    activated = json.loads(active.read_text(encoding="utf-8"))
    mirrored = json.loads((registry / "state.json").read_text(encoding="utf-8"))
    assert result["status"] == "activated"
    assert result["active_leases"] == 0
    assert activated["execution_enabled"] is True
    assert set(activated["workers"]) == {"shared", "residual_lgb", "h96_a08", "x1_a09"}
    assert mirrored["policy_sha256"] == _digest(activated) == result["policy_sha256"]
    assert mirrored["events"][-1]["event"] == "policy_rebound_append_only"


class _FixedGate:
    def route(self, raw):
        assert raw.shape == (20_000, 112)
        return 2


class _NativeLikeSpecialist:
    def __init__(self, value):
        self.value = np.float32(value)
        self.calls = []

    def forward_chunk(self, values, state=None):
        self.calls.append((len(values), state))
        output = np.full((len(values), 2), self.value, np.float32)
        return output, np.array([self.value], np.float32)


def test_x1_routing_warms_all_four_then_advances_only_selected():
    raw = np.zeros((20_000, 112), np.float32)
    x1 = np.zeros((20_000, 448), np.float32)
    specialists = [_NativeLikeSpecialist(value) for value in range(4)]
    route, prediction = routed_x1_specialist_predictions(
        raw, x1, _FixedGate(), specialists,
    )
    assert route == 2
    assert np.array_equal(prediction[:99], np.zeros((99, 2), np.float32))
    assert np.array_equal(prediction[99:], np.full((19_901, 2), 2, np.float32))
    assert [len(model.calls) for model in specialists] == [1, 1, 2, 1]
    assert all(model.calls[0][0] == 99 for model in specialists)
    assert specialists[2].calls[1][0] == 19_901
    assert np.array_equal(specialists[2].calls[1][1], np.array([2], np.float32))


def test_noe_materialization_preserves_g_and_route_and_zeros_only_e(tmp_path):
    source, output = tmp_path / "source", tmp_path / "noe"
    source.mkdir()
    global_prediction = np.arange(40_000, dtype=np.float32).reshape(20_000, 2)
    specialist = np.full((20_000, 2), 3, np.float32)
    with (source / "0.npz").open("xb") as stream:
        np.savez(stream, seq_ix=np.int64(123), route=np.int64(2),
                 global_prediction=global_prediction, specialist=specialist)
    import hashlib
    digest = hashlib.sha256((source / "0.npz").read_bytes()).hexdigest()
    (source / "manifest.json").write_text(
        '{"seq_ix":[123],"files_sha256":{"0.npz":"' + digest + '"}}\n',
        encoding="utf-8",
    )
    generate_noe_predictions(source, [123], output)
    with np.load(output / "0.npz", allow_pickle=False) as saved:
        assert int(saved["seq_ix"]) == 123
        assert int(saved["route"]) == 2
        assert np.array_equal(saved["global_prediction"], global_prediction)
        assert np.array_equal(saved["specialist"], np.zeros_like(specialist))


@pytest.mark.parametrize("recipe", ("A09", "A09S"))
def test_publish_replaces_only_predeclared_x1_rows(tmp_path, monkeypatch, recipe):
    docs = tmp_path / "docs"
    evidence = tmp_path / "artifacts/runs/x1_a09_a09s_20261103"
    benchmark = evidence / recipe / "benchmark"
    benchmark.mkdir(parents=True)
    docs.mkdir()
    header = "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Δ к DYN-CONTROL | Submissions | Итог |"
    separator = "|---|---|---:|---:|---:|---:|---|---|"
    control = "| [DYN-CONTROL](metrics.json) | U512 | 0,430000 | 0,430000 | **0,430000** | **0,000000** | submission | control |"
    keep = "| Existing | U512 | 0,4 | 0,4 | 0,4 | −0,03 | submission | keep |"
    labels = {
        "A09": "A09: G/E GRU(448,64,2), X1",
        "A09-NOE": "A09-NOE: GX1 без специалистов",
        "A09S": "A09S: A09 с S4-mask",
        "A09S-NOE": "A09S-NOE: GX1-S4 без специалистов",
    }
    own = (recipe, f"{recipe}-NOE")
    planned = [
        f"| {labels[name]} | U512 · план | — | — | — | — |  | Запланирован |"
        for name in own
    ]
    document = docs / "model_results.md"
    document.write_text(
        "\n".join((header, separator, control, keep, *planned, "")), encoding="utf-8",
    )
    (benchmark / "result.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(x1, "ROOT", tmp_path)
    monkeypatch.setattr(x1, "EVIDENCE", evidence)

    class Pool:
        def document_lock(self, name):
            assert name == "model_results"
            return nullcontext()

    class Lease:
        pool = Pool()

    variants = x1.BENCHMARK_VARIANTS[recipe]
    result = {
        "status": "complete", "recipe": recipe,
        "membership_sha256": x1.load_config()["sources"]["comparison_membership_sha256"],
        "metrics": {
            name: {"wp_t0": .41, "wp_t1": .42, "wp": .415} for name in variants
        },
        "deltas": {name: {"wp": .001} for name in variants},
        "paired_bootstrap": {
            name: {"ci95_delta_mean": [-.002, .004]} for name in variants
        },
    }
    marker = x1._publish_u512(result, Lease(), recipe=recipe)
    updated = document.read_text(encoding="utf-8")
    assert marker["status"] == "published"
    assert keep in updated
    assert "U512 · план" not in updated
    assert "**−0,015000**" in updated
    assert "paired CI к DYN-CONTROL не рассчитывался" in updated
    assert "A14-ENS" not in updated
    assert updated.index(labels[recipe]) < updated.index("| Existing |")
    for name in own:
        assert f"{recipe}/benchmark/variants/{name}/metrics.json" in updated


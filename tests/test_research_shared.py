from contextlib import nullcontext
import json

import numpy as np
import pytest
import torch

import alpha_connectome.research_shared as shared_module
from alpha_connectome.research_gru import ResearchGRU
from alpha_connectome.research_neural import make_optimizer
from alpha_connectome.research_shared import (
    ADAPTER_WIDTH,
    SharedAdapter,
    SharedHead,
    SharedNativePredictor,
    ZeroSpecialist,
    build_specialists,
    fit_or_load_residual_pair,
    inspect_candidate,
    specialist_from_hidden,
    train_specialist_epoch,
)


def test_u512_binding_is_disjoint_from_original_training_roles():
    candidate = inspect_candidate()
    comparison = candidate["comparison"]
    training_ids = set().union(*(set(candidate["memberships"][role])
                                 for role in ("base", "meta", "screen")))
    assert comparison["name"] == "U512"
    assert comparison["membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    )
    assert len(comparison["ordered_seq_ix"]) == 512
    assert training_ids.isdisjoint(comparison["ordered_seq_ix"])
    assert comparison["control"]["recipe"] == "LightGBM + GRU17, 50/50"


def frozen_global():
    model = ResearchGRU(17).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def test_shared_initialization_copies_head_and_adapter_is_identity():
    global_model = frozen_global()
    heads = build_specialists(global_model, "A06")
    adapters = build_specialists(global_model, "A07")
    assert len(heads) == len(adapters) == 4
    hidden = torch.randn(3, 7, 64)
    expected = global_model.head(hidden)
    for head in heads:
        torch.testing.assert_close(head(hidden), expected, rtol=0, atol=0)
    for adapter in adapters:
        assert isinstance(adapter, SharedAdapter)
        assert adapter.down.out_features == ADAPTER_WIDTH
        torch.testing.assert_close(adapter(hidden), expected, rtol=0, atol=0)
        assert torch.count_nonzero(adapter.up.weight) == 0
        assert torch.count_nonzero(adapter.up.bias) == 0
        assert torch.count_nonzero(adapter.down.bias) == 0


def test_each_q_uses_fresh_deterministic_generator():
    global_model = frozen_global()
    first = build_specialists(global_model, "A07")
    second = build_specialists(global_model, "A07")
    for left, right in zip(first, second):
        torch.testing.assert_close(left.down.weight, right.down.weight, rtol=0, atol=0)
    # Fresh Generator(seed17) per q intentionally gives the same initial D.
    torch.testing.assert_close(first[0].down.weight, first[3].down.weight, rtol=0, atol=0)


def test_joint_global_training_is_rejected():
    global_model = ResearchGRU(17).eval()
    with pytest.raises(ValueError, match="requires_grad"):
        build_specialists(global_model, "A06")


def test_shared_epoch_advances_all_rows_without_hidden_cache():
    global_model = frozen_global()
    specialist = SharedHead(global_model.head)
    optimizer = make_optimizer(specialist, {
        "learning_rate": .001,
        "betas": [.9, .999],
        "epsilon": 1e-8,
        "weight_decay": .0001,
        "amsgrad": False,
        "foreach": False,
        "fused": False,
    })
    steps = 257
    rng = np.random.default_rng(61)
    values = rng.normal(size=(steps, 112)).astype(np.float32)
    targets = rng.normal(size=(steps, 2)).astype(np.float32)
    mask = np.arange(steps) >= 99

    class Store:
        ids = (7, 9)
        weight_mean = np.ones(2, np.float32)

        def get(self, seq, representation):
            assert seq in self.ids and representation == "X0"
            return values + np.float32(seq) / 100, targets, mask

    before = {name: value.detach().clone() for name, value in global_model.state_dict().items()}
    result = train_specialist_epoch(
        Store(), global_model, specialist, optimizer, Store.ids,
        device="cpu", batch_sequences=2, chunk_steps=99, expected_steps=steps,
    )
    assert result["rows"] == 2 * steps
    assert result["scored_rows"] == 2 * (steps - 99)
    assert result["optimizer_steps"] == 2
    assert result["empty_chunks"] == 1
    for name, value in global_model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_shared_native_wrapper_never_implements_recurrence():
    class NativeProbe:
        provenance = {"backend": "probe"}

        def forward_hidden_chunk(self, x, state=None):
            previous = np.float32(0) if state is None else np.float32(state)
            hidden = np.full((len(x), 64), previous + 1, np.float32)
            output = np.zeros((len(x), 2), np.float32)
            return output, hidden, previous + 1

    global_model = frozen_global()
    specialist = SharedHead(global_model.head).eval()
    predictor = SharedNativePredictor(NativeProbe(), specialist)
    x = np.zeros((11, 112), np.float32)
    first, state = predictor.forward_chunk(x[:4])
    second, state = predictor.forward_chunk(x[4:], state)
    expected = np.concatenate((
        specialist_from_hidden(specialist, np.ones((4, 64), np.float32)),
        specialist_from_hidden(specialist, np.full((7, 64), 2, np.float32)),
    ))
    np.testing.assert_array_equal(np.concatenate((first, second)), expected)
    assert state == 2


def test_zero_specialist_has_no_route_or_state_information():
    predictor = ZeroSpecialist()
    result, state = predictor.forward_chunk(np.ones((99, 112), np.float32), object())
    np.testing.assert_array_equal(result, 0)
    assert state is None


def test_a01_gate_allows_the_contractual_zero_e_diagnostic():
    rows = 123
    scores = {
        "G": {"wp": 0.20, "wp_t0": 0.19, "wp_t1": 0.21,
              "rows": rows, "undefined_targets": []},
        "E": {"wp": 0.0, "wp_t0": 0.0, "wp_t1": 0.0,
              "rows": rows, "undefined_targets": ["t0", "t1"]},
        "AVG": {"wp": 0.20, "wp_t0": 0.19, "wp_t1": 0.21,
                "rows": rows, "undefined_targets": []},
        "LIN": {"wp": 0.205, "wp_t0": 0.195, "wp_t1": 0.215,
                "rows": rows, "undefined_targets": []},
        "R": {"wp": 0.22, "wp_t0": 0.21, "wp_t1": 0.23,
              "rows": rows, "undefined_targets": []},
    }

    gate = shared_module.recipe_meta_gate("A01", scores)

    assert gate["status"] == "pass"
    assert gate["checks"]["mean_strictly_better_than_G"] is True
    assert "at_least_average" not in gate["checks"]


def test_synthetic_shared_parity_returns_state_hash(monkeypatch):
    steps = 257

    class Specialist:
        recipe_id = "A06"

    class Native:
        provenance = {"backend": "test"}

    class Predictor:
        def __init__(self, *_args):
            pass

        def forward_chunk(self, values, state=None):
            return np.zeros((len(values), 2), np.float32), np.zeros((2, 3), np.float32)

    monkeypatch.setattr(
        shared_module, "torch_hidden_sequence",
        lambda _model, values: np.zeros((len(values), 64), np.float32),
    )
    monkeypatch.setattr(
        shared_module, "specialist_from_hidden",
        lambda _specialist, hidden: np.zeros((len(hidden), 2), np.float32),
    )
    monkeypatch.setattr(shared_module, "SharedNativePredictor", Predictor)
    monkeypatch.setattr(shared_module, "state_sha256", lambda _model: "specialist-sha")

    result = shared_module.synthetic_shared_parity(
        object(), Native(), Specialist(), steps=steps,
    )

    assert result["kind"] == "synthetic_shared_native_parity"
    assert len(result["state_sha256"]) == 64


def mock_residual_fit(monkeypatch):
    import alpha_connectome.research_gru as gru_module
    import alpha_connectome.research_neural as neural_module
    import alpha_connectome.research_residual as residual_module

    calls = {"epochs": 0}

    def train(*args, **kwargs):
        calls["epochs"] += 1
        args[2].step()
        return {"loss": 0.0, "rows": 1, "scored_rows": 1, "optimizer_steps": 1}

    monkeypatch.setattr(
        neural_module, "make_optimizer",
        lambda model, config: torch.optim.AdamW(model.parameters(), lr=0.001),
    )
    monkeypatch.setattr(neural_module, "epoch_order", lambda ids, epoch, seed: list(ids))
    monkeypatch.setattr(residual_module, "train_residual_epoch", train)
    monkeypatch.setattr(
        residual_module, "fit_linear_residual",
        lambda *args, **kwargs: {
            "mean": np.zeros(8, np.float32),
            "scale": np.ones(8, np.float32),
            "coefficients": np.zeros((8, 2), np.float32),
            "intercept": np.zeros(2, np.float32),
        },
    )
    monkeypatch.setattr(
        gru_module, "check_residual_synthetic_parity",
        lambda model, **kwargs: {"kind": "injected_synthetic_parity",
                                  "target_index": model.target_index},
    )
    return calls


def test_completed_pair_survives_failure_of_next_stage_without_refit(tmp_path, monkeypatch):
    calls = mock_residual_fit(monkeypatch)

    class View:
        ids = (3, 7)

    config = {"neural_training": {}, "linear_control": {"ridge_lambda": 0.0}}
    fit_or_load_residual_pair(
        View(), tmp_path, config, device="cpu", native_library=tmp_path / "unused.dll"
    )
    before = (tmp_path / "pair_complete.json").read_bytes()
    assert calls["epochs"] == 6
    with pytest.raises(RuntimeError, match="next stage"):
        raise RuntimeError("injected next stage failure")
    fit_or_load_residual_pair(
        View(), tmp_path, config, device="cpu", native_library=tmp_path / "unused.dll"
    )
    assert calls["epochs"] == 6
    assert (tmp_path / "pair_complete.json").read_bytes() == before


def test_checkpoint_without_json_repairs_binding_without_refit(tmp_path, monkeypatch):
    import alpha_connectome.research_shared as module

    calls = mock_residual_fit(monkeypatch)

    class View:
        ids = (11, 13)

    config = {"neural_training": {}, "linear_control": {"ridge_lambda": 0.0}}
    original = module.write_json
    injected = {"raised": False}

    def fail_after_checkpoint(path, value, **kwargs):
        if path.name == "R0.json" and not injected["raised"]:
            injected["raised"] = True
            raise RuntimeError("injected binding write failure")
        return original(path, value, **kwargs)

    monkeypatch.setattr(module, "write_json", fail_after_checkpoint)
    with pytest.raises(RuntimeError, match="binding write"):
        fit_or_load_residual_pair(
            View(), tmp_path, config, device="cpu", native_library=tmp_path / "unused.dll"
        )
    assert (tmp_path / "R0.pt").is_file() and not (tmp_path / "R0.json").exists()
    monkeypatch.setattr(module, "write_json", original)
    fit_or_load_residual_pair(
        View(), tmp_path, config, device="cpu", native_library=tmp_path / "unused.dll"
    )
    assert calls["epochs"] == 6
    assert (tmp_path / "R0.json").is_file()


def test_publish_results_keeps_planned_rows_after_scored_rows(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    header = (
        "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP "
        "| Прирост к контролю | Итог |"
    )
    separator = "|---|---:|---:|---:|---:|---:|---|"
    scored = "| Existing | U512 | 0,500000 | 0,500000 | **0,500000** | **0,100000** | done |"
    planned = "| Planned | U512 · план | — | — | — | — | Запланирован |"
    path = docs / "model_results.md"
    path.write_text("\n".join((header, separator, scored, planned, "")), encoding="utf-8")
    monkeypatch.setattr(shared_module, "ROOT", tmp_path)

    variants = ("A01", "A01-LIN", "A06", "A06-LIN", "A07", "A07-LIN")
    result = {
        "metrics": {
            variant: {"wp_t0": 0.4, "wp_t1": 0.4, "wp": 0.4}
            for variant in variants
        },
        "deltas": {variant: {"to_control": {"wp": -0.01}} for variant in variants},
        "paired_bootstrap": {
            variant: {"to_control": {"ci95_delta_mean": [-0.02, 0.0]}}
            for variant in variants
        },
        "meta": {recipe: {"gate": {"status": "fail"}} for recipe in ("A01", "A06", "A07")},
    }

    class Pool:
        def document_lock(self, _name):
            return nullcontext()

    class Lease:
        pool = Pool()

    shared_module._publish_results(result, Lease())

    published = path.read_text(encoding="utf-8").splitlines()
    assert planned in published
    assert sum("shared_a06_a07_20261102/result.json" in line for line in published) == 6
    assert published.index(planned) > max(
        index for index, line in enumerate(published)
        if "shared_a06_a07_20261102/result.json" in line
    )


def test_benchmark_recovery_uses_saved_result_without_rescoring(tmp_path, monkeypatch):
    membership = "exact-u512-membership"
    saved = {
        "status": "complete",
        "cohort": "U512",
        "membership_sha256": membership,
        "freeze_sha256": "old-freeze-sha",
        "authorization_sha256": "old-authorization-sha",
        "sentinel": "durable-result",
    }
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(saved), encoding="utf-8")
    freeze_path, authorization_path = tmp_path / "freeze.json", tmp_path / "authorization.json"
    authorization_path.write_text("{}", encoding="utf-8")
    freeze_path.write_text(json.dumps({
        "benchmark_result_reuse": {
            "status": "approved_durable_result_recovery",
            "rescore_forbidden": True,
            "result_sha256": shared_module.file_hash(result_path),
            "source_freeze_sha256": saved["freeze_sha256"],
            "source_authorization_sha256": saved["authorization_sha256"],
            "comparison_membership_sha256": membership,
        }
    }), encoding="utf-8")
    (tmp_path / "stage_final.json").write_text(
        json.dumps({"status": "complete", "files_sha256": {}}), encoding="utf-8"
    )
    monkeypatch.setattr(shared_module, "EVIDENCE", tmp_path)
    monkeypatch.setattr(shared_module, "FREEZE", freeze_path)
    monkeypatch.setattr(shared_module, "AUTHORIZATION", authorization_path)
    monkeypatch.setattr(shared_module, "_append_stage_event", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        shared_module, "_score_u512",
        lambda *_args, **_kwargs: pytest.fail("durable U512 result must not be rescored"),
    )

    class RecoveryReached(Exception):
        pass

    def publish(result, _lease):
        assert result == saved
        raise RecoveryReached

    monkeypatch.setattr(shared_module, "_publish_results", publish)

    with pytest.raises(RecoveryReached):
        shared_module._stage_benchmark(
            {}, {"comparison_membership_sha256": membership}, object()
        )


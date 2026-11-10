from contextlib import nullcontext
import hashlib
import json
import tomllib

import numpy as np
import pytest
import torch

from alpha_connectome import research_h96 as h96
from alpha_connectome.research_neural import state_sha256, train_epoch


def test_a15_optimizer_hook_checks_lease_and_returns_none():
    class Admission:
        calls = 0
        def check(self):
            self.calls += 1
            return {"telemetry": "must not escape the hook"}
    admission = Admission()
    hook = h96._admission_step_hook(admission)
    assert hook(None, (), {}) is None
    assert admission.calls == 1


def test_a15_r3_isolated_attempt_keeps_scientific_recipe():
    try:
        h96.select_protocol("a15r3")
        inspected = h96.inspect_protocol()
        assert h96.EXPERIMENT_ID == "h96_a15_r3"
        assert h96.RECIPE_ID == "A15"
        assert h96.WORKER_ID == "h96_a15_r3"
        assert h96.EVIDENCE.name == "h96_a15_r3_20261104"
        assert h96.FREEZE.name == "experiment_h96_a15_r3.freeze.json"
        assert inspected["epoch_memberships"] is not None
        assert inspected["config"]["neural"]["epochs"] == 14
        assert inspected["config"]["epoch_selection"]["candidate_epochs"] == list(range(1, 15))
    finally:
        h96.select_protocol("v1")


def test_a15_r4_isolated_attempt_keeps_scientific_recipe_and_new_guard():
    try:
        h96.select_protocol("a15r4")
        inspected = h96.inspect_protocol()
        assert h96.EXPERIMENT_ID == "h96_a15_r4"
        assert h96.RECIPE_ID == "A15"
        assert h96.WORKER_ID == "h96_a15_r4"
        assert h96.EVIDENCE.name == "h96_a15_r4_20261104"
        assert h96.FREEZE.name == "experiment_h96_a15_r4.freeze.json"
        assert inspected["epoch_memberships"] is not None
        assert inspected["config"]["neural"]["epochs"] == 14
        assert inspected["config"]["epoch_selection"]["candidate_epochs"] == list(range(1, 15))
        assert inspected["native"]["python_wrapper_sha256"] == h96.file_hash(
            h96.ROOT / "src/alpha_connectome/research_gru.py"
        )
    finally:
        h96.select_protocol("v1")


def test_a15_r4_has_zero_scientific_config_delta_from_r3():
    def load(name):
        path = h96.ROOT / "configs" / name
        return tomllib.loads(path.read_text(encoding="utf-8-sig"))

    r3 = load("experiment_h96_a15_r3.toml")
    r4 = load("experiment_h96_a15_r4.toml")
    for document in (r3, r4):
        document["experiment"]["id"] = "normalized"
        document["experiment"]["evidence"] = "normalized"
        document["experiment"]["user_command"] = "normalized"
        document["resources"]["worker_id"] = "normalized"
        document["resources"]["active_policy"] = "normalized"
        document["resources"]["pending_policy"] = "normalized"
        document["resources"]["existing_generic_pool"] = "normalized"
        document["native"]["h96_seed17_parity_evidence"] = "normalized"
        document["native"]["h96_seed17_parity_evidence_sha256"] = "normalized"
    assert r4 == r3


def test_inspect_binds_original_5plus2_and_exact_u512_without_data():
    inspected = h96.inspect_protocol()
    assert [len(inspected["memberships"][name]) for name in ("base", "meta", "screen")] == [6144, 2048, 256]
    assert [len(part) for part in inspected["folds"]] == [512] * 4
    assert inspected["u512"]["membership_sha256"] == h96.U512_SHA256
    ancestors = set().union(*(set(inspected["memberships"][name]) for name in ("base", "meta", "screen")))
    assert ancestors.isdisjoint(inspected["u512"]["ordered_seq_ix"])
    assert inspected["data_opened"] is False


def test_a08_plan_has_five_base_sixteen_oof_and_four_final_fits():
    plan = h96.training_plan()
    assert [item["role"] for item in plan["base"]] == list(h96.BASE_ROLES)
    assert len(plan["oof"]) == 16
    assert len(plan["final"]) == 4
    assert plan["fit_count"] == 25
    assert plan["u512"] == ["A08", "A08-NOE"]
    assert plan["negative_meta_does_not_prune"] is True
    assert {(item["fold"], item["variant"], item["head"]) for item in plan["oof"]} == {
        (fold, variant, head) for fold in range(4)
        for variant in ("A08", "A08-NOE") for head in (0, 1)
    }


def test_v2_changes_only_checkpoint_policy_and_stays_non_authorized():
    try:
        h96.select_protocol("v2")
        config = h96._config()
        h96._validate_recipe(config)
        policy = h96._checkpoint_policy(config)
        assert h96.EXPERIMENT_ID == "h96_a08_v2"
        assert h96.RECIPE_ID == "A08-V2"
        assert h96.EVIDENCE == h96.ROOT / "artifacts/runs/h96_a08_v2_20261103"
        assert policy["kind"] == "latest_native_compatible"
        assert policy["candidate_epochs"] == [1, 2, 3]
        assert policy["selection"] == "latest passing epoch; no metric participates"
        assert policy["python_fallback"] is False
        assert policy["reuse_v1_checkpoint"] is False
        assert config["execution"] == {
            "data_access_permission": False,
            "run_permission": False,
            "u512_permission": False,
            "screen_permission": False,
            "confirm_permission": False,
            "independent_confirm_permission": False,
            "submission_permission": False,
            "resource_admission_required": True,
            "native_h96_required_before_meta_predictions": True,
        }
        assert config["resources"]["reserve_cpu_seconds"] == 45000
    finally:
        h96.select_protocol("v1")


def test_a15_freezes_base_only_epoch_selection_without_execution():
    try:
        h96.select_protocol("a15r2")
        inspected = h96.inspect_protocol()
        policy = h96._checkpoint_policy(inspected["config"])
        memberships = inspected["epoch_memberships"]
        assert h96.EXPERIMENT_ID == "h96_a15_v1"
        assert h96.RECIPE_ID == "A15"
        assert h96.VARIANTS == ("A15", "A15-NOE")
        assert h96.FREEZE.name == "experiment_h96_a15_v1.r2.freeze.json"
        assert h96.AUTHORIZATION.name == "experiment_h96_a15_v1.r2.authorization.json"
        assert policy["kind"] == "validation_selected"
        assert policy["candidate_epochs"] == list(range(1, 15))
        assert len(memberships["fit"]) == 4917
        assert len(memberships["validation"]) == 1227
        assert not set(memberships["fit"]).intersection(memberships["validation"])
        assert h96.canonical_hash(memberships["fit"]) == (
            "58b502d0e909c114a0477856e5182b1dc01432b678c98fbe4384601d90cdaf6e"
        )
        assert h96.canonical_hash(memberships["validation"]) == (
            "5a35d6970be174b095e269fabff6ef23514af514452a9edd6d25d90efb70a3b4"
        )
        assert inspected["config"]["execution"]["run_permission"] is False
        assert inspected["config"]["execution"]["data_access_permission"] is False
        plan = h96.training_plan()
        assert plan["fit_count"] == 30
        assert len(plan["base"]) == 10
    finally:
        h96.select_protocol("v1")


def test_a15_paired_one_se_prefers_earliest_eligible(monkeypatch, tmp_path):
    try:
        h96.select_protocol("a15")
        ids = (11, 22, 33)
        metrics = {
            1: {"wp_t0": .40, "wp_t1": .42, "wp": .41},
            2: {"wp_t0": .401, "wp_t1": .421, "wp": .411},
        }
        synthetic_moments = {}
        for epoch, score in metrics.items():
            checkpoint, record, parity, moments, metric = h96._a15_candidate_paths(
                tmp_path, epoch
            )
            checkpoint.write_bytes(b"checkpoint")
            record.write_text("{}", encoding="utf-8")
            parity.write_text(json.dumps({"status": "passed"}), encoding="utf-8")
            synthetic_moments[epoch] = np.full((3, 6, 2), epoch, np.float64)
            np.savez(moments, seq_ix=np.asarray(ids), moments=synthetic_moments[epoch])
            metric.write_text(json.dumps(score), encoding="utf-8")
        for epoch in range(3, 15):
            _checkpoint, _record, parity, _moments, _metric = h96._a15_candidate_paths(
                tmp_path, epoch
            )
            parity.write_text(json.dumps({"status": "failed"}), encoding="utf-8")

        monkeypatch.setattr(
            h96, "_verify_a15_validation_evidence",
            lambda _directory, epoch, _ids: (metrics[epoch], synthetic_moments[epoch]),
        )
        def fake_bootstrap(values, _indices):
            if float(values[0, 0, 0]) == 1.0:
                return np.asarray([[.398, .418], [.402, .422], [.398, .418]])
            return np.asarray([[.40, .42], [.402, .422], [.400, .420]])
        monkeypatch.setattr("alpha_connectome.research.bootstrap_scores", fake_bootstrap)
        selected = h96._select_a15_epoch(
            tmp_path, "G96", ids, h96.inspect_protocol()
        )
        assert selected["raw_best_epoch"] == 2
        assert selected["selected_epoch"] == 1
        selection_path = tmp_path / "selection.json"
        tampered = json.loads(selection_path.read_text(encoding="utf-8"))
        tampered["selected_epoch"] = 2
        selection_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises(ValueError, match="selection evidence changed"):
            h96._select_a15_epoch(tmp_path, "G96", ids, h96.inspect_protocol())
    finally:
        h96.select_protocol("v1")


def test_a15_validation_evidence_binds_checkpoint_parity_and_recomputed_moments(tmp_path):
    from alpha_connectome.research import MOMENT_NAMES
    try:
        h96.select_protocol("a15r2")
        ids = (11, 22)
        checkpoint, record, parity, moments_path, metrics_path = h96._a15_candidate_paths(
            tmp_path, 1
        )
        checkpoint.write_bytes(b"candidate")
        record.write_text("{}", encoding="utf-8")
        parity.write_text(json.dumps({
            "status": "passed", "checkpoint_sha256": h96.file_hash(checkpoint),
        }), encoding="utf-8")
        packed, rows = [], []
        x = np.linspace(-1.0, 1.0, 19_901, dtype=np.float32)
        targets = np.column_stack((x, np.sin(3 * x))).astype(np.float32)
        mask = np.ones(len(x), dtype=np.bool_)
        for offset in (0.0, 0.01):
            prediction = np.column_stack((x + offset, np.sin(3 * x) - offset)).astype(np.float32)
            one, count = h96._sequence_moments(targets, prediction, mask)
            packed.append(one); rows.append(count)
        packed, rows = np.stack(packed), np.asarray(rows, np.int64)
        np.savez(moments_path, seq_ix=np.asarray(ids, np.int64), moments=packed,
                 rows=rows, names=np.asarray(MOMENT_NAMES))
        score = h96._metric_from_moments(packed, rows)
        metrics = {
            "status": "complete", "epoch": 1, "seq_ix": list(ids),
            "wp_t0": score["wp_t0"], "wp_t1": score["wp_t1"], "wp": score["wp"],
            "rows": score["rows"], "undefined_targets": [],
            "validation_membership_sha256": h96.canonical_hash(list(ids)),
            "checkpoint_sha256": h96.file_hash(checkpoint),
            "candidate_record_sha256": h96.file_hash(record),
            "native_parity_sha256": h96.file_hash(parity),
            "moments_sha256": h96.file_hash(moments_path),
        }
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
        verified, actual = h96._verify_a15_validation_evidence(tmp_path, 1, ids)
        assert verified["wp"] == score["wp"]
        assert np.array_equal(actual, packed)
        checkpoint.write_bytes(b"tampered")
        with pytest.raises(ValueError, match="provenance changed"):
            h96._verify_a15_validation_evidence(tmp_path, 1, ids)
    finally:
        h96.select_protocol("v1")


def test_a15_candidate_parity_rejects_mid_stage_wrapper_source_drift(
        monkeypatch, tmp_path):
    try:
        h96.select_protocol("a15r3")
        checkpoint = tmp_path / "candidate.pt"
        checkpoint.write_bytes(b"candidate")
        monkeypatch.setattr(h96, "_native_library", lambda _inspected: tmp_path / "native.dll")
        monkeypatch.setattr(
            "alpha_connectome.research_gru.check_generic_synthetic_parity",
            lambda *_args, **_kwargs: {
                "status": "passed",
                "python_source_sha256": "changed-wrapper-sha",
            },
        )
        inspected = {
            "config": {"epoch_selection": {"parity_steps": 20_000}},
            "native": {"python_wrapper_sha256": "frozen-wrapper-sha"},
        }
        with pytest.raises(ValueError, match="source.*changed"):
            h96._candidate_parity(object(), checkpoint, 2, inspected)
    finally:
        h96.select_protocol("v1")


def test_a15_completed_refit_rejects_recorded_wrapper_source_drift(tmp_path):
    try:
        h96.select_protocol("a15r3")
        selection_path = tmp_path / "selection.json"
        selection = {
            "status": "selected", "role": "E1", "selected_epoch": 1,
            "candidate_epochs": list(range(1, 15)),
        }
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        refit = tmp_path / "refit"
        refit.mkdir()
        parity_path = refit / "native_parity.json"
        parity_path.write_text(json.dumps({
            "status": "passed",
            "python_source_sha256": "changed-wrapper-sha",
        }), encoding="utf-8")
        (refit / "complete.json").write_text(json.dumps({
            "status": "complete", "role": "E1", "selected_epoch": 1,
            "selection_sha256": h96.file_hash(selection_path),
            "files_sha256": {
                "native_parity.json": h96.file_hash(parity_path),
            },
        }), encoding="utf-8")
        inspected = {"native": {"python_wrapper_sha256": "frozen-wrapper-sha"}}
        with pytest.raises(ValueError, match="source.*changed"):
            h96._fit_a15_refit(
                None, refit, "E1", selection_path, None, inspected
            )
    finally:
        h96.select_protocol("v1")


def test_a15_refit_requires_in_grid_selection_and_binds_complete_marker(tmp_path):
    try:
        h96.select_protocol("a15r2")
        selection_path = tmp_path / "selection.json"
        selection = {
            "status": "selected", "role": "G96", "selected_epoch": 15,
            "candidate_epochs": list(range(1, 15)),
        }
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        with pytest.raises(ValueError, match="invalid A15 selection"):
            h96._fit_a15_refit(None, tmp_path / "refit", "G96", selection_path, None, {})
        selection["selected_epoch"] = 1
        selection_path.write_text(json.dumps(selection), encoding="utf-8")
        refit = tmp_path / "complete_refit"; refit.mkdir()
        (refit / "complete.json").write_text(json.dumps({
            "status": "complete", "role": "G96", "selected_epoch": 1,
            "selection_sha256": "wrong", "files_sha256": {},
        }), encoding="utf-8")
        with pytest.raises(ValueError, match="selected epoch changed"):
            h96._fit_a15_refit(None, refit, "G96", selection_path, None, {})
    finally:
        h96.select_protocol("v1")


def test_a15_publication_inserts_into_current_eight_column_table_by_score():
    try:
        h96.select_protocol("a15")
        header = "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Прирост к контролю | Submissions | Итог |"
        text = "\n".join((
            "# Results", "", header,
            "|---|---|---:|---:|---:|---:|---|---|",
            "| Better | U512 | 0,5 | 0,5 | **0,500000** | **0,1** |  | x |",
            "| Worse | U512 | 0,3 | 0,3 | **0,300000** | **-0,1** |  | x |",
            "", "tail",
        )) + "\n"
        replacements = {
            "A15": "| [A15: G/E H96, epoch selected on Base-only EpochVal](x) | U512 | 0,4 | 0,4 | **0,400000** | **0,0** |  | x |",
            "A15-NOE": "| [A15-NOE: G96, epoch selected on Base-only EpochVal](y) | U512 | 0,2 | 0,2 | **0,200000** | **-0,2** |  | y |",
        }
        result = {"metrics": {"A15": {"wp": .4}, "A15-NOE": {"wp": .2}}}
        updated = h96._insert_a15_publication_rows(text, replacements, result)
        assert updated.index("| Better |") < updated.index("[A15: G/E")
        assert updated.index("[A15: G/E") < updated.index("| Worse |")
        assert updated.index("| Worse |") < updated.index("[A15-NOE:")
    finally:
        h96.select_protocol("v1")


def test_v2_selects_latest_native_compatible_epoch_without_metric():
    evidence = {
        1: {"status": "passed", "epoch": 1},
        2: {"status": "failed", "epoch": 2},
        3: {"status": "passed", "epoch": 3},
    }
    assert h96._select_compatible_epoch(evidence) == 3
    evidence[3]["status"] = "failed"
    assert h96._select_compatible_epoch(evidence) == 1
    evidence[1]["status"] = "failed"
    with pytest.raises(RuntimeError, match="no A08-v2 base epoch"):
        h96._select_compatible_epoch(evidence)


def test_v2_candidate_is_self_describing_resumable_and_tamper_evident(tmp_path):
    model, optimizer = h96.initialized_model()
    core = {
        "role": "G96", "seed": 17, "epoch": 1,
        "train_ids": [3, 7], "initial_state_sha256": state_sha256(model),
        "fresh_optimizer_initial_state_entries": 0,
        "final_state_sha256": state_sha256(model),
        "history": [{"epoch": 1}],
    }
    checkpoint, record_path, parity_path = h96._candidate_paths(tmp_path, 1)
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "epoch": 1, "record": core,
    }, checkpoint)
    record = {**core, "checkpoint_sha256": h96.file_hash(checkpoint)}
    record_path.write_text(json.dumps(record), encoding="utf-8")
    loaded = h96._load_base_candidate(tmp_path, "G96", 1, [3, 7])
    assert loaded is not None and loaded[2] is None
    parity_path.write_text(json.dumps({
        "status": "passed", "epoch": 1,
        "checkpoint_sha256": h96.file_hash(checkpoint),
    }), encoding="utf-8")
    assert h96._load_base_candidate(tmp_path, "G96", 1, [3, 7])[2]["status"] == "passed"
    checkpoint.write_bytes(checkpoint.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="candidate record changed"):
        h96._load_base_candidate(tmp_path, "G96", 1, [3, 7])


def test_authorization_satisfies_base_meta_reader_contract(monkeypatch, tmp_path):
    inspected = {"memberships": {"base": [11], "meta": [12]}}
    frozen = {"user_command": "approved A08 test run"}
    freeze = tmp_path / "freeze.json"
    authorization_path = tmp_path / "authorization.json"
    freeze.write_text(json.dumps(frozen), encoding="utf-8")

    review_paths = {}
    for name in ("leakage", "validation"):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps({
            "verdict": "PASS",
            "freeze_sha256": h96.file_hash(freeze),
        }), encoding="utf-8")
        review_paths[name] = path

    monkeypatch.setattr(h96, "FREEZE", freeze)
    monkeypatch.setattr(h96, "AUTHORIZATION", authorization_path)
    monkeypatch.setattr(h96, "LEAKAGE_REVIEW", review_paths["leakage"])
    monkeypatch.setattr(h96, "VALIDATION_REVIEW", review_paths["validation"])
    monkeypatch.setattr(h96, "verify_freeze", lambda: (inspected, frozen))
    monkeypatch.setattr(h96, "_configured_train_path", lambda: "approved/train.parquet")

    from alpha_connectome import research_scale_io
    monkeypatch.setattr(research_scale_io, "source_binding", lambda: {"source": "bound"})

    authorization = h96.authorize()
    expected = {
        "confirm_permission": False,
        "base_meta_membership_sha256": h96.canonical_hash(inspected["memberships"]),
    }
    assert {key: authorization.get(key) for key in expected} == expected


def test_open_reader_wraps_resource_lease_as_authorized_admission(monkeypatch):
    inspected = {"memberships": {"base": [11], "meta": [12]}}
    checks = []

    class Lease:
        def check(self, **kwargs):
            checks.append(kwargs)
            return "lease-checked"

    class Reader:
        def __init__(self, memberships, authorization, admission):
            assert memberships == inspected["memberships"]
            assert authorization == {"run": "authorized"}
            assert admission.authorized is True
            assert admission.check() == "lease-checked"

    from alpha_connectome import research_scale_io
    monkeypatch.setattr(research_scale_io, "BaseMetaReader", Reader)

    h96._open_reader(inspected, {"run": "authorized"}, Lease())
    assert checks == [{}]


def test_pending_resource_registration_is_exact_and_not_fit_permission():
    inspected = h96.inspect_protocol()
    resource = inspected["pending_resource"]
    assert resource["execution_enabled"] is False
    assert resource["validation_status"] == "pending_a08_a09_admission_validation"
    worker = resource["worker"]
    assert worker["output_directory"] == "artifacts/runs/h96_a08_20261103"
    assert worker["cpu_threads"] == 4
    assert worker["max_ram_bytes"] == 12 * 1024**3
    assert worker["max_vram_bytes"] == 6 * 1024**3
    assert worker["max_disk_bytes"] == 32 * 1024**3


def test_native_contract_is_versioned_and_part_of_scientific_freeze_inputs():
    inspected = h96.inspect_protocol()
    native = inspected["config"]["native"]
    assert native["library"] == "artifacts/runs/native_gru_v2_20261103/native_gru_v2.dll"
    assert native["build_metadata"].endswith("native_gru_v2.build.json")
    assert native["factory"].endswith("make_generic_predictor")
    paths = h96._scientific_paths()
    assert h96.ROOT / native["library"] in paths
    assert h96.ROOT / native["build_metadata"] in paths
    assert h96.ROOT / "src/alpha_connectome/native_gru.cpp" in paths
    assert h96.ROOT / "src/alpha_connectome/research_gru.py" in paths
    assert inspected["active_policy"] not in paths
    binding = inspected["native"]
    assert binding["status"] == "passed_repeatable_H96_factory_gate"
    assert len(binding["library_sha256"]) == 64
    assert len(binding["native_source_sha256"]) == 64
    assert len(binding["python_wrapper_sha256"]) == 64
    assert len(binding["h96_seed17_parity_evidence_sha256"]) == 64
    assert h96.ROOT / native["h96_seed17_parity_evidence"] in paths


def test_h96_initialization_is_private_deterministic_and_exact_shape():
    torch.manual_seed(991)
    before = torch.get_rng_state().clone()
    left = h96.H96GRU(17)
    after = torch.get_rng_state()
    right = h96.H96GRU(17)
    assert torch.equal(before, after)
    assert state_sha256(left) == state_sha256(right)
    assert left.gru.input_size == 112
    assert left.gru.hidden_size == 96
    assert left.gru.num_layers == 2
    assert left.head.in_features == 96 and left.head.out_features == 2
    assert torch.count_nonzero(left.head.bias) == 0


def test_h96_uses_common_trainer_and_profile_n_optimizer():
    class Store:
        weight_mean = np.ones(2, dtype=np.float32)

        def get(self, seq, representation="X0"):
            assert representation == "X0"
            rng = np.random.default_rng(seq)
            values = rng.normal(size=(17, 112)).astype(np.float32)
            targets = rng.normal(size=(17, 2)).astype(np.float32)
            mask = np.arange(17) >= 3
            return values, targets, mask

    model, optimizer = h96.initialized_model()
    initial = state_sha256(model)
    result = train_epoch(Store(), model, optimizer, [11, 29], device="cpu",
                         batch_sequences=2, chunk_steps=4,
                         expected_steps=17, warmup_steps=3)
    assert result["rows"] == 34
    assert result["scored_rows"] == 28
    assert result["optimizer_steps"] == 5
    assert optimizer.state
    assert state_sha256(model) != initial
    assert optimizer.param_groups[0]["lr"] == pytest.approx(.001)
    assert {group["weight_decay"] for group in optimizer.param_groups} == {.0001, 0.0}


def test_entrypoint_imports_torch_before_research_module():
    source = (h96.ROOT / "scripts/prepare_h96.py").read_text(encoding="utf-8")
    assert source.index("import torch") < source.index("from alpha_connectome import research_h96")


def test_execution_is_fail_closed_before_preparation(monkeypatch, tmp_path):
    monkeypatch.setattr(h96, "EVIDENCE", tmp_path / "future-evidence")
    monkeypatch.setattr(h96, "verify_authorization", lambda: ({}, {}, {}))
    with pytest.raises(PermissionError, match="preparation stage"):
        h96.run_stage("base")


def test_completed_marker_detects_checkpoint_tamper(tmp_path):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"durable-h96")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (tmp_path / "complete.json").write_text(json.dumps({
        "status": "complete", "files_sha256": {"model.pt": digest}
    }), encoding="utf-8")
    assert h96._verified_marker(tmp_path)["status"] == "complete"
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        h96._verified_marker(tmp_path)


def test_manifest_commit_is_idempotent_but_rejects_partial_drift(tmp_path):
    path = tmp_path / "manifest.json"
    expected = {"seq_ix": [3, 7], "files_sha256": {"0.npz": "a" * 64}}
    h96._write_or_verify_json(path, expected, "manifest changed")
    h96._write_or_verify_json(path, expected, "manifest changed")
    with pytest.raises(ValueError, match="manifest changed"):
        h96._write_or_verify_json(
            path, {"seq_ix": [3, 8], "files_sha256": {}}, "manifest changed"
        )


def test_moment_reconstruction_matches_pooled_metric():
    from alpha_connectome.metric import GlobalWeightedPearson
    rng = np.random.default_rng(191)
    packed, rows = [], []
    pooled = GlobalWeightedPearson()
    for _ in range(3):
        targets = rng.normal(size=(31, 2)).astype(np.float32)
        prediction = rng.normal(size=(31, 2)).astype(np.float32)
        mask = np.arange(31) >= 3
        moments, count = h96._sequence_moments(targets, prediction, mask)
        packed.append(moments); rows.append(count)
        pooled.update(targets, prediction, mask)
    reconstructed = h96._metric_from_moments(
        np.stack(packed), np.asarray(rows, np.int64)
    )
    expected = pooled.result()
    assert reconstructed["rows"] == expected["rows"]
    for key in ("wp_t0", "wp_t1", "wp"):
        assert reconstructed[key] == pytest.approx(expected[key], abs=1e-12)


def test_noe_gate_accepts_exact_zero_e_diagnostic():
    from alpha_connectome.research_shared import recipe_meta_gate
    rows = 123
    scores = {
        "G": {"wp": .20, "wp_t0": .19, "wp_t1": .21,
              "rows": rows, "undefined_targets": []},
        "E": {"wp": 0., "wp_t0": 0., "wp_t1": 0.,
              "rows": rows, "undefined_targets": ["t0", "t1"]},
        "AVG": {"wp": .20, "wp_t0": .19, "wp_t1": .21,
                "rows": rows, "undefined_targets": []},
        "LIN": {"wp": .205, "wp_t0": .195, "wp_t1": .215,
                "rows": rows, "undefined_targets": []},
        "R": {"wp": .22, "wp_t0": .21, "wp_t1": .23,
              "rows": rows, "undefined_targets": []},
    }
    assert recipe_meta_gate("A01", scores)["status"] == "pass"


def test_publish_replaces_only_predeclared_a08_rows(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    evidence = tmp_path / "artifacts/runs/h96_a08_20261103"
    (evidence / "benchmark").mkdir(parents=True)
    docs.mkdir()
    header = "| Модель / рецепт | Этап · выборка | WP t0 | WP t1 | Средний WP | Прирост к контролю | Итог |"
    separator = "|---|---|---:|---:|---:|---:|---|"
    keep = "| Existing | U512 | 0,4 | 0,4 | 0,4 | 0 | keep |"
    a08 = "| A08: G/E GRU(112,96,2) | U512 · план | — | — | — | — | Запланирован |"
    noe = "| A08-NOE: G96 без специалистов | U512 · план | — | — | — | — | Запланирован |"
    document = docs / "model_results.md"
    document.write_text("\n".join((header, separator, keep, a08, noe, "")), encoding="utf-8")
    (evidence / "benchmark/result.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(h96, "ROOT", tmp_path)
    monkeypatch.setattr(h96, "EVIDENCE", evidence)

    class Pool:
        def document_lock(self, name):
            assert name == "model_results"
            return nullcontext()

    class Lease:
        pool = Pool()

    result = {
        "status": "complete", "membership_sha256": h96.U512_SHA256,
        "metrics": {
            variant: {"wp_t0": .41, "wp_t1": .42, "wp": .415}
            for variant in h96.VARIANTS
        },
        "deltas": {variant: {"wp": .001} for variant in h96.VARIANTS},
        "paired_bootstrap": {
            variant: {"ci95_delta_mean": [-.002, .004]}
            for variant in h96.VARIANTS
        },
    }
    marker = h96.publish(result, Lease())
    updated = document.read_text(encoding="utf-8")
    assert marker["status"] == "published"
    assert keep in updated
    assert "A08: G/E GRU(112,96,2)</a>" not in updated
    assert "h96_a08_20261103/benchmark/variants/A08/metrics.json" in updated
    assert "h96_a08_20261103/benchmark/variants/A08-NOE/metrics.json" in updated
    assert "U512 · план" not in updated


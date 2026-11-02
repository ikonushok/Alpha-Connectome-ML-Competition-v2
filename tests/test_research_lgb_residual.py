from __future__ import annotations

import json
from pathlib import Path
import copy

import numpy as np
import pytest

from alpha_connectome import research_lgb_residual as subject


class _View:
    def __init__(self, data):
        self.data = data

    def get(self, seq):
        return self.data[seq]


def _sequence(rows, offset=0.0):
    values = (np.arange(rows * subject.WIDTH, dtype=np.float32).reshape(rows, subject.WIDTH) / 1000)
    values += np.float32(offset)
    values[:, 116] = np.linspace(-.5, .5, rows, dtype=np.float32)
    values[:, 117] = np.linspace(.4, -.4, rows, dtype=np.float32)
    target = np.column_stack((
        np.linspace(-3, 3, rows, dtype=np.float32),
        np.linspace(2.5, -2.5, rows, dtype=np.float32),
    )).astype(np.float32)
    mask = np.arange(rows) >= 2
    return values, target, mask


def test_recipe_is_exact_fixed_lgb_l():
    config = subject._config()
    subject._validate_recipe(config)
    assert config["lightgbm"]["num_boost_round"] == 300
    assert config["lightgbm"]["sequence_batch_rows"] == 32768
    assert config["lightgbm"]["num_threads"] == 8
    assert config["residual"]["oof_fits"] == 16
    assert config["residual"]["final_fits"] == 4
    assert subject.OUTPUT.relative_to(subject.ROOT).as_posix() == config["execution"]["evidence_root"]


def test_materialized_labels_weights_and_row_order_are_training_only(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "SEQUENCE_LENGTH", 8)
    data = {11: _sequence(8), 13: _sequence(8, 1.0), 17: _sequence(8, 99.0)}
    spool = subject.materialize_training(_View(data), [11, 13], tmp_path / "spool")
    assert spool.sequences == (11, 13)
    assert spool.rows == 12
    manifest = json.loads((spool.directory / "manifest.json").read_text())
    assert manifest["seq_ix"] == [11, 13]
    assert 17 not in manifest["seq_ix"]

    features = np.memmap(spool.features, np.float32, "r", shape=(12, subject.WIDTH))
    y0 = np.memmap(spool.labels[0], np.float32, "r", shape=(12,))
    w0 = np.memmap(spool.weights[0], np.float32, "r", shape=(12,))
    try:
        expected_x = np.concatenate((data[11][0][data[11][2]], data[13][0][data[13][2]]))
        clipped = np.concatenate((np.clip(data[11][1][data[11][2]], -2, 2),
                                  np.clip(data[13][1][data[13][2]], -2, 2)))
        expected_y0 = clipped[:, 0] - np.clip(expected_x[:, 116], -2, 2)
        assert np.array_equal(features, expected_x)
        assert np.allclose(y0, expected_y0, rtol=0, atol=0)
        assert np.isclose(w0.mean(dtype=np.float64), 1.0, rtol=0, atol=2e-7)
        assert np.allclose(w0, np.abs(clipped[:, 0]) / np.mean(np.abs(clipped[:, 0])), atol=2e-7)
    finally:
        features._mmap.close(); y0._mmap.close(); w0._mmap.close()


def test_no_e_sequence_is_bounded_view_without_second_spool(tmp_path):
    rows = 6
    values = np.arange(rows * subject.WIDTH, dtype=np.float32).reshape(rows, subject.WIDTH)
    path = tmp_path / "features.float32"
    path.write_bytes(values.tobytes())
    with subject.Float32SequenceRows(path, rows, subject.WIDTH, 3, no_e=True) as reader:
        actual = reader[1:4]
        assert np.array_equal(actual[:, :118], values[1:4, :118])
        assert np.array_equal(actual[:, 118:120], np.zeros((3, 2), np.float32))
        with pytest.raises(ValueError, match="batch_rows"):
            _ = reader[:4]
    assert list(tmp_path.glob("*.float32")) == [path]


def test_fold_training_excludes_complete_heldout_sequences():
    folds = [[1, 2], [3, 4], [5, 6], [7, 8]]
    meta = [8, 1, 6, 3, 2, 7, 4, 5]
    for number, held in enumerate(folds):
        train = subject.fold_training_ids(meta, folds, number)
        assert not set(train) & set(held)
        assert train == [seq for seq in meta if seq not in held]
        assert len(train) == 6


class _Booster:
    def __init__(self, column):
        self.column = column

    def predict(self, values, **_):
        return values[:, self.column]


def test_full_and_no_e_prediction_layout():
    values = np.zeros((5, subject.WIDTH), np.float32)
    values[:, 116] = .25; values[:, 117] = -.25
    values[:, 118] = 1.0; values[:, 119] = -1.0
    full = subject.BoosterPair((_Booster(118), _Booster(119)), "A10L", (Path("a"), Path("b")))
    no_e = subject.BoosterPair((_Booster(118), _Booster(119)), "A10L-NOE", (Path("a"), Path("b")))
    assert np.array_equal(subject.corrected_prediction(values, full),
                          np.tile(np.asarray([1.25, -1.25], np.float32), (5, 1)))
    assert np.array_equal(subject.corrected_prediction(values, no_e),
                          np.tile(np.asarray([.25, -.25], np.float32), (5, 1)))


def test_lightgbm_bins_construct_from_declared_training_spool_only(tmp_path, monkeypatch):
    lgb = pytest.importorskip("lightgbm")
    monkeypatch.setattr(subject, "SEQUENCE_LENGTH", 12)
    data = {1: _sequence(12), 2: _sequence(12, .1), 99: _sequence(12, 1000.0)}
    spool = subject.materialize_training(_View(data), [1, 2], tmp_path / "spool")
    params = subject._params(subject._config())
    params.update(min_data_in_leaf=1, bin_construct_sample_cnt=spool.rows)
    dataset = subject.construct_dataset(lgb, spool, 0, no_e=False, params=params, batch_rows=8)
    try:
        assert dataset.num_data() == spool.rows
        assert dataset.num_feature() == subject.WIDTH
        assert json.loads((spool.directory / "manifest.json").read_text())["seq_ix"] == [1, 2]
    finally:
        del dataset


def test_gate_rule_never_skips_mandatory_end():
    config = subject._config()
    assert config["meta_oof"]["negative_gate_skips_final_or_benchmark"] is False
    assert config["comparison"]["name"] == "U512"
    assert config["comparison"]["ordered_membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d")
    assert config["execution"]["screen_permission"] is False
    assert config["execution"]["independent_confirm_permission"] is False


def test_u512_control_subset_preserves_frozen_order_and_metric(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "ROOT", tmp_path)
    parent = tmp_path / "parent.npz"
    seq_ix = np.asarray([11, 13, 17, 19], np.int64)
    moments, rows = [], []
    for offset in (0.01, 0.02, 0.03, 0.04):
        _, target, mask = _sequence(8, offset)
        prediction = np.column_stack((target[:, 0] * .2 + offset,
                                      target[:, 1] * -.1 - offset)).astype(np.float32)
        scorer = subject.GlobalWeightedPearson(); scorer.update(target, prediction, mask)
        moments.append(subject._moments(scorer)); rows.append(19_901)
    np.savez(parent, seq_ix=seq_ix, moments=np.stack(moments), rows=np.asarray(rows, np.int64),
             names=np.asarray(subject.MOMENT_NAMES))
    binding = {"control": {"parent_moments": "parent.npz"}}
    selected = [19, 13]
    metric = subject._materialize_u512_control(tmp_path / "control", selected, binding)
    with np.load(tmp_path / "control/moments.npz", allow_pickle=False) as saved:
        assert saved["seq_ix"].tolist() == selected
        assert np.array_equal(saved["moments"], np.stack([moments[3], moments[1]]))
    expected = subject._score_sequence_moments([moments[3], moments[1]], [19_901, 19_901])
    assert metric["wp"] == expected["wp"]
    assert metric["rows"] == 39_802


def test_fit_pair_uses_precreated_empty_attempt_directory(tmp_path, monkeypatch):
    class Spool:
        manifest_sha256 = "spool-sha"
        sequences = (1, 2)
        rows = 10
        weight_mean = (1.0, 1.0)

    class Booster:
        def num_trees(self): return 300
        def current_iteration(self): return 300
        def save_model(self, path, **_): Path(path).write_text("model\n", encoding="utf-8")

    class FakeLGB:
        @staticmethod
        def train(*_, **__): return Booster()

    monkeypatch.setattr(subject, "construct_dataset", lambda *_, **__: object())
    attempt = subject._next_attempt(tmp_path / "A10L")
    pair = subject.fit_pair(FakeLGB, Spool(), attempt, "A10L", subject._config())
    assert pair.model_paths == (attempt / "t0.txt", attempt / "t1.txt")
    assert json.loads((attempt / "fit.json").read_text())["status"] == "complete"


def test_durable_sequence_moments_reproduce_streaming_score():
    total = subject.GlobalWeightedPearson()
    moments, rows = [], []
    for offset in (0.0, .07, -.03):
        _, target, mask = _sequence(8, offset)
        prediction = np.column_stack((target[:, 0] * .3 + offset,
                                      target[:, 1] * -.2 - offset)).astype(np.float32)
        total.update(target, prediction, mask)
        one = subject.GlobalWeightedPearson(); one.update(target, prediction, mask)
        moments.append(subject._moments(one)); rows.append(one.rows)
    actual, expected = subject._score_sequence_moments(moments, rows), total.result()
    assert actual["rows"] == expected["rows"]
    assert actual["undefined_targets"] == expected["undefined_targets"]
    assert np.allclose([actual["wp_t0"], actual["wp_t1"], actual["wp"]],
                       [expected["wp_t0"], expected["wp_t1"], expected["wp"]],
                       rtol=0, atol=1e-15)


def test_completed_fit_and_fold_survive_next_stage_failure_without_refit(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "SEQUENCE_LENGTH", 4)
    monkeypatch.setattr(subject, "_ledger", lambda *_, **__: None)
    calls = []

    class FakeBooster:
        def __init__(self, model_file=None):
            self.model_file = model_file

        def predict(self, values, **_):
            return np.zeros(len(values), np.float32)

        def num_trees(self):
            return 300

    class FakeLGB:
        Booster = FakeBooster

    class Lease:
        check = staticmethod(lambda **_: None)
        health_snapshot = staticmethod(lambda: {"ok": True})

    def fake_fit(_lgb, _spool, directory, variant, _config, check):
        check()
        calls.append(variant)
        paths = tuple(directory / f"t{target}.txt" for target in range(2))
        for target, path in enumerate(paths):
            path.write_text(f"{variant}:{target}\n", encoding="utf-8")
        (directory / "fit.json").write_text('{"status":"complete"}\n', encoding="utf-8")
        return subject.BoosterPair((FakeBooster(), FakeBooster()), variant, paths)

    monkeypatch.setattr(subject, "fit_pair", fake_fit)
    fold_dir = tmp_path / "oof" / "fold0"
    for variant in subject.VARIANTS:
        subject._fit_or_load_variant(FakeLGB, object(), fold_dir, variant, {}, Lease())

    held_out = [101, 103]
    predictions = {variant: np.full((2, 4, 2), number, np.float32)
                   for number, variant in enumerate(subject.VARIANTS, start=1)}
    target = np.asarray([[.2, -.1], [.3, -.4], [.6, -.8], [1.0, -1.2]], np.float32)
    mask = np.ones(4, bool)
    moments = {name: [] for name in subject.METRIC_NAMES}
    for name_number, name in enumerate(subject.METRIC_NAMES):
        for sequence in range(2):
            scorer = subject.GlobalWeightedPearson()
            scorer.update(target, np.full((4, 2), .01 * (name_number + sequence), np.float32), mask)
            moments[name].append(subject._moments(scorer))
    committed = subject._write_fold_commit(fold_dir, held_out, predictions, moments, [4, 4])
    fit_sha = {variant: subject.file_hash(fold_dir / variant / "complete.json")
               for variant in subject.VARIANTS}
    fold_sha = committed["record_sha256"]

    with pytest.raises(RuntimeError, match="next stage"):
        raise RuntimeError("next stage failed after durable fold commit")

    # Crash debris is ignored because only complete.json pointers authorize reuse.
    debris = fold_dir / "A10L" / "attempt_002"
    debris.mkdir(); (debris / "t0.txt").write_text("partial", encoding="utf-8")
    loaded = subject._load_fold_commit(fold_dir, held_out)
    assert loaded["record_sha256"] == fold_sha
    for variant in subject.VARIANTS:
        subject._fit_or_load_variant(FakeLGB, object(), fold_dir, variant, {}, Lease())
        assert subject.file_hash(fold_dir / variant / "complete.json") == fit_sha[variant]
    assert calls == list(subject.VARIANTS)
    assert all(np.array_equal(loaded["predictions"][name], predictions[name])
               for name in subject.VARIANTS)


def test_target_resume_reuses_completed_checkpoint_without_refit(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "_ledger", lambda *_, **__: None)
    constructed_targets = []

    class Spool:
        manifest_sha256 = "spool-sha"
        sequences = (1, 2)
        rows = 10
        weight_mean = (1.0, 1.0)

    class Booster:
        def __init__(self, model_file=None):
            self.model_file = model_file

        def num_trees(self): return 300
        def current_iteration(self): return 300
        def save_model(self, path, **_): Path(path).write_text("new-model\n", encoding="utf-8")

    class FakeLGB:
        @staticmethod
        def train(*_, **__): return Booster()
    FakeLGB.Booster = Booster

    class Lease:
        check = staticmethod(lambda **_: None)
        health_snapshot = staticmethod(lambda: {"ok": True})

    def construct(_lgb, _spool, target, **_):
        constructed_targets.append(target)
        return object()

    monkeypatch.setattr(subject, "construct_dataset", construct)
    variant_dir = tmp_path / "oof" / "fold2" / "A10L"
    attempt = variant_dir / "attempt_001"
    attempt.mkdir(parents=True)
    model = attempt / "t0.txt"
    model.write_text("completed-model\n", encoding="utf-8")
    subject.write_json(attempt / "t0.json", {
        "target": 0, "variant": "A10L", "trees": 300,
        "model": "t0.txt", "model_sha256": subject.file_hash(model),
        "fit_wall_seconds": 1.0, "fit_process_cpu_seconds": 1.0,
        "spool_manifest_sha256": Spool.manifest_sha256,
    }, exclusive=True)
    original_sha = subject.file_hash(model)

    pair = subject._fit_or_load_variant(
        FakeLGB, Spool(), variant_dir.parent, "A10L", subject._config(), Lease())

    assert constructed_targets == [1]
    assert subject.file_hash(model) == original_sha
    assert pair.model_paths == (attempt / "t0.txt", attempt / "t1.txt")
    assert json.loads((variant_dir / "complete.json").read_text())["attempt"] == "attempt_001"


def test_unrelated_worker_policy_change_does_not_invalidate_residual_implementation(
        tmp_path, monkeypatch):
    policy_path = tmp_path / "configs/parallel_workers_v1.json"
    policy_path.parent.mkdir(parents=True)
    policy = json.loads(subject.POLICY.read_text(encoding="utf-8"))
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    monkeypatch.setattr(subject, "POLICY", policy_path)
    monkeypatch.setattr(subject, "_native_runtime_binding", lambda _lgb: {
        "lightgbm_binary_path": r"C:\fixture\lib_lightgbm.dll",
        "lightgbm_binary_sha256": "a" * 64,
        "msvcp140_path": r"C:\fixture\msvcp140.dll",
        "msvcp140_sha256": "b" * 64,
    })

    before = subject.inspect_protocol()
    own_budget = copy.deepcopy(policy["workers"]["residual_lgb"])
    other = next(name for name in policy["workers"] if name != "residual_lgb")
    policy["workers"][other]["thread_id"] += "-unrelated-change"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    after = subject.inspect_protocol()

    assert policy["workers"]["residual_lgb"] == own_budget
    assert before["files_sha256"] == after["files_sha256"]
    assert subject._worker_budget_snapshot() == own_budget

    policy["workers"]["residual_lgb"]["cpu_threads"] += 1
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    assert subject._worker_budget_snapshot() != own_budget


def test_windows_runtime_binding_ignores_path_case_but_not_binary_sha(monkeypatch):
    monkeypatch.setattr(subject.os, "name", "nt")
    frozen = {
        "version": "4.7.0",
        "lightgbm_binary_path": r"C:\ENV\LIGHTGBM\LIB_LIGHTGBM.DLL",
        "lightgbm_binary_sha256": "a" * 64,
        "msvcp140_path": r"C:\WINDOWS\SYSTEM32\MSVCP140.dll",
        "msvcp140_sha256": "b" * 64,
    }
    same_binaries = {
        **frozen,
        "lightgbm_binary_path": r"C:\env\lightgbm\lib_lightgbm.dll",
        "msvcp140_path": r"C:\Windows\System32\msvcp140.dll",
    }
    changed_binary = {**same_binaries, "msvcp140_sha256": "c" * 64}

    assert subject._normalize_runtime_binding(frozen) == subject._normalize_runtime_binding(same_binaries)
    assert subject._normalize_runtime_binding(frozen) != subject._normalize_runtime_binding(changed_binary)

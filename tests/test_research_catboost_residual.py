from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from alpha_connectome import research_catboost_residual as subject


class _View:
    def __init__(self, data): self.data = data
    def get(self, seq): return self.data[seq]


def _sequence(rows, offset=0.0):
    values = np.arange(rows * subject.WIDTH, dtype=np.float32).reshape(rows, subject.WIDTH) / 1000
    values += np.float32(offset)
    values[:, 116] = np.linspace(-.5, .5, rows, dtype=np.float32)
    values[:, 117] = np.linspace(.4, -.4, rows, dtype=np.float32)
    target = np.column_stack((np.linspace(-3, 3, rows, dtype=np.float32),
                              np.linspace(2.5, -2.5, rows, dtype=np.float32)))
    mask = np.arange(rows) >= 2
    return values, target.astype(np.float32), mask


def test_recipe_is_exact_fixed_catboost_c():
    config = subject._config()
    subject._validate_recipe(config)
    assert config["catboost"]["version"] == "1.2.10"
    assert config["catboost"]["iterations"] == 300
    assert config["catboost"]["thread_count"] == 8
    assert config["catboost"]["bootstrap_type"] == "No"
    assert config["residual"]["oof_fits"] == 16
    assert config["residual"]["final_fits"] == 4


def test_materialization_is_training_only_f_order_and_exact(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "SEQUENCE_LENGTH", 8)
    data = {11: _sequence(8), 13: _sequence(8, .1), 17: _sequence(8, 99.)}
    spool = subject.materialize_training(_View(data), [11, 13], tmp_path / "spool")
    manifest = json.loads((spool.directory / "manifest.json").read_text())
    assert manifest["seq_ix"] == [11, 13]
    assert manifest["fortran_order"] is True
    assert 17 not in manifest["seq_ix"]
    features = np.load(spool.features, mmap_mode="r", allow_pickle=False)
    try:
        expected = np.concatenate((data[11][0][data[11][2]], data[13][0][data[13][2]]))
        assert features.flags.f_contiguous
        assert np.array_equal(features, expected)
    finally:
        features._mmap.close()
    assert not (spool.directory / "features.c.float32").exists()


def test_complete_spool_reopens_only_for_exact_membership_and_sha(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "SEQUENCE_LENGTH", 8)
    spool = subject.materialize_training(
        _View({11: _sequence(8), 13: _sequence(8, .1)}), [11, 13], tmp_path / "spool")
    reopened = subject.load_training_spool(spool.directory, [11, 13])
    assert reopened == spool
    with pytest.raises(ValueError, match="manifest contract"):
        subject.load_training_spool(spool.directory, [13, 11])
    with spool.labels[0].open("r+b") as stream:
        stream.seek(0); stream.write(b"\0\0\0\0")
    with pytest.raises(ValueError, match="file changed"):
        subject.load_training_spool(spool.directory, [11, 13])


def test_training_only_quantization_and_noe_do_not_create_second_features(tmp_path, monkeypatch):
    cb = pytest.importorskip("catboost")
    monkeypatch.setattr(subject, "SEQUENCE_LENGTH", 10)
    spool = subject.materialize_training(
        _View({1: _sequence(10), 2: _sequence(10, .2)}), [1, 2], tmp_path / "spool")
    full = subject.construct_quantized_pool(
        cb, spool, 0, no_e=False, borders_path=tmp_path / "full.tsv")
    try:
        assert full.pool.is_quantized()
        assert full.borders_sha256 == subject.file_hash(tmp_path / "full.tsv")
    finally:
        full.close()
    del full
    noe = subject.construct_quantized_pool(
        cb, spool, 0, no_e=True, borders_path=tmp_path / "noe.tsv")
    try:
        noe_zero = bool(np.all(noe.features[:, 118:120] == 0))
        assert noe_zero
        assert noe.pool.is_quantized()
    finally:
        noe.close()
    del noe
    assert list(spool.directory.glob("features*")) == [spool.features]


def test_fold_training_excludes_whole_heldout_sequences():
    folds = [[1, 2], [3, 4], [5, 6], [7, 8]]
    meta = [8, 1, 6, 3, 2, 7, 4, 5]
    for number, held in enumerate(folds):
        train = subject.fold_training_ids(meta, folds, number)
        assert not set(train) & set(held)
        assert train == [seq for seq in meta if seq not in held]


class _Model:
    def __init__(self, column): self.column = column
    def predict(self, values, **_): return values[:, self.column]


def test_full_and_noe_prediction_layout():
    values = np.zeros((5, subject.WIDTH), np.float32)
    values[:, 116:120] = np.asarray([.25, -.25, 1., -1.], np.float32)
    full = subject.BoosterPair((_Model(118), _Model(119)), "A10C", (Path("a"), Path("b")))
    noe = subject.BoosterPair((_Model(118), _Model(119)), "A10C-NOE", (Path("a"), Path("b")))
    assert np.array_equal(subject.corrected_prediction(values, full),
                          np.tile(np.asarray([1.25, -1.25], np.float32), (5, 1)))
    assert np.array_equal(subject.corrected_prediction(values, noe),
                          np.tile(np.asarray([.25, -.25], np.float32), (5, 1)))


def test_u512_and_closed_stages_are_fixed():
    config = subject._config()
    assert config["comparison"]["ordered_membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d")
    assert config["meta_oof"]["negative_gate_skips_final_or_benchmark"] is False
    assert config["execution"]["screen_permission"] is False
    assert config["execution"]["independent_confirm_permission"] is False
    assert config["execution"]["submission_permission"] is False

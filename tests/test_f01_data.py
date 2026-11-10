from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_connectome.data import SEQUENCE_LENGTH, footer_sha256
from alpha_connectome.f01_data import READ_COLUMNS, TwoSourceBaseMetaReader, validate_f01_source_map
from alpha_connectome.features import FEATURE_NAMES, TARGET_NAMES
from alpha_connectome.research import canonical_hash


@dataclass
class Admission:
    authorized: bool = True
    checks: int = 0

    def check(self) -> None:
        self.checks += 1


def table(seq_ix: int, *, valid: bool) -> pa.Table:
    steps = np.arange(SEQUENCE_LENGTH, dtype=np.int32)
    payload: dict[str, object] = {
        "seq_ix": np.full(SEQUENCE_LENGTH, seq_ix, dtype=np.int64),
        "step_in_seq": steps,
        "need_prediction": steps >= 99,
    }
    if valid:
        payload["is_scored"] = steps % 11 == 0
    zeros = np.zeros(SEQUENCE_LENGTH, dtype=np.float32)
    for name in FEATURE_NAMES:
        payload[name] = zeros
    for name in TARGET_NAMES:
        payload[name] = np.where(steps >= 99, np.float32(0.12543313), 0).astype(np.float32)
    return pa.table(payload)


def write_source(path: Path, sequences: list[int], *, valid: bool) -> dict:
    writer = None
    try:
        for seq_ix in sequences:
            current = table(seq_ix, valid=valid)
            if writer is None:
                writer = pq.ParquetWriter(path, current.schema)
            writer.write_table(current, row_group_size=SEQUENCE_LENGTH)
    finally:
        if writer is not None:
            writer.close()
    return {
        "bytes": path.stat().st_size,
        "footer_sha256": footer_sha256(path),
        "row_groups": len(sequences),
        "rows": len(sequences) * SEQUENCE_LENGTH,
        "sequence_length": SEQUENCE_LENGTH,
    }


def authorization(memberships, source_by_seq, train: Path, valid: Path) -> dict:
    return {
        "data_access_permission": True,
        "run_permission": True,
        "scoring_permission": False,
        "submission_permission": False,
        "memberships_sha256": canonical_hash(memberships),
        "source_map_sha256": canonical_hash(
            {str(seq): source_by_seq[seq] for seq in sorted(source_by_seq)}
        ),
        "train_path": str(train.resolve()),
        "valid_path": str(valid.resolve()),
    }


def test_two_source_reader_returns_complete_train_and_valid_sequences(tmp_path: Path) -> None:
    assert "is_scored" not in READ_COLUMNS
    train, valid = tmp_path / "train.parquet", tmp_path / "valid.parquet"
    bindings = {
        "train": write_source(train, [101, 102], valid=False),
        "valid": write_source(valid, [201], valid=True),
    }
    memberships = {"base": [101, 201], "meta": [102]}
    source_by_seq = {101: "train", 102: "train", 201: "valid"}
    indices = {"train": {101: 0, 102: 1}, "valid": {201: 0}}
    admission = Admission()

    with TwoSourceBaseMetaReader(
        memberships,
        source_by_seq,
        indices,
        {"train": train, "valid": valid},
        bindings,
        authorization(memberships, source_by_seq, train, valid),
        admission,
    ) as reader:
        for seq_ix in (101, 102, 201):
            x, y, mask = reader(seq_ix)
            assert x.shape == (SEQUENCE_LENGTH, 112)
            assert y.shape == (SEQUENCE_LENGTH, 2)
            assert mask.sum() == SEQUENCE_LENGTH - 99
        with pytest.raises(PermissionError):
            reader(999)
    assert admission.checks == 4


def test_two_source_reader_rejects_valid_meta() -> None:
    with pytest.raises(ValueError, match="Meta2048 must remain train-only"):
        validate_f01_source_map(
            {"base": [101], "meta": [201]}, {101: "train", 201: "valid"}
        )


def test_two_source_reader_requires_explicit_run_permission(tmp_path: Path) -> None:
    train, valid = tmp_path / "train.parquet", tmp_path / "valid.parquet"
    bindings = {
        "train": write_source(train, [101, 102], valid=False),
        "valid": write_source(valid, [201], valid=True),
    }
    memberships = {"base": [101, 201], "meta": [102]}
    source_by_seq = {101: "train", 102: "train", 201: "valid"}
    auth = authorization(memberships, source_by_seq, train, valid)
    auth["run_permission"] = False
    with pytest.raises(PermissionError, match="fit permission"):
        TwoSourceBaseMetaReader(
            memberships,
            source_by_seq,
            {"train": {101: 0, 102: 1}, "valid": {201: 0}},
            {"train": train, "valid": valid},
            bindings,
            auth,
            Admission(),
        )

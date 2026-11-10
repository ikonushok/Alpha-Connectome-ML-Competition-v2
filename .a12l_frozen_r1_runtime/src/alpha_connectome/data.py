"""Bounded Parquet inspection and one-row-group sequence reads."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .features import FEATURE_NAMES, TARGET_NAMES


SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99


def column_names(role: str) -> list[str]:
    if role == "valid_mask":
        return ["seq_ix", "step_in_seq", "is_scored"]
    if role not in {"train", "valid"}:
        raise ValueError(f"unknown dataset role: {role}")
    service = ["seq_ix", "step_in_seq", "need_prediction"]
    if role == "valid":
        service.append("is_scored")
    return service + list(FEATURE_NAMES) + list(TARGET_NAMES)


def validate_schema(schema: pa.Schema, role: str) -> None:
    expected = column_names(role)
    if schema.names != expected:
        raise ValueError(
            f"{role}: unexpected column names/order; numeric order such as p2 before p10 is required"
        )
    for field in schema:
        if field.name in {"seq_ix", "step_in_seq"}:
            valid = pa.types.is_integer(field.type)
        elif field.name in {"need_prediction", "is_scored"}:
            valid = pa.types.is_boolean(field.type)
        else:
            valid = field.type == pa.float32()
        if not valid:
            raise ValueError(f"{role}: unexpected type for {field.name}: {field.type}")


def footer_sha256(path: str | Path) -> str:
    """Hash only the serialized footer, never the Parquet data pages."""
    path = Path(path)
    with path.open("rb") as stream:
        stream.seek(0, 2)
        file_size = stream.tell()
        if file_size < 8:
            raise ValueError(f"{path}: truncated Parquet file")
        stream.seek(-8, 2)
        trailer = stream.read(8)
        if trailer[4:] != b"PAR1":
            raise ValueError(f"{path}: unsupported Parquet trailer")
        remaining = int.from_bytes(trailer[:4], "little")
        if remaining > file_size - 8:
            raise ValueError(f"{path}: invalid Parquet footer length")
        stream.seek(file_size - 8 - remaining)
        digest = hashlib.sha256()
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                raise ValueError(f"{path}: truncated Parquet footer")
            digest.update(chunk)
            remaining -= len(chunk)
    return digest.hexdigest()


def inspect_parquet(
    path: str | Path,
    role: str,
    sequence_length: int = SEQUENCE_LENGTH,
) -> dict:
    """Read metadata/footer only and validate schema plus row-group sizes."""
    path = Path(path).resolve()
    stat = path.stat()
    with pq.ParquetFile(path) as parquet:
        validate_schema(parquet.schema_arrow, role)
        groups = parquet.num_row_groups
        if groups == 0:
            raise ValueError(f"{role}: no row groups")
        for group in range(groups):
            rows = parquet.metadata.row_group(group).num_rows
            if rows != sequence_length:
                raise ValueError(
                    f"{role}: row group {group} has {rows} rows, expected {sequence_length}"
                )
        total_rows = parquet.metadata.num_rows
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "footer_sha256": footer_sha256(path),
        "role": role,
        "rows": total_rows,
        "row_groups": groups,
        "sequence_length": sequence_length,
        "columns": column_names(role),
        "body_hash": "not_computed",
    }


@dataclass(frozen=True)
class ValidationSequence:
    row_group: int
    seq_ix: int
    steps: np.ndarray
    need_prediction: np.ndarray
    states: np.ndarray
    is_scored: np.ndarray
    targets: np.ndarray | None


def read_valid_sequence(
    parquet: pq.ParquetFile,
    row_group: int,
    *,
    include_targets: bool = False,
) -> ValidationSequence:
    """Read one complete valid sequence and enforce the streaming contract."""
    if not 0 <= row_group < parquet.num_row_groups:
        raise ValueError(f"invalid row group: {row_group}")
    columns = [
        "seq_ix",
        "step_in_seq",
        "need_prediction",
        "is_scored",
        *FEATURE_NAMES,
    ]
    if include_targets:
        columns.extend(TARGET_NAMES)
    table = parquet.read_row_group(row_group, columns=columns, use_threads=False)
    seq = table["seq_ix"].to_numpy()
    steps = table["step_in_seq"].to_numpy()
    need = table["need_prediction"].to_numpy()
    scored = table["is_scored"].to_numpy()
    if len(seq) != SEQUENCE_LENGTH or np.any(seq != seq[0]):
        raise ValueError(f"row group {row_group} is not one complete sequence")
    expected_steps = np.arange(SEQUENCE_LENGTH, dtype=steps.dtype)
    if not np.array_equal(steps, expected_steps):
        raise ValueError(f"row group {row_group}: step_in_seq is not 0..19999")
    if need.dtype != np.bool_ or not np.array_equal(need, steps >= WARMUP_STEPS):
        raise ValueError(f"row group {row_group}: invalid need_prediction mask")
    if scored.dtype != np.bool_:
        raise ValueError(f"row group {row_group}: is_scored must be boolean")
    states = np.ascontiguousarray(
        np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]),
        dtype=np.float32,
    )
    if states.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES)) or not np.isfinite(states).all():
        raise ValueError(f"row group {row_group}: invalid feature matrix")
    targets = None
    if include_targets:
        targets = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]),
            dtype=np.float32,
        )
        if targets.shape != (SEQUENCE_LENGTH, 2):
            raise ValueError(f"row group {row_group}: invalid target matrix")
    return ValidationSequence(
        row_group=row_group,
        seq_ix=int(seq[0]),
        steps=steps,
        need_prediction=need,
        states=states,
        is_scored=scored,
        targets=targets,
    )


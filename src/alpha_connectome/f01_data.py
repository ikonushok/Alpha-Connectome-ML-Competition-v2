"""Fail-closed two-source Parquet reader for the F01 final-refit split.

The reader is deliberately independent from the historical single-train
``BaseMetaReader``.  Base may contain train and valid sequences, while Meta is
required to remain train-only.  ``is_scored`` is never read or returned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from .data import SEQUENCE_LENGTH, WARMUP_STEPS, footer_sha256, validate_schema
from .features import FEATURE_NAMES, TARGET_NAMES
from .research import canonical_hash


ROLES = ("train", "valid")
READ_COLUMNS = (
    "seq_ix",
    "step_in_seq",
    "need_prediction",
    *FEATURE_NAMES,
    *TARGET_NAMES,
)


def validate_f01_source_map(
    memberships: Mapping[str, Sequence[int]],
    source_by_seq: Mapping[int, str],
) -> None:
    if set(memberships) != {"base", "meta"}:
        raise ValueError("F01 requires exact Base and Meta memberships")
    base, meta = tuple(memberships["base"]), tuple(memberships["meta"])
    flat = base + meta
    if (
        not base
        or not meta
        or any(type(seq) is not int for seq in flat)
        or len(flat) != len(set(flat))
    ):
        raise ValueError("F01 memberships must be nonempty disjoint integer lists")
    if set(source_by_seq) != set(flat) or any(role not in ROLES for role in source_by_seq.values()):
        raise ValueError("every admitted sequence needs exactly one train/valid source role")
    if any(source_by_seq[seq] != "train" for seq in meta):
        raise ValueError("F01 Meta2048 must remain train-only")
    if not any(source_by_seq[seq] == "valid" for seq in base):
        raise ValueError("F01 Base must include the frozen valid component")


class TwoSourceBaseMetaReader:
    """Read exact F01 sequences from train and valid Parquet row groups.

    Construction requires explicit data and run permission plus an admitted
    capability.  The caller supplies exact paths, fingerprints and row-group
    indices already bound by the F01 freeze.
    """

    def __init__(
        self,
        memberships: Mapping[str, Sequence[int]],
        source_by_seq: Mapping[int, str],
        indices: Mapping[str, Mapping[int, int]],
        paths: Mapping[str, str | Path],
        bindings: Mapping[str, Mapping[str, object]],
        authorization: Mapping[str, object],
        admission,
    ) -> None:
        validate_f01_source_map(memberships, source_by_seq)
        if (
            authorization.get("data_access_permission") is not True
            or authorization.get("run_permission") is not True
            or authorization.get("scoring_permission") is not False
            or authorization.get("submission_permission") is not False
            or admission is None
            or getattr(admission, "authorized", False) is not True
        ):
            raise PermissionError("admitted F01 fit permission is required before Parquet access")
        admission.check()

        normalized_memberships = {name: list(values) for name, values in memberships.items()}
        if authorization.get("memberships_sha256") != canonical_hash(normalized_memberships):
            raise PermissionError("F01 membership differs from the authorized split")
        if authorization.get("source_map_sha256") != canonical_hash(
            {str(seq): source_by_seq[seq] for seq in sorted(source_by_seq)}
        ):
            raise PermissionError("F01 source map differs from the authorization")

        self.allowed = frozenset(source_by_seq)
        self.source_by_seq = dict(source_by_seq)
        self.indices = {role: dict(indices[role]) for role in ROLES}
        self.paths = {role: Path(paths[role]).resolve() for role in ROLES}
        self.bindings = {role: dict(bindings[role]) for role in ROLES}
        self.admission = admission
        self.parquets: dict[str, pq.ParquetFile] = {}
        self.stats = {}

        try:
            for role in ROLES:
                role_ids = {seq for seq, source in source_by_seq.items() if source == role}
                if set(self.indices[role]) != role_ids:
                    raise ValueError(f"{role} row-group index differs from the admitted source map")
                if any(type(group) is not int or group < 0 for group in self.indices[role].values()):
                    raise ValueError(f"{role} row-group index is invalid")

                path = self.paths[role]
                binding = self.bindings[role]
                if str(path) != authorization.get(f"{role}_path"):
                    raise ValueError(f"resolved {role} path was not explicitly authorized")
                stat = path.stat()
                if (
                    stat.st_size != binding.get("bytes")
                    or footer_sha256(path) != binding.get("footer_sha256")
                ):
                    raise ValueError(f"{role} Parquet fingerprint changed")
                parquet = pq.ParquetFile(path)
                self.parquets[role] = parquet
                self.stats[role] = stat
                validate_schema(parquet.schema_arrow, role)
                if (
                    parquet.num_row_groups != binding.get("row_groups")
                    or parquet.metadata.num_rows != binding.get("rows")
                    or binding.get("sequence_length") != SEQUENCE_LENGTH
                ):
                    raise ValueError(f"{role} Parquet shape changed")
                if len(set(self.indices[role].values())) != len(self.indices[role]):
                    raise ValueError(f"{role} row groups are assigned more than once")
                for group in self.indices[role].values():
                    if (
                        group >= parquet.num_row_groups
                        or parquet.metadata.row_group(group).num_rows != SEQUENCE_LENGTH
                    ):
                        raise ValueError(f"{role} row group is not one complete sequence")
        except BaseException:
            self.close()
            raise

    def __call__(self, seq: int):
        if type(seq) is not int or seq not in self.allowed:
            raise PermissionError("sequence is outside the admitted F01 Base/Meta split")
        self.admission.check()
        role = self.source_by_seq[seq]
        path, stat = self.paths[role], self.stats[role]
        current = path.stat()
        if (current.st_size, current.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            raise ValueError(f"{role} source changed during the run")

        table = self.parquets[role].read_row_group(
            self.indices[role][seq], columns=list(READ_COLUMNS), use_threads=False
        )
        keys = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if (
            len(keys) != SEQUENCE_LENGTH
            or np.any(keys != seq)
            or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH, dtype=steps.dtype))
            or mask.dtype != np.bool_
            or not np.array_equal(mask, steps >= WARMUP_STEPS)
        ):
            raise ValueError(f"{role} sequence key/order/mask changed")
        x = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]), dtype=np.float32
        )
        y = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]), dtype=np.float32
        )
        if (
            x.shape != (SEQUENCE_LENGTH, len(FEATURE_NAMES))
            or y.shape != (SEQUENCE_LENGTH, len(TARGET_NAMES))
            or not np.isfinite(x).all()
            or not np.isfinite(y[mask]).all()
        ):
            raise ValueError(f"{role} contains nonfinite or malformed training values")
        return x, y, mask

    def close(self) -> None:
        for parquet in self.parquets.values():
            parquet.close()
        self.parquets.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


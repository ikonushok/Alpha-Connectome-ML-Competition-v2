"""5+2 source admission and append-only evidence. No import-time data access."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import threading

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS, footer_sha256, validate_schema
from .features import FEATURE_NAMES, TARGET_NAMES
from .research import canonical_hash, file_hash, utc_now, write_json

ROOT = Path(__file__).resolve().parents[2]
SOURCE_MANIFEST = ROOT / "configs/pilot_wave1_split.json"
SOURCE_INDEX = ROOT / "artifacts/runs/research_20261101/source_index.json"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def source_binding():
    """Local census only. Does NOT resolve, stat or open the external data path."""
    source = read_json(SOURCE_MANIFEST)["source"]
    index = read_json(SOURCE_INDEX)["census"]
    observed = source["observed"]
    if (canonical_hash(index) != observed["census_sha256"]
            or len(index) != observed["row_groups"]
            or len({s for s, _ in index}) != len(index)
            or sorted(g for _, g in index) != list(range(len(index)))):
        raise ValueError("source index differs from frozen census")
    return {"source_manifest_sha256": file_hash(SOURCE_MANIFEST),
            "source_index_sha256": file_hash(SOURCE_INDEX), "census_sha256": observed["census_sha256"],
            "footer_sha256": observed["footer_sha256"], "bytes": observed["bytes"],
            "row_groups": observed["row_groups"], "rows": observed["rows"],
            "path_config": "configs/paths.local.toml", "dataset": "train.parquet",
            "contract": "docs/data_contract.md", "contract_sha256": file_hash(ROOT / "docs/data_contract.md")}


class BaseMetaReader:
    """Canonical Parquet reader; no full census read and no other role access.

    Public construction requires an already-admitted supervisor capability.
    Source file fingerprint and schema are checked before any feature row read;
    each request checks seq_ix, exact row count/order, mask and finite values.
    """
    def __init__(self, memberships, authorization, admission):
        from .paths import DEFAULT_CONFIG, load_data_paths
        import pyarrow.parquet as pq

        if (authorization.get("data_access_permission") is not True
                or authorization.get("run_permission") is not True
                or authorization.get("screen_permission") is not False
                or authorization.get("confirm_permission") is not False
                or admission is None or getattr(admission, "authorized", False) is not True):
            raise PermissionError("admitted Base/Meta source permission required before path access")
        admission.check()
        self.binding = source_binding()
        if authorization.get("source_binding") != self.binding:
            raise ValueError("authorized source binding differs from local census")
        if set(memberships) != {"base", "meta"}:
            raise PermissionError("reader supports only Base and Meta")
        ids = [s for values in memberships.values() for s in values]
        if (not ids or any(type(s) is not int for s in ids) or len(ids) != len(set(ids))
                or any(not v for v in memberships.values())):
            raise ValueError("nonempty disjoint Base/Meta required")
        if authorization.get("base_meta_membership_sha256") != canonical_hash(memberships):
            raise PermissionError("reader membership differs from explicitly admitted Base/Meta")
        self.allowed = frozenset(ids)
        # paths.local is a local repository config, not permission for external I/O.
        if file_hash(DEFAULT_CONFIG) != authorization.get("path_config_sha256"):
            raise ValueError("local path config changed")
        self.path = load_data_paths().train
        if str(self.path) != authorization.get("train_path"):
            raise ValueError("resolved train.parquet path not explicitly authorized")
        self.stat = self.path.stat()
        if self.stat.st_size != self.binding["bytes"] or footer_sha256(self.path) != self.binding["footer_sha256"]:
            raise ValueError("source file fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        try:
            validate_schema(self.parquet.schema_arrow, "train")
            if (self.parquet.num_row_groups != self.binding["row_groups"]
                    or self.parquet.metadata.num_rows != self.binding["rows"]):
                raise ValueError("source row count changed")
            self.index = dict(read_json(SOURCE_INDEX)["census"])
            if not self.allowed <= self.index.keys():
                raise ValueError("authorized sequence missing from source census")
            for seq in self.allowed:
                if self.parquet.metadata.row_group(self.index[seq]).num_rows != SEQUENCE_LENGTH:
                    raise ValueError("authorized row group is not a complete sequence")
        except BaseException:
            self.parquet.close()
            raise
        self.admission = admission

    def __call__(self, seq):
        if type(seq) is not int or seq not in self.allowed:
            raise PermissionError("sequence outside admitted Base/Meta; Screen/Confirm closed")
        self.admission.check()
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns):
            raise ValueError("source changed during run")
        table = self.parquet.read_row_group(self.index[seq], use_threads=False)
        keys = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if (len(keys) != SEQUENCE_LENGTH or np.any(keys != seq)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH))
                or mask.dtype != np.bool_ or not np.array_equal(mask, steps >= WARMUP_STEPS)):
            raise ValueError("source sequence key/order/mask changed")
        x = np.ascontiguousarray(np.column_stack([table[k].to_numpy() for k in FEATURE_NAMES]), dtype=np.float32)
        y = np.ascontiguousarray(np.column_stack([table[k].to_numpy() for k in TARGET_NAMES]), dtype=np.float32)
        if not np.isfinite(x).all() or not np.isfinite(y[mask]).all():
            raise ValueError("nonfinite source inputs or scored targets")
        return x, y, mask

    def close(self):
        self.parquet.close()


class Ledger:
    """One owner; fsync per event, hash-chain; existing accounting never truncated."""
    def __init__(self, directory, *, name="ledger.jsonl", append_existing=False):
        self.path = Path(directory) / name
        self.previous, self.count = "0" * 64, 0
        if append_existing and self.path.exists():
            verified = verify_ledger(self.path)
            self.previous, self.count = verified["last_event_sha256"], verified["events"]
        self.stream = self.path.open("a" if append_existing else "x", encoding="utf-8", newline="\n")
        self.lock = threading.Lock()

    def append(self, event, **details):
        with self.lock:
            if set(details) & {"index", "previous_sha256", "utc", "event", "sha256"}:
                raise ValueError("ledger event cannot overwrite chain metadata")
            record = {"index": self.count, "previous_sha256": self.previous,
                      "utc": utc_now(), "event": event, **details}
            record["sha256"] = canonical_hash(record)
            self.stream.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            self.stream.flush()
            os.fsync(self.stream.fileno())
            self.previous, self.count = record["sha256"], self.count + 1
            return record

    def close(self):
        self.stream.close()


def verify_ledger(path):
    previous, count = "0" * 64, 0
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError("truncated ledger")
            record = json.loads(line)
            digest = record.pop("sha256")
            if record["index"] != count or record["previous_sha256"] != previous or canonical_hash(record) != digest:
                raise ValueError("ledger hash-chain mismatch")
            previous, count = digest, count + 1
    if not count:
        raise ValueError("empty ledger")
    return {"events": count, "last_event_sha256": previous, "file_sha256": file_hash(path)}


def _sealed_inventory_errors(directory, sealed_files):
    directory = Path(directory).resolve()
    errors = []
    for name, entry in sealed_files.items():
        target = (directory / name).resolve()
        if not target.is_relative_to(directory):
            errors.append(f"sealed artifact leaves run directory: {name}")
            continue
        try:
            if not target.is_file():
                errors.append(f"sealed artifact missing: {name}")
            elif target.stat().st_size != entry["bytes"] or file_hash(target) != entry["sha256"]:
                errors.append(f"sealed artifact size/SHA mismatch: {name}")
        except OSError:
            errors.append(f"sealed artifact unreadable: {name}")
    return errors


class ArtifactRegistry:
    """Bind immutable stage files; include every surviving partial file on failure."""
    FINAL_FILES = {"ledger.jsonl", "artifact_manifest.json", "artifact_manifest.sha256"}

    def __init__(self, directory, ledger):
        self.directory = Path(directory).resolve()
        self.ledger, self.files = ledger, {}

    def seal(self, relative):
        original = self.directory / relative
        path = original.resolve()
        if (not path.is_relative_to(self.directory) or original.is_symlink()
                or (hasattr(original, "is_junction") and original.is_junction())):
            raise ValueError("artifact leaves run directory")
        name = path.relative_to(self.directory).as_posix()
        if name in self.FINAL_FILES:
            raise ValueError("final evidence uses the explicit closing protocol")
        digest = file_hash(path)
        if name in self.files and self.files[name]["sha256"] != digest:
            raise ValueError(f"sealed artifact changed: {name}")
        if name not in self.files:
            entry = {"sha256": digest, "bytes": path.stat().st_size}
            self.ledger.append("artifact_sealed", path=name, artifact_sha256=digest, bytes=entry["bytes"])
            self.files[name] = entry

    def finish(self, status, *, closing_check=None):
        errors = []
        for path in sorted(self.directory.rglob("*")):
            if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
                raise ValueError("symlink in evidence directory")
            if not path.is_file() or path.relative_to(self.directory).as_posix() in self.FINAL_FILES:
                continue
            name = path.relative_to(self.directory).as_posix()
            try:
                self.seal(name)
            except ValueError as error:
                errors.append(str(error))
        current = {p.relative_to(self.directory).as_posix(): {"sha256": file_hash(p), "bytes": p.stat().st_size}
                   for p in sorted(self.directory.rglob("*")) if p.is_file() and p.relative_to(self.directory).as_posix() not in self.FINAL_FILES}
        if closing_check:
            self.ledger.append("closing_resources", sample=closing_check())
        errors.extend(_sealed_inventory_errors(self.directory, self.files))
        if errors:
            # Preserve historical seals, including files absent from the current scan.
            status = "integrity_failure"
        self.ledger.append("evidence_closed", status=status, artifacts_sha256=canonical_hash(current), integrity_errors=errors)
        self.ledger.close()
        manifest = {"schema": "scale_run_artifacts_v1", "status": status, "files": current,
                    "sealed_files": self.files, "integrity_errors": errors,
                    "ledger": verify_ledger(self.directory / "ledger.jsonl")}
        path = self.directory / "artifact_manifest.json"
        write_json(path, manifest, exclusive=True)
        with (self.directory / "artifact_manifest.sha256").open("x", encoding="ascii") as stream:
            stream.write(file_hash(path) + "\n")
        return manifest


def verify_artifacts(directory):
    directory = Path(directory)
    path = directory / "artifact_manifest.json"
    manifest = read_json(path)
    if file_hash(path) != (directory / "artifact_manifest.sha256").read_text().strip():
        raise ValueError("artifact manifest SHA mismatch")
    if manifest["ledger"] != verify_ledger(directory / "ledger.jsonl"):
        raise ValueError("ledger changed after closure")
    if manifest["status"] == "integrity_failure" or manifest["integrity_errors"]:
        raise ValueError("run contains artifact drift")
    if any(p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()) for p in directory.rglob("*")):
        raise ValueError("linked evidence rejected")
    sealed_errors = _sealed_inventory_errors(directory, manifest["sealed_files"])
    if sealed_errors:
        raise ValueError("; ".join(sealed_errors))
    names = {p.relative_to(directory).as_posix() for p in directory.rglob("*")
             if p.is_file() and p.relative_to(directory).as_posix() not in ArtifactRegistry.FINAL_FILES}
    if names != set(manifest["files"]):
        raise ValueError("artifact inventory differs")
    for name, entry in manifest["files"].items():
        target = (directory / name).resolve()
        if not target.is_relative_to(directory.resolve()) or file_hash(target) != entry["sha256"]:
            raise ValueError("artifact SHA mismatch")
    return manifest


class RunAccounting:
    """Minimal permanent expenses across failed attempts; no failed model artifacts."""
    KEYS = ("cpu_seconds", "wall_seconds")

    def __init__(self, directory, run_id):
        self.ledger = Ledger(directory, name="execution_accounting.jsonl", append_existing=True)
        self.previous = dict.fromkeys(self.KEYS, 0.)
        if self.ledger.count:
            with self.ledger.path.open(encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    if record["event"] == "expenses":
                        for key in self.KEYS:
                            self.previous[key] += record["delta"][key]
        self.last, self.run_id = dict.fromkeys(self.KEYS, 0.), run_id
        self.ledger.append("attempt_started", run_id=run_id, previous_totals=self.previous)

    @classmethod
    def resume_interrupted(cls, directory, run_id):
        """Append telemetry to the same admitted attempt after process loss."""
        obj = cls.__new__(cls)
        obj.ledger = Ledger(directory, name="execution_accounting.jsonl", append_existing=True)
        records = [json.loads(line) for line in obj.ledger.path.read_text(encoding="utf-8").splitlines()]
        starts = [record for record in records
                  if record["event"] == "attempt_started" and record.get("run_id") == run_id]
        finishes = [record for record in records
                    if record["event"] == "attempt_finished" and record.get("run_id") == run_id]
        if len(starts) != 1 or finishes:
            obj.ledger.close()
            raise PermissionError("interrupted attempt is not uniquely open")
        obj.previous = dict.fromkeys(cls.KEYS, 0.)
        for record in records:
            if record["event"] == "expenses":
                for key in cls.KEYS:
                    obj.previous[key] += record["delta"][key]
        obj.last, obj.run_id = dict.fromkeys(cls.KEYS, 0.), run_id
        obj.ledger.append("attempt_recovery_started", run_id=run_id,
                          previous_totals=obj.previous)
        return obj

    def record(self, sample, stage):
        delta = {k: float(sample[k]) - self.last[k] for k in self.KEYS}
        if any(not np.isfinite(v) or v < 0 for v in delta.values()):
            raise ValueError("resource counters regressed or became unknown")
        self.ledger.append("expenses", run_id=self.run_id, stage=stage, delta=delta)
        self.last = {k: float(sample[k]) for k in self.KEYS}

    def cumulative(self, sample):
        return {**sample, **{k: sample[k] + self.previous[k] for k in self.KEYS}}

    def close(self, status, reason=None, manifest_sha256=None):
        self.ledger.append("attempt_finished", run_id=self.run_id, status=status, reason=reason,
                           manifest_sha256=manifest_sha256, measured=self.last,
                           gpu_seconds=None, gpu_measurement="not implemented; fit launch blocked pending budget decision")
        self.ledger.close()


def cleanup_owned(directory, parent, run_id):
    """Delete only this attempt, never canonical evidence or prior accounting."""
    parent, directory = Path(parent).resolve(), Path(directory)
    expected = parent / (".inflight_scale_" + run_id)
    resolved = directory.resolve()
    if resolved != expected or not resolved.is_relative_to(parent) or not run_id.isalnum():
        raise ValueError("refuse cleanup outside exact owned attempt")
    marker = read_json(resolved / "owner.json")
    if marker != {"run_id": run_id, "parent": str(parent)}:
        raise ValueError("attempt ownership not proven")
    for item in [directory, *directory.rglob("*")]:
        if item.is_symlink() or (hasattr(item, "is_junction") and item.is_junction()) or not item.resolve().is_relative_to(resolved):
            raise ValueError("refuse cleanup across a link/junction")
    shutil.rmtree(resolved)


def publish_owned(directory, destination, run_id):
    directory, destination = Path(directory), Path(destination)
    if destination.exists():
        raise FileExistsError("canonical result already exists; no overwrite")
    expected = destination.parent.resolve() / (".inflight_scale_" + run_id)
    if directory.resolve() != expected:
        raise ValueError("publication source is not this owned attempt")
    if read_json(directory / "owner.json") != {"run_id": run_id, "parent": str(destination.parent.resolve())}:
        raise ValueError("publication ownership mismatch")
    manifest = verify_artifacts(directory)
    if manifest["status"] != "completed":
        raise ValueError("only verified complete evidence can be published")
    # Same-parent NTFS rename publishes the complete directory atomically.
    directory.rename(destination)

"""P4 data views over authenticated P2 memberships and immutable preprocessing.

P2/P3 adapters cannot accept this new split or loss experiment. This adapter
reuses ResearchStore's reader/features, but writes only in P4 and never opens
the newly reserved Confirm. Cache restoration has one explicit writer.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import time

import numpy as np
import pyarrow.parquet as pq

from .data import footer_sha256, validate_schema
from .paths import load_data_paths
from .research import (EVIDENCE, ROOT, ResearchStore, canonical_hash,
                       expanded_features, file_hash, utc_now, write_json)

P4 = EVIDENCE / "P4"
SPLIT = ROOT / "configs/research_wave2_split.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def checked_file(relative, expected, base=ROOT):
    path = (Path(base) / relative).resolve()
    if not path.is_relative_to(Path(base).resolve()) or file_hash(path) != expected:
        raise ValueError(f"frozen artifact changed or outside root: {relative}")
    return path


def split_manifest():
    value = read(SPLIT)
    if (value.get("status") != "frozen" or value.get("run_permission") is not True
            or value.get("confirm_open") is not False):
        raise PermissionError("P4 split must be frozen with Confirm closed")
    if canonical_hash({k: v for k, v in value.items() if k != "payload_sha256"}) != value["payload_sha256"]:
        raise ValueError("P4 split payload changed")
    for name, digest in value["source_sha256"].items():
        checked_file(name, digest)
    roles = value["memberships"]
    flat = [key for values in roles.values() for key in values]
    if (len(flat) != len(set(flat)) or any(type(key) is not int for key in flat)
            or {k: len(v) for k, v in roles.items()} != {"fit": 512, "tune": 128, "compare": 256, "confirm": 768}
            or canonical_hash(roles) != value["membership_sha256"]):
        raise ValueError("P4 memberships differ from the frozen partition")
    return value


def validate_code_lock():
    lock = read(P4 / "implementation.json")
    if lock.get("status") != "frozen" or lock.get("run_permission") is not True:
        raise PermissionError("P4 implementation is not admitted")
    for name, digest in lock["code_sha256"].items():
        checked_file(name, digest)
    for name, digest in lock["artifact_sha256"].items():
        checked_file(name, digest)
    if lock["split_sha256"] != file_hash(SPLIT):
        raise ValueError("P4 split changed after implementation freeze")
    return lock


def validate_compare_gate():
    # Each worker validates all code on construction and at completion. Per-row
    # access authenticates the small immutable selection gate, not all models.
    lock = read(P4 / "implementation.json")
    gate = read(P4 / "compare_open.json")
    if gate["implementation_sha256"] != file_hash(P4 / "implementation.json"):
        raise ValueError("Compare implementation binding changed")
    if set(gate["selection_sha256"]) != set(lock["recipe_order"]):
        raise ValueError("Compare needs all planned selections")
    for key, digest in gate["selection_sha256"].items():
        checked_file(f"selections/{key}.json", digest, P4)
    return gate


class ContinuationStore(ResearchStore):
    """One P4 cache, no refit and no write to the old evidence."""

    def __init__(self, *, preparing=False):
        self.root, self.stage = P4, "P4"
        self.protocol = read(P4 / "protocol.json")
        manifest = split_manifest()
        validate_code_lock()
        if (self.protocol["memberships"] != manifest["memberships"]
                or self.protocol["source_manifest_sha256"] != file_hash(SPLIT)
                or self.protocol["source_p2_ready_sha256"] != file_hash(EVIDENCE / "P2/ready.json")):
            raise ValueError("P4 data protocol differs from frozen lineage")
        self._roles = {key: role for role, ids in manifest["memberships"].items() for key in ids}
        self.cache = P4 / "cache"
        self.preparing, self._verified = preparing, set()
        self._verified_x0, self.input_hashes = set(), {}
        self.path = load_data_paths().train
        source = manifest["source"]["observed"]
        if self.path.stat().st_size != source["bytes"] or footer_sha256(self.path) != source["footer_sha256"]:
            raise ValueError("train source changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        self.index = self._index()
        self.scalers = {}
        self._load_scalers()
        old_ready = read(EVIDENCE / "P2/ready.json")
        self.expected_raw = dict(old_ready["source_array_hashes"])
        compare_path = EVIDENCE / "P2/compare_source_arrays.json"
        verified = read(EVIDENCE / "P2/cache_verification.json")
        if verified["sources"]["compare_source_arrays.json"] != file_hash(compare_path):
            raise ValueError("historical Compare raw hashes changed")
        self.expected_raw.update(read(compare_path)["arrays"])
        for rep, digest in old_ready["scaler_sha256"].items():
            checked_file(f"scaler_{rep}.npz", digest, P4)
        checked_file("weight_mean.npy", old_ready["weight_mean_sha256"], P4)
        if not preparing:
            preparation = read(P4 / "prepared_files.json")
            if preparation["implementation_sha256"] != file_hash(P4 / "implementation.json"):
                raise ValueError("preparation refers to a different implementation")
            for name, digest in preparation["file_sha256"].items():
                checked_file(name, digest, P4)
            ready = read(P4 / "ready.json")
            if ready["protocol_sha256"] != file_hash(P4 / "protocol.json"):
                raise ValueError("P4 readiness binding changed")
            self.input_hashes = dict(ready["input_array_sha256"])

    def _check_access(self, seq_ix):
        role = self._roles.get(seq_ix)
        if role is None:
            raise ValueError("sequence outside P4")
        if role == "confirm":
            raise PermissionError("new Confirm stays closed throughout P4 development")
        if role == "compare":
            validate_compare_gate()
            if not self.preparing:
                receipt = read(P4 / "compare_ready.json")
                if receipt["gate_sha256"] != file_hash(P4 / "compare_open.json"):
                    raise ValueError("Compare cache refers to a different gate")
                self.input_hashes.update(receipt["input_array_sha256"])

    def _raw(self, seq_ix):
        self._check_access(seq_ix)
        directory = self.cache / "raw" / str(seq_ix)
        if not self.preparing and not (directory / "complete.json").is_file():
            raise PermissionError("only the coordinator may restore a missing cache sequence")
        result = super()._raw(seq_ix)
        if seq_ix not in self._verified:
            actual = {name: file_hash(directory / f"{name}.npy") for name in ("x", "y", "mask")}
            if actual != self.expected_raw[str(seq_ix)] or actual != self.raw_hash(seq_ix):
                raise ValueError("restored raw arrays differ from P2 evidence")
            self._verified.add(seq_ix)
        return result

    def get(self, seq_ix, representation="X0"):
        if representation not in ("X0", "X1"):
            raise ValueError("unknown representation")
        raw, y, mask = self._raw(seq_ix)
        # X1 is needed only for diagnostics; avoid a persistent 32 GB copy.
        if representation == "X1":
            mean, scale = self.scalers[representation]
            return (expanded_features(raw, representation) - mean) / scale, y, mask
        path = self.cache / "X0" / f"{seq_ix}.npy"
        if not self.preparing and not path.is_file():
            raise PermissionError("only the coordinator may restore transformed inputs")
        result = super().get(seq_ix, representation)
        if seq_ix not in self._verified_x0:
            if self.preparing:
                mean, scale = self.scalers["X0"]
                if not np.array_equal(result[0], (np.asarray(raw) - mean) / scale):
                    raise ValueError("restored X0 differs from frozen scaler arithmetic")
                self.input_hashes[str(seq_ix)] = file_hash(path)
            elif file_hash(path) != self.input_hashes[str(seq_ix)]:
                raise ValueError("X0 cache changed after preparation")
            self._verified_x0.add(seq_ix)
        return result


class RecipeStore:
    """Per-recipe trainer binding; all workers share immutable P4 data."""

    def __init__(self, recipe_id):
        if (P4 / "compare_open.json").exists():
            raise PermissionError("P4 training views close when Compare opens")
        if recipe_id not in validate_code_lock()["recipe_order"]:
            raise ValueError("unplanned P4 recipe")
        self.base = ContinuationStore()
        self.root = P4 / "recipes" / recipe_id
        self.protocol = read(self.root / "protocol.json")
        if self.protocol["memberships"] != self.base.protocol["memberships"]:
            raise ValueError("recipe membership changed")
        self.weight_mean, self.scalers = self.base.weight_mean, self.base.scalers

    def ids(self, role):
        return self.base.ids(role)

    def get(self, seq_ix, representation="X0"):
        return self.base.get(seq_ix, representation)

    def iter_sequences(self, role, representation="X0"):
        return self.base.iter_sequences(role, representation)


def prepare_data():
    """Restore Fit/Tune with exact P2 raw/scaler SHA; no learned transformation."""
    lock = validate_code_lock()
    if (P4 / "ready.json").exists():
        raise FileExistsError("P4 is already prepared")
    started = time.monotonic()
    old = EVIDENCE / "P2"
    for name in ("scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy"):
        destination = P4 / name
        if destination.exists():
            if file_hash(destination) != file_hash(old / name):
                raise ValueError("incomplete preparation has a different scaler")
        else:
            shutil.copyfile(old / name, destination)
    store = ContinuationStore(preparing=True)
    hashes = {}
    for role in ("fit", "tune"):
        for number, key in enumerate(store.ids(role), 1):
            store.get(key, "X0")
            hashes[str(key)] = store.raw_hash(key)
            if number % 64 == 0:
                print(json.dumps({"role": role, "restored": number}), flush=True)
    old_ready = read(old / "ready.json")
    ready = {"status": "ready", "created_utc": utc_now(), "protocol_sha256": file_hash(P4 / "protocol.json"),
             "scaler_sha256": old_ready["scaler_sha256"], "weight_mean_sha256": old_ready["weight_mean_sha256"],
             "source_array_hashes": hashes, "input_array_sha256": store.input_hashes,
             "preprocessing_refit": False,
             "previous_ready_sha256": file_hash(old / "ready.json"),
             "wall_seconds": time.monotonic() - started, "compare_values_read": False,
             "confirm_values_read": False}
    for key in lock["recipe_order"]:
        view = P4 / "recipes" / key
        for name in ("scaler_X0.npz", "weight_mean.npy"):
            shutil.copyfile(P4 / name, view / name)
        view_ready = dict(ready, protocol_sha256=file_hash(view / "protocol.json"))
        write_json(view / "ready.json", view_ready, exclusive=True)
    write_json(P4 / "ready.json", ready, exclusive=True)
    prepared = [P4 / "ready.json", P4 / "weight_mean.npy", P4 / "scaler_X0.npz", P4 / "scaler_X1.npz"]
    for key in lock["recipe_order"]:
        prepared.extend(P4 / "recipes" / key / name for name in ("ready.json", "weight_mean.npy", "scaler_X0.npz"))
    write_json(P4 / "prepared_files.json", {
        "implementation_sha256": file_hash(P4 / "implementation.json"),
        "file_sha256": {p.relative_to(P4).as_posix(): file_hash(p) for p in prepared},
    }, exclusive=True)
    return ready

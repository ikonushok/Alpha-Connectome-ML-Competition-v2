"""R4 stage bindings and one-writer, authenticated X0/X1 cache.

P4 remains historical. Only this stage's coordinator restores raw/derived arrays;
workers read cache files without opening Parquet or fitting transformations.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import time
import uuid

import numpy as np

from .research import (ROOT, EVIDENCE, ResearchStore, canonical_hash, expanded_features,
                       file_hash, utc_now, versions, write_json)

R4 = EVIDENCE / "R4"
SPLIT = ROOT / "configs/research_wave2_split.json"
SPLIT_SHA = "20ba61747365f63594498f6a6e015538307a939f29b9ad96892b8f70070703e4"
REPRESENTATIONS = {"X0": 112, "X1": 448}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def within(base, name):
    base = Path(base).resolve()
    path = (base / name).resolve()
    if not path.is_relative_to(base):
        raise ValueError("path leaves its bound root")
    return path


def checked_file(name, digest, base=ROOT):
    path = within(base, name)
    if file_hash(path) != digest:
        raise ValueError(f"SHA mismatch: {name}")
    return path


def split_manifest():
    if file_hash(SPLIT) != SPLIT_SHA:
        raise ValueError("R4 must reuse the coordinator's exact wave2 split")
    value = read(SPLIT)
    if value["status"] != "frozen" or value["confirm_open"] is not False:
        raise PermissionError("split is not frozen with Confirm closed")
    if canonical_hash({k: v for k, v in value.items() if k != "payload_sha256"}) != value["payload_sha256"]:
        raise ValueError("split payload SHA mismatch")
    members = value["memberships"]
    flat = [i for ids in members.values() for i in ids]
    if ({r: len(ids) for r, ids in members.items()} != {"fit": 512, "tune": 128, "compare": 256, "confirm": 768}
            or any(type(i) is not int for i in flat) or len(flat) != len(set(flat))
            or canonical_hash(members) != value["membership_sha256"]):
        raise ValueError("invalid whole-sequence partition")
    return value


def closed_confirm():
    if (R4 / "confirm_open.json").exists():
        raise PermissionError("R4 has no Confirm-opening action")


def validate_code_lock():
    closed_confirm()
    lock = read(R4 / "implementation.json")
    if lock.get("schema") != "research_r4_implementation_v1" or lock.get("status") != "frozen":
        raise PermissionError("R4 implementation is not frozen")
    if lock["split_sha256"] != file_hash(SPLIT) or lock["versions"] != versions():
        raise ValueError("R4 split/environment changed")
    for kind in ("code_sha256", "artifact_sha256"):
        for name, digest in lock[kind].items():
            checked_file(name, digest)
    for name, digest in lock["code_sha256"].items():
        checked_file(name, digest, R4 / "source_snapshot")
    return lock


def require_review(action=None):
    lock = validate_code_lock()
    review = read(R4 / "implementation_review.json")
    if (review.get("schema") != "research_r4_review_v1"
            or review.get("status") not in ("PASS", "PASS_WITH_RISKS")
            or review.get("independent") is not True or review.get("run_permission") is not True
            or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip()
            or review.get("implementation_sha256") != file_hash(R4 / "implementation.json")
            or review.get("code_sha256") != lock["code_sha256"]
            or review.get("artifact_sha256") != lock["artifact_sha256"]
            or (action is not None and action not in review.get("allowed_actions", []))):
        raise PermissionError("matching independent R4 review/admission required")
    return lock


def assert_fit_open():
    closed_confirm()
    if (R4 / "compare_open.json").exists():
        raise PermissionError("all R4 Fit/Tune views close when Compare opens")


def validate_compare_gate():
    closed_confirm()
    lock = read(R4 / "implementation.json")
    gate = read(R4 / "compare_open.json")
    if (gate.get("implementation_sha256") != file_hash(R4 / "implementation.json")
            or gate.get("role") != "compare" or gate.get("confirm_open") is not False
            or set(gate.get("selection_sha256", {})) != set(lock["recipe_order"])):
        raise PermissionError("Compare requires all six locked selections")
    for key, digest in gate["selection_sha256"].items():
        checked_file(f"selections/{key}.json", digest, R4)
    return gate


@contextmanager
def exclusive_slot(name, count=1):
    """Owned active-operation markers, never reclaim somebody else's stale lock."""
    token = uuid.uuid4().hex
    chosen = None
    R4.mkdir(parents=True, exist_ok=True)
    for number in range(count):
        path = R4 / f".{name}_{number}.lock"
        try:
            write_json(path, {"pid": os.getpid(), "token": token, "utc": utc_now()}, exclusive=True)
            chosen = path
            break
        except FileExistsError:
            continue
    if chosen is None:
        raise PermissionError(f"all {name} slots occupied; coordinator must schedule or inspect stale owners")
    try:
        yield
    finally:
        if read(chosen).get("token") != token:
            raise ValueError("owned operation lock changed")
        chosen.unlink()


class R4Store(ResearchStore):
    def __init__(self, *, preparing=False, phase="fit_tune"):
        if phase not in ("fit_tune", "compare"):
            raise ValueError("R4 supports Fit/Tune and admitted Compare only")
        require_review("prepare" if preparing and phase == "fit_tune" else
                       "open-compare" if preparing else "fit" if phase == "fit_tune" else "evaluate")
        self.stage, self.root, self.cache = "R4", R4, R4 / "cache"
        self.preparing, self.phase = preparing, phase
        self.protocol = read(R4 / "protocol.json")
        split = split_manifest()
        if (self.protocol["memberships"] != split["memberships"]
                or self.protocol["source_manifest_sha256"] != file_hash(SPLIT)
                or self.protocol["source_p2_ready_sha256"] != file_hash(EVIDENCE / "P2/ready.json")):
            raise ValueError("R4 data lineage changed")
        self._roles = {i: role for role, ids in self.protocol["memberships"].items() for i in ids}
        self._verified_raw, self._verified_inputs = set(), set()
        self.input_hashes = {rep: {} for rep in REPRESENTATIONS}
        old_ready = read(EVIDENCE / "P2/ready.json")
        self.expected_raw = dict(old_ready["source_array_hashes"])
        verification = read(EVIDENCE / "P2/cache_verification.json")
        compare_hashes = EVIDENCE / "P2/compare_source_arrays.json"
        checked_file(compare_hashes, verification["sources"]["compare_source_arrays.json"])
        self.expected_raw.update(read(compare_hashes)["arrays"])
        self.scalers = {}
        for rep, width in REPRESENTATIONS.items():
            path = checked_file(f"scaler_{rep}.npz", old_ready["scaler_sha256"][rep], R4)
            with np.load(path, allow_pickle=False) as values:
                mean, scale = values["mean"].copy(), values["scale"].copy()
            if (mean.dtype != np.float32 or scale.dtype != np.float32 or mean.shape != (width,)
                    or scale.shape != (width,) or not np.isfinite(mean).all()
                    or not np.isfinite(scale).all() or np.any(scale <= 0)):
                raise ValueError("invalid immutable P2 scaler")
            self.scalers[rep] = (mean, scale)
        self.weight_mean = np.load(checked_file("weight_mean.npy", old_ready["weight_mean_sha256"], R4), allow_pickle=False)
        if (self.weight_mean.dtype != np.float32 or self.weight_mean.shape != (2,)
                or not np.isfinite(self.weight_mean).all() or np.any(self.weight_mean <= 0)):
            raise ValueError("invalid immutable P2 weight means")
        if phase == "fit_tune":
            assert_fit_open()
        else:
            validate_compare_gate()
        self.parquet = None
        if preparing:
            # Only the explicit coordinator writer ever opens the external file.
            import pyarrow.parquet as pq
            from .data import footer_sha256, validate_schema
            from .paths import load_data_paths
            self.path = load_data_paths().train
            source = self.protocol["source"]["observed"]
            if self.path.stat().st_size != source["bytes"] or footer_sha256(self.path) != source["footer_sha256"]:
                raise ValueError("source Parquet fingerprint changed")
            self.parquet = pq.ParquetFile(self.path)
            validate_schema(self.parquet.schema_arrow, "train")
            census = read(EVIDENCE / "source_index.json")["census"]
            if canonical_hash(census) != source["census_sha256"]:
                raise ValueError("source census changed")
            self.index = dict(census)
        else:
            files = read(R4 / "prepared_files.json")
            if files["implementation_sha256"] != file_hash(R4 / "implementation.json"):
                raise ValueError("prepared data has a different implementation")
            for name, digest in files["file_sha256"].items():
                checked_file(name, digest, R4)
            ready = read(R4 / "ready.json")
            if ready["protocol_sha256"] != file_hash(R4 / "protocol.json"):
                raise ValueError("prepared protocol changed")
            if phase == "compare":
                receipt = read(R4 / "compare_ready.json")
                if receipt["gate_sha256"] != file_hash(R4 / "compare_open.json"):
                    raise ValueError("Compare cache has a different gate")
                ready = receipt
            self.input_hashes = ready["input_array_sha256"]
            expected_ids = set(self.ids("compare") if phase == "compare" else self.ids("fit") + self.ids("tune"))
            if (set(self.input_hashes) != set(REPRESENTATIONS)
                    or any(set(hashes) != set(map(str, expected_ids)) for hashes in self.input_hashes.values())
                    or ready["source_array_hashes"] != {str(i): self.expected_raw[str(i)] for i in expected_ids}
                    or ready["implementation_sha256"] != file_hash(R4 / "implementation.json")
                    or ready["protocol_sha256"] != file_hash(R4 / "protocol.json")):
                raise ValueError("prepared cache membership incomplete")

    def ids(self, role):
        if role == "confirm":
            raise PermissionError("new Confirm is not available to R4")
        if role not in (("fit", "tune") if self.phase == "fit_tune" else ("compare",)):
            raise PermissionError("role is outside this store view")
        if self.phase == "fit_tune":
            assert_fit_open()
        else:
            validate_compare_gate()
        return list(self.protocol["memberships"][role])

    def _check_access(self, seq_ix):
        role = self._roles.get(seq_ix)
        if role is None or role == "confirm":
            raise PermissionError("sequence is outside admitted R4 development")
        if seq_ix not in self.ids(role):
            raise PermissionError("sequence is outside this store view")

    def _raw(self, seq_ix):
        self._check_access(seq_ix)
        directory = self.cache / "raw" / str(seq_ix)
        if self.preparing:
            result = super()._raw(seq_ix)
        else:
            if not (directory / "complete.json").is_file():
                raise PermissionError("read-only worker cannot restore raw cache")
            result = tuple(np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
                           for name in ("x", "y", "mask"))
        if seq_ix not in self._verified_raw:
            actual = {name: file_hash(directory / f"{name}.npy") for name in ("x", "y", "mask")}
            if actual != self.expected_raw[str(seq_ix)] or actual != self.raw_hash(seq_ix):
                raise ValueError("raw cache differs from frozen P2 arrays")
            self._verified_raw.add(seq_ix)
        return result

    def get(self, seq_ix, representation="X0"):
        if representation not in REPRESENTATIONS:
            raise ValueError("unknown feature representation")
        raw, y, mask = self._raw(seq_ix)
        path = self.cache / representation / f"{seq_ix}.npy"
        if not path.is_file():
            if not self.preparing:
                raise PermissionError("read-only worker cannot restore feature cache")
            mean, scale = self.scalers[representation]
            values = (expanded_features(raw, representation) - mean) / scale
            if values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError("invalid expanded/scaled inputs")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                np.save(stream, values, allow_pickle=False)
        result = np.load(path, mmap_mode="r", allow_pickle=False)
        key = (seq_ix, representation)
        if key not in self._verified_inputs:
            if result.dtype != np.float32 or result.shape != (20000, REPRESENTATIONS[representation]):
                raise ValueError("invalid full-sequence cache shape/dtype")
            if self.preparing:
                mean, scale = self.scalers[representation]
                if not np.array_equal(result, (expanded_features(raw, representation) - mean) / scale):
                    raise ValueError("feature cache differs from canonical causal arithmetic")
                self.input_hashes[representation][str(seq_ix)] = file_hash(path)
            elif file_hash(path) != self.input_hashes[representation][str(seq_ix)]:
                raise ValueError("feature cache changed after preparation")
            self._verified_inputs.add(key)
        return result, y, mask

    def close(self):
        if self.parquet is not None:
            self.parquet.close()


class RecipeStore:
    """Explicit trainer binding, shared immutable data, no representation aliasing."""
    def __init__(self, recipe_id):
        lock = require_review("fit")
        assert_fit_open()
        if recipe_id not in lock["recipe_order"]:
            raise ValueError("unplanned R4 recipe")
        self.root, self.stage = R4 / "recipes" / recipe_id, "R4"
        self.recipe_id = recipe_id
        self.recipe = read(self.root / "recipe.json")
        self.representation = self.recipe["recipes"][recipe_id]["representation"]
        self.protocol = read(self.root / "protocol.json")
        if self.protocol["source_recipe_sha256"] != file_hash(self.root / "recipe.json"):
            raise ValueError("recipe protocol binding changed")
        self.base = R4Store()
        if self.protocol["memberships"] != self.base.protocol["memberships"]:
            raise ValueError("recipe memberships differ from shared stage")
        self.weight_mean, self.scalers = self.base.weight_mean, self.base.scalers

    def ids(self, role):
        assert_fit_open()
        if role not in ("fit", "tune"):
            raise PermissionError("training worker may read only Fit/Tune")
        return self.base.ids(role)

    def get(self, seq_ix, representation="X0"):
        assert_fit_open()
        if representation != self.representation:
            raise ValueError("requested features differ from explicit recipe representation")
        return self.base.get(seq_ix, representation)

    def iter_sequences(self, role, representation="X0"):
        for seq_ix in self.ids(role):
            yield seq_ix, *self.get(seq_ix, representation)

    def close(self):
        self.base.close()


def prepare_data(phase="fit_tune"):
    action = "prepare" if phase == "fit_tune" else "open-compare"
    lock = require_review(action)
    result_name = "ready.json" if phase == "fit_tune" else "compare_ready.json"
    if (R4 / result_name).exists():
        raise FileExistsError("this data view is already prepared")
    with exclusive_slot("data_writer"):
        started = time.monotonic()
        old = EVIDENCE / "P2"
        old_ready = read(old / "ready.json")
        for name in ("scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy"):
            destination = R4 / name
            if destination.exists():
                if file_hash(destination) != file_hash(old / name):
                    raise ValueError("immutable preprocessing copy changed")
            else:
                shutil.copyfile(old / name, destination)
        store = R4Store(preparing=True, phase=phase)
        hashes = {}
        try:
            for role in (("fit", "tune") if phase == "fit_tune" else ("compare",)):
                for number, seq in enumerate(store.ids(role), 1):
                    for rep in REPRESENTATIONS:
                        store.get(seq, rep)
                    hashes[str(seq)] = store.raw_hash(seq)
                    if number % 64 == 0:
                        print(json.dumps({"stage": "R4", "role": role, "restored": number}), flush=True)
            result = {"status": "ready", "stage": "R4", "protocol_sha256": file_hash(R4 / "protocol.json"),
                "implementation_sha256": file_hash(R4 / "implementation.json"),
                "scaler_sha256": old_ready["scaler_sha256"], "weight_mean_sha256": old_ready["weight_mean_sha256"],
                "source_array_hashes": hashes, "input_array_sha256": store.input_hashes,
                "previous_ready_sha256": file_hash(old / "ready.json"), "preprocessing_refit": False,
                "confirm_values_read": False, "compare_values_read": phase == "compare",
                "wall_seconds": time.monotonic() - started, "created_utc": utc_now()}
            require_review(action)
            if phase == "compare":
                validate_compare_gate()
                result["gate_sha256"] = file_hash(R4 / "compare_open.json")
            else:
                assert_fit_open()
                prepared = [R4 / "ready.json", *[R4 / name for name in ("scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy")]]
                for key in lock["recipe_order"]:
                    view = R4 / "recipes" / key
                    rep = read(view / "recipe.json")["recipes"][key]["representation"]
                    for name in (f"scaler_{rep}.npz", "weight_mean.npy"):
                        shutil.copyfile(R4 / name, view / name)
                        prepared.append(view / name)
                    write_json(view / "ready.json", dict(result, protocol_sha256=file_hash(view / "protocol.json")), exclusive=True)
                    prepared.append(view / "ready.json")
            write_json(R4 / result_name, result, exclusive=True)
            if phase == "fit_tune":
                write_json(R4 / "prepared_files.json", {"implementation_sha256": file_hash(R4 / "implementation.json"),
                    "file_sha256": {p.relative_to(R4).as_posix(): file_hash(p) for p in prepared}}, exclusive=True)
            return result
        finally:
            store.close()

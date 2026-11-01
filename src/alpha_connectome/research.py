"""Shared, bounded data/scaler/evaluation path for the authorized research.

ResearchStore never opens an evaluation role before its explicit local barrier.
The source recipes remain immutable preparation records; protocol.json is the
effective authorization/binding, created before any learned preprocessing.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import tomllib

import numpy as np
import pyarrow.parquet as pq

from .data import SEQUENCE_LENGTH, WARMUP_STEPS, footer_sha256, validate_schema
from .features import FEATURE_NAMES, TARGET_NAMES
from .metric import GlobalWeightedPearson
from .paths import PROJECT_ROOT, load_data_paths

ROOT = PROJECT_ROOT
EVIDENCE = ROOT / "artifacts/runs/research_20261101"
MOMENT_NAMES = ("weight", "mean_y", "mean_p", "yy", "pp", "yp")


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(",", ":")).encode()).hexdigest()


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value, *, exclusive=False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def versions() -> dict:
    names = ("numpy", "pyarrow", "scipy", "torch", "lightgbm")
    result = {"python": platform.python_version(), "platform": platform.platform()}
    for name in names:
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result


def expanded_features(raw: np.ndarray, representation: str) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != len(FEATURE_NAMES) or len(raw) == 0:
        raise ValueError("expected nonempty [steps,112] input")
    if representation == "X0":
        return raw
    if representation != "X1":
        raise ValueError(f"unknown representation {representation}")
    # lfilter implements a float32 first-order causal recursion. Initial row is
    # assigned exactly, not rounded by an artificial zero-history update.
    from scipy.signal import lfilter

    result = np.empty((len(raw), 4 * len(FEATURE_NAMES)), dtype=np.float32)
    result[:, :112] = raw
    result[0, 112:224] = 0
    result[1:, 112:224] = raw[1:] - raw[:-1]
    for block, period in enumerate((16, 128), start=2):
        alpha = np.float32(2 / (period + 1))
        beta = np.float32(1) - alpha
        result[0, block * 112:(block + 1) * 112] = raw[0]
        if len(raw) > 1:
            ema, _ = lfilter(np.array([alpha], np.float32),
                             np.array([1, -beta], np.float32), raw[1:], axis=0,
                             zi=(beta * raw[0])[None, :])
            result[1:, block * 112:(block + 1) * 112] = ema
    return result


class PopulationMoments:
    def __init__(self, dimensions: int):
        self.count = 0
        self.mean = np.zeros(dimensions, np.float64)
        self.m2 = np.zeros(dimensions, np.float64)

    def update(self, values):
        values = np.asarray(values, dtype=np.float64)
        count = len(values)
        if not count:
            return
        mean = values.mean(axis=0)
        delta = mean - self.mean
        centered = values - mean
        self.m2 += np.einsum("ij,ij->j", centered, centered)
        self.m2 += delta * delta * (self.count * count / (self.count + count))
        self.mean += delta * (count / (self.count + count))
        self.count += count

    def scaler(self):
        if not self.count:
            raise ValueError("empty scaler fit")
        scale = np.sqrt(np.maximum(self.m2 / self.count, 0)).astype(np.float32)
        scale[scale == 0] = 1
        mean = self.mean.astype(np.float32)
        if not np.isfinite(mean).all() or not np.isfinite(scale).all():
            raise ValueError("nonfinite scaler")
        return mean, scale


def _load_source_manifest():
    path = ROOT / "configs/pilot_wave1_split.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if canonical_hash({k: v for k, v in manifest.items() if k != "payload_sha256"}) != manifest["payload_sha256"]:
        raise ValueError("source manifest payload changed")
    if file_hash(ROOT / manifest["recipe_config"]) != manifest["recipe_sha256"]:
        raise ValueError("source recipe changed")
    if file_hash(ROOT / manifest["generator"]) != manifest["generator_sha256"]:
        raise ValueError("source split generator changed")
    ids = [i for group in manifest["pool_seq_ix"].values() for i in group]
    if len(ids) != len(set(ids)):
        raise ValueError("overlapping pools")
    if canonical_hash(manifest["active_seq_ix"]) != manifest["active_membership_sha256"]:
        raise ValueError("membership hash mismatch")
    return manifest


def prepare_research() -> dict:
    """Freeze P1 and prepare only Fit/Tune; no Compare/Meta/Confirm values."""
    started = time.monotonic()
    manifest = _load_source_manifest()
    root = EVIDENCE / "P1"
    root.mkdir(parents=True, exist_ok=True)
    protocol_path = root / "protocol.json"
    effective = {
        "id": "research_20261101/P1", "status": "frozen",
        "authorization": "docs/methodology.md section 8; user autonomous research mandate",
        "budget": "open_by_explicit_user_request", "run_permission": True,
        "source_manifest_sha256": file_hash(ROOT / "configs/pilot_wave1_split.json"),
        "source_recipe_sha256": manifest["recipe_sha256"],
        "memberships": manifest["active_seq_ix"],
        "membership_sha256": manifest["active_membership_sha256"],
        "source": manifest["source"], "versions": versions(),
        "preprocessing_code_sha256": file_hash(__file__),
        "scorer_sha256": file_hash(ROOT / "src/alpha_connectome/metric.py"),
        "feature_engine": "float32 scipy.signal.lfilter, exact first-row initialization",
        "device": {"neural_fit": "cuda:0", "tree_linear_fit": "cpu", "dtype": "float32"},
        "prior_holdout_independence": "unknown",
        "compare_barrier": "all six choices locked before first compare read",
    }
    if any(effective["versions"][name] is None for name in ("scipy", "torch", "lightgbm")):
        raise RuntimeError("install and verify research backends before freezing")
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text(encoding="utf-8"))
        if {k: v for k, v in existing.items() if k != "frozen_utc"} != effective:
            raise ValueError("frozen P1 protocol differs; use explicit revision, never overwrite")
    else:
        write_json(protocol_path, {**effective, "frozen_utc": utc_now()}, exclusive=True)
    store = ResearchStore("P1", preparing=True)
    moments = {"X0": PopulationMoments(112), "X1": PopulationMoments(448)}
    weight_sum = np.zeros(2, np.float64)
    scored_rows = 0
    source_hashes = {}
    for number, seq_ix in enumerate(store.ids("fit"), 1):
        raw, y, mask = store._raw(seq_ix)
        source_hashes[str(seq_ix)] = store.raw_hash(seq_ix)
        for representation, accumulator in moments.items():
            accumulator.update(expanded_features(raw, representation))
        clipped = np.clip(y[mask], -2, 2)
        weight_sum += np.abs(clipped).astype(np.float64).sum(axis=0)
        scored_rows += int(mask.sum())
        if number % 16 == 0:
            print(json.dumps({"prepare_fit": number, "total": 128}), flush=True)
    weight_mean = (weight_sum / scored_rows).astype(np.float32)
    if np.any(weight_mean <= 0) or not np.isfinite(weight_mean).all():
        raise ValueError("invalid Fit target weights")
    for representation, accumulator in moments.items():
        mean, scale = accumulator.scaler()
        path = root / f"scaler_{representation}.npz"
        if path.exists():
            with np.load(path) as old:
                if not np.array_equal(mean, old["mean"]) or not np.array_equal(scale, old["scale"]):
                    raise ValueError("previous scaler differs")
        else:
            np.savez(path, mean=mean, scale=scale, count=np.int64(accumulator.count))
    np.save(root / "weight_mean.npy", weight_mean)
    store._load_scalers()
    for role in ("fit", "tune"):
        for number, seq_ix in enumerate(store.ids(role), 1):
            for representation in ("X0", "X1"):
                store.get(seq_ix, representation)
            source_hashes[str(seq_ix)] = store.raw_hash(seq_ix)
            if number % 16 == 0:
                print(json.dumps({"cache_role": role, "sequences": number}), flush=True)
    result = {"status": "ready", "created_utc": utc_now(),
              "wall_seconds": time.monotonic() - started, "fit_scored_rows": scored_rows,
              "weight_mean": weight_mean.tolist(), "source_array_hashes": source_hashes,
              "scaler_sha256": {r: file_hash(root / f"scaler_{r}.npz") for r in moments},
              "protocol_sha256": file_hash(protocol_path),
              "compare_values_read": False}
    write_json(root / "ready.json", result)
    return result


class ResearchStore:
    def __init__(self, stage="P1", *, preparing=False):
        if stage != "P1":
            raise ValueError("stage needs its own frozen binding before use")
        self.stage = stage
        self.root = EVIDENCE / stage
        self.protocol = json.loads((self.root / "protocol.json").read_text(encoding="utf-8"))
        self._roles = {int(i): role for role, ids in self.protocol["memberships"].items() for i in ids}
        self.cache = self.root / "cache"
        self.cache.mkdir(exist_ok=True)
        self.path = load_data_paths().train
        source = self.protocol["source"]["observed"]
        if self.path.stat().st_size != source["bytes"] or footer_sha256(self.path) != source["footer_sha256"]:
            raise ValueError("source train fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        self.index = self._index()
        self.scalers = {}
        if not preparing:
            if not (self.root / "ready.json").exists():
                raise RuntimeError("common preprocessing not ready")
            self._load_scalers()

    def _index(self):
        path = EVIDENCE / "source_index.json"
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            census = value["census"]
        else:
            census = []
            for group in range(self.parquet.num_row_groups):
                table = self.parquet.read_row_group(group, columns=["seq_ix"], use_threads=False)
                values = table["seq_ix"].to_numpy()
                if len(values) != SEQUENCE_LENGTH or not np.isfinite(values).all() or np.any(values != values[0]):
                    raise ValueError("invalid source sequence key")
                census.append([int(values[0]), group])
            write_json(path, {"census": census}, exclusive=True)
        if canonical_hash(census) != self.protocol["source"]["observed"]["census_sha256"]:
            raise ValueError("source census changed")
        return dict(census)

    def _load_scalers(self):
        for representation in ("X0", "X1"):
            with np.load(self.root / f"scaler_{representation}.npz") as data:
                self.scalers[representation] = (data["mean"].copy(), data["scale"].copy())
        self.weight_mean = np.load(self.root / "weight_mean.npy")

    def ids(self, role):
        if role not in self.protocol["memberships"]:
            raise ValueError(f"role outside frozen stage: {role}")
        return list(self.protocol["memberships"][role])

    def _check_access(self, seq_ix):
        if seq_ix not in self._roles:
            raise ValueError("sequence outside authorized stage")
        if self._roles[seq_ix] == "compare" and not (self.root / "compare_open.json").exists():
            raise PermissionError("Compare closed until all six selections are locked")

    def _raw(self, seq_ix):
        self._check_access(seq_ix)
        directory = self.cache / "raw" / str(seq_ix)
        if not (directory / "complete.json").exists():
            group = self.index[seq_ix]
            table = self.parquet.read_row_group(group, use_threads=False)
            keys = table["seq_ix"].to_numpy()
            steps = table["step_in_seq"].to_numpy()
            mask = table["need_prediction"].to_numpy()
            if len(keys) != SEQUENCE_LENGTH or np.any(keys != seq_ix):
                raise ValueError("source group mismatch")
            if not np.array_equal(steps, np.arange(SEQUENCE_LENGTH)):
                raise ValueError("steps not 0..19999")
            if mask.dtype != np.bool_ or not np.array_equal(mask, steps >= WARMUP_STEPS):
                raise ValueError("invalid training mask")
            x = np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]).astype(np.float32)
            y = np.column_stack([table[name].to_numpy() for name in TARGET_NAMES]).astype(np.float32)
            if not np.isfinite(x).all() or not np.isfinite(y[mask]).all():
                raise ValueError("nonfinite data")
            directory.mkdir(parents=True, exist_ok=True)
            np.save(directory / "x.npy", x)
            np.save(directory / "y.npy", y)
            np.save(directory / "mask.npy", mask)
            write_json(directory / "complete.json", {"seq_ix": seq_ix, "row_group": group,
                       "array_sha256": {name: file_hash(directory / f"{name}.npy") for name in ("x", "y", "mask")}})
        return tuple(np.load(directory / f"{name}.npy", mmap_mode="r") for name in ("x", "y", "mask"))

    def raw_hash(self, seq_ix):
        return json.loads((self.cache / "raw" / str(seq_ix) / "complete.json").read_text())["array_sha256"]

    def get(self, seq_ix, representation="X0"):
        self._check_access(seq_ix)
        raw, targets, mask = self._raw(seq_ix)
        path = self.cache / representation / f"{seq_ix}.npy"
        if not path.exists():
            values = expanded_features(raw, representation)
            mean, scale = self.scalers[representation]
            values = (values - mean) / scale
            if not np.isfinite(values).all():
                raise ValueError("nonfinite transformed features")
            path.parent.mkdir(exist_ok=True)
            temporary = path.with_suffix(f".{os.getpid()}.tmp.npy")
            np.save(temporary, values)
            os.replace(temporary, path)
        return np.load(path, mmap_mode="r"), targets, mask

    def iter_sequences(self, role, representation="X0"):
        for seq_ix in self.ids(role):
            yield seq_ix, *self.get(seq_ix, representation)


def evaluate(store, role, predict_sequence, output_dir, representation="X0"):
    """Persist predictions and centered sufficient moments in sequence order."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "metrics.json").exists():
        raise FileExistsError("evaluation already recorded; do not overwrite evidence")
    ids = store.ids(role)
    predictions = np.lib.format.open_memmap(output_dir / "predictions.npy", mode="w+",
                                           dtype=np.float32, shape=(len(ids), SEQUENCE_LENGTH, 2))
    rows = []
    moments = []
    overall = GlobalWeightedPearson()
    started = time.monotonic()
    for number, (seq_ix, x, y, mask) in enumerate(store.iter_sequences(role, representation)):
        prediction = np.asarray(predict_sequence(x), dtype=np.float32)
        if prediction.shape != y.shape or not np.isfinite(prediction).all():
            raise ValueError("invalid full-sequence prediction")
        predictions[number] = prediction
        overall.update(y, prediction, mask)
        sequence = GlobalWeightedPearson()
        sequence.update(y, prediction, mask)
        moments.append(np.stack([getattr(sequence, name) for name in MOMENT_NAMES]))
        rows.append(sequence.rows)
    predictions.flush()
    del predictions
    result = {**overall.result(), "role": role, "sequence_count": len(ids),
              "wall_seconds": time.monotonic() - started, "created_utc": utc_now()}
    if result["undefined_targets"]:
        raise ValueError("undefined target metric; model cannot be ranked")
    np.savez(output_dir / "moments.npz", seq_ix=np.asarray(ids, np.int64),
             moments=np.stack(moments), rows=np.asarray(rows, np.int64),
             names=np.asarray(MOMENT_NAMES))
    result["predictions_sha256"] = file_hash(output_dir / "predictions.npy")
    result["moments_sha256"] = file_hash(output_dir / "moments.npz")
    write_json(output_dir / "metrics.json", result, exclusive=True)
    return result


def bind_attempt(recipe_id, source_paths, *, attempt=1):
    """Create an immutable pre-fit implementation binding; never reuse an attempt."""
    with (ROOT / "configs/pilot_wave1.toml").open("rb") as stream:
        recipes = tomllib.load(stream)
    if recipe_id not in recipes["recipes"]:
        raise ValueError("new family requires a separately frozen recipe")
    stage = EVIDENCE / "P1"
    ready = json.loads((stage / "ready.json").read_text(encoding="utf-8"))
    if ready["protocol_sha256"] != file_hash(stage / "protocol.json"):
        raise ValueError("effective protocol changed")
    frozen = json.loads((stage / "protocol.json").read_text(encoding="utf-8"))
    if versions() != frozen["versions"]:
        raise ValueError("runtime changed after freeze")
    if file_hash(__file__) != frozen["preprocessing_code_sha256"]:
        raise ValueError("common code changed after freeze; explicit revision required")
    for representation, digest in ready["scaler_sha256"].items():
        if digest != file_hash(stage / f"scaler_{representation}.npz"):
            raise ValueError("Fit scaler changed")
    directory = stage / recipe_id / f"attempt_{attempt:02d}"
    directory.mkdir(parents=True, exist_ok=True)
    binding = {"recipe_id": recipe_id, "attempt": attempt, "started_utc": utc_now(),
               "protocol_sha256": ready["protocol_sha256"], "versions": versions(),
               "code_sha256": {str(Path(path).relative_to(ROOT)): file_hash(path) for path in source_paths},
               "scaler_sha256": ready["scaler_sha256"],
               "fit_weight_mean_sha256": file_hash(stage / "weight_mean.npy")}
    write_json(directory / "binding.json", binding, exclusive=True)
    return directory


def lock_selection(recipe_id, selection, artifact_paths):
    stage = EVIDENCE / "P1"
    if (stage / "compare_open.json").exists():
        raise PermissionError("all recipe choices must precede Compare")
    evidence = {"recipe_id": recipe_id, "selection": selection, "locked_utc": utc_now(),
                "artifacts": {str(Path(path).relative_to(EVIDENCE)): file_hash(path) for path in artifact_paths}}
    write_json(stage / "selections" / f"{recipe_id}.json", evidence, exclusive=True)
    return evidence


def open_compare():
    stage = EVIDENCE / "P1"
    with (ROOT / "configs/pilot_wave1.toml").open("rb") as stream:
        recipe_ids = tomllib.load(stream)["protocol"]["recipe_order"]
    bindings = {}
    for recipe_id in recipe_ids:
        path = stage / "selections" / f"{recipe_id}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        for name, digest in value["artifacts"].items():
            if file_hash(EVIDENCE / name) != digest:
                raise ValueError(f"selected artifact changed: {name}")
        bindings[recipe_id] = file_hash(path)
    result = {"opened_utc": utc_now(), "selection_sha256": bindings,
              "rule": "all six recipe choices locked before opening any Compare values"}
    write_json(stage / "compare_open.json", result, exclusive=True)
    return result


def bootstrap_scores(moments, indices):
    """Recompute global WP from resampled whole-sequence centered moments."""
    sampled = np.asarray(moments, np.float64)[indices]
    weight, my, mp, yy, pp, yp = (sampled[:, :, i, :] for i in range(6))
    total = weight.sum(axis=1)
    mean_y = (weight * my).sum(axis=1) / total
    mean_p = (weight * mp).sum(axis=1) / total
    dy = my - mean_y[:, None, :]
    dp = mp - mean_p[:, None, :]
    syy = (yy + weight * dy * dy).sum(axis=1)
    spp = (pp + weight * dp * dp).sum(axis=1)
    syp = (yp + weight * dy * dp).sum(axis=1)
    if np.any(total < 1e-8) or np.any(syy / total <= 1e-16) or np.any(spp / total <= 1e-16):
        raise ValueError("undefined bootstrap replicate")
    return np.clip(syp / np.sqrt(syy * spp), -1, 1)


def paired_comparison(candidate_dir, control_dir):
    with np.load(Path(candidate_dir) / "moments.npz") as data:
        ids, candidate = data["seq_ix"].copy(), data["moments"].copy()
    with np.load(Path(control_dir) / "moments.npz") as data:
        if not np.array_equal(ids, data["seq_ix"]):
            raise ValueError("paired bootstrap needs identical ordered sequences")
        control = data["moments"].copy()
    indices = np.random.default_rng(17).integers(0, len(ids), size=(1000, len(ids)))
    difference = bootstrap_scores(candidate, indices) - bootstrap_scores(control, indices)
    ci = np.quantile(difference, [.025, .975], axis=0)
    mean_ci = np.quantile(difference.mean(axis=1), [.025, .975])
    return {"paired_sequences": len(ids), "repetitions": 1000, "seed": 17,
            "ci95_delta_t0": ci[:, 0].tolist(), "ci95_delta_t1": ci[:, 1].tolist(),
            "ci95_delta_mean": mean_ci.tolist(),
            "interpretation": "exploratory; multiple comparisons, not a confirmation test"}

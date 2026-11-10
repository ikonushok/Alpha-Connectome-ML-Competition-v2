"""Fixed 5+2 Base/Meta coordinator; exact freeze authorization required to launch.

No technical health result grants run/data permission. Screen and Confirm stay closed.
"""
from __future__ import annotations

from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import time
import tomllib

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .metric import GlobalWeightedPearson
from .research import PopulationMoments, canonical_hash, file_hash, utc_now, write_json
from .research_scale import Q_VALUES, ScaleGate, routed_specialist_predictions, gate_inference_compatibility

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_v1.toml"
LIN_RESIDUAL_CONFIG = ROOT / "configs/experiment_lin_residual_gru_v1.toml"
PLAN = "docs/working_plans/global_scale_specialists_residual_20261027.md"
EVIDENCE = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
LIN_RESIDUAL_EVIDENCE = ROOT / "artifacts/runs/lin_residual_gru_20261102"
LIN_RESIDUAL_DIAGNOSTIC_EVIDENCE = (
    ROOT / "artifacts/runs/lin_residual_gru_t1_diagnostic_20261102"
)
MODELS = ("G", "E1", "E2", "E3", "E4")
CONTROLS = ("G", "E", "AVG", "LIN", "R")
LIN_RESIDUAL_SCOPE = "LIN residual GRU Meta OOF and conditional final Meta fit"
LIN_RESIDUAL_DIAGNOSTIC_SCOPE = "LIN residual GRU exact Meta OOF diagnostic replay"


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(path):
    path = (ROOT / path).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("binding leaves repository")
    return path


def validate_memberships(memberships, folds, labels):
    if set(memberships) != {"base", "meta", "screen"} or len(folds) != 4:
        raise ValueError("expected Base/Meta/Screen and four folds")
    flat = [seq for ids in memberships.values() for seq in ids]
    if (any(not ids for ids in memberships.values()) or any(type(s) is not int for s in flat)
            or len(set(flat)) != len(flat)):
        raise ValueError("memberships must be nonempty disjoint integer lists")
    folded = [seq for ids in folds for seq in ids]
    if (any(not ids for ids in folds) or len(folded) != len(set(folded))
            or set(folded) != set(memberships["meta"])):
        raise ValueError("folds must partition Meta exactly")
    if any(type(labels.get(str(seq))) is not int or labels[str(seq)] not in range(4) for seq in flat):
        raise ValueError("every sequence requires a frozen scale label")
    if any(not any(labels[str(seq)] == q for seq in memberships["base"]) for q in range(4)):
        raise ValueError("Base needs all four specialist classes")


def fold_training_ids(meta, folds, held_out):
    """Preserve the frozen Meta order, exclude whole held-out sequences."""
    if held_out not in range(4):
        raise ValueError("invalid fold")
    excluded = set(folds[held_out])
    return [seq for seq in meta if seq not in excluded]


def base_training_ids(base, labels, name):
    if name not in MODELS:
        raise ValueError("unknown Base model")
    return list(base) if name == "G" else [seq for seq in base if labels[str(seq)] == MODELS.index(name) - 1]


def inspect_candidate(config_path=CONFIG):
    """Metadata/hash checks only; never opens Parquet, Screen values or CUDA."""
    config_path = _local(config_path)
    config = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    split_ref = _json(_local(config["split"]["manifest"]))
    split_path = _local(config["split"]["materialized_manifest"])
    folds_path = _local(config["split"]["fold_manifest"])
    labels_path = _local(config["scale_labels"]["manifest"])
    split, folded, label_doc = map(_json, (split_path, folds_path, labels_path))
    folds = [folded["folds"][str(i)] for i in range(4)]
    memberships, labels = split["memberships"], label_doc["labels"]
    validate_memberships(memberships, folds, labels)
    if (canonical_hash(memberships) != config["split"]["materialized_membership_sha256"]
            or canonical_hash(memberships) != split["membership_sha256"]
            or canonical_hash(memberships) != split_ref["membership_sha256"]
            or folded["split_membership_sha256"] != split["membership_sha256"]
            or canonical_hash(folds) != config["split"]["folds_sha256"]
            or canonical_hash(folds) != folded["folds_sha256"]
            or canonical_hash(labels) != config["scale_labels"]["labels_sha256"]
            or canonical_hash(labels) != label_doc["labels_sha256"]
            or split["labels_sha256"] != label_doc["labels_sha256"]):
        raise ValueError("membership/folds/labels SHA mismatch")
    for doc, path, prefix in ((split, split_path, "materialized"), (folded, folds_path, "fold")):
        if (file_hash(path) != split_ref[f"{prefix}_manifest_sha256"]
                or canonical_hash({k: v for k, v in doc.items() if k != "payload_sha256"}) != doc["payload_sha256"]
                or doc["payload_sha256"] != split_ref[f"{prefix}_payload_sha256"]):
            raise ValueError("split/fold file or payload SHA mismatch")
    if (config["experiment"]["seed"] != 17 or split["seed"] != 17 or folded["seed"] != 17
            or config["scale_labels"]["q_values"] != Q_VALUES.tolist()
            or any(len(memberships[r]) != n for r, n in (("base", 6144), ("meta", 2048), ("screen", 256)))
            or any(len(ids) != 512 for ids in folds)):
        raise ValueError("fixed seed/q/count contract changed")
    class_counts = {r: [sum(labels[str(s)] == q for s in ids) for q in range(4)]
                    for r, ids in memberships.items()}
    if class_counts != split["class_counts_q1_q4"] or class_counts != split_ref["class_counts_q1_q4"]:
        raise ValueError("class distribution mismatch")
    # Gate evidence is historical and remains immutable, even as current code evolves.
    gate_paths = []
    for key in ("evidence_protocol", "evidence_result", "evidence_review"):
        path = _local(config["scale_classifier"][key])
        if file_hash(path) != config["scale_classifier"][key + "_sha256"]:
            raise ValueError("scale gate evidence changed")
        gate_paths.append(path)
    gate_protocol, gate_result, gate_review = map(_json, gate_paths)
    if (gate_result["status"] != "pass" or gate_result["screen_read"] is not False
            or gate_result["validation_balanced_accuracy"] < 0.4
            or gate_result["protocol_sha256"] != file_hash(gate_paths[0])
            or gate_protocol["validation_seq_ix"] != folds[0]
            or len(gate_protocol["train_seq_ix"]) != 384
            or len(set(gate_protocol["train_seq_ix"])) != 384
            or not set(gate_protocol["train_seq_ix"]) <= set(memberships["base"])
            or gate_review["status"] not in ("PASS", "PASS_WITH_RISKS")):
        raise ValueError("scale gate provenance/gate failed")
    if (any(sum(labels[str(s)] == q for s in gate_protocol["train_seq_ix"]) != 96 for q in range(4))
            or canonical_hash(gate_protocol["train_seq_ix"]) != gate_protocol["train_membership_sha256"]
            or canonical_hash(gate_protocol["validation_seq_ix"]) != gate_protocol["validation_membership_sha256"]
            or gate_protocol["labels_sha256"] != label_doc["labels_sha256"]
            or gate_protocol["split_membership_sha256"] != split["membership_sha256"]
            or gate_protocol["folds_sha256"] != folded["folds_sha256"]):
        raise ValueError("scale gate training/validation binding mismatch")
    model_path = gate_paths[1].parent / "model.npz"
    if file_hash(model_path) != gate_result["files_sha256"]["model.npz"]:
        raise ValueError("scale gate model changed")
    with np.load(model_path, allow_pickle=False) as arrays:
        gate = ScaleGate(*(arrays[k].copy() for k in ("mean", "scale", "coefficients", "intercept")))
    compatibility = gate_inference_compatibility(gate_protocol, gate, {
        name: ROOT / name for name in ("configs/experiment_v1.toml", "scripts/prepare_scale_experiment.py",
                                       "src/alpha_connectome/research_scale.py")})
    _validate_recipe(config)
    return {"config": config, "memberships": memberships, "folds": folds, "labels": labels,
            "gate": gate, "class_counts": class_counts,
            "metadata_paths": [config_path, _local(config["split"]["manifest"]), split_path,
                               folds_path, labels_path, *gate_paths, model_path],
            "gate_compatibility": compatibility, "run_permission": False}


def inspect_linear_residual_candidate(config_path=LIN_RESIDUAL_CONFIG):
    """Validate the narrow follow-up and every reused artifact without data access."""
    base = inspect_candidate()
    config_path = _local(config_path)
    config = tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
    recipe = config.get("lin_residual_gru", {})
    if (config.get("experiment", {}).get("id") != "lin_residual_gru_v1"
            or config.get("execution", {}).get("run_permission") is not False
            or recipe.get("input_size") != 8 or recipe.get("hidden_size") != 8
            or recipe.get("layers") != 1 or recipe.get("epochs") != 3
            or recipe.get("seed") != 17 or recipe.get("zero_output_head") is not True
            or recipe.get("parameter_count_per_head") != 441):
        raise ValueError("unsupported LIN-residual recipe")
    reuse = config["reuse"]
    if (reuse["split_membership_sha256"] != canonical_hash(base["memberships"])
            or reuse["folds_sha256"] != canonical_hash(base["folds"])
            or reuse["refit_base_models"] is not False
            or reuse["regenerate_meta_predictions"] is not False):
        raise ValueError("LIN-residual reuse binding changed")
    paths = {
        reuse["base_predictions_manifest"]: reuse["base_predictions_manifest_sha256"],
        reuse["base_scaler"]: reuse["base_scaler_sha256"],
        config["comparable_evaluation"]["split_path"]: config["comparable_evaluation"]["split_sha256"],
        config["comparable_evaluation"]["comparison_protocol"]:
            config["comparable_evaluation"]["comparison_protocol_sha256"],
    }
    control = config["linear_control"]
    for fold in range(4):
        paths[control[f"fold{fold}_path"]] = control[f"fold{fold}_sha256"]
        paths[control[f"fold{fold}_membership"]] = control[f"fold{fold}_membership_sha256"]
    paths[control["final_path"]] = control["final_sha256"]
    paths[control["final_fit_binding"]] = control["final_fit_binding_sha256"]
    for name, digest in paths.items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"reused artifact changed: {name}")
    split = _json(_local(config["comparable_evaluation"]["split_path"]))
    confirm = split["memberships"]["confirm"]
    final_fit = _json(_local(control["final_fit_binding"]))
    if (canonical_hash(confirm) != config["comparable_evaluation"]["membership_sha256"]
            or len(confirm) != config["comparable_evaluation"]["sequence_count"]
            or set(confirm) & set(base["memberships"]["base"] + base["memberships"]["meta"])
            or config["comparable_evaluation"]["independent_holdout_claim"] is not False
            or canonical_hash(base["memberships"]["meta"])
                != control["final_training_membership_sha256"]
            or final_fit.get("training_membership_sha256")
                != control["final_training_membership_sha256"]
            or final_fit.get("parameters_sha256") != control["final_sha256"]):
        raise ValueError("invalid reused Confirm comparison binding")
    for name in [control[f"fold{fold}_path"] for fold in range(4)] + [control["final_path"]]:
        with np.load(_local(name), allow_pickle=False) as linear:
            if (set(linear.files) != {"mean", "scale", "coefficients", "intercept"}
                    or linear["mean"].shape != (8,) or linear["scale"].shape != (8,)
                    or linear["coefficients"].shape != (8, 2)
                    or linear["intercept"].shape != (2,)
                    or not all(np.isfinite(linear[key]).all() for key in linear.files)
                    or np.any(linear["scale"] <= 0)):
                raise ValueError("invalid frozen LIN parameters")
    for fold in range(4):
        binding = _json(_local(control[f"fold{fold}_membership"]))
        expected_train = fold_training_ids(
            base["memberships"]["meta"], base["folds"], fold
        )
        if (binding.get("train") != expected_train
                or binding.get("holdout") != base["folds"][fold]
                or len(binding.get("weight_mean", [])) != 2):
            raise ValueError("frozen fold LIN membership differs")
    return {
        "config": config,
        "config_sha256": file_hash(config_path),
        "base": base,
        "memberships": base["memberships"],
        "folds": base["folds"],
        "confirm": confirm,
        "reuse_files_sha256": paths,
        "run_permission": False,
    }


def _validate_recipe(config):
    b, r, n = (config[k] for k in ("base_models", "residual_models", "neural_training"))
    for actual, required in ((b, {"family": "gru", "count": 5, "layers": 2, "hidden_size": 64,
                                 "epochs": 3, "seed": 17, "batch_sequences": 8, "chunk_steps": 256,
                                 "gradient_clip": 1.0}),
                             (r, {"family": "gru", "count": 2, "layers": 2, "hidden_size": 32,
                                 "epochs": 3, "folds": 4}),
                             (n, {"learning_rate": .001, "betas": [.9, .999], "epsilon": 1e-8,
                                 "weight_decay": .0001, "amsgrad": False, "foreach": False,
                                 "fused": False, "dtype": "float32", "seed": 17})):
        if any(actual.get(key) != value for key, value in required.items()):
            raise ValueError("unsupported fixed training recipe")
    if (config["linear_control"]["ridge_lambda"] != .001
            or not config["controls"]["linear_residual"] or not config["controls"]["simple_average"]):
        raise ValueError("fixed controls required")
    expected_gates = {
        "meta_primary": "R0/R1 OOF mean WP > G OOF mean WP",
        "meta_per_target": "each target delta to G >= -0.001",
        "screen_open": "R0/R1 OOF mean WP >= 50/50(G,E) and >= LIN0/LIN1",
        "screen_primary": "delta mean to G >= 0.0005",
        "screen_per_target": "each target delta to G >= -0.001", "screen_repeats": 1,
    }
    if config["gates"] != expected_gates:
        raise ValueError("fixed gates changed")


class SequenceView:
    """Capability restricted reader; scaler is supplied after a Base-only fit."""
    def __init__(self, reader, ids, *, scaler=None, weight_mean=None, check=lambda: None):
        self.reader, self.ids = reader, tuple(ids)
        self.allowed = frozenset(ids)
        self.scaler, self.weight_mean, self.check = scaler, weight_mean, check

    def get(self, seq, representation="X0"):
        if seq not in self.allowed or representation != "X0":
            raise PermissionError("sequence/representation outside this stage")
        self.check()
        x, y, mask = (np.asarray(a) for a in self.reader(seq))
        if (x.shape != (SEQUENCE_LENGTH, 112) or x.dtype != np.float32
                or y.shape != (SEQUENCE_LENGTH, 2) or y.dtype != np.float32
                or mask.shape != (SEQUENCE_LENGTH,) or mask.dtype != np.bool_
                or mask[:WARMUP_STEPS].any() or not np.isfinite(x).all()
                or not np.isfinite(y[mask]).all()):
            raise ValueError("reader must return a finite complete float32 sequence")
        if self.scaler is not None:
            mean, scale = self.scaler
            x = (x - mean) / scale
            if not np.isfinite(x).all():
                raise FloatingPointError("nonfinite scaled inputs")
        return x, y, mask


def fit_base_scaler(base_view):
    moments = PopulationMoments(112)
    sums, rows = np.zeros(2, np.float64), 0
    for seq in base_view.ids:
        x, y, mask = base_view.get(seq)
        moments.update(x)
        sums += np.abs(np.clip(y[mask], -2, 2)).sum(axis=0, dtype=np.float64)
        rows += int(mask.sum())
    if not rows or np.any(sums <= 0):
        raise ValueError("positive Base weights required")
    return moments.scaler(), (sums / rows).astype(np.float32)


def meta_gate(scores):
    """Only full pooled Global WP; a pass never grants Screen permission."""
    if set(scores) != set(CONTROLS):
        raise ValueError("missing fixed Meta controls")
    if len({s["rows"] for s in scores.values()}) != 1:
        raise ValueError("Meta controls must use identical scored rows")
    for score in scores.values():
        if (score["undefined_targets"] or score["rows"] <= 0
                or not all(np.isfinite(score[k]) for k in ("wp", "wp_t0", "wp_t1"))):
            raise ValueError("undefined/nonfinite Meta metric")
    g, r = scores["G"], scores["R"]
    checks = {"mean_strictly_better_than_G": r["wp"] > g["wp"],
              "each_target_delta_ge_minus_001": all(r[k] - g[k] >= -0.001 for k in ("wp_t0", "wp_t1")),
              "at_least_average": r["wp"] >= scores["AVG"]["wp"],
              "at_least_linear": r["wp"] >= scores["LIN"]["wp"]}
    return {"status": "pass" if all(checks.values()) else "fail", "checks": checks,
            "screen_eligible": all(checks.values()), "screen_permission": False,
            "confirm_permission": False}


def lin_residual_meta_gate(scores):
    """Gate for a temporal residual whose explicit baseline is frozen LIN."""
    if set(scores) != set(CONTROLS):
        raise ValueError("all matched Meta controls required")
    candidate, control = scores["R"], scores["LIN"]
    checks = {
        "mean_strictly_better_than_LIN": candidate["wp"] > control["wp"],
        "each_target_delta_to_LIN_ge_minus_001": all(
            candidate[key] - control[key] >= -0.001 for key in ("wp_t0", "wp_t1")
        ),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "final_meta_fit_eligible": all(checks.values()),
        "screen_permission": False,
        "confirm_permission": False,
    }


class MetaView:
    """Fold-restricted R5 features from immutable Base-only predictions."""
    def __init__(self, scaled_view, directory, all_meta, ids, *, weight_mean=None):
        self.scaled_view, self.directory = scaled_view, Path(directory)
        self.index = {seq: i for i, seq in enumerate(all_meta)}
        self.ids, self.allowed = tuple(ids), frozenset(ids)
        self.weight_mean = weight_mean
        manifest = _json(self.directory / "manifest.json")
        if manifest["seq_ix"] != list(all_meta):
            raise ValueError("Meta prediction membership/order changed")
        self.hashes, self.verified = manifest["files_sha256"], set()

    def get(self, seq):
        from .research_residual import residual_features
        if seq not in self.allowed:
            raise PermissionError("sequence outside residual fold")
        path = self.directory / f"{self.index[seq]}.npz"
        if seq not in self.verified:
            if file_hash(path) != self.hashes[path.name]:
                raise ValueError("Meta prediction SHA mismatch")
            self.verified.add(seq)
        x, y, mask = self.scaled_view.get(seq)
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["seq_ix"]) != seq:
                raise ValueError("Meta prediction order mismatch")
            values = residual_features(x, int(saved["route"]), saved["global_prediction"], saved["specialist"])
        return values, y, mask

    def fit_weight_mean(self):
        sums, rows = np.zeros(2, np.float64), 0
        for seq in self.ids:
            _, y, mask = self.get(seq)
            sums += np.abs(np.clip(y[mask], -2, 2)).sum(axis=0, dtype=np.float64)
            rows += int(mask.sum())
        if not rows or np.any(sums <= 0):
            raise ValueError("positive training-fold weights required")
        self.weight_mean = (sums / rows).astype(np.float32)
        return self.weight_mean


class CachedLinearTrainingView:
    """RAM cache of only q4/G2/E2, targets and mask; never stores raw112."""

    def __init__(self, view, cache):
        if not isinstance(cache, dict):
            raise TypeError("shared compact cache must be a dict")
        self.view, self.cache = view, cache
        self.ids, self.allowed = view.ids, view.allowed
        self.weight_mean = view.weight_mean

    def get_linear(self, seq, parameters):
        from .research_residual import linear_residual_from_eight

        if seq not in self.allowed:
            raise PermissionError("sequence outside cached residual fold")
        if seq not in self.cache:
            values, targets, mask = self.view.get(seq)
            self.cache[seq] = (
                np.ascontiguousarray(values[:, 112:], dtype=np.float32),
                np.ascontiguousarray(targets, dtype=np.float32),
                np.ascontiguousarray(mask, dtype=np.bool_),
            )
        compact, targets, mask = self.cache[seq]
        features, baseline = linear_residual_from_eight(parameters, compact)
        return features, baseline, targets, mask


def generate_meta(raw_view, scaler, gate, predictors, directory):
    """Predict all Meta once, after all five Base checkpoints are locked."""
    if set(predictors) != set(MODELS):
        raise ValueError("five fixed base predictors required")
    directory = Path(directory)
    directory.mkdir(exist_ok=False)
    hashes = {}
    for index, seq in enumerate(raw_view.ids):
        raw, _, _ = raw_view.get(seq)
        x = (raw - scaler[0]) / scaler[1]
        g = np.asarray(predictors["G"](x))
        if g.shape != (SEQUENCE_LENGTH, 2) or g.dtype != np.float32 or not np.isfinite(g).all():
            raise ValueError("invalid Global predictions")
        route, e = routed_specialist_predictions(raw, x, gate, [predictors[k] for k in MODELS[1:]])
        path = directory / f"{index}.npz"
        with path.open("xb") as stream:
            np.savez(stream, seq_ix=np.int64(seq), route=np.int64(route),
                     global_prediction=g, specialist=e)
        hashes[path.name] = file_hash(path)
    write_json(directory / "manifest.json", {"seq_ix": list(raw_view.ids), "files_sha256": hashes,
               "routing": "predicted prefix-only", "created_utc": utc_now()}, exclusive=True)


def verify_meta_predictions(directory, expected_ids):
    """Recheck immutable prediction bytes at stage boundaries, not each epoch."""
    directory = Path(directory)
    manifest = _json(directory / "manifest.json")
    expected_names = {f"{i}.npz" for i in range(len(expected_ids))}
    if manifest["seq_ix"] != list(expected_ids) or set(manifest["files_sha256"]) != expected_names:
        raise ValueError("Meta prediction manifest mismatch")
    for name, digest in manifest["files_sha256"].items():
        if file_hash(directory / name) != digest:
            raise ValueError("Meta prediction SHA mismatch")
    return file_hash(directory / "manifest.json")


_MOMENT_NAMES = ("weight", "mean_y", "mean_p", "yy", "pp", "yp")
_DIAGNOSTIC_TIME_BUCKETS = ((99, 1024), (1024, 4096), (4096, SEQUENCE_LENGTH))


def _metric_moments(metric):
    return np.stack([getattr(metric, name) for name in _MOMENT_NAMES])


def _metric_decomposition(metric):
    result = metric.result()
    weight = metric.weight.copy()
    sd_y = np.sqrt(np.divide(metric.yy, weight, out=np.zeros(2), where=weight > 0))
    sd_p = np.sqrt(np.divide(metric.pp, weight, out=np.zeros(2), where=weight > 0))
    covariance = np.divide(metric.yp, weight, out=np.zeros(2), where=weight > 0)
    return {
        **result,
        "weight": weight.tolist(),
        "mean_y": metric.mean_y.tolist(),
        "mean_p": metric.mean_p.tolist(),
        "sd_y": sd_y.tolist(),
        "sd_p": sd_p.tolist(),
        "covariance": covariance.tolist(),
    }


def _merge_sequence_moments(rows, moments, indices):
    metric = GlobalWeightedPearson()
    metric.rows = int(np.asarray(rows, dtype=np.int64)[indices].sum())
    for packed in np.asarray(moments, dtype=np.float64)[indices]:
        weight, mean_y, mean_p, yy, pp, yp = packed
        total = metric.weight + weight
        ratio = np.divide(weight, total, out=np.zeros(2), where=total > 0)
        factor = metric.weight * ratio
        delta_y, delta_p = mean_y - metric.mean_y, mean_p - metric.mean_p
        metric.yy += yy + factor * delta_y**2
        metric.pp += pp + factor * delta_p**2
        metric.yp += yp + factor * delta_y * delta_p
        metric.mean_y += ratio * delta_y
        metric.mean_p += ratio * delta_p
        metric.weight = total
    return _metric_decomposition(metric)


def cross_fit_meta(
    candidate, scaled_meta, predictions_dir, output_dir, fit_pair, *, guard=None,
    gate_fn=meta_gate, diagnostic=False, recover=False,
):
    """Fixed 4-fold OOF: fit_pair sees a restricted training view, never holdout.

    fit_pair(train_view, output_dir) returns (R predictor, LIN predictor), both
    mapping one full R5 input sequence to corrected float32 [20000,2].
    The callback boundary allows synthetic probes without fitting real models.
    """
    meta, folds = candidate["memberships"]["meta"], candidate["folds"]
    validate_memberships(candidate["memberships"], folds, candidate["labels"])
    predictions_sha = verify_meta_predictions(predictions_dir, meta)
    directory = Path(output_dir)
    if recover:
        if not directory.is_dir():
            raise FileNotFoundError("recovery OOF directory is missing")
    else:
        directory.mkdir(exist_ok=False)
    index = {seq: i for i, seq in enumerate(meta)}
    oof = {name: np.lib.format.open_memmap(directory / f"{name}.npy", mode="r+" if recover else "w+", dtype=np.float32,
                                         shape=(len(meta), SEQUENCE_LENGTH, 2)) for name in ("R", "LIN")}
    coverage = np.zeros(len(meta), np.int64)
    diagnostic_rows = np.zeros(len(meta), np.int64)
    diagnostic_routes = np.full(len(meta), -1, np.int8)
    diagnostic_folds = np.full(len(meta), -1, np.int8)
    diagnostic_moments = {
        name: np.zeros((len(meta), len(_MOMENT_NAMES), 2), np.float64)
        for name in ("R", "LIN")
    }
    time_metrics = {
        f"{start}:{stop}": {name: GlobalWeightedPearson() for name in ("R", "LIN")}
        for start, stop in _DIAGNOSTIC_TIME_BUCKETS
    } if diagnostic else {}
    correction = {
        "rows": 0,
        "abs_sum": np.zeros(2, np.float64),
        "square_sum": np.zeros(2, np.float64),
        "positive": np.zeros(2, np.int64),
        "negative": np.zeros(2, np.int64),
        "candidate_clipped": np.zeros(2, np.int64),
        "control_clipped": np.zeros(2, np.int64),
    }
    try:
        for number, held_out in enumerate(folds):
            stage = f"oof.recovery.fold{number}" if recover else f"oof.fold{number}"
            with guard.stage(stage) if guard else nullcontext():
                train_ids = fold_training_ids(meta, folds, number)
                train = MetaView(scaled_meta, predictions_dir, meta, train_ids)
                train.fit_weight_mean()
                fold_dir = directory / f"fold{number}"
                membership = {"train": train_ids, "holdout": held_out,
                              "weight_mean": train.weight_mean.tolist()}
                if fold_dir.exists():
                    if not recover or _json(fold_dir / "membership.json") != membership:
                        raise ValueError("recovery fold membership mismatch")
                else:
                    fold_dir.mkdir()
                    write_json(fold_dir / "membership.json", membership, exclusive=True)
                predict_r, predict_lin = fit_pair(train, fold_dir)
                held = MetaView(scaled_meta, predictions_dir, meta, held_out)
                for seq in held_out:
                    x, _, _ = held.get(seq)
                    diagnostic_folds[index[seq]] = number
                    for name, predict in (("R", predict_r), ("LIN", predict_lin)):
                        values = np.asarray(predict(x))
                        if (values.shape != (SEQUENCE_LENGTH, 2) or values.dtype != np.float32
                                or not np.isfinite(values).all()):
                            raise ValueError("invalid OOF predictions")
                        oof[name][index[seq]] = values
                    coverage[index[seq]] += 1
                del predict_r, predict_lin
                if guard:
                    guard.seal(*sorted(fold_dir.iterdir()))
        if not np.all(coverage == 1):
            raise ValueError("OOF predictions must cover each Meta sequence exactly once")
        for values in oof.values():
            values.flush()
        with guard.stage("oof.score") if guard else nullcontext():
            metrics = {name: GlobalWeightedPearson() for name in CONTROLS}
            view = MetaView(scaled_meta, predictions_dir, meta, meta)
            for seq in meta:  # One pooled metric in frozen Meta order, never a fold mean.
                x, y, mask = view.get(seq)
                g, e = x[:, 116:118], x[:, 118:120]
                predictions = {"G": g, "E": e, "AVG": np.float32(.5) * (g + e),
                               "R": oof["R"][index[seq]], "LIN": oof["LIN"][index[seq]]}
                for name, prediction in predictions.items():
                    metrics[name].update(y, prediction, mask)
                if diagnostic:
                    position = index[seq]
                    diagnostic_rows[position] = int(mask.sum())
                    route_values = x[WARMUP_STEPS, 112:116]
                    if (route_values.shape != (4,) or np.count_nonzero(route_values == 1) != 1
                            or np.count_nonzero(route_values) != 1):
                        raise ValueError("invalid frozen predicted route in diagnostic input")
                    diagnostic_routes[position] = int(np.argmax(route_values))
                    for name in ("R", "LIN"):
                        one = GlobalWeightedPearson()
                        one.update(y, predictions[name], mask)
                        diagnostic_moments[name][position] = _metric_moments(one)
                        for start, stop in _DIAGNOSTIC_TIME_BUCKETS:
                            bucket_mask = np.zeros_like(mask)
                            bucket_mask[start:stop] = mask[start:stop]
                            time_metrics[f"{start}:{stop}"][name].update(
                                y, predictions[name], bucket_mask
                            )
                    selected_r = np.asarray(predictions["R"])[mask]
                    selected_lin = np.asarray(predictions["LIN"])[mask]
                    effective = selected_r - selected_lin
                    correction["rows"] += len(effective)
                    correction["abs_sum"] += np.abs(effective).sum(axis=0, dtype=np.float64)
                    correction["square_sum"] += np.square(
                        effective.astype(np.float64)
                    ).sum(axis=0)
                    correction["positive"] += (effective > 0).sum(axis=0)
                    correction["negative"] += (effective < 0).sum(axis=0)
                    correction["candidate_clipped"] += (
                        np.abs(selected_r) >= np.float32(2)
                    ).sum(axis=0)
                    correction["control_clipped"] += (
                        np.abs(selected_lin) >= np.float32(2)
                    ).sum(axis=0)
            scores = {name: metric.result() for name, metric in metrics.items()}
            if verify_meta_predictions(predictions_dir, meta) != predictions_sha:
                raise ValueError("Base predictions changed during OOF")
            result = {"scores": scores, "gate": gate_fn(scores), "seq_ix": meta,
                      "coverage": coverage.tolist(), "base_predictions_manifest_sha256": predictions_sha,
                      "created_utc": utc_now()}
            if diagnostic:
                if (np.any(diagnostic_rows <= 0) or np.any(diagnostic_routes < 0)
                        or np.any(diagnostic_folds < 0)):
                    raise ValueError("incomplete diagnostic sequence coverage")
                by_fold, by_route = {}, {}
                positions = np.arange(len(meta))
                for group_name, group_values, destination in (
                    ("fold", diagnostic_folds, by_fold),
                    ("route", diagnostic_routes, by_route),
                ):
                    for group in sorted(set(group_values.tolist())):
                        selected = positions[group_values == group]
                        destination[str(group)] = {
                            name: _merge_sequence_moments(
                                diagnostic_rows, diagnostic_moments[name], selected
                            ) for name in ("R", "LIN")
                        }
                        destination[str(group)]["delta"] = {
                            key: destination[str(group)]["R"][key]
                            - destination[str(group)]["LIN"][key]
                            for key in ("wp_t0", "wp_t1", "wp")
                        }
                ordered = np.argsort(diagnostic_moments["LIN"][:, 0, 1])
                by_weight = {}
                for quartile, selected in enumerate(np.array_split(ordered, 4), start=1):
                    values = diagnostic_moments["LIN"][selected, 0, 1]
                    by_weight[str(quartile)] = {
                        "sequence_count": len(selected),
                        "t1_weight_range": [float(values.min()), float(values.max())],
                        **{
                            name: _merge_sequence_moments(
                                diagnostic_rows, diagnostic_moments[name], selected
                            ) for name in ("R", "LIN")
                        },
                    }
                    by_weight[str(quartile)]["delta"] = {
                        key: by_weight[str(quartile)]["R"][key]
                        - by_weight[str(quartile)]["LIN"][key]
                        for key in ("wp_t0", "wp_t1", "wp")
                    }
                rows = correction["rows"]
                result["diagnostics"] = {
                    "status": "post-fit Meta OOF diagnostic; no Confirm values read",
                    "pooled": {
                        name: _metric_decomposition(metrics[name])
                        for name in ("R", "LIN")
                    },
                    "by_fold": by_fold,
                    "by_predicted_route": by_route,
                    "by_t1_target_weight_quartile": by_weight,
                    "time_buckets": {
                        bucket: {
                            **{
                                name: _metric_decomposition(bucket_metrics[name])
                                for name in ("R", "LIN")
                            },
                            "delta": {
                                key: bucket_metrics["R"].result()[key]
                                - bucket_metrics["LIN"].result()[key]
                                for key in ("wp_t0", "wp_t1", "wp")
                            },
                        }
                        for bucket, bucket_metrics in time_metrics.items()
                    },
                    "effective_correction": {
                        "rows": rows,
                        "mean_absolute": (correction["abs_sum"] / rows).tolist(),
                        "rms": np.sqrt(correction["square_sum"] / rows).tolist(),
                        "positive_fraction": (correction["positive"] / rows).tolist(),
                        "negative_fraction": (correction["negative"] / rows).tolist(),
                        "candidate_clip_fraction": (
                            correction["candidate_clipped"] / rows
                        ).tolist(),
                        "control_clip_fraction": (
                            correction["control_clipped"] / rows
                        ).tolist(),
                    },
                    "selection_rule": "none; diagnostics cannot tune on Confirm",
                }
    finally:
        for values in oof.values():
            values.flush()
            mapping = getattr(values, "_mmap", None)
            if mapping is not None:
                mapping.close()
        oof.clear()
    result["prediction_sha256"] = {name: file_hash(directory / f"{name}.npy") for name in ("R", "LIN")}
    diagnostic_paths = []
    if diagnostic:
        moments_path = directory / "sequence_moments.npz"
        with moments_path.open("xb") as stream:
            np.savez(
                stream,
                seq_ix=np.asarray(meta, np.int64),
                rows=diagnostic_rows,
                folds=diagnostic_folds,
                predicted_routes=diagnostic_routes,
                names=np.asarray(_MOMENT_NAMES),
                candidate=diagnostic_moments["R"],
                control=diagnostic_moments["LIN"],
            )
        result["sequence_moments_sha256"] = file_hash(moments_path)
        diagnostic_paths.append(moments_path)
    write_json(directory / "result.json", result, exclusive=True)
    if guard:
        guard.seal(
            directory / "R.npy", directory / "LIN.npy", directory / "result.json",
            *diagnostic_paths,
        )
    return result


def _fit_pair(view, directory, config, device, check):
    import torch
    from .research_neural import epoch_order, make_optimizer, state_sha256
    from .research_residual import (ResidualGRU, corrected_prediction, fit_linear_residual,
                                    predict_linear_residual, predict_residual, train_residual_epoch)
    models = []
    for head in (0, 1):
        check()
        model = ResidualGRU(head, 17).to(device)
        optimizer = make_optimizer(model, config["neural_training"])
        _check_optimizer_steps(optimizer, check)
        initial = state_sha256(model)
        history = []
        for epoch in range(1, 4):
            check()
            order = epoch_order(view.ids, epoch, 17)
            history.append({"epoch": epoch, "order_sha256": canonical_hash(order),
                            **train_residual_epoch(view, model, optimizer, order, device=device)})
        checkpoint = Path(directory) / f"R{head}.pt"
        with checkpoint.open("xb") as stream:
            torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(), "epoch": 3}, stream)
        write_json(Path(directory) / f"R{head}.json", {"initial_state_sha256": initial,
                   "final_state_sha256": state_sha256(model), "checkpoint_sha256": file_hash(checkpoint),
                   "train_ids": list(view.ids), "history": history}, exclusive=True)
        models.append(model.eval())
        del optimizer
    check()
    linear = fit_linear_residual(view, view.ids, ridge_lambda=config["linear_control"]["ridge_lambda"])
    with (Path(directory) / "LIN.npz").open("xb") as stream:
        np.savez(stream, **linear)

    def predict(values):
        check()
        result = values[:, 116:118]
        for head, model in enumerate(models):
            result = corrected_prediction(result, predict_residual(model, values), head)
        return result

    return predict, lambda values: predict_linear_residual(linear, values)


def _fit_linear_residual_gru_pair(
    view, directory, config, device, check, *, linear_parameters,
    recover_existing=False,
):
    """Fit the fixed 8->8 temporal correction to an already bound LIN control."""
    import torch
    from .research_neural import epoch_order, make_optimizer, state_sha256
    from .research_residual import (
        LinearResidualGRU,
        corrected_prediction,
        predict_linear_residual,
        predict_linear_residual_correction,
        train_linear_residual_epoch,
    )

    recipe = config.get("lin_residual_gru", {})
    required_recipe = {
        "input_size": 8,
        "hidden_size": 8,
        "layers": 1,
        "epochs": 3,
        "seed": 17,
        "zero_output_head": True,
    }
    if any(recipe.get(key) != value for key, value in required_recipe.items()):
        raise ValueError("unsupported LIN-residual GRU recipe")
    models = []
    for head in (0, 1):
        check()
        model = LinearResidualGRU(head, recipe["seed"]).to(device)
        checkpoint = Path(directory) / f"LINR{head}.pt"
        metadata_path = Path(directory) / f"LINR{head}.json"
        if checkpoint.exists() or metadata_path.exists():
            if not recover_existing or not checkpoint.is_file() or not metadata_path.is_file():
                raise ValueError("incomplete or unauthorized LIN-residual checkpoint recovery")
            metadata = _json(metadata_path)
            expected_orders = [
                canonical_hash(epoch_order(view.ids, epoch, recipe["seed"]))
                for epoch in range(1, recipe["epochs"] + 1)
            ]
            if (metadata.get("initial_state_sha256") != state_sha256(model)
                    or metadata.get("checkpoint_sha256") != file_hash(checkpoint)
                    or metadata.get("train_ids") != list(view.ids)
                    or [row.get("epoch") for row in metadata.get("history", [])] != [1, 2, 3]
                    or [row.get("order_sha256") for row in metadata["history"]] != expected_orders):
                raise ValueError("saved LIN-residual checkpoint provenance mismatch")
            saved = torch.load(checkpoint, map_location=device, weights_only=True)
            if saved.get("epoch") != recipe["epochs"] or set(saved) != {"model", "optimizer", "epoch"}:
                raise ValueError("saved LIN-residual checkpoint format mismatch")
            model.load_state_dict(saved["model"], strict=True)
            if metadata.get("final_state_sha256") != state_sha256(model):
                raise ValueError("saved LIN-residual model state mismatch")
            models.append(model.eval())
            continue
        optimizer = make_optimizer(model, config["neural_training"])
        _check_optimizer_steps(optimizer, check)
        initial = state_sha256(model)
        history = []
        for epoch in range(1, recipe["epochs"] + 1):
            check()
            order = epoch_order(view.ids, epoch, recipe["seed"])
            history.append({
                "epoch": epoch,
                "order_sha256": canonical_hash(order),
                **train_linear_residual_epoch(
                    view,
                    model,
                    optimizer,
                    order,
                    linear_parameters=linear_parameters,
                    device=device,
                ),
            })
        with checkpoint.open("xb") as stream:
            torch.save({
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "epoch": recipe["epochs"],
            }, stream)
        write_json(
            metadata_path,
            {
                "initial_state_sha256": initial,
                "final_state_sha256": state_sha256(model),
                "checkpoint_sha256": file_hash(checkpoint),
                "train_ids": list(view.ids),
                "history": history,
            },
            exclusive=True,
        )
        models.append(model.eval())
        del optimizer

    def predict(values):
        check()
        result = predict_linear_residual(linear_parameters, values)
        for head, model in enumerate(models):
            correction = predict_linear_residual_correction(
                model, linear_parameters, values
            )
            result = corrected_prediction(result, correction, head)
        return result

    return predict, lambda values: predict_linear_residual(linear_parameters, values)


def _check_optimizer_steps(optimizer, check):
    def before_step(_optimizer, _args, _kwargs):
        check()
    optimizer.register_step_pre_hook(before_step)


def _require_authorization_flags(authorization):
    if (not isinstance(authorization, dict)
            or authorization.get("run_permission") is not True
            or authorization.get("scope") != "5+2 Base/Meta only"
            or not isinstance(authorization.get("user_command"), str)
            or not authorization["user_command"].strip()
            or any(authorization.get(k) is not True for k in
                   ("split_accepted", "recipe_accepted", "data_access_permission"))
            or authorization.get("screen_permission") is not False
            or authorization.get("confirm_permission") is not False):
        raise PermissionError("separate accepted split/recipe/run/data authorization required")


def _require_linear_residual_authorization_flags(authorization):
    if (not isinstance(authorization, dict)
            or authorization.get("run_permission") is not True
            or authorization.get("scope") not in (
                LIN_RESIDUAL_SCOPE, LIN_RESIDUAL_DIAGNOSTIC_SCOPE
            )
            or not isinstance(authorization.get("user_command"), str)
            or not authorization["user_command"].strip()
            or any(authorization.get(key) is not True for key in
                   ("split_accepted", "recipe_accepted", "data_access_permission"))
            or authorization.get("screen_permission") is not False
            or authorization.get("confirm_permission") is not False):
        raise PermissionError("exact LIN-residual split/recipe/run/data authorization required")


def _configured_train_path():
    """Lexical local-config path binding; do not stat/resolve an external dataset."""
    from .paths import DEFAULT_CONFIG
    config = tomllib.loads(DEFAULT_CONFIG.read_text(encoding="utf-8-sig"))
    value = config.get("data", {}).get("root")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("invalid local data root")
    root = Path(os.path.expanduser(value))
    if not root.is_absolute():
        root = DEFAULT_CONFIG.parent / root
    return str(Path(os.path.abspath(root)) / "train.parquet")


def require_run_authorization(freeze_path, authorization, candidate=None):
    """Direction permission and the candidate itself can never authorize fit."""
    _require_authorization_flags(authorization)
    freeze_path = _local(freeze_path)
    freeze = _json(freeze_path)
    if (freeze.get("status") != "frozen-candidate" or freeze.get("run_permission") is not False
            or authorization.get("implementation_freeze_sha256") != file_hash(freeze_path)
            or freeze.get("screen_permission") is not False or freeze.get("confirm_permission") is not False):
        raise PermissionError("authorization must bind the exact closed-Screen/Confirm implementation freeze")
    if (canonical_hash({k: v for k, v in freeze.items() if k != "payload_sha256"}) != freeze.get("payload_sha256")
            or not freeze.get("files_sha256")
            or canonical_hash(freeze["files_sha256"]) != freeze.get("file_set_sha256")):
        raise ValueError("invalid freeze payload/file-set SHA")
    for name, digest in freeze["files_sha256"].items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"implementation freeze changed: {name}")
    if candidate is None:
        candidate = inspect_candidate()
    if (candidate["config"] != freeze["recipe_snapshot"]
            or canonical_hash(candidate["memberships"]) != freeze["membership_sha256"]
            or canonical_hash(candidate["folds"]) != freeze["folds_sha256"]):
        raise ValueError("run candidate differs from freeze")
    if authorization.get("base_meta_membership_sha256") != canonical_hash(
            {r: candidate["memberships"][r] for r in ("base", "meta")}):
        raise PermissionError("authorization must bind the exact Base/Meta reader membership")
    from .paths import DEFAULT_CONFIG
    from .research_scale_io import source_binding
    if (authorization.get("source_binding") != freeze["source_binding"]
            or source_binding() != freeze["source_binding"]
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != _configured_train_path()):
        raise PermissionError("authorization source/path binding differs")
    if (candidate["gate_compatibility"]["status"] != "compatible_saved_artifact_inference"
            or candidate["gate_compatibility"] != freeze["gate_compatibility"]):
        raise ValueError("historical gate/current loader compatibility not frozen")
    from .research_scale_resources import _admitted_capability
    return _admitted_capability(file_hash(freeze_path), authorization)


def require_linear_residual_run_authorization(freeze_path, authorization, candidate=None):
    """Admit only the exact Meta-only LIN-residual follow-up; Confirm stays closed."""
    _require_linear_residual_authorization_flags(authorization)
    freeze_path = _local(freeze_path)
    freeze = _json(freeze_path)
    if (freeze.get("status") != "frozen-candidate" or freeze.get("run_permission") is not False
            or freeze.get("screen_permission") is not False
            or freeze.get("confirm_permission") is not False
            or authorization.get("implementation_freeze_sha256") != file_hash(freeze_path)):
        raise PermissionError("authorization must bind the exact closed-Confirm freeze")
    if (canonical_hash({key: value for key, value in freeze.items() if key != "payload_sha256"})
            != freeze.get("payload_sha256")
            or canonical_hash(freeze.get("files_sha256", {})) != freeze.get("file_set_sha256")):
        raise ValueError("invalid LIN-residual freeze payload")
    for name, digest in freeze["files_sha256"].items():
        if file_hash(_local(name)) != digest:
            raise ValueError(f"LIN-residual implementation freeze changed: {name}")
    if candidate is None:
        candidate = inspect_linear_residual_candidate()
    if (candidate["config_sha256"] != freeze["recipe_sha256"]
            or canonical_hash(candidate["memberships"]) != freeze["membership_sha256"]
            or canonical_hash(candidate["folds"]) != freeze["folds_sha256"]
            or candidate["reuse_files_sha256"] != freeze["reuse_files_sha256"]):
        raise ValueError("LIN-residual candidate differs from freeze")
    admitted_memberships = {
        role: candidate["memberships"][role] for role in ("base", "meta")
    }
    if authorization.get("base_meta_membership_sha256") != canonical_hash(admitted_memberships):
        raise PermissionError("authorization must bind exact Base/Meta reader membership")
    from .paths import DEFAULT_CONFIG
    from .research_scale_io import source_binding
    if (source_binding() != freeze["source_binding"]
            or authorization.get("source_binding") != freeze["source_binding"]
            or authorization.get("path_config_sha256") != file_hash(DEFAULT_CONFIG)
            or authorization.get("train_path") != _configured_train_path()):
        raise PermissionError("LIN-residual source/path binding differs")
    from .research_scale_resources import _admitted_capability
    return _admitted_capability(file_hash(freeze_path), authorization)


def _execute_base_meta(*, authorization, resource_guard, freeze_path):
    """Admitted engine; writes only to its transaction-owned staging directory."""
    import torch
    from .research_gru import NativeGRUPredictor, ResearchGRU, _check_synthetic_parity
    from .research_neural import configure_runtime, epoch_order, make_optimizer, state_sha256, train_epoch
    from .research_scale_io import BaseMetaReader

    candidate = inspect_candidate()
    admission = require_run_authorization(freeze_path, authorization, candidate)
    from .research_scale_resources import ScaleRunGuard
    if (type(resource_guard) is not ScaleRunGuard or not resource_guard.authorized
            or resource_guard.capability.freeze_sha256 != admission.freeze_sha256
            or resource_guard.capability.authorization_sha256 != admission.authorization_sha256):
        raise PermissionError("separately admitted execution policy required")
    check = resource_guard.check
    check()
    config, members = candidate["config"], candidate["memberships"]
    output = _local(resource_guard.directory)
    if (output.parent != EVIDENCE.resolve() or not output.name.startswith(".inflight_scale_")
            or not output.is_dir()
            or _json(output / "owner.json") != {"run_id": output.name.removeprefix(".inflight_scale_"),
                                                 "parent": str(EVIDENCE.resolve())}):
        raise PermissionError("execution requires an owned staging directory; canonical writes forbidden")
    started, cpu = time.monotonic(), time.process_time()
    reader = None
    try:
        with resource_guard.stage("startup"):
            runtime = configure_runtime("cuda")
            write_json(output / "runtime.json", runtime, exclusive=True)
            resource_guard.seal(output / "runtime.json")
        with resource_guard.stage("reader"):
            reader = BaseMetaReader({r: list(members[r]) for r in ("base", "meta")}, authorization, resource_guard)
            write_json(output / "source_binding.json", reader.binding, exclusive=True)
            resource_guard.seal(output / "source_binding.json")
        with resource_guard.stage("scaler"):
            raw_base = SequenceView(reader, members["base"], check=check)
            scaler, weight_mean = fit_base_scaler(raw_base)
            with (output / "scaler.npz").open("xb") as stream:
                np.savez(stream, mean=scaler[0], scale=scaler[1], weight_mean=weight_mean)
            resource_guard.seal(output / "scaler.npz")
        base = SequenceView(reader, members["base"], scaler=scaler, weight_mean=weight_mean, check=check)
        with ExitStack() as stack:
            predictors, binding = {}, {}
            for name in MODELS:
                with resource_guard.stage(f"base.{name}"):
                    check()
                    ids = base_training_ids(base.ids, candidate["labels"], name)
                    model = ResearchGRU(17).to("cuda")
                    initial = state_sha256(model)
                    optimizer = make_optimizer(model, config["neural_training"])
                    _check_optimizer_steps(optimizer, check)
                    history = []
                    for epoch in range(1, 4):
                        check()
                        order = epoch_order(ids, epoch, 17)
                        history.append({"epoch": epoch, "order_sha256": canonical_hash(order),
                                        **train_epoch(base, model, optimizer, order, device="cuda")})
                    checkpoint = output / f"{name}.pt"
                    with checkpoint.open("xb") as stream:
                        torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                                    "optimizer": optimizer.state_dict(), "epoch": 3}, stream)
                    predictor = NativeGRUPredictor(model)
                    stack.callback(predictor.close)
                    parity = _check_synthetic_parity(model, predictor, steps=SEQUENCE_LENGTH)
                    binding[name] = {"train_ids": ids, "initial_state_sha256": initial,
                                     "checkpoint_sha256": file_hash(checkpoint), "history": history, "parity": parity}
                    write_json(output / f"{name}.json", binding[name], exclusive=True)
                    resource_guard.seal(checkpoint, output / f"{name}.json")
                    predictors[name] = predictor
                    del model, optimizer
            write_json(output / "base_locked.json", binding, exclusive=True)
            resource_guard.seal(output / "base_locked.json")
            with resource_guard.stage("meta_predictions"):
                generate_meta(SequenceView(reader, members["meta"], check=check), scaler,
                              candidate["gate"], predictors, output / "meta_predictions")
                resource_guard.seal(*sorted((output / "meta_predictions").iterdir()))
        scaled_meta = SequenceView(reader, members["meta"], scaler=scaler, check=check)
        fit_pair = lambda view, directory: _fit_pair(view, directory, config, "cuda", check)
        result = cross_fit_meta(candidate, scaled_meta, output / "meta_predictions", output / "oof", fit_pair,
                                guard=resource_guard)
        if result["gate"]["status"] == "pass":
            with resource_guard.stage("final_meta"):
                final_view = MetaView(scaled_meta, output / "meta_predictions", members["meta"], members["meta"])
                final_view.fit_weight_mean()
                final_dir = output / "final_meta"
                final_dir.mkdir()
                _fit_pair(final_view, final_dir, config, "cuda", check)
                resource_guard.seal(*sorted(final_dir.iterdir()))
        with resource_guard.stage("completion"):
            check()
            require_run_authorization(freeze_path, authorization, inspect_candidate())
            verify_meta_predictions(output / "meta_predictions", members["meta"])
            write_json(output / "completion.json", {"status": "complete", "meta_gate": result["gate"],
                       "wall_seconds": time.monotonic() - started, "cpu_seconds": time.process_time() - cpu,
                       "screen_read": False, "confirm_read": False}, exclusive=True)
            resource_guard.seal(output / "completion.json")
        return result
    except BaseException as error:
        write_json(output / "failure.json", {"type": type(error).__name__, "message": str(error),
                   "wall_seconds": time.monotonic() - started, "cpu_seconds": time.process_time() - cpu}, exclusive=True)
        raise
    finally:
        if reader is not None:
            reader.close()


def _load_linear_parameters(path):
    path = _local(path)
    with np.load(path, allow_pickle=False) as arrays:
        return {name: arrays[name].copy() for name in ("mean", "scale", "coefficients", "intercept")}


def _validated_final_meta_resume(authorization):
    """Prove that a prior admitted attempt reached final_meta after OOF scoring."""
    resume = authorization.get("resume")
    if not isinstance(resume, dict) or set(resume) != {
        "mode", "prior_run_id", "prior_implementation_freeze_sha256",
        "prior_experiment_code_sha256",
    } or resume["mode"] != "final_meta_only":
        return None
    run_id = resume["prior_run_id"]
    digests = (
        resume["prior_implementation_freeze_sha256"],
        resume["prior_experiment_code_sha256"],
    )
    if (not isinstance(run_id, str) or len(run_id) != 32
            or any(not isinstance(value, str) or len(value) != 64 for value in digests)):
        raise PermissionError("invalid final-meta resume binding")
    from .research_scale_io import verify_ledger
    accounting = LIN_RESIDUAL_EVIDENCE / "execution_accounting.jsonl"
    verified = verify_ledger(accounting)
    records = [
        json.loads(line) for line in accounting.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("run_id") == run_id
    ]
    starts = [record for record in records if record["event"] == "attempt_started"]
    finishes = [record for record in records if record["event"] == "attempt_finished"]
    score = [record for record in records if record.get("stage") == "oof.score"]
    final = [record for record in records if record.get("stage") == "final_meta"]
    if (len(starts) != 1 or len(finishes) != 1 or not score or not final
            or max(record["index"] for record in score) >= min(record["index"] for record in final)
            or finishes[0].get("status") != "failed"
            or finishes[0].get("reason") != "ScaleBudgetExceeded"):
        raise PermissionError("prior attempt does not prove OOF-to-final-meta transition")
    return {
        **resume,
        "accounting_path": str(accounting.relative_to(ROOT)),
        "accounting_file_sha256": verified["file_sha256"],
        "accounting_last_event_sha256": verified["last_event_sha256"],
        "transition_event_sha256": final[0]["sha256"],
        "failed_attempt_event_sha256": finishes[0]["sha256"],
        "inference": "final_meta is reachable only when the prior OOF gate status was pass",
        "oof_metric_recoverable": False,
        "oof_artifacts_recoverable": False,
    }


def _execute_linear_residual_meta(*, authorization, resource_guard, freeze_path,
                                  recovery=False):
    """Run only the frozen Meta OOF and conditional final LIN-residual fit."""
    from .research_neural import configure_runtime
    from .research_scale_io import BaseMetaReader
    from .research_scale_resources import ScaleRunGuard

    candidate = inspect_linear_residual_candidate()
    admission = require_linear_residual_run_authorization(
        freeze_path, authorization, candidate
    )
    if (type(resource_guard) is not ScaleRunGuard or not resource_guard.authorized
            or resource_guard.capability.freeze_sha256 != admission.freeze_sha256
            or resource_guard.capability.authorization_sha256 != admission.authorization_sha256):
        raise PermissionError("separately admitted LIN-residual execution policy required")
    check = resource_guard.check
    check()
    config = candidate["config"]
    members = candidate["memberships"]
    output = _local(resource_guard.directory)
    diagnostic = authorization["scope"] == LIN_RESIDUAL_DIAGNOSTIC_SCOPE
    expected_parent = (
        LIN_RESIDUAL_DIAGNOSTIC_EVIDENCE if diagnostic else LIN_RESIDUAL_EVIDENCE
    ).resolve()
    if (output.parent != expected_parent
            or not output.name.startswith(".inflight_scale_") or not output.is_dir()
            or _json(output / "owner.json") != {
                "run_id": output.name.removeprefix(".inflight_scale_"),
                "parent": str(expected_parent),
            }):
        raise PermissionError("LIN-residual execution requires its owned staging directory")
    started, cpu = time.monotonic(), time.process_time()
    reader = None
    try:
        with resource_guard.stage("recovery.startup" if recovery else "startup"):
            runtime = configure_runtime("cuda")
            if recovery:
                prior_runtime = _json(output / "runtime.json")
                dynamic = {"free_gpu_bytes", "gpu_processes", "host_ram"}
                if ({key: value for key, value in prior_runtime.items() if key not in dynamic}
                        != {key: value for key, value in runtime.items() if key not in dynamic}):
                    raise ValueError("runtime changed before recovery")
            else:
                write_json(output / "runtime.json", runtime, exclusive=True)
                resource_guard.seal(output / "runtime.json")
        with resource_guard.stage("recovery.reader" if recovery else "reader"):
            admitted = {role: list(members[role]) for role in ("base", "meta")}
            reader = BaseMetaReader(admitted, authorization, resource_guard)
            if recovery:
                if _json(output / "source_binding.json") != reader.binding:
                    raise ValueError("source binding changed before recovery")
            else:
                write_json(output / "source_binding.json", reader.binding, exclusive=True)
                resource_guard.seal(output / "source_binding.json")
        with np.load(_local(config["reuse"]["base_scaler"]), allow_pickle=False) as arrays:
            scaler = (arrays["mean"].copy(), arrays["scale"].copy())
        if (scaler[0].shape != (112,) or scaler[1].shape != (112,)
                or not np.isfinite(scaler[0]).all() or not np.isfinite(scaler[1]).all()
                or np.any(scaler[1] <= 0)):
            raise ValueError("invalid reused Base scaler")
        scaled_meta = SequenceView(reader, members["meta"], scaler=scaler, check=check)
        compact_cache = {}

        def fit_pair(view, directory):
            name = Path(directory).name
            if not name.startswith("fold") or not name[4:].isdigit():
                raise ValueError("fold-bound LIN parameters required")
            fold = int(name[4:])
            if fold not in range(4):
                raise ValueError("invalid LIN-residual fold")
            path = config["linear_control"][f"fold{fold}_path"]
            digest = config["linear_control"][f"fold{fold}_sha256"]
            if file_hash(_local(path)) != digest:
                raise ValueError("fold LIN changed before fit")
            binding = {"path": path, "sha256": digest,
                       "role": "frozen fold control and baseline"}
            binding_path = Path(directory) / "LIN_binding.json"
            if binding_path.exists():
                if not recovery or _json(binding_path) != binding:
                    raise ValueError("recovery LIN binding mismatch")
            else:
                write_json(binding_path, binding, exclusive=True)
            return _fit_linear_residual_gru_pair(
                CachedLinearTrainingView(view, compact_cache),
                directory,
                config,
                "cuda",
                check,
                linear_parameters=_load_linear_parameters(path),
                recover_existing=recovery,
            )

        resume = _validated_final_meta_resume(authorization)
        if diagnostic and resume is not None:
            raise PermissionError("diagnostic replay must execute exact OOF, not resume final fit")
        if resume is None:
            result = cross_fit_meta(
                candidate["base"],
                scaled_meta,
                _local(config["reuse"]["base_predictions_manifest"]).parent,
                output / "oof",
                fit_pair,
                guard=resource_guard,
                gate_fn=lin_residual_meta_gate,
                diagnostic=diagnostic,
                recover=recovery,
            )
        else:
            write_json(output / "resume_provenance.json", resume, exclusive=True)
            resource_guard.seal(output / "resume_provenance.json")
            result = {
                "gate": {
                    "status": "pass",
                    "basis": "validated prior OOF-to-final-meta ledger transition",
                    "prior_run_id": resume["prior_run_id"],
                    "exact_oof_metric_available": False,
                },
                "resume": resume,
            }
        if result["gate"]["status"] == "pass" and not diagnostic:
            with resource_guard.stage("final_meta"):
                final_view = MetaView(
                    scaled_meta,
                    _local(config["reuse"]["base_predictions_manifest"]).parent,
                    members["meta"],
                    members["meta"],
                )
                final_view.fit_weight_mean()
                final_dir = output / "final_meta"
                final_dir.mkdir()
                path = config["linear_control"]["final_path"]
                digest = config["linear_control"]["final_sha256"]
                write_json(
                    final_dir / "LIN_binding.json",
                    {"path": path, "sha256": digest, "role": "frozen all-Meta baseline"},
                    exclusive=True,
                )
                _fit_linear_residual_gru_pair(
                    CachedLinearTrainingView(final_view, compact_cache),
                    final_dir,
                    config,
                    "cuda",
                    check,
                    linear_parameters=_load_linear_parameters(path),
                )
                resource_guard.seal(*sorted(final_dir.iterdir()))
        with resource_guard.stage("completion"):
            check()
            require_linear_residual_run_authorization(
                freeze_path, authorization, inspect_linear_residual_candidate()
            )
            write_json(
                output / "completion.json",
                {
                    "status": "complete",
                    "meta_gate": result["gate"],
                    "wall_seconds": time.monotonic() - started,
                    "cpu_seconds": time.process_time() - cpu,
                    "screen_read": False,
                    "confirm_read": False,
                    "resume_final_meta_only": resume is not None,
                    "oof_artifacts_available": resume is None,
                    "diagnostic_only": diagnostic,
                },
                exclusive=True,
            )
            resource_guard.seal(output / "completion.json")
        return result
    except BaseException as error:
        write_json(
            output / "failure.json",
            {
                "type": type(error).__name__,
                "message": str(error),
                "wall_seconds": time.monotonic() - started,
                "cpu_seconds": time.process_time() - cpu,
            },
            exclusive=True,
        )
        raise
    finally:
        if reader is not None:
            reader.close()


def run_base_meta(freeze_path=None, authorization_path=None):
    """Compatibility entrypoint uses exactly the same authorization/transaction."""
    return launch_base_meta(freeze_path, authorization_path)


def launch_base_meta(freeze_path=None, authorization_path=None):
    """Fail closed before health/data/CUDA/staging unless every binding is valid."""
    if freeze_path is None or authorization_path is None:
        raise PermissionError("exact freeze and separate accepted authorization required")
    authorization = (json.loads(json.dumps(authorization_path)) if isinstance(authorization_path, dict)
                     else _json(_local(authorization_path)))
    _require_authorization_flags(authorization)
    capability = require_run_authorization(freeze_path, authorization)
    from .research_scale_resources import (execute_evidence_transaction,
                                           recover_evidence_transaction,
                                           windows_health_snapshot)

    def probe():
        # Existing R4 slots are never acquired/reclaimed by this experiment.
        r4 = ROOT / "artifacts/runs/research_20261101/R4"
        if list(r4.glob(".*_fit_*.lock")):
            raise PermissionError("R4 fit slots are occupied")
        return windows_health_snapshot(EVIDENCE)

    def execute(staging, registry, guard):
        # Revalidate immediately before any CUDA/data action after bounded health wait.
        require_run_authorization(freeze_path, authorization)
        frozen = _json(freeze_path)
        write_json(staging / "authorization.json", authorization, exclusive=True)
        write_json(staging / "protocol.json", {
            "implementation_freeze_sha256": capability.freeze_sha256,
            "authorization_sha256": capability.authorization_sha256,
            "recipe": frozen["recipe_snapshot"],
            "files_sha256": frozen["files_sha256"], "source_binding": frozen["source_binding"],
            "membership_sha256": frozen["membership_sha256"], "folds_sha256": frozen["folds_sha256"],
            "resource_accounting": "observational only; no CPU/GPU/wall/RAM/disk ceilings",
            "screen_permission": False, "confirm_permission": False}, exclusive=True)
        guard.seal(staging / "authorization.json", staging / "protocol.json")
        _execute_base_meta(authorization=authorization, resource_guard=guard, freeze_path=freeze_path)

    return execute_evidence_transaction(EVIDENCE / "base_meta", execute, probe, capability=capability)


def launch_linear_residual_meta(freeze_path=None, authorization_path=None):
    """Fail closed until the exact narrow follow-up is accepted and authorized."""
    if freeze_path is None or authorization_path is None:
        raise PermissionError("exact LIN-residual freeze and authorization required")
    authorization = (
        json.loads(json.dumps(authorization_path))
        if isinstance(authorization_path, dict)
        else _json(_local(authorization_path))
    )
    _require_linear_residual_authorization_flags(authorization)
    capability = require_linear_residual_run_authorization(
        freeze_path, authorization
    )
    from .research_scale_resources import (execute_evidence_transaction,
                                           recover_evidence_transaction,
                                           windows_health_snapshot)

    diagnostic = authorization["scope"] == LIN_RESIDUAL_DIAGNOSTIC_SCOPE
    evidence_parent = (
        LIN_RESIDUAL_DIAGNOSTIC_EVIDENCE if diagnostic else LIN_RESIDUAL_EVIDENCE
    )
    destination = evidence_parent / ("meta_oof" if diagnostic else "meta")
    frozen = _json(_local(freeze_path))
    recovery = frozen.get("recovery_binding")
    if recovery is not None and not diagnostic:
        raise PermissionError("only the diagnostic replay may recover interrupted OOF")
    if evidence_parent.exists() and not evidence_parent.is_dir():
        raise FileExistsError("LIN-residual evidence parent is not a directory")
    evidence_parent.mkdir(exist_ok=True)

    def probe():
        r4 = ROOT / "artifacts/runs/research_20261101/R4"
        if list(r4.glob(".*_fit_*.lock")):
            raise PermissionError("R4 fit slots are occupied")
        return windows_health_snapshot(evidence_parent)

    def execute(staging, registry, guard):
        require_linear_residual_run_authorization(freeze_path, authorization)
        protocol = {
                "implementation_freeze_sha256": capability.freeze_sha256,
                "authorization_sha256": capability.authorization_sha256,
                "recipe": inspect_linear_residual_candidate()["config"],
                "resource_policy": "preflight and telemetry only; no execution ceilings",
                "files_sha256": frozen["files_sha256"],
                "reuse_files_sha256": frozen["reuse_files_sha256"],
                "source_binding": frozen["source_binding"],
                "membership_sha256": frozen["membership_sha256"],
                "folds_sha256": frozen["folds_sha256"],
                "scope": authorization["scope"],
                "comparison_status": (
                    "Meta OOF diagnostic only; Confirm forbidden"
                    if diagnostic else "development; Confirm768 already consumed"
                ),
                "screen_permission": False,
                "confirm_permission": False,
            }
        if recovery is None:
            write_json(staging / "authorization.json", authorization, exclusive=True)
            write_json(staging / "protocol.json", protocol, exclusive=True)
            guard.seal(staging / "authorization.json", staging / "protocol.json")
        else:
            prior_protocol = _json(staging / "protocol.json")
            if prior_protocol.get("implementation_freeze_sha256") != recovery.get(
                    "prior_implementation_freeze_sha256"):
                raise PermissionError("prior transaction protocol differs from recovery binding")
            write_json(staging / "recovery_authorization.json", authorization, exclusive=True)
            write_json(staging / "recovery_protocol.json", {
                **protocol,
                "recovery_binding": recovery,
                "prior_protocol_sha256": file_hash(staging / "protocol.json"),
                "prior_authorization_sha256": file_hash(staging / "authorization.json"),
            }, exclusive=True)
            guard.seal(staging / "recovery_authorization.json",
                       staging / "recovery_protocol.json")
        _execute_linear_residual_meta(
            authorization=authorization,
            resource_guard=guard,
            freeze_path=freeze_path,
            recovery=recovery is not None,
        )

    if recovery is not None:
        return recover_evidence_transaction(
            destination, execute, probe, recovery, capability=capability
        )
    return execute_evidence_transaction(destination, execute, probe, capability=capability)

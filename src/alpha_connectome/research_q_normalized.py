"""T04 matched CatBoost-GPU pilot for the q-normalized target.

Static preparation never resolves the external dataset.  A real run requires a
final SHA-bound freeze, a separate authorization, an explicit override of the
sealed negative T02 result, and the sealed positive T03 gate.  The scientific
contrast changes only the training target and reconstruction rule; features,
rows, weights, learner and evaluation membership are identical.  Model fit and
research inference fail closed unless CatBoost uses GPU device 0.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import time
import tomllib
from typing import Any, Mapping, Sequence

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS
from .features import FEATURE_NAMES
from .metric import GlobalWeightedPearson
from .research import canonical_hash, file_hash, utc_now, write_json
from .research_scale import LATTICE_INTEGER_ATOL, Q_VALUES


ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "T04"
EXPERIMENT_ID = "T04-q-normalized-catboost-gpu-v2"
CONFIG_PATH = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.toml"
SPLIT_PATH = ROOT / "configs/research_v2_t04_q_normalized_v1.split.candidate.json"
PREFLIGHT_PATH = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.preflight.json"
OVERRIDE_PREFLIGHT_PATH = PREFLIGHT_PATH
FINAL_FREEZE = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.freeze.json"
FINAL_AUTHORIZATION = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.authorization.json"
RESUME_FREEZE = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.resume.freeze.json"
RESUME_AUTHORIZATION = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.resume.authorization.json"
RESUME2_FREEZE = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.resume2.freeze.json"
RESUME2_AUTHORIZATION = ROOT / "configs/research_v2_t04_q_normalized_gpu_v2.resume2.authorization.json"
WAVE2_SPLIT = ROOT / "configs/research_wave2_split.json"
T03_SPLIT = ROOT / "configs/research_v2_t03_q_gate_v2.split.json"
T03_EVIDENCE = ROOT / "artifacts/runs/research_v2/T03/q_gate_v2_r2"
T03_MODEL = T03_EVIDENCE / "models/final_candidate.npz"
T03_META_ROUTES = T03_EVIDENCE / "meta_routes.npz"
T03_GATE_RESULT = T03_EVIDENCE / "gate_fit_result.json"
T03_RESULT = T03_EVIDENCE / "result.json"
T03_COMPLETION = T03_EVIDENCE / "completion.json"
SCALE_LABELS = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/scale_labels.json"
U512 = ROOT / "configs/universal_compare_u512.json"
T02_EVALUATION_FREEZE = ROOT / "configs/research_v2_t02_q_lattice_v1.evaluation.freeze.json"
T02_BASE_FREEZE = ROOT / "configs/research_v2_t02_q_lattice_v1.freeze.json"
T02_SELECTION_RESULT = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1/selection/result.json"
T02_EVALUATION_ROOT = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1/evaluation"
T02_EVALUATION_RESULT = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1/evaluation/result.json"
T02_EVALUATION_COMPLETE = ROOT / "artifacts/runs/research_v2/T02/q_lattice_v1/evaluation/complete.json"
OVERRIDE_OUTPUT_ROOT = "artifacts/runs/research_v2/T04/q_normalized_catboost_gpu_v2_20261106"
OVERRIDE_SCRATCH_ROOT = "artifacts/scratch/research_v2/T04/q_normalized_catboost_gpu_v2_20261106"
U512_OUTPUT_ROOT = "artifacts/runs/research_v2/T04/q_normalized_catboost_gpu_v2_20261106_u512"
A16_U512_CONTROL = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512"
MODEL_RESULTS_V2 = ROOT / "docs/model_results_v2.md"
FORMULATIONS = ("raw_y", "q_normalized")
PRIMARY_VARIANT = "predicted_q_hard"
VARIANTS = ("raw_control", PRIMARY_VARIANT, "predicted_q_soft", "oracle_q")
FEATURE_COUNT = len(FEATURE_NAMES)
SCORED_ROWS_PER_SEQUENCE = SEQUENCE_LENGTH - WARMUP_STEPS


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha_text(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    ).hexdigest()


def _relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def normalize_targets(targets: np.ndarray, q_class: int) -> np.ndarray:
    """Return the exact T04 training label ``y / q_true`` as float32."""
    values = np.asarray(targets)
    if values.ndim != 2 or values.shape[1] != 2 or values.dtype != np.float32:
        raise ValueError("targets must be float32 [rows,2]")
    if not np.isfinite(values).all() or type(q_class) is not int or q_class not in range(4):
        raise ValueError("targets and q class must be finite and valid")
    return (values / np.float32(Q_VALUES[q_class])).astype(np.float32)


def official_training_weights(targets: np.ndarray) -> np.ndarray:
    """Return the unnormalised official per-target weights ``abs(clip(y))``."""
    values = np.asarray(targets)
    if values.ndim != 2 or values.shape[1] != 2 or values.dtype != np.float32:
        raise ValueError("targets must be float32 [rows,2]")
    if not np.isfinite(values).all():
        raise ValueError("targets must be finite")
    return np.abs(np.clip(values, -2.0, 2.0)).astype(np.float32)


def reconstruct_predictions(normalized: np.ndarray, q_class: int | np.ndarray) -> np.ndarray:
    """Reconstruct raw predictions from hard predicted/oracle q and clip."""
    values = np.asarray(normalized)
    if values.ndim != 2 or values.shape[1] != 2 or values.dtype != np.float32:
        raise ValueError("normalized predictions must be float32 [rows,2]")
    if not np.isfinite(values).all():
        raise ValueError("normalized predictions must be finite")
    route = np.asarray(q_class)
    if route.ndim == 0:
        if route.dtype.kind not in "iu" or int(route) not in range(4):
            raise ValueError("invalid scalar q class")
        scale = np.float32(Q_VALUES[int(route)])
    else:
        if route.shape != (len(values),) or route.dtype.kind not in "iu" or np.any((route < 0) | (route > 3)):
            raise ValueError("q classes must be one integer per prediction row")
        scale = np.asarray(Q_VALUES, dtype=np.float32)[route][:, None]
    return np.clip(values * scale, -2.0, 2.0).astype(np.float32)


def reconstruct_soft_predictions(
    normalized: np.ndarray, q_probabilities: np.ndarray
) -> np.ndarray:
    """Posterior-average the four clipped predicted-q reconstructions.

    The posterior must come from the causal prefix gate.  This function never
    accepts a target-derived q label and is an ablation beside the hard route.
    """
    values = np.asarray(normalized)
    probabilities = np.asarray(q_probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or values.dtype != np.float32:
        raise ValueError("normalized predictions must be float32 [rows,2]")
    if probabilities.shape == (4,):
        probabilities = np.broadcast_to(probabilities, (len(values), 4))
    if probabilities.shape != (len(values), 4):
        raise ValueError("q posterior must be [4] or [rows,4]")
    if (not np.isfinite(values).all() or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0.0, atol=1e-8)):
        raise ValueError("invalid predicted-q posterior")
    routed = np.stack(
        [reconstruct_predictions(values, q_class) for q_class in range(4)], axis=1
    ).astype(np.float64)
    mixed = np.sum(routed * probabilities[:, :, None], axis=1)
    return np.clip(mixed, -2.0, 2.0).astype(np.float32)


class LatticeIndexCensus:
    """Streaming design for the future Fit-only ordinal-support census."""

    def __init__(self) -> None:
        self.rows = 0
        self.sequences = 0
        self.q_class_sequences = [0] * 4
        self.q_class_rows = [0] * 4
        self.off_lattice = [0, 0]
        self.max_abs_residual = [0.0, 0.0]
        self.outside_metric_clip = [0, 0]
        self.histograms: list[dict[int, int]] = [{}, {}]

    def update(
        self, targets: np.ndarray, q_class: int, mask: np.ndarray | None = None
    ) -> None:
        values = np.asarray(targets)
        if values.ndim != 2 or values.shape[1] != 2 or values.dtype != np.float32:
            raise ValueError("targets must be float32 [rows,2]")
        if type(q_class) is not int or q_class not in range(4):
            raise ValueError("q class must be an integer in [0,3]")
        selected = np.ones(len(values), dtype=bool) if mask is None else np.asarray(mask)
        if selected.shape != (len(values),) or selected.dtype != np.bool_:
            raise ValueError("census mask must be bool [rows]")
        observed = values[selected]
        if not len(observed) or not np.isfinite(observed).all():
            raise ValueError("census requires finite selected targets")
        normalized = observed.astype(np.float64) / float(Q_VALUES[q_class])
        nearest = np.rint(normalized)
        if np.any(np.abs(nearest) > np.iinfo(np.int64).max):
            raise ValueError("lattice index exceeds int64")
        indices = nearest.astype(np.int64)
        residual = np.abs(normalized - nearest)
        self.rows += len(observed)
        self.sequences += 1
        self.q_class_sequences[q_class] += 1
        self.q_class_rows[q_class] += len(observed)
        for target in range(2):
            self.off_lattice[target] += int(
                np.count_nonzero(residual[:, target] > LATTICE_INTEGER_ATOL)
            )
            self.max_abs_residual[target] = max(
                self.max_abs_residual[target], float(residual[:, target].max())
            )
            self.outside_metric_clip[target] += int(
                np.count_nonzero(np.abs(observed[:, target]) > 2.0)
            )
            unique, counts = np.unique(indices[:, target], return_counts=True)
            for index, count in zip(unique.tolist(), counts.tolist()):
                self.histograms[target][int(index)] = (
                    self.histograms[target].get(int(index), 0) + int(count)
                )

    def result(self) -> dict:
        if not self.rows:
            raise ValueError("empty lattice-index census")
        supports = []
        for target, histogram in enumerate(self.histograms):
            ordered = dict(sorted(histogram.items()))
            supports.append({
                "target": f"t{target}",
                "min_index": min(ordered),
                "max_index": max(ordered),
                "unique_indices": len(ordered),
                "histogram": {str(index): count for index, count in ordered.items()},
                "off_lattice_values": self.off_lattice[target],
                "max_abs_integer_residual": self.max_abs_residual[target],
                "outside_metric_clip_values": self.outside_metric_clip[target],
            })
        eligible = not any(self.off_lattice)
        return {
            "schema": "research_v2_t04_lattice_index_census_v1",
            "status": "eligible_for_separate_ordinal_freeze" if eligible else "blocked_off_lattice",
            "normalization": "raw float32 y / q_true in float64 for census",
            "mask": "need_prediction",
            "integer_tolerance": LATTICE_INTEGER_ATOL,
            "rows": self.rows,
            "sequences": self.sequences,
            "q_class_sequence_counts": self.q_class_sequences,
            "q_class_row_counts": self.q_class_rows,
            "supports": supports,
            "ordinal_recipe_frozen": False,
        }


class ReconstructedTargetMetric:
    """Tune diagnostic on raw y after the frozen reconstruction rule."""

    def __init__(self, raw_target: np.ndarray, q_classes: np.ndarray | None) -> None:
        target = np.asarray(raw_target)
        if target.ndim != 1 or target.dtype != np.float32 or not np.isfinite(target).all():
            raise ValueError("raw metric target must be finite float32")
        self.target = target
        if q_classes is None:
            self.q_classes = None
        else:
            routes = np.asarray(q_classes)
            if routes.shape != target.shape or routes.dtype.kind not in "iu" or np.any((routes < 0) | (routes > 3)):
                raise ValueError("metric q classes differ from target rows")
            self.q_classes = routes.astype(np.int8, copy=True)

    def __call__(self, predictions, _dataset) -> tuple[str, float, bool]:
        prediction = np.asarray(predictions, dtype=np.float32)
        if prediction.shape != self.target.shape or not np.isfinite(prediction).all():
            raise ValueError("invalid Tune prediction")
        if self.q_classes is not None:
            prediction = reconstruct_predictions(
                np.column_stack((prediction, prediction)).astype(np.float32), self.q_classes
            )[:, 0]
        metric = GlobalWeightedPearson()
        for start in range(0, len(self.target), 65_536):
            y = self.target[start:start + 65_536]
            p = prediction[start:start + 65_536]
            metric.update(
                np.column_stack((y, y)), np.column_stack((p, p)),
                np.ones(len(y), dtype=bool),
            )
        result = metric.result()
        if result["undefined_targets"]:
            raise ValueError("undefined T04 Tune metric")
        return "raw_global_wp", result["wp_t0"], True


def _membership_sources() -> tuple[dict, dict, dict]:
    wave2, t03, labels = _json(WAVE2_SPLIT), _json(T03_SPLIT), _json(SCALE_LABELS)
    if wave2.get("status") != "frozen" or t03.get("schema") != "research_v2_t03_q_gate_split_v1":
        raise ValueError("T04 membership sources are not frozen")
    memberships = {
        "fit": list(map(int, wave2["memberships"]["fit"])),
        "tune": list(map(int, wave2["memberships"]["tune"])),
        "evaluation": list(map(int, t03["evaluation_seq_ix"])),
    }
    return memberships, wave2, labels


def build_split_candidate() -> dict:
    """Bind existing exact lists; never resolve or open the external dataset."""
    memberships, wave2, labels_document = _membership_sources()
    labels = labels_document["labels"]
    flat = [seq for role in ("fit", "tune", "evaluation") for seq in memberships[role]]
    if len(flat) != len(set(flat)):
        raise ValueError("T04 Fit/Tune/evaluation memberships overlap")
    t03_base = set(_json(T03_SPLIT)["fit_seq_ix"])
    if not set(memberships["fit"] + memberships["tune"]) <= t03_base:
        raise ValueError("T04 Fit/Tune must be exact T03 Base subsets")
    u512 = list(map(int, _json(U512)["ordered_seq_ix"]))
    if set(flat) & set(u512):
        raise ValueError("T04 internal memberships overlap exact U512")
    class_counts = {
        role: [sum(int(labels[str(seq)]) == q for seq in ids) for q in range(4)]
        for role, ids in memberships.items()
    }
    payload = {
        "schema": "research_v2_t04_q_normalized_split_candidate_v1",
        "status": "candidate_closed_negative_T02_gate",
        "seed": 17,
        "memberships": {
            "fit": {
                "source": _relative(WAVE2_SPLIT), "source_sha256": file_hash(WAVE2_SPLIT),
                "field": "memberships.fit", "count": len(memberships["fit"]),
                "ordered_sha256": _sha_text(memberships["fit"]),
            },
            "tune": {
                "source": _relative(WAVE2_SPLIT), "source_sha256": file_hash(WAVE2_SPLIT),
                "field": "memberships.tune", "count": len(memberships["tune"]),
                "ordered_sha256": _sha_text(memberships["tune"]),
            },
            "evaluation": {
                "source": _relative(T03_SPLIT), "source_sha256": file_hash(T03_SPLIT),
                "field": "evaluation_seq_ix", "count": len(memberships["evaluation"]),
                "ordered_sha256": _sha_text(memberships["evaluation"]),
            },
        },
        "ordered_membership_sha256": _sha_text(memberships),
        "counts": {role: len(ids) for role, ids in memberships.items()},
        "q_class_counts_q1_q4": class_counts,
        "whole_sequences": True,
        "roles_disjoint": True,
        "fit_tune_are_t03_base_subsets": True,
        "evaluation_is_exact_t03_meta": True,
        "u512_overlap_count": 0,
        "u512_membership_sha256": _sha_text(u512),
        "q_labels": {
            "path": _relative(SCALE_LABELS), "sha256": file_hash(SCALE_LABELS),
            "q_values": labels_document["q_values"],
        },
        "wave2_source_membership_sha256": wave2["membership_sha256"],
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def load_memberships(split: Mapping | None = None) -> dict[str, list[int]]:
    split = _json(SPLIT_PATH) if split is None else dict(split)
    payload = {key: value for key, value in split.items() if key != "payload_sha256"}
    if canonical_hash(payload) != split.get("payload_sha256"):
        raise ValueError("T04 split payload SHA mismatch")
    expected = build_split_candidate()
    if split != expected:
        raise ValueError("T04 split candidate differs from exact source lists")
    memberships, _, _ = _membership_sources()
    return memberships


def resource_projection() -> dict:
    counts = {"fit": 512, "tune": 128, "evaluation": 2048}
    fit_tune_rows = (counts["fit"] + counts["tune"]) * SCORED_ROWS_PER_SEQUENCE
    spool = fit_tune_rows * FEATURE_COUNT * np.dtype(np.float32).itemsize
    predictions = len(VARIANTS) * counts["evaluation"] * SEQUENCE_LENGTH * 2 * 4
    return {
        "features": FEATURE_COUNT,
        "fit_tune_scored_rows": fit_tune_rows,
        "evaluation_processed_rows": counts["evaluation"] * SEQUENCE_LENGTH,
        "evaluation_scored_rows": counts["evaluation"] * SCORED_ROWS_PER_SEQUENCE,
        "scratch_feature_spool_bytes": spool,
        "estimated_quantized_bytes": (
            fit_tune_rows * FEATURE_COUNT * 135 + 99
        ) // 100,
        "durable_prediction_bytes": predictions,
        "variants": list(VARIANTS),
        "models": 4,
    }


def _t03_binding() -> dict:
    from .research_q_gate_v2 import verify_t03_evidence

    verified = verify_t03_evidence(T03_EVIDENCE)
    result, completion = _json(T03_RESULT), _json(T03_COMPLETION)
    if (verified.get("status") != "complete" or result.get("gate", {}).get("status") != "pass"
            or result["gate"].get("t04_escalation_signal") is not True
            or result.get("u512_scored") is not False or result.get("screen_read") is not False
            or completion.get("scratch_removed") is not True):
        raise ValueError("T03 is not a sealed positive T04 dependency")
    return {
        "status": "pass",
        "evidence_root": _relative(T03_EVIDENCE),
        "result_sha256": file_hash(T03_RESULT),
        "completion_sha256": file_hash(T03_COMPLETION),
        "gate_model_sha256": file_hash(T03_MODEL),
        "meta_routes_sha256": file_hash(T03_META_ROUTES),
        "gate_fit_result_sha256": file_hash(T03_GATE_RESULT),
        "meta_membership_sha256": result["meta_gate"]["membership_sha256"],
        "gate_status": result["gate"]["status"],
    }


def _t02_binding() -> dict | None:
    """Return a cryptographically verified final T02 seal and its gate outcome."""
    required = (
        T02_BASE_FREEZE, T02_EVALUATION_FREEZE, T02_SELECTION_RESULT,
        T02_EVALUATION_RESULT, T02_EVALUATION_COMPLETE,
    )
    if not all(path.is_file() for path in required):
        return None
    evaluation_freeze = _json(T02_EVALUATION_FREEZE)
    result, complete = _json(T02_EVALUATION_RESULT), _json(T02_EVALUATION_COMPLETE)
    escalate = result.get("gate", {}).get("escalate_to_t04")
    if (evaluation_freeze.get("schema") != "research_v2_t02_evaluation_freeze_v1"
            or evaluation_freeze.get("base_freeze_sha256") != file_hash(T02_BASE_FREEZE)
            or evaluation_freeze.get("selection_result_sha256") != file_hash(T02_SELECTION_RESULT)
            or canonical_hash(evaluation_freeze.get("evaluation_seq_ix"))
            != evaluation_freeze.get("evaluation_membership_sha256")
            or type(escalate) is not bool
            or result.get("schema") != "research_v2_t02_evaluation_result_v1"
            or result.get("status") != "complete"
            or result.get("membership_sha256") != evaluation_freeze.get("evaluation_membership_sha256")
            or result.get("selected_alpha") != evaluation_freeze.get("selected_alpha")
            or result.get("raw_control_replayed") is not True
            or result.get("development_reused") is not True
            or result.get("independent_holdout_claim") is not False
            or result.get("screen_read") is not False
            or complete.get("status") != "complete"
            or complete.get("result_sha256") != file_hash(T02_EVALUATION_RESULT)
            or complete.get("evaluation_preflight_sha256")
            != file_hash(T02_EVALUATION_ROOT / "preflight.json")
            or complete.get("seal_preflight_sha256")
            != file_hash(T02_EVALUATION_ROOT / "seal_preflight.json")):
        raise ValueError("T02 final evaluation evidence is invalid")
    expected_control = evaluation_freeze["control"]
    raw = result["raw_metric"]
    if (raw.get("membership_sha256") != expected_control["membership_sha256"]
            or any(abs(float(raw[key]) - float(expected_control[key])) > 5e-12
                   for key in ("wp_t0", "wp_t1", "wp"))):
        raise ValueError("T02 replayed control differs from its evaluation freeze")
    metrics = {
        "raw": raw,
        **result["predicted_q_metrics"],
        **result["oracle_q_diagnostic_metrics"],
    }
    if (set(result["predicted_q_metrics"]) & set(result["oracle_q_diagnostic_metrics"])
            or set(metrics) != {
                "raw", "predicted_hard", "predicted_shrink_025",
                "oracle_hard", "oracle_shrink_025",
            }):
        raise ValueError("T02 working and oracle evidence sets differ")
    for name, metric in metrics.items():
        directory = T02_EVALUATION_ROOT / "variants" / name
        if (file_hash(directory / "metrics.json") != metric.get("metrics_sha256")
                or file_hash(directory / "moments.npz") != metric.get("moments_sha256")):
            raise ValueError(f"T02 sealed variant changed: {name}")
    predicted_delta = result["delta_to_raw"]
    best_variant = max(
        result["predicted_q_metrics"], key=lambda name: predicted_delta[name]["wp"]
    )
    max_oracle_gap = max(value["wp"] for value in result["oracle_minus_predicted"].values())
    return {
        "status": "pass" if escalate else "fail",
        "gate_status": "pass" if escalate else "fail",
        "evaluation_freeze_path": _relative(T02_EVALUATION_FREEZE),
        "evaluation_freeze_sha256": file_hash(T02_EVALUATION_FREEZE),
        "result_path": _relative(T02_EVALUATION_RESULT),
        "result_sha256": file_hash(T02_EVALUATION_RESULT),
        "completion_sha256": file_hash(T02_EVALUATION_COMPLETE),
        "selected_alpha": result["selected_alpha"],
        "evaluation_membership_sha256": result["membership_sha256"],
        "best_predicted_variant": best_variant,
        "best_predicted_delta_wp": predicted_delta[best_variant]["wp"],
        "max_oracle_gap_wp": max_oracle_gap,
        "oracle_gap_threshold_wp": result["gate"]["oracle_gap_threshold_wp"],
        "escalate_to_t04": escalate,
    }


def inspect_candidate() -> dict:
    """Static candidate inspection; external dataset and CatBoost stay unopened."""
    config = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    split = _json(SPLIT_PATH)
    memberships = load_memberships(split)
    projection = resource_projection()
    expected_projection = resource_projection()
    if (config["experiment"]["id"] != EXPERIMENT_ID
            or config["features"]["layout"] != "RAW112"
            or config["features"]["count"] != FEATURE_COUNT
            or config["targets"]["control"] != "raw float32 y"
            or config["targets"]["candidate"] != "raw float32 y/q_true"
            or config["targets"]["fit_weight"] != "abs(clip(float32 y,-2,2)); no renormalization"
            or config["inference"]["primary"] != "clip(q_hat_hard*z_hat,-2,2)"
            or config["inference"]["soft_ablation"]
            != "posterior mean of clip(q_k*z_hat,-2,2) over causal q posterior"
            or config["routing"]["q_values"] != list(Q_VALUES)
            or config["census"]["integer_tolerance"] != LATTICE_INTEGER_ATOL
            or config["catboost"]["task_type"] != "GPU"
            or config["catboost"]["devices"] != "0"
            or config["catboost"]["thread_count"] > 2
            or config["catboost"]["cpu_fallback"] is not False
            or config["catboost"]["use_best_model"] is not False
            or config["catboost"]["iterations"] != 300
            or config["resources"]["cpu_threads_cap"] > 2
            or config["resources"]["ram_bytes_cap"] != 20 * 1024**3
            or config["resources"]["gpu_required"] is not True
            or config["resources"]["gpu_index"] != 0
            or config["resources"]["fit_tune_scored_rows"]
            != expected_projection["fit_tune_scored_rows"]
            or config["resources"]["scratch_feature_spool_bytes"]
            != expected_projection["scratch_feature_spool_bytes"]
            or config["resources"]["estimated_quantized_bytes"]
            != expected_projection["estimated_quantized_bytes"]
            or config["resources"]["durable_prediction_bytes"]
            != expected_projection["durable_prediction_bytes"]
            or config["u512_comparison"]["membership_sha256"]
            != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or config["u512_comparison"]["overlap_fit_tune_evaluation"] != 0):
        raise ValueError("T04 config differs from implementation contracts")
    t03 = _t03_binding()
    t02 = _t02_binding()
    if t02 is None:
        blocked = ["T02.seal"]
        status = "candidate_blocked_dependency"
    elif t02["status"] != "pass":
        blocked = ["T02.gate_negative"]
        status = "candidate_closed_negative_dependency"
    else:
        blocked = []
        status = "candidate_ready"
    return {
        "status": status,
        "task_id": TASK_ID,
        "external_data_read": False,
        "run_permission": False,
        "blocked_dependencies": blocked,
        "memberships": memberships,
        "split": split,
        "config": config,
        "projection": projection,
        "dependencies": {"T02": t02 or {"status": "missing"}, "T03": t03},
    }


def build_freeze_candidate() -> dict:
    """Build a deterministic non-authorizing freeze candidate from static evidence."""
    candidate = inspect_candidate()
    config = candidate["config"]
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding

    memberships = candidate["memberships"]
    base_meta = {
        "base": memberships["fit"] + memberships["tune"],
        "meta": memberships["evaluation"],
    }
    data_binding = {
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "base_meta_membership_sha256": canonical_hash(base_meta),
        "external_data_opened_during_freeze": False,
    }
    source_paths = (
        CONFIG_PATH,
        SPLIT_PATH,
        ROOT / "src/alpha_connectome/research_q_normalized.py",
        ROOT / "scripts/prepare_q_normalized.py",
        ROOT / "tests/test_research_q_normalized.py",
        ROOT / "src/alpha_connectome/research_q_gate_v2.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "configs/research_v2_t00_t06.spec.json",
        U512,
        ROOT / "docs/data_contract.md",
        ROOT / "docs/working_plans/post_a16_parallel_research_20261106.md",
        ROOT / "AGENTS.md",
    )
    missing = [str(path.relative_to(ROOT)) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"T04 freeze sources are missing: {missing}")
    if candidate["blocked_dependencies"] == ["T02.gate_negative"]:
        status = "closed_negative_T02_gate"
    elif candidate["blocked_dependencies"]:
        status = "candidate_blocked_T02"
    else:
        status = "candidate_ready_for_final_reviews"
    payload = {
        "schema": "research_v2_t04_q_normalized_gpu_freeze_v2",
        "task_id": TASK_ID,
        "experiment_id": EXPERIMENT_ID,
        "status": status,
        "authority": {
            "static_preparation_authorized": True,
            "external_data_read_authorized": False,
            "fit_authorized": False,
            "meta_prediction_authorized": False,
            "u512_authorized": False,
            "screen_authorized": False,
            "commit_push_authorized": False,
        },
        "dependencies": candidate["dependencies"],
        "blocked_dependencies": candidate["blocked_dependencies"],
        "config_path": _relative(CONFIG_PATH),
        "config_sha256": file_hash(CONFIG_PATH),
        "split_path": _relative(SPLIT_PATH),
        "split_sha256": file_hash(SPLIT_PATH),
        "split": candidate["split"],
        "preparation_preflight": {
            "path": _relative(PREFLIGHT_PATH),
            "sha256": file_hash(PREFLIGHT_PATH),
            "status": _json(PREFLIGHT_PATH)["status"],
            "does_not_authorize_run": True,
        },
        "recipe": {
            "features": config["features"],
            "targets": config["targets"],
            "census": config["census"],
            "routing": config["routing"],
            "inference": config["inference"],
            "catboost": config["catboost"],
            "gates": config["gates"],
        },
        "comparison_binding": {
            "role": "internal exact ordered T03 Meta2048",
            "membership_sha256": candidate["split"]["memberships"]["evaluation"]["ordered_sha256"],
            "control": "matched RAW112 CatBoost-GPU trained on raw y",
            "candidate": "matched RAW112 CatBoost-GPU trained on y divided by true q",
            "scorer": "src/alpha_connectome/metric.py:GlobalWeightedPearson",
            "mask": "need_prediction",
            "dtype": "float32",
            "clip": [-2.0, 2.0],
            "fit_backend": "CatBoost task_type=GPU devices=0",
            "research_inference_backend": (
                "CatBoost predict task_type=GPU devices=0 plus sealed T03 softmax via torch cuda:0"
            ),
            "cpu_research_inference_allowed": False,
            "working_route": "sealed T03 hard predicted q",
            "soft_q_ablation": "sealed T03 causal posterior; never selected post hoc",
            "oracle_is_diagnostic_only": True,
            "development_reused": True,
            "independent_holdout_claim": False,
            "u512_open": False,
        },
        "u512_comparison_binding": {
            **config["u512_comparison"],
            "membership_config_sha256": file_hash(U512),
            "candidate_membership_overlap": candidate["split"]["u512_overlap_count"],
            "scoring_owned_by_t04": False,
            "control_binding_complete": False,
        },
        "data_binding": data_binding,
        "resources": {
            "cpu_threads_cap": config["resources"]["cpu_threads_cap"],
            "ram_bytes_cap": config["resources"]["ram_bytes_cap"],
            "gpu_requested": True,
            "gpu_index": config["resources"]["gpu_index"],
            "gpu_min_free_vram_bytes": config["resources"]["gpu_min_free_vram_bytes"],
            "gpu_ram_part": config["resources"]["gpu_ram_part"],
            "projection": candidate["projection"],
            "stages": {
                "fit_tree_pilot": {
                    "cpu_threads": config["resources"]["cpu_threads"],
                    "ram_bytes": config["resources"]["ram_bytes_cap"],
                    "disk_bytes": config["resources"]["minimum_free_disk_bytes"],
                    "gpu_required": True,
                    "gpu_index": config["resources"]["gpu_index"],
                    "min_free_vram_bytes": config["resources"]["gpu_min_free_vram_bytes"],
                },
                "evaluate_predicted_q": {
                    "cpu_threads": config["resources"]["cpu_threads"],
                    "ram_bytes": config["resources"]["ram_bytes_cap"],
                    "disk_bytes": config["resources"]["minimum_free_disk_bytes"],
                    "gpu_required": True,
                    "gpu_index": config["resources"]["gpu_index"],
                    "min_free_vram_bytes": config["resources"]["gpu_min_free_vram_bytes"],
                },
                "seal": {
                    "cpu_threads": 1, "ram_bytes": 1024**3,
                    "disk_bytes": 64 * 1024**2, "gpu_required": False,
                },
            },
            "foreign_processes_are_telemetry_only": True,
            "launch_requires_fresh_live_preflight": True,
        },
        "artifacts": {
            "output_root": OVERRIDE_OUTPUT_ROOT,
            "scratch_root": OVERRIDE_SCRATCH_ROOT,
            "output_exists_at_freeze": False,
            "scratch_exists_at_freeze": False,
            "durable_prediction_variants": list(VARIANTS),
            "cleanup_scope": "only the exact T04-owned scratch attempt",
        },
        "permissions": {
            "run_permission": False,
            "data_access_permission": False,
            "fit_permission": False,
            "meta_prediction_permission": False,
            "u512_permission": False,
            "screen_permission": False,
            "submission_permission": False,
            "commit_push_permission": False,
        },
        "source_files_sha256": {
            _relative(path): file_hash(path) for path in source_paths
        },
        "external_data_opened_during_freeze": False,
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def build_override_freeze(user_command: str) -> dict:
    """Freeze the user-requested T02 override without granting run authority."""
    if not isinstance(user_command, str) or not user_command.strip():
        raise ValueError("override freeze requires the exact user command")
    if not OVERRIDE_PREFLIGHT_PATH.is_file():
        raise FileNotFoundError("fresh T04 override preflight is absent")
    override_preflight = _json(OVERRIDE_PREFLIGHT_PATH)
    if (override_preflight.get("status") != "pass"
            or override_preflight.get("gpu_requested") is not True
            or override_preflight.get("gpu_index") != 0
            or override_preflight.get("catboost_gpu_fit_probe") != "pass"
            or override_preflight.get("catboost_gpu_predict_probe") != "pass"
            or override_preflight.get("cpu_threads_cap") != 2
            or override_preflight.get("ram_bytes_cap") != 20 * 1024**3):
        raise ValueError("T04 override preflight does not match the frozen resource policy")
    payload = build_freeze_candidate()
    t02 = payload["dependencies"]["T02"]
    if (t02.get("status") != "fail" or t02.get("escalate_to_t04") is not False
            or payload.get("blocked_dependencies") != ["T02.gate_negative"]):
        raise ValueError("T04 override requires the sealed negative T02 gate")
    control_files = {
        name: A16_U512_CONTROL / name
        for name in ("metrics.json", "moments.npz", "predictions.npy", "complete.json")
    }
    if any(not path.is_file() for path in control_files.values()):
        raise FileNotFoundError("A16 exact U512 control is incomplete")
    control_metric = _json(control_files["metrics.json"])
    expected_membership = payload["u512_comparison_binding"]["membership_sha256"]
    if (control_metric.get("membership_sha256") != expected_membership
            or abs(float(control_metric.get("wp")) - 0.429949358224216) > 5e-15):
        raise ValueError("A16 exact U512 control binding differs")
    payload.pop("payload_sha256", None)
    payload["status"] = "frozen"
    payload["blocked_dependencies"] = []
    payload["override"] = {
        "kind": "explicit_user_override_of_negative_T02_gate",
        "user_command": user_command.strip(),
        "date_local": "2026-11-06 Asia/Sakhalin",
        "t02_original_status": "fail",
        "t02_result_sha256": t02["result_sha256"],
        "t02_escalate_to_t04": False,
        "fit_meta_requested": True,
        "exact_u512_requested": True,
        "u512_runs_after_technical_completion_regardless_of_meta_sign": True,
        "does_not_change_T02_result": True,
        "does_not_grant_run_authority": True,
    }
    payload["run_preflight"] = {
        "path": _relative(OVERRIDE_PREFLIGHT_PATH),
        "sha256": file_hash(OVERRIDE_PREFLIGHT_PATH),
        "observed": override_preflight,
        "must_be_rechecked_at_each_stage": True,
    }
    payload["authority"]["negative_T02_override_frozen"] = True
    payload["recipe"]["gates"]["override_u512_rule"] = (
        "run one exact frozen U512 transaction after technically complete Fit/Tune/Meta, "
        "regardless of Meta delta sign; never retune after U512"
    )
    payload["artifacts"]["output_root"] = OVERRIDE_OUTPUT_ROOT
    payload["artifacts"]["scratch_root"] = OVERRIDE_SCRATCH_ROOT
    payload["u512_comparison_binding"].update({
        "status": "frozen_for_one_post_fit_transaction",
        "control_id": "A16-ENS",
        "control_metric": {
            key: control_metric[key] for key in ("wp_t0", "wp_t1", "wp")
        },
        "control_artifacts": {
            name: {"path": _relative(path), "sha256": file_hash(path), "bytes": path.stat().st_size}
            for name, path in control_files.items()
        },
        "control_binding_complete": True,
        "scoring_owned_by_t04": False,
        "coordinator_required_after_fit": True,
    })
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def _resolve_owned(relative: str, prefix: tuple[str, ...]) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or path.parts[:len(prefix)] != prefix:
        raise PermissionError("T04 path is outside its owned root")
    resolved = (ROOT / path).resolve()
    if not resolved.is_relative_to(ROOT):
        raise PermissionError("T04 path escapes repository")
    return resolved


def validate_run_authority(freeze_path: Path | str, authorization_path: Path | str) -> dict:
    """Fail closed before external path resolution or output creation."""
    freeze_path, authorization_path = Path(freeze_path), Path(authorization_path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    if not authorization_path.is_absolute():
        authorization_path = ROOT / authorization_path
    freeze, authorization = _json(freeze_path), _json(authorization_path)
    dependencies = freeze.get("dependencies", {})
    override = freeze.get("override", {})
    t02_pass = dependencies.get("T02", {}).get("status") == "pass"
    t02_override = (
        dependencies.get("T02", {}).get("status") == "fail"
        and dependencies.get("T02", {}).get("escalate_to_t04") is False
        and override.get("kind") == "explicit_user_override_of_negative_T02_gate"
        and override.get("fit_meta_requested") is True
        and override.get("exact_u512_requested") is True
    )
    if (freeze.get("schema") != "research_v2_t04_q_normalized_gpu_freeze_v2"
            or freeze.get("status") != "frozen"
            or not (t02_pass or t02_override)
            or dependencies.get("T03", {}).get("status") != "pass"):
        raise PermissionError("final T04 freeze with sealed T02/T03 dependencies is absent")
    frozen_payload = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    if canonical_hash(frozen_payload) != freeze.get("payload_sha256"):
        raise ValueError("T04 final freeze payload SHA mismatch")
    freeze_sha = file_hash(freeze_path)
    if (authorization.get("schema") != "research_v2_t04_q_normalized_gpu_authorization_v2"
            or authorization.get("status") != "authorized"
            or authorization.get("freeze_sha256") != freeze_sha
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("fit_permission") is not True
            or authorization.get("meta_prediction_permission") is not True
            or authorization.get("override_negative_t02") is not t02_override
            or authorization.get("u512_permission") is not False
            or authorization.get("screen_permission") is not False
            or authorization.get("submission_permission") is not False
            or (t02_override and authorization.get("request_context_sha256")
                != canonical_hash(override))
            or not str(authorization.get("user_command", "")).strip()):
        raise PermissionError("exact T04 run authorization is absent")
    source_files = freeze.get("source_files_sha256", {})
    for relative, digest in source_files.items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f"T04 source changed after freeze: {relative}")
    if t02_override:
        run_preflight = freeze.get("run_preflight", {})
        if (run_preflight.get("path") != _relative(OVERRIDE_PREFLIGHT_PATH)
                or file_hash(OVERRIDE_PREFLIGHT_PATH) != run_preflight.get("sha256")):
            raise ValueError("T04 override preflight changed after freeze")
    if file_hash(CONFIG_PATH) != freeze.get("config_sha256") or file_hash(SPLIT_PATH) != freeze.get("split_sha256"):
        raise ValueError("T04 config or split changed after freeze")
    candidate = inspect_candidate()
    if candidate["blocked_dependencies"] and not (
        t02_override and candidate["blocked_dependencies"] == ["T02.gate_negative"]
    ):
        raise PermissionError("T04 dependency became unavailable")
    if candidate["dependencies"] != freeze["dependencies"]:
        raise ValueError("T04 dependency binding changed")
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding

    memberships = candidate["memberships"]
    base_meta = {
        "base": memberships["fit"] + memberships["tune"],
        "meta": memberships["evaluation"],
    }
    current_data_binding = {
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "base_meta_membership_sha256": canonical_hash(base_meta),
        "external_data_opened_during_freeze": False,
    }
    if freeze.get("data_binding") != current_data_binding:
        raise ValueError("T04 data binding changed after freeze")
    for key in ("source_binding", "path_config_sha256", "train_path", "base_meta_membership_sha256"):
        if authorization.get(key) != current_data_binding[key]:
            raise PermissionError(f"T04 authorization data binding differs: {key}")
    resources = authorization.get("resources", {})
    expected_threads = candidate["config"]["catboost"]["thread_count"]
    if (resources.get("cpu_threads") != expected_threads
            or resources.get("ram_bytes_cap") != freeze["resources"]["ram_bytes_cap"]
            or resources.get("gpu_requested") is not True
            or resources.get("gpu_index") != freeze["resources"]["gpu_index"]
            or resources.get("gpu_min_free_vram_bytes")
            != freeze["resources"]["gpu_min_free_vram_bytes"]):
        raise PermissionError("T04 authorization resources differ from the frozen recipe")
    if (authorization.get("output_root") != freeze["artifacts"]["output_root"]
            or authorization.get("scratch_root") != freeze["artifacts"]["scratch_root"]):
        raise PermissionError("T04 attempt paths differ from the frozen roots")
    output = _resolve_owned(authorization["output_root"], ("artifacts", "runs", "research_v2", "T04"))
    scratch = _resolve_owned(authorization["scratch_root"], ("artifacts", "scratch", "research_v2", "T04"))
    if output.exists() or scratch.exists():
        raise FileExistsError("T04 attempt path already exists")
    return {
        "freeze": freeze, "freeze_path": freeze_path.resolve(), "freeze_sha256": freeze_sha,
        "authorization": authorization, "authorization_path": authorization_path.resolve(),
        "authorization_sha256": file_hash(authorization_path), "candidate": candidate,
        "output": output, "scratch": scratch,
    }


def build_override_authorization(freeze_path: Path | str, user_command: str) -> dict:
    """Bind the explicit override command to one frozen Fit/Tune/Meta attempt."""
    freeze_path = Path(freeze_path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    freeze = _json(freeze_path)
    if (freeze.get("schema") != "research_v2_t04_q_normalized_gpu_freeze_v2"
            or freeze.get("status") != "frozen"
            or freeze.get("override", {}).get("kind")
            != "explicit_user_override_of_negative_T02_gate"
            or not user_command.strip()):
        raise ValueError("T04 override freeze or separate approval command is invalid")
    frozen_payload = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    if canonical_hash(frozen_payload) != freeze.get("payload_sha256"):
        raise ValueError("T04 override freeze payload SHA mismatch")
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding

    memberships = load_memberships()
    base_meta = {
        "base": memberships["fit"] + memberships["tune"],
        "meta": memberships["evaluation"],
    }
    return {
        "schema": "research_v2_t04_q_normalized_gpu_authorization_v2",
        "status": "authorized",
        "created_local": "2026-11-06 Asia/Sakhalin",
        "freeze_path": _relative(freeze_path),
        "freeze_sha256": file_hash(freeze_path),
        "user_command": user_command.strip(),
        "request_context_sha256": canonical_hash(freeze["override"]),
        "approval_after_freeze": True,
        "override_negative_t02": True,
        "run_permission": True,
        "data_access_permission": True,
        "fit_permission": True,
        "meta_prediction_permission": True,
        "u512_permission": False,
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
        "commit_push_permission": False,
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "base_meta_membership_sha256": canonical_hash(base_meta),
        "resources": {
            "cpu_threads": freeze["resources"]["stages"]["fit_tree_pilot"]["cpu_threads"],
            "ram_bytes_cap": freeze["resources"]["ram_bytes_cap"],
            "gpu_requested": True,
            "gpu_index": freeze["resources"]["gpu_index"],
            "gpu_min_free_vram_bytes": freeze["resources"]["gpu_min_free_vram_bytes"],
        },
        "output_root": freeze["artifacts"]["output_root"],
        "scratch_root": freeze["artifacts"]["scratch_root"],
    }


def build_resume_freeze(
    previous_freeze_path: Path | str = FINAL_FREEZE,
    previous_authorization_path: Path | str = FINAL_AUTHORIZATION,
) -> dict:
    """Freeze a Meta-only continuation from the completed GPU fit checkpoint."""
    previous_freeze_path = Path(previous_freeze_path)
    previous_authorization_path = Path(previous_authorization_path)
    if not previous_freeze_path.is_absolute():
        previous_freeze_path = ROOT / previous_freeze_path
    if not previous_authorization_path.is_absolute():
        previous_authorization_path = ROOT / previous_authorization_path
    previous_freeze = _json(previous_freeze_path)
    previous_authorization = _json(previous_authorization_path)
    output = _resolve_owned(
        previous_authorization["output_root"], ("artifacts", "runs", "research_v2", "T04")
    )
    scratch = _resolve_owned(
        previous_authorization["scratch_root"],
        ("artifacts", "scratch", "research_v2", "T04"),
    )
    if (not output.is_dir()
            or (scratch.exists() and (not scratch.is_dir() or any(scratch.rglob("*"))))):
        raise ValueError("T04 resume requires a durable fit checkpoint and released scratch")
    forbidden = {
        "result.json", "completion.json", "artifact_manifest.json", "cleanup.json",
        "meta2048_predictions.npy", "resume_protocol.json", "resume_authorization.json",
    }
    if any((output / name).exists() for name in forbidden):
        raise ValueError("T04 resume output is not at the exact pre-Meta checkpoint")
    fit = _json(output / "fit_result.json")
    if (fit.get("schema") != "research_v2_t04_catboost_gpu_fit_v2"
            or fit.get("status") != "fit_complete_evaluation_closed"
            or fit.get("training_device") != "GPU:0"
            or fit.get("cpu_training_fallback") is not False
            or len(fit.get("models", [])) != 4):
        raise ValueError("T04 GPU fit checkpoint is incomplete")
    protocol = _json(output / "protocol.json")
    if protocol != previous_freeze:
        raise ValueError("T04 fit protocol differs from the original freeze")
    saved_authorization = _json(output / "authorization.json")
    for key, value in previous_authorization.items():
        if saved_authorization.get(key) != value:
            raise ValueError("T04 saved authorization differs")
    inventory = {
        path.relative_to(output).as_posix(): {
            "sha256": file_hash(path), "bytes": path.stat().st_size,
        }
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    expected_names = {
        "protocol.json", "authorization.json", "fit_result.json", "fit_cleanup.json",
        "resources_fit_tree_pilot.json", "resources_evaluate_predicted_q.json",
        *(f"models/{formulation}_t{target}{suffix}" for formulation in FORMULATIONS
          for target in range(2) for suffix in (".cbm", "_history.json")),
    }
    if set(inventory) != expected_names:
        raise ValueError("T04 fit checkpoint inventory differs")
    for record in fit["models"]:
        model_path = output / "models" / record["model_file"]
        if file_hash(model_path) != record["model_sha256"]:
            raise ValueError("T04 GPU fit model SHA differs")
    candidate = inspect_candidate()
    source_paths = (
        CONFIG_PATH, SPLIT_PATH,
        ROOT / "src/alpha_connectome/research_q_normalized.py",
        ROOT / "scripts/prepare_q_normalized.py",
        ROOT / "tests/test_research_q_normalized.py",
        ROOT / "src/alpha_connectome/research_q_gate_v2.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "reports/bug-reproducer/t04-catboost-reload-evidence.json",
        ROOT / "reports/bug-reproducer/t04-catboost-reload-report.md",
        ROOT / "AGENTS.md",
    )
    if any(not path.is_file() for path in source_paths):
        raise FileNotFoundError("T04 resume source evidence is incomplete")
    payload = {
        "schema": "research_v2_t04_gpu_resume_freeze_v1",
        "status": "frozen",
        "task_id": TASK_ID,
        "experiment_id": EXPERIMENT_ID,
        "scope": "Meta2048 continuation only from exact completed GPU fit checkpoint",
        "change": (
            "replace invalid CatBoost n_features_in_ reload assertion with exact ordered "
            "feature_names_ equality; no model, recipe, data, split or metric change"
        ),
        "previous_attempt": {
            "freeze_path": _relative(previous_freeze_path),
            "freeze_sha256": file_hash(previous_freeze_path),
            "authorization_path": _relative(previous_authorization_path),
            "authorization_sha256": file_hash(previous_authorization_path),
            "output_root": _relative(output),
            "checkpoint_inventory": inventory,
            "fit_result_sha256": file_hash(output / "fit_result.json"),
            "fit_reused": True,
            "repeat_fit_allowed": False,
            "failure_stage": "model reload before Meta prediction allocation",
            "meta_rows_consumed_before_failure": 0,
        },
        "dependencies": candidate["dependencies"],
        "override": previous_freeze["override"],
        "split": previous_freeze["split"],
        "recipe": previous_freeze["recipe"],
        "comparison_binding": previous_freeze["comparison_binding"],
        "u512_comparison_binding": previous_freeze["u512_comparison_binding"],
        "data_binding": previous_freeze["data_binding"],
        "resources": {
            **previous_freeze["resources"],
            "stages": {
                "resume_evaluate_predicted_q": {
                    **previous_freeze["resources"]["stages"]["evaluate_predicted_q"],
                },
                "seal": previous_freeze["resources"]["stages"]["seal"],
            },
        },
        "artifacts": {
            "output_root": _relative(output),
            "scratch_root": _relative(scratch),
            "output_exists_at_freeze": True,
            "scratch_exists_at_freeze": scratch.exists(),
            "scratch_is_empty_at_freeze": scratch.exists() and not any(scratch.rglob("*")),
            "pre_meta_inventory_sha256": canonical_hash(inventory),
        },
        "permissions": {
            "run_permission": False,
            "data_access_permission": False,
            "fit_permission": False,
            "meta_prediction_permission": False,
            "u512_permission": False,
            "screen_permission": False,
            "submission_permission": False,
            "commit_push_permission": False,
        },
        "source_files_sha256": {_relative(path): file_hash(path) for path in source_paths},
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def build_resume_authorization(freeze_path: Path | str, user_command: str) -> dict:
    freeze_path = Path(freeze_path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    freeze = _json(freeze_path)
    frozen = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    if (freeze.get("schema") != "research_v2_t04_gpu_resume_freeze_v1"
            or freeze.get("status") != "frozen"
            or canonical_hash(frozen) != freeze.get("payload_sha256")
            or not str(user_command).strip()):
        raise ValueError("invalid T04 resume freeze or approval command")
    stage_name, _, _ = _resume_attempt_names(freeze)
    return {
        "schema": "research_v2_t04_gpu_resume_authorization_v1",
        "status": "authorized",
        "created_local": "2026-11-06 Asia/Sakhalin",
        "freeze_path": _relative(freeze_path),
        "freeze_sha256": file_hash(freeze_path),
        "user_command": str(user_command).strip(),
        "run_permission": True,
        "data_access_permission": True,
        "fit_permission": False,
        "meta_prediction_permission": True,
        "u512_permission": False,
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
        "commit_push_permission": False,
        **freeze["data_binding"],
        "resources": {
            "cpu_threads": freeze["resources"]["stages"][stage_name][
                "cpu_threads"
            ],
            "ram_bytes_cap": freeze["resources"]["ram_bytes_cap"],
            "gpu_requested": True,
            "gpu_index": freeze["resources"]["gpu_index"],
            "gpu_min_free_vram_bytes": freeze["resources"]["gpu_min_free_vram_bytes"],
        },
        "output_root": freeze["artifacts"]["output_root"],
        "scratch_root": freeze["artifacts"]["scratch_root"],
    }


def _resume_attempt_names(freeze: Mapping) -> tuple[str, str, str]:
    attempt_id = freeze.get("attempt_id", "resume")
    if attempt_id not in ("resume", "resume2"):
        raise ValueError("invalid T04 resume attempt id")
    return (
        f"{attempt_id}_evaluate_predicted_q",
        f"{attempt_id}_protocol.json",
        f"{attempt_id}_authorization.json",
    )


def build_resume2_freeze(
    previous_resume_freeze_path: Path | str = RESUME_FREEZE,
    previous_resume_authorization_path: Path | str = RESUME_AUTHORIZATION,
) -> dict:
    """Freeze a second Meta-only continuation without overwriting failed evidence."""
    previous_resume_freeze_path = Path(previous_resume_freeze_path)
    previous_resume_authorization_path = Path(previous_resume_authorization_path)
    if not previous_resume_freeze_path.is_absolute():
        previous_resume_freeze_path = ROOT / previous_resume_freeze_path
    if not previous_resume_authorization_path.is_absolute():
        previous_resume_authorization_path = ROOT / previous_resume_authorization_path
    previous = _json(previous_resume_freeze_path)
    previous_authorization = _json(previous_resume_authorization_path)
    frozen = {key: value for key, value in previous.items() if key != "payload_sha256"}
    if (previous.get("schema") != "research_v2_t04_gpu_resume_freeze_v1"
            or previous.get("status") != "frozen"
            or canonical_hash(frozen) != previous.get("payload_sha256")
            or previous_authorization.get("freeze_sha256") != file_hash(previous_resume_freeze_path)
            or previous_authorization.get("fit_permission") is not False
            or previous_authorization.get("meta_prediction_permission") is not True):
        raise ValueError("invalid first T04 resume transaction")
    output = _resolve_owned(
        previous["artifacts"]["output_root"], ("artifacts", "runs", "research_v2", "T04")
    )
    scratch = _resolve_owned(
        previous["artifacts"]["scratch_root"], ("artifacts", "scratch", "research_v2", "T04")
    )
    if (not output.is_dir()
            or (scratch.exists() and (not scratch.is_dir() or any(scratch.rglob("*"))))):
        raise ValueError("T04 resume2 requires durable fit evidence and empty scratch")
    if any((output / name).exists() for name in (
        "result.json", "completion.json", "artifact_manifest.json", "cleanup.json",
        "meta2048_predictions.npy", "resume2_protocol.json", "resume2_authorization.json",
        "resources_resume2_evaluate_predicted_q.json",
    )):
        raise ValueError("T04 resume2 output is not at the exact failed-resume checkpoint")
    inventory = {
        path.relative_to(output).as_posix(): {
            "sha256": file_hash(path), "bytes": path.stat().st_size,
        }
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    expected = set(previous["previous_attempt"]["checkpoint_inventory"]) | {
        "resume_protocol.json", "resume_authorization.json",
        "resources_resume_evaluate_predicted_q.json",
    }
    if set(inventory) != expected:
        raise ValueError("T04 failed-resume inventory differs")
    if _json(output / "resume_protocol.json") != previous:
        raise ValueError("T04 saved first resume protocol differs")
    saved_authorization = _json(output / "resume_authorization.json")
    for key, value in previous_authorization.items():
        if saved_authorization.get(key) != value:
            raise ValueError("T04 saved first resume authorization differs")
    resource = _json(output / "resources_resume_evaluate_predicted_q.json")
    if resource.get("stage") != "resume_evaluate_predicted_q":
        raise ValueError("T04 failed-resume resource evidence differs")
    fit = _json(output / "fit_result.json")
    if (fit.get("status") != "fit_complete_evaluation_closed"
            or fit.get("training_device") != "GPU:0" or len(fit.get("models", [])) != 4):
        raise ValueError("T04 fit checkpoint is incomplete")
    for record in fit["models"]:
        model_path = output / "models" / record["model_file"]
        if file_hash(model_path) != record["model_sha256"]:
            raise ValueError("T04 GPU fit model SHA differs")
    source_paths = (
        CONFIG_PATH, SPLIT_PATH,
        ROOT / "src/alpha_connectome/research_q_normalized.py",
        ROOT / "scripts/prepare_q_normalized.py",
        ROOT / "tests/test_research_q_normalized.py",
        ROOT / "src/alpha_connectome/research_q_gate_v2.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "reports/bug-reproducer/t04-catboost-reload-evidence.json",
        ROOT / "reports/bug-reproducer/t04-catboost-reload-report.md",
        ROOT / "reports/bug-reproducer/t04-windows-cuda-import-order-evidence.json",
        ROOT / "reports/bug-reproducer/t04-windows-cuda-import-order-report.md",
        ROOT / "AGENTS.md",
    )
    if any(not path.is_file() for path in source_paths):
        raise FileNotFoundError("T04 resume2 source evidence is incomplete")
    original_fit_freeze_sha = previous["previous_attempt"].get(
        "fit_freeze_sha256", previous["previous_attempt"]["freeze_sha256"]
    )
    payload = {
        "schema": "research_v2_t04_gpu_resume_freeze_v1",
        "status": "frozen",
        "attempt_id": "resume2",
        "task_id": TASK_ID,
        "experiment_id": EXPERIMENT_ID,
        "scope": "Meta2048 continuation only from exact failed-resume checkpoint",
        "change": (
            "preload Torch before CatBoost on Windows; preserve the first failed "
            "resume evidence; no model, recipe, data, split or metric change"
        ),
        "previous_attempt": {
            "freeze_path": _relative(previous_resume_freeze_path),
            "freeze_sha256": file_hash(previous_resume_freeze_path),
            "authorization_path": _relative(previous_resume_authorization_path),
            "authorization_sha256": file_hash(previous_resume_authorization_path),
            "fit_freeze_sha256": original_fit_freeze_sha,
            "output_root": _relative(output),
            "checkpoint_inventory": inventory,
            "fit_result_sha256": file_hash(output / "fit_result.json"),
            "fit_reused": True,
            "repeat_fit_allowed": False,
            "failure_stage": "Torch c10.dll initialization before first Meta row",
            "meta_rows_consumed_before_failure": 0,
        },
        "dependencies": previous["dependencies"],
        "override": previous["override"],
        "split": previous["split"],
        "recipe": previous["recipe"],
        "comparison_binding": previous["comparison_binding"],
        "u512_comparison_binding": previous["u512_comparison_binding"],
        "data_binding": previous["data_binding"],
        "resources": {
            **{key: value for key, value in previous["resources"].items() if key != "stages"},
            "stages": {
                "resume2_evaluate_predicted_q": previous["resources"]["stages"][
                    "resume_evaluate_predicted_q"
                ],
                "seal": previous["resources"]["stages"]["seal"],
            },
        },
        "artifacts": {
            "output_root": _relative(output),
            "scratch_root": _relative(scratch),
            "output_exists_at_freeze": True,
            "scratch_exists_at_freeze": scratch.exists(),
            "scratch_is_empty_at_freeze": scratch.exists() and not any(scratch.rglob("*")),
            "pre_meta_inventory_sha256": canonical_hash(inventory),
            "prior_resume_evidence_preserved": True,
        },
        "permissions": {
            "run_permission": False, "data_access_permission": False,
            "fit_permission": False, "meta_prediction_permission": False,
            "u512_permission": False, "screen_permission": False,
            "submission_permission": False, "commit_push_permission": False,
        },
        "source_files_sha256": {_relative(path): file_hash(path) for path in source_paths},
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def validate_resume_authority(freeze_path: Path | str, authorization_path: Path | str) -> dict:
    freeze_path, authorization_path = Path(freeze_path), Path(authorization_path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    if not authorization_path.is_absolute():
        authorization_path = ROOT / authorization_path
    freeze, authorization = _json(freeze_path), _json(authorization_path)
    frozen = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    freeze_sha = file_hash(freeze_path)
    if (freeze.get("schema") != "research_v2_t04_gpu_resume_freeze_v1"
            or freeze.get("status") != "frozen"
            or canonical_hash(frozen) != freeze.get("payload_sha256")):
        raise PermissionError("exact T04 resume freeze is absent")
    if (authorization.get("schema") != "research_v2_t04_gpu_resume_authorization_v1"
            or authorization.get("status") != "authorized"
            or authorization.get("freeze_sha256") != freeze_sha
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("fit_permission") is not False
            or authorization.get("meta_prediction_permission") is not True
            or authorization.get("u512_permission") is not False
            or authorization.get("screen_permission") is not False
            or authorization.get("submission_permission") is not False):
        raise PermissionError("exact T04 resume authorization is absent")
    for relative, digest in freeze["source_files_sha256"].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f"T04 resume source changed after freeze: {relative}")
    output = _resolve_owned(
        freeze["artifacts"]["output_root"], ("artifacts", "runs", "research_v2", "T04")
    )
    scratch = _resolve_owned(
        freeze["artifacts"]["scratch_root"],
        ("artifacts", "scratch", "research_v2", "T04"),
    )
    if (not output.is_dir()
            or (scratch.exists() and (not scratch.is_dir() or any(scratch.rglob("*"))))):
        raise ValueError("T04 resume paths changed")
    current_inventory = {
        path.relative_to(output).as_posix(): {
            "sha256": file_hash(path), "bytes": path.stat().st_size,
        }
        for path in sorted(output.rglob("*")) if path.is_file()
    }
    if current_inventory != freeze["previous_attempt"]["checkpoint_inventory"]:
        raise ValueError("T04 pre-Meta checkpoint changed after resume freeze")
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding

    current_data = {
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "base_meta_membership_sha256": freeze["data_binding"]["base_meta_membership_sha256"],
        "external_data_opened_during_freeze": False,
    }
    if current_data != freeze["data_binding"]:
        raise ValueError("T04 resume data binding changed")
    for key in ("source_binding", "path_config_sha256", "train_path", "base_meta_membership_sha256"):
        if authorization.get(key) != current_data[key]:
            raise PermissionError(f"T04 resume authorization differs: {key}")
    stage_name, _, _ = _resume_attempt_names(freeze)
    expected_resources = {
        "cpu_threads": 2,
        "ram_bytes_cap": freeze["resources"]["ram_bytes_cap"],
        "gpu_requested": True,
        "gpu_index": freeze["resources"]["gpu_index"],
        "gpu_min_free_vram_bytes": freeze["resources"]["gpu_min_free_vram_bytes"],
    }
    if (authorization.get("resources") != expected_resources
            or authorization.get("output_root") != freeze["artifacts"]["output_root"]
            or authorization.get("scratch_root") != freeze["artifacts"]["scratch_root"]):
        raise PermissionError("T04 resume resources or paths differ")
    candidate = inspect_candidate()
    return {
        "freeze": freeze, "freeze_path": freeze_path.resolve(), "freeze_sha256": freeze_sha,
        "authorization": authorization, "authorization_path": authorization_path.resolve(),
        "authorization_sha256": file_hash(authorization_path), "candidate": candidate,
        "output": output, "scratch": scratch,
    }


@dataclass
class _Rows:
    path: Path
    targets: np.ndarray
    q_true: np.ndarray
    q_predicted: np.ndarray
    sequence_rows: list[dict]
    data_sha256: str
    feature_count: int = FEATURE_COUNT


def _reader(authority: Mapping):
    from .research_scale_io import BaseMetaReader, source_binding
    from .paths import DEFAULT_CONFIG

    memberships = authority["candidate"]["memberships"]
    base_meta = {
        "base": memberships["fit"] + memberships["tune"],
        "meta": memberships["evaluation"],
    }
    authorization = authority["authorization"]
    expected = {
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": authorization["train_path"],
        "base_meta_membership_sha256": canonical_hash(base_meta),
        "data_access_permission": True,
        "run_permission": True,
        "screen_permission": False,
        "confirm_permission": False,
    }
    for key in ("source_binding", "path_config_sha256", "train_path", "base_meta_membership_sha256"):
        if authorization.get(key) != expected[key]:
            raise PermissionError(f"T04 data binding differs: {key}")
    check = lambda: _check_immutable(authority)
    admission = type("Admission", (), {"authorized": True, "check": staticmethod(check)})()
    return BaseMetaReader(base_meta, expected, admission)


def _check_immutable(authority: Mapping) -> None:
    if file_hash(authority["freeze_path"]) != authority["freeze_sha256"]:
        raise ValueError("T04 freeze changed during run")
    if file_hash(authority["authorization_path"]) != authority["authorization_sha256"]:
        raise ValueError("T04 authorization changed during run")


def _route_maps(candidate: Mapping) -> tuple[dict[int, int], dict[int, int]]:
    labels = {int(key): int(value) for key, value in _json(SCALE_LABELS)["labels"].items()}
    gate = _json(T03_GATE_RESULT)["base_oof"]
    oof = {int(seq): int(route) for seq, route in zip(gate["ordered_seq_ix"], gate["candidate_predictions"])}
    needed = candidate["memberships"]["fit"] + candidate["memberships"]["tune"]
    if any(seq not in labels or seq not in oof for seq in needed):
        raise ValueError("T04 Base labels/OOF q routes are incomplete")
    return labels, oof


def _materialize(reader, ids: Sequence[int], destination: Path, labels: Mapping[int, int],
                 predicted: Mapping[int, int]) -> _Rows:
    targets, q_true, q_predicted, records = [], [], [], []
    digest = hashlib.sha256()
    with destination.open("xb") as stream:
        for seq in ids:
            raw, target, mask = reader(int(seq))
            selected_x = np.ascontiguousarray(raw[mask], dtype=np.float32)
            selected_y = np.ascontiguousarray(target[mask], dtype=np.float32)
            if len(selected_x) != SCORED_ROWS_PER_SEQUENCE:
                raise ValueError("T04 sequence scored-row count differs")
            if not np.isfinite(selected_y).all():
                raise ValueError("T04 scored targets must be finite")
            stream.write(memoryview(selected_x))
            targets.append(selected_y)
            q_true.append(np.full(len(selected_y), labels[int(seq)], dtype=np.int8))
            q_predicted.append(np.full(len(selected_y), predicted[int(seq)], dtype=np.int8))
            record = {"seq_ix": int(seq), "processed_rows": len(raw), "scored_rows": len(selected_y)}
            records.append(record)
            digest.update(json.dumps(record, sort_keys=True).encode())
            digest.update(memoryview(selected_x)); digest.update(memoryview(selected_y))
    return _Rows(
        destination, np.concatenate(targets), np.concatenate(q_true),
        np.concatenate(q_predicted), records, digest.hexdigest(),
    )


def _catboost_recipe(config: Mapping, threads: int) -> tuple[dict, dict]:
    section = config["catboost"]
    names = (
        "task_type", "devices", "loss_function", "eval_metric", "iterations",
        "learning_rate", "depth", "grow_policy", "l2_leaf_reg", "boosting_type",
        "bootstrap_type", "random_strength", "border_count", "feature_border_type",
        "nan_mode", "leaf_estimation_method", "leaf_estimation_iterations",
        "leaf_estimation_backtracking", "boost_from_average", "has_time",
        "random_seed", "gpu_ram_part", "allow_writing_files", "use_best_model",
    )
    params = {name: section[name] for name in names}
    params["thread_count"] = threads
    recipe = {
        "iterations": section["iterations"],
        "checkpoint_policy": section["checkpoint_policy"],
        "training_dtype": section["training_dtype"],
        "determinism": section["determinism"],
        "research_prediction_task_type": "GPU",
        "prediction_batch_rows": 65_536,
    }
    if (params["task_type"] != "GPU" or params["devices"] != "0"
            or section["cpu_fallback"] is not False):
        raise ValueError("T04 CatBoost recipe must be GPU-only on device 0")
    return recipe, params


def _gpu_predict_model(model, features: np.ndarray, *, threads: int,
                       batch_rows: int = 65_536) -> np.ndarray:
    prediction = np.empty(len(features), dtype=np.float32)
    for start in range(0, len(features), batch_rows):
        stop = min(start + batch_rows, len(features))
        block = np.ascontiguousarray(features[start:stop], dtype=np.float32)
        value = model.predict(block, task_type="GPU", thread_count=threads)
        prediction[start:stop] = np.asarray(value, dtype=np.float32)
    if not np.isfinite(prediction).all():
        raise ValueError("nonfinite CatBoost GPU prediction")
    return prediction


def _fit_models(authority: Mapping, reader) -> dict:
    import catboost as cb

    output, scratch = authority["output"], authority["scratch"]
    model_dir, spool = output / "models", scratch / "fit"
    model_dir.mkdir(parents=True, exist_ok=False); spool.mkdir(parents=True, exist_ok=False)
    config = authority["candidate"]["config"]
    ids = authority["candidate"]["memberships"]
    labels, oof = _route_maps(authority["candidate"])
    fit = _materialize(reader, ids["fit"], spool / "fit.x.float32", labels, oof)
    tune = _materialize(reader, ids["tune"], spool / "tune.x.float32", labels, oof)
    fit_weights = official_training_weights(fit.targets)
    tune_weights = official_training_weights(tune.targets)
    threads = authority["authorization"]["resources"]["cpu_threads"]
    recipe, params = _catboost_recipe(config, threads)
    try:
        models = []
        for formulation in FORMULATIONS:
            for target_index in range(2):
                if formulation == "raw_y":
                    fit_label, tune_label = fit.targets[:, target_index], tune.targets[:, target_index]
                    metric = ReconstructedTargetMetric(tune.targets[:, target_index], None)
                else:
                    q_fit = np.asarray(Q_VALUES, dtype=np.float32)[fit.q_true]
                    q_tune = np.asarray(Q_VALUES, dtype=np.float32)[tune.q_true]
                    fit_label = fit.targets[:, target_index] / q_fit
                    tune_label = tune.targets[:, target_index] / q_tune
                    metric = ReconstructedTargetMetric(tune.targets[:, target_index], tune.q_predicted)
                fit_features = np.memmap(
                    fit.path, dtype=np.float32, mode="r",
                    shape=(len(fit.targets), FEATURE_COUNT),
                )
                pool = cb.Pool(
                    fit_features,
                    label=np.ascontiguousarray(fit_label, dtype=np.float32),
                    weight=np.ascontiguousarray(fit_weights[:, target_index], dtype=np.float32),
                    feature_names=list(FEATURE_NAMES),
                )
                booster = cb.CatBoostRegressor(**params)
                booster.fit(pool, verbose=25)
                if int(booster.tree_count_) != recipe["iterations"]:
                    raise RuntimeError("T04 fixed CatBoost GPU checkpoint is incomplete")
                used_split_borders_sha256 = canonical_hash(booster.get_borders())
                del pool
                if getattr(fit_features, "_mmap", None) is not None:
                    fit_features._mmap.close()
                del fit_features
                gc.collect()
                tune_features = np.memmap(
                    tune.path, dtype=np.float32, mode="r",
                    shape=(len(tune.targets), FEATURE_COUNT),
                )
                tune_prediction = _gpu_predict_model(
                    booster, tune_features, threads=threads,
                    batch_rows=recipe["prediction_batch_rows"],
                )
                if getattr(tune_features, "_mmap", None) is not None:
                    tune_features._mmap.close()
                del tune_features
                _, tune_wp, _ = metric(tune_prediction, None)
                model_path = model_dir / f"{formulation}_t{target_index}.cbm"
                booster.save_model(str(model_path), format="cbm")
                record = {
                    "formulation": formulation, "target": f"t{target_index}",
                    "best_iteration": recipe["iterations"], "best_tune_wp": tune_wp,
                    "rounds_evaluated": recipe["iterations"],
                    "checkpoint_policy": "fixed_iteration300_no_tune_selection",
                    "tune_role": "post_fit_diagnostic_only",
                    "training_task_type": "GPU", "research_prediction_task_type": "GPU",
                    "used_split_borders_sha256": used_split_borders_sha256,
                    "model_file": model_path.name,
                    "model_sha256": file_hash(model_path),
                }
                write_json(model_dir / f"{formulation}_t{target_index}_history.json", {
                    **record, "tune_raw_global_wp_at_fixed_checkpoint": tune_wp,
                }, exclusive=True)
                models.append(record)
                del booster
        result = {
            "schema": "research_v2_t04_catboost_gpu_fit_v2",
            "status": "fit_complete_evaluation_closed",
            "fit_membership_sha256": _sha_text(ids["fit"]),
            "tune_membership_sha256": _sha_text(ids["tune"]),
            "fit_feature_data_sha256": fit.data_sha256,
            "tune_feature_data_sha256": tune.data_sha256,
            "training_weight_contract": "abs(clip(float32 y,-2,2)); no renormalization",
            "recipe": recipe, "parameters": params,
            "catboost_version": cb.__version__,
            "training_device": "GPU:0", "cpu_training_fallback": False,
            "research_prediction_device": "GPU:0",
            "models": models, "evaluation_opened": False,
        }
        write_json(output / "fit_result.json", result, exclusive=True)
        return result
    finally:
        gc.collect()
        deleted = []
        if spool.exists():
            allowed = {"fit.x.float32", "tune.x.float32"}
            unknown = {item.name for item in spool.iterdir()} - allowed
            if unknown:
                raise RuntimeError(f"unexpected T04 scratch files: {sorted(unknown)}")
            for name in sorted(allowed):
                path = spool / name
                if path.exists():
                    deleted.append({"path": _relative(path), "bytes": path.stat().st_size})
                    path.unlink()
            spool.rmdir()
        write_json(output / "fit_cleanup.json", {
            "status": "complete", "deleted": deleted, "durable_evidence_deleted": False,
            "shared_cache_deleted": False,
        }, exclusive=True)


def _load_models(authority: Mapping, fit: Mapping):
    import catboost as cb

    model_dir = authority["output"] / "models"
    threads = authority["authorization"]["resources"]["cpu_threads"]
    models = {}
    for record in fit["models"]:
        path = model_dir / record["model_file"]
        if file_hash(path) != record["model_sha256"]:
            raise ValueError("T04 model SHA changed")
        booster = cb.CatBoostRegressor()
        booster.load_model(str(path))
        if (list(booster.feature_names_) != list(FEATURE_NAMES)
                or int(booster.tree_count_) != record["best_iteration"]):
            raise ValueError("T04 loaded model differs")
        models[(record["formulation"], int(record["target"][1:]))] = (
            booster, int(record["best_iteration"]), threads,
        )
    return models


def _predict_pair(models: Mapping, formulation: str, raw: np.ndarray) -> np.ndarray:
    prediction = np.column_stack([
        models[(formulation, target)][0].predict(
            np.ascontiguousarray(raw, dtype=np.float32),
            ntree_end=models[(formulation, target)][1],
            task_type="GPU", thread_count=models[(formulation, target)][2],
        )
        for target in range(2)
    ]).astype(np.float32)
    if prediction.shape != (len(raw), 2) or not np.isfinite(prediction).all():
        raise ValueError("invalid T04 prediction")
    return prediction


class _GPUQGateV2:
    """Frozen T03 softmax executed only on CUDA for research routing."""

    def __init__(self, path: Path | str):
        import torch
        from .research_q_gate_v2 import load_q_gate_v2

        if not torch.cuda.is_available():
            raise RuntimeError("T04 research routing requires CUDA")
        runtime = _json(PREFLIGHT_PATH)["runtime"]
        if (torch.__version__ != runtime["torch"]
                or torch.version.cuda != runtime["torch_cuda"]
                or torch.cuda.get_device_name(0) != _json(PREFLIGHT_PATH)["gpu"]["name"]):
            raise RuntimeError("T04 torch/CUDA routing runtime changed after freeze")
        gate = load_q_gate_v2(path)
        self.torch = torch
        self.device = torch.device("cuda:0")
        self.mean = torch.as_tensor(gate.mean, dtype=torch.float64, device=self.device)
        self.scale = torch.as_tensor(gate.scale, dtype=torch.float64, device=self.device)
        self.coefficients = torch.as_tensor(
            gate.coefficients, dtype=torch.float64, device=self.device
        )
        self.intercept = torch.as_tensor(
            gate.intercept, dtype=torch.float64, device=self.device
        )
        self.metadata = {
            "backend": "torch_cuda",
            "device": "cuda:0",
            "device_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "dtype": "float64",
            "cpu_fallback": False,
            "model_sha256": file_hash(Path(path)),
        }

    def probabilities_from_features(self, features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.shape[-1:] != (len(self.mean),) or not np.isfinite(values).all():
            raise ValueError("invalid q-gate v2 GPU features")
        with self.torch.inference_mode():
            tensor = self.torch.as_tensor(values, dtype=self.torch.float64, device=self.device)
            z = self.torch.clamp((tensor - self.mean) / self.scale, -8.0, 8.0)
            probabilities = self.torch.softmax(z @ self.coefficients + self.intercept, dim=-1)
            self.torch.cuda.synchronize(self.device)
            result = probabilities.cpu().numpy()
        if not np.isfinite(result).all():
            raise ValueError("nonfinite q-gate v2 GPU probabilities")
        return result


def _evaluate(authority: Mapping, reader, fit: Mapping) -> dict:
    from .research_q_gate_v2 import prefix_features_v2

    output = authority["output"]
    models = _load_models(authority, fit)
    gate = _GPUQGateV2(T03_MODEL)
    ids = authority["candidate"]["memberships"]["evaluation"]
    labels = {int(key): int(value) for key, value in _json(SCALE_LABELS)["labels"].items()}
    with np.load(T03_META_ROUTES, allow_pickle=False) as routes:
        if routes["seq_ix"].tolist() != ids:
            raise ValueError("T04 evaluation order differs from T03 Meta routes")
        predicted_routes = routes["candidate"].copy()
        if routes["labels"].tolist() != [labels[seq] for seq in ids]:
            raise ValueError("T04 q labels differ from T03 Meta evidence")
    prediction_path = output / "meta2048_predictions.npy"
    mapped = np.lib.format.open_memmap(
        prediction_path, mode="w+", dtype=np.float32,
        shape=(len(VARIANTS), len(ids), SEQUENCE_LENGTH, 2),
    )
    scorers = {name: GlobalWeightedPearson() for name in VARIANTS}
    try:
        for number, seq in enumerate(ids):
            _check_immutable(authority)
            raw, target, mask = reader(seq)
            control = np.clip(_predict_pair(models, "raw_y", raw), -2.0, 2.0).astype(np.float32)
            normalized = _predict_pair(models, "q_normalized", raw)
            posterior = gate.probabilities_from_features(prefix_features_v2(raw))
            hard_route = int(np.argmax(posterior))
            if hard_route != int(predicted_routes[number]):
                raise ValueError("T04 hard route differs from sealed T03 Meta route")
            predicted_hard = reconstruct_predictions(normalized, hard_route)
            predicted_soft = reconstruct_soft_predictions(normalized, posterior)
            oracle = reconstruct_predictions(normalized, labels[seq])
            for value in (control, predicted_hard, predicted_soft, oracle):
                value[:WARMUP_STEPS] = 0.0
            values = dict(zip(VARIANTS, (control, predicted_hard, predicted_soft, oracle)))
            for index, name in enumerate(VARIANTS):
                mapped[index, number] = values[name]
                scorers[name].update(target, values[name], mask)
        mapped.flush()
    finally:
        del mapped
    metrics = {name: scorer.result() for name, scorer in scorers.items()}
    control, candidate, soft, oracle = (metrics[name] for name in VARIANTS)
    delta = {key: candidate[key] - control[key] for key in ("wp_t0", "wp_t1", "wp")}
    soft_delta = {key: soft[key] - control[key] for key in ("wp_t0", "wp_t1", "wp")}
    oracle_delta = {key: oracle[key] - candidate[key] for key in ("wp_t0", "wp_t1", "wp")}
    checks = {
        "predicted_q_mean_wp_strictly_better": delta["wp"] > 0,
        "each_target_delta_ge_minus_001": delta["wp_t0"] >= -0.001 and delta["wp_t1"] >= -0.001,
    }
    result = {
        "schema": "research_v2_t04_q_normalized_gpu_result_v2", "status": "complete",
        "gate": {
            "status": "pass" if all(checks.values()) else "fail", "checks": checks,
            "optional_shared_gru_signal": all(checks.values()),
            "u512_permission": False,
            "u512_separate_transaction_requested": (
                authority["freeze"].get("override", {}).get("exact_u512_requested") is True
            ),
            "u512_is_not_blocked_by_meta_sign_under_override": (
                authority["freeze"].get("override", {}).get(
                    "u512_runs_after_technical_completion_regardless_of_meta_sign"
                ) is True
            ),
            "screen_permission": False,
        },
        "metrics": metrics, "predicted_minus_raw": delta,
        "soft_ablation_minus_raw": soft_delta,
        "oracle_minus_predicted": oracle_delta,
        "evaluation_membership_sha256": _sha_text(ids),
        "predictions_path": prediction_path.name,
        "predictions_sha256": file_hash(prediction_path),
        "predicted_q_source_sha256": {
            "hard_routes": file_hash(T03_META_ROUTES),
            "soft_posterior_model": file_hash(T03_MODEL),
        },
        "predicted_q_inference": gate.metadata,
        "working_result_uses_predicted_q": True, "oracle_is_diagnostic_only": True,
        "override": authority["freeze"].get("override"),
        "development_reused": True, "independent_holdout_claim": False,
        "u512_scored": False, "screen_read": False,
    }
    write_json(output / "result.json", result, exclusive=True)
    return result


def _inventory(output: Path) -> dict:
    excluded = {"artifact_manifest.json", "completion.json"}
    return {
        "schema": "research_v2_t04_gpu_artifact_manifest_v2", "status": "completed",
        "files": {
            path.relative_to(output).as_posix(): {"sha256": file_hash(path), "bytes": path.stat().st_size}
            for path in sorted(output.rglob("*")) if path.is_file() and path.name not in excluded
        },
        "created_utc": utc_now(),
    }


def _gpu_snapshot(index: int = 0) -> dict:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,utilization.gpu,driver_version",
            "--format=csv,noheader,nounits",
        ],
        check=True, capture_output=True, text=True, timeout=10,
    )
    records = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        fields = [value.strip() for value in line.split(",")]
        if len(fields) != 8:
            raise ValueError("unexpected nvidia-smi T04 telemetry")
        records.append({
            "index": int(fields[0]), "name": fields[1], "uuid": fields[2],
            "memory_total_bytes": int(fields[3]) * 1024**2,
            "memory_used_bytes": int(fields[4]) * 1024**2,
            "memory_free_bytes": int(fields[5]) * 1024**2,
            "utilization_gpu_pct": int(fields[6]), "driver_version": fields[7],
        })
    match = [record for record in records if record["index"] == index]
    if len(match) != 1:
        raise RuntimeError(f"required T04 GPU index {index} is unavailable")
    return match[0]


def _require_gpu(request: Mapping) -> dict | None:
    required = request.get("gpu_required")
    if type(required) is not bool:
        raise ValueError("T04 stage must state gpu_required")
    if not required:
        return None
    index = request.get("gpu_index")
    minimum = request.get("min_free_vram_bytes")
    if type(index) is not int or type(minimum) is not int or minimum <= 0:
        raise ValueError("invalid frozen T04 GPU request")
    observed = _gpu_snapshot(index)
    if observed["memory_free_bytes"] < minimum:
        raise RuntimeError(
            f"T04 GPU stage READY: free VRAM {observed['memory_free_bytes']} < {minimum}"
        )
    return observed


@contextmanager
def _stage(authority: Mapping, name: str):
    from .research_t05_runner import live_resources

    request = authority["freeze"]["resources"]["stages"][name]
    before = live_resources(ROOT)
    if (type(request.get("cpu_threads")) is not int
            or not 1 <= request["cpu_threads"] <= authority["freeze"]["resources"]["cpu_threads_cap"]
            or type(request.get("ram_bytes")) is not int
            or not 0 < request["ram_bytes"] <= authority["freeze"]["resources"]["ram_bytes_cap"]
            or type(request.get("disk_bytes")) is not int
            or request["disk_bytes"] < 0):
        raise ValueError(f"invalid frozen T04 stage resources: {name}")
    if (before["ram_available_bytes"] is not None
            and before["ram_available_bytes"] < request["ram_bytes"]):
        raise RuntimeError(f"T04 stage RAM unavailable: {name}")
    if before["disk_free_bytes"] < request["disk_bytes"]:
        raise RuntimeError(f"T04 stage disk unavailable: {name}")
    gpu_before = _require_gpu(request)
    started = time.monotonic(); cpu = time.process_time()
    try:
        yield
    finally:
        after = live_resources(ROOT)
        write_json(authority["output"] / f"resources_{name}.json", {
            "stage": name, "request": request, "admitted": True,
            "before": before, "after": after, "gpu_before": gpu_before,
            "gpu_after": _gpu_snapshot(request["gpu_index"])
            if request.get("gpu_required") else None,
            "wall_seconds": time.monotonic() - started,
            "process_cpu_seconds": time.process_time() - cpu,
            "foreign_processes_policy": "telemetry_only",
        }, exclusive=True)


def run_t04(freeze_path: Path | str, authorization_path: Path | str) -> dict:
    """Execute the exact GPU-only pilot after preloading the GPU native stack."""
    if "catboost" not in __import__("sys").modules:
        raise RuntimeError("preload catboost; use scripts/prepare_q_normalized.py run")
    authority = validate_run_authority(freeze_path, authorization_path)
    output, scratch = authority["output"], authority["scratch"]
    import catboost as cb
    expected_version = authority["candidate"]["config"]["catboost"]["version"]
    if cb.__version__ != expected_version:
        raise RuntimeError(f"CatBoost version changed: {cb.__version__} != {expected_version}")
    _require_gpu(authority["freeze"]["resources"]["stages"]["fit_tree_pilot"])
    output.mkdir(parents=True, exist_ok=False); scratch.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", authority["freeze"], exclusive=True)
    write_json(output / "authorization.json", {
        **authority["authorization"], "authorization_path": _relative(authority["authorization_path"]),
    }, exclusive=True)
    reader = _reader(authority)
    try:
        with _stage(authority, "fit_tree_pilot"):
            fit = _fit_models(authority, reader)
        with _stage(authority, "evaluate_predicted_q"):
            result = _evaluate(authority, reader, fit)
    finally:
        reader.close()
    if scratch.exists():
        if any(scratch.rglob("*")):
            raise RuntimeError("nonempty T04 scratch blocks cleanup")
        scratch.rmdir()
    write_json(output / "cleanup.json", {
        "status": "complete", "scratch_removed": not scratch.exists(),
        "durable_evidence_deleted": False, "shared_cache_deleted": False,
    }, exclusive=True)
    manifest = _inventory(output)
    write_json(output / "artifact_manifest.json", manifest, exclusive=True)
    write_json(output / "completion.json", {
        "schema": "research_v2_t04_gpu_completion_v2", "status": "complete",
        "freeze_sha256": authority["freeze_sha256"],
        "authorization_sha256": authority["authorization_sha256"],
        "result_sha256": file_hash(output / "result.json"),
        "artifact_manifest_sha256": file_hash(output / "artifact_manifest.json"),
        "scratch_removed": not scratch.exists(), "created_utc": utc_now(),
    }, exclusive=True)
    return result


def resume_t04_meta(freeze_path: Path | str, authorization_path: Path | str) -> dict:
    """Resume only Meta2048 from the exact durable GPU fit checkpoint."""
    if "catboost" not in __import__("sys").modules:
        raise RuntimeError("preload catboost; use scripts/prepare_q_normalized.py resume")
    authority = validate_resume_authority(freeze_path, authorization_path)
    output = authority["output"]
    stage_name, protocol_name, authorization_name = _resume_attempt_names(
        authority["freeze"]
    )
    import catboost as cb
    fit = _json(output / "fit_result.json")
    if fit.get("catboost_version") != cb.__version__:
        raise RuntimeError("CatBoost version changed before T04 Meta continuation")
    _require_gpu(authority["freeze"]["resources"]["stages"][stage_name])
    write_json(output / protocol_name, authority["freeze"], exclusive=True)
    write_json(output / authorization_name, {
        **authority["authorization"],
        "authorization_path": _relative(authority["authorization_path"]),
    }, exclusive=True)
    reader = _reader(authority)
    try:
        with _stage(authority, stage_name):
            result = _evaluate(authority, reader, fit)
    finally:
        reader.close()
    if authority["scratch"].exists():
        if any(authority["scratch"].rglob("*")):
            raise RuntimeError("nonempty T04 resume scratch blocks cleanup")
        authority["scratch"].rmdir()
    write_json(output / "cleanup.json", {
        "status": "complete", "scratch_removed": not authority["scratch"].exists(),
        "durable_evidence_deleted": False, "shared_cache_deleted": False,
        "fit_reused_without_refit": True,
    }, exclusive=True)
    manifest = _inventory(output)
    write_json(output / "artifact_manifest.json", manifest, exclusive=True)
    write_json(output / "completion.json", {
        "schema": "research_v2_t04_gpu_resume_completion_v1", "status": "complete",
        "freeze_sha256": authority["freeze_sha256"],
        "authorization_sha256": authority["authorization_sha256"],
        "previous_fit_freeze_sha256": authority["freeze"]["previous_attempt"].get(
            "fit_freeze_sha256", authority["freeze"]["previous_attempt"]["freeze_sha256"]
        ),
        "fit_result_sha256": file_hash(output / "fit_result.json"),
        "result_sha256": file_hash(output / "result.json"),
        "artifact_manifest_sha256": file_hash(output / "artifact_manifest.json"),
        "fit_reused_without_refit": True,
        "scratch_removed": not authority["scratch"].exists(),
        "created_utc": utc_now(),
    }, exclusive=True)
    return result


def verify_evidence(path: Path | str) -> dict:
    output = Path(path)
    manifest, completion = _json(output / "artifact_manifest.json"), _json(output / "completion.json")
    if (manifest.get("status") != "completed" or completion.get("status") != "complete"
            or completion.get("artifact_manifest_sha256") != file_hash(output / "artifact_manifest.json")
            or completion.get("result_sha256") != file_hash(output / "result.json")
            or completion.get("scratch_removed") is not True):
        raise ValueError("invalid T04 completion binding")
    expected = set(manifest["files"]) | {"artifact_manifest.json", "completion.json"}
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError("T04 evidence inventory differs")
    for relative, record in manifest["files"].items():
        path = output / relative
        if file_hash(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"T04 evidence changed: {relative}")
    return {"status": "complete", "files": len(actual), "result": _json(output / "result.json")}


def build_u512_freeze(fit_evidence: Path | str, user_command: str) -> dict:
    """Freeze one unconditional exact-U512 transaction after sealed T04 fit."""
    if not isinstance(user_command, str) or not user_command.strip():
        raise ValueError("U512 freeze requires the exact user command")
    fit_root = Path(fit_evidence)
    if not fit_root.is_absolute():
        fit_root = ROOT / fit_root
    verified = verify_evidence(fit_root)
    fit_protocol = _json(fit_root / "protocol.json")
    fit_result = _json(fit_root / "result.json")
    if (fit_protocol.get("override", {}).get("exact_u512_requested") is not True
            or fit_result.get("status") != "complete"
            or fit_result.get("u512_scored") is not False):
        raise ValueError("sealed T04 fit is not eligible for the requested U512 transaction")
    u512 = _json(U512)
    if (u512.get("membership_sha256")
            != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or u512.get("sequence_count") != 512):
        raise ValueError("exact U512 binding differs")
    internal = load_memberships()
    if set(sum(internal.values(), [])) & set(map(int, u512["ordered_seq_ix"])):
        raise ValueError("T04 internal memberships overlap U512")
    control_files = {
        name: A16_U512_CONTROL / name
        for name in ("metrics.json", "moments.npz", "predictions.npy", "complete.json")
    }
    control_metric = _json(control_files["metrics.json"])
    if control_metric.get("membership_sha256") != u512["membership_sha256"]:
        raise ValueError("A16 control membership differs from exact U512")
    fit_models = _json(fit_root / "fit_result.json")["models"]
    model_files = {
        record["model_file"]: {
            "sha256": file_hash(fit_root / "models" / record["model_file"]),
            "bytes": (fit_root / "models" / record["model_file"]).stat().st_size,
        }
        for record in fit_models
    }
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding

    source_paths = (
        ROOT / "src/alpha_connectome/research_q_normalized.py",
        ROOT / "src/alpha_connectome/research_q_gate_v2.py",
        ROOT / "src/alpha_connectome/metric.py",
        ROOT / "src/alpha_connectome/features.py",
        ROOT / "src/alpha_connectome/data.py",
        ROOT / "scripts/run_t04_u512.py",
        U512,
        SCALE_LABELS,
        MODEL_RESULTS_V2,
    )
    missing = [str(path.relative_to(ROOT)) for path in source_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"T04 U512 freeze sources are missing: {missing}")
    payload = {
        "schema": "research_v2_t04_gpu_u512_freeze_v2",
        "status": "frozen",
        "task_id": TASK_ID,
        "experiment_id": EXPERIMENT_ID,
        "user_command": user_command.strip(),
        "override_negative_T02": True,
        "run_permission": False,
        "fit_evidence": {
            "root": _relative(fit_root),
            "completion_sha256": file_hash(fit_root / "completion.json"),
            "manifest_sha256": file_hash(fit_root / "artifact_manifest.json"),
            "result_sha256": file_hash(fit_root / "result.json"),
            "fit_result_sha256": file_hash(fit_root / "fit_result.json"),
            "verified_files": verified["files"],
            "models": model_files,
        },
        "evaluation": {
            "config_path": _relative(U512),
            "config_sha256": file_hash(U512),
            "ordered_membership_sha256": u512["membership_sha256"],
            "ordered_seq_ix": list(map(int, u512["ordered_seq_ix"])),
            "sequence_count": 512,
            "processed_rows": 10_240_000,
            "scored_rows": 10_189_312,
            "mask": "need_prediction",
            "scorer": "src/alpha_connectome/metric.py:GlobalWeightedPearson",
            "dtype": "float32",
            "clip": [-2.0, 2.0],
            "weight": "abs(clipped target)",
            "development_reused": True,
            "independent_holdout_claim": False,
        },
        "variants": {
            "table_primary": PRIMARY_VARIANT,
            "all": list(VARIANTS),
            "raw_control": "same frozen learner trained on raw y",
            "predicted_q_hard": "working candidate; sealed T03 causal hard q",
            "predicted_q_soft": "predeclared diagnostic ablation; sealed T03 causal posterior",
            "oracle_q": "target-derived diagnostic only; never table primary",
            "selection_after_u512": False,
        },
        "control": {
            "id": "A16-ENS",
            "metric": {key: control_metric[key] for key in ("wp_t0", "wp_t1", "wp")},
            "artifacts": {
                name: {"path": _relative(path), "sha256": file_hash(path), "bytes": path.stat().st_size}
                for name, path in control_files.items()
            },
        },
        "data_binding": {
            "source_binding": source_binding(),
            "path_config_sha256": file_hash(DEFAULT_CONFIG),
            "train_path": str(load_data_paths().train),
            "membership_sha256": u512["membership_sha256"],
        },
        "resources": {
            "cpu_threads_cap": 2,
            "ram_bytes_cap": 4 * 1024**3,
            "gpu_requested": True,
            "gpu_index": 0,
            "research_inference_task_type": "GPU",
            "cpu_research_inference_allowed": False,
            "stages": {
                "u512": {
                    "cpu_threads": 2,
                    "ram_bytes": 4 * 1024**3,
                    "disk_bytes": 2 * 1024**3,
                    "gpu_required": True,
                    "gpu_index": 0,
                    "min_free_vram_bytes": 2 * 1024**3,
                },
                "seal": {
                    "cpu_threads": 1, "ram_bytes": 1024**3,
                    "disk_bytes": 64 * 1024**2, "gpu_required": False,
                },
            },
            "fresh_live_preflight_required": True,
            "foreign_processes_are_telemetry_only": True,
        },
        "artifacts": {
            "output_root": U512_OUTPUT_ROOT,
            "output_exists_at_freeze": (ROOT / U512_OUTPUT_ROOT).exists(),
            "scratch_created": False,
        },
        "publication": {
            "destination": _relative(MODEL_RESULTS_V2),
            "row_id": "T04",
            "publication_requires_completed_review": True,
        },
        "permissions": {
            "data_access_permission": False,
            "u512_permission": False,
            "screen_permission": False,
            "confirm_permission": False,
            "submission_permission": False,
            "commit_push_permission": False,
        },
        "source_files_sha256": {_relative(path): file_hash(path) for path in source_paths},
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def build_u512_authorization(freeze_path: Path | str, user_command: str) -> dict:
    freeze_path = Path(freeze_path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    freeze = _json(freeze_path)
    frozen_payload = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    if (freeze.get("schema") != "research_v2_t04_gpu_u512_freeze_v2"
            or freeze.get("status") != "frozen"
            or freeze.get("user_command") != user_command.strip()
            or canonical_hash(frozen_payload) != freeze.get("payload_sha256")):
        raise ValueError("T04 U512 freeze and user command differ")
    return {
        "schema": "research_v2_t04_gpu_u512_authorization_v2",
        "status": "authorized",
        "created_local": "2026-11-06 Asia/Sakhalin",
        "freeze_path": _relative(freeze_path),
        "freeze_sha256": file_hash(freeze_path),
        "user_command": user_command.strip(),
        "run_permission": True,
        "data_access_permission": True,
        "u512_permission": True,
        "fit_permission": False,
        "meta_prediction_permission": False,
        "screen_permission": False,
        "confirm_permission": False,
        "submission_permission": False,
        "commit_push_permission": False,
        **freeze["data_binding"],
        "resources": {
            "cpu_threads": freeze["resources"]["stages"]["u512"]["cpu_threads"],
            "ram_bytes_cap": freeze["resources"]["ram_bytes_cap"],
            "gpu_requested": True,
            "gpu_index": 0,
            "research_inference_task_type": "GPU",
        },
        "output_root": freeze["artifacts"]["output_root"],
    }


def validate_u512_authority(freeze_path: Path | str, authorization_path: Path | str) -> dict:
    freeze_path, authorization_path = Path(freeze_path), Path(authorization_path)
    if not freeze_path.is_absolute():
        freeze_path = ROOT / freeze_path
    if not authorization_path.is_absolute():
        authorization_path = ROOT / authorization_path
    freeze, authorization = _json(freeze_path), _json(authorization_path)
    frozen_payload = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    freeze_sha = file_hash(freeze_path)
    if (freeze.get("schema") != "research_v2_t04_gpu_u512_freeze_v2"
            or freeze.get("status") != "frozen"
            or canonical_hash(frozen_payload) != freeze.get("payload_sha256")
            or freeze["artifacts"].get("output_exists_at_freeze") is not False):
        raise PermissionError("exact frozen T04 U512 protocol is absent")
    if (authorization.get("schema") != "research_v2_t04_gpu_u512_authorization_v2"
            or authorization.get("status") != "authorized"
            or authorization.get("freeze_sha256") != freeze_sha
            or authorization.get("user_command") != freeze.get("user_command")
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("u512_permission") is not True
            or authorization.get("fit_permission") is not False
            or authorization.get("meta_prediction_permission") is not False
            or authorization.get("screen_permission") is not False
            or authorization.get("submission_permission") is not False):
        raise PermissionError("exact T04 U512 authorization is absent")
    for relative, digest in freeze["source_files_sha256"].items():
        if file_hash(ROOT / relative) != digest:
            raise ValueError(f"T04 U512 source changed after freeze: {relative}")
    fit_root = _resolve_owned(
        freeze["fit_evidence"]["root"], ("artifacts", "runs", "research_v2", "T04")
    )
    verified = verify_evidence(fit_root)
    if (file_hash(fit_root / "completion.json") != freeze["fit_evidence"]["completion_sha256"]
            or file_hash(fit_root / "artifact_manifest.json")
            != freeze["fit_evidence"]["manifest_sha256"]
            or file_hash(fit_root / "result.json") != freeze["fit_evidence"]["result_sha256"]):
        raise ValueError("T04 fit evidence changed after U512 freeze")
    for name, record in freeze["fit_evidence"]["models"].items():
        path = fit_root / "models" / name
        if file_hash(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"T04 frozen model changed: {name}")
    u512 = _json(U512)
    if (file_hash(U512) != freeze["evaluation"]["config_sha256"]
            or u512.get("membership_sha256") != freeze["evaluation"]["ordered_membership_sha256"]
            or list(map(int, u512["ordered_seq_ix"])) != freeze["evaluation"]["ordered_seq_ix"]):
        raise ValueError("exact U512 membership changed")
    for record in freeze["control"]["artifacts"].values():
        path = ROOT / record["path"]
        if file_hash(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError("A16 U512 control changed")
    from .paths import DEFAULT_CONFIG, load_data_paths
    from .research_scale_io import source_binding

    current_data = {
        "source_binding": source_binding(),
        "path_config_sha256": file_hash(DEFAULT_CONFIG),
        "train_path": str(load_data_paths().train),
        "membership_sha256": u512["membership_sha256"],
    }
    if freeze["data_binding"] != current_data:
        raise ValueError("T04 U512 data binding changed")
    for key, value in current_data.items():
        if authorization.get(key) != value:
            raise PermissionError(f"T04 U512 authorization differs: {key}")
    if (authorization.get("resources") != {
            "cpu_threads": 2, "ram_bytes_cap": 4 * 1024**3,
            "gpu_requested": True, "gpu_index": 0,
            "research_inference_task_type": "GPU",
            } or authorization.get("output_root") != freeze["artifacts"]["output_root"]):
        raise PermissionError("T04 U512 resources or output differ")
    output = _resolve_owned(
        authorization["output_root"], ("artifacts", "runs", "research_v2", "T04")
    )
    if output.exists():
        raise FileExistsError("T04 U512 output already exists")
    return {
        "freeze": freeze, "freeze_path": freeze_path.resolve(), "freeze_sha256": freeze_sha,
        "authorization": authorization, "authorization_path": authorization_path.resolve(),
        "authorization_sha256": file_hash(authorization_path), "fit_root": fit_root,
        "fit_verified": verified, "output": output,
    }


class _T04U512Reader:
    """Exact U512 reader isolated from A02/P3-specific authorization classes."""

    def __init__(self, authority: Mapping):
        from .data import footer_sha256, validate_schema
        from .features import TARGET_NAMES
        from .paths import load_data_paths
        from .research_scale_io import SOURCE_INDEX, source_binding
        import pyarrow.parquet as pq

        self.ids = list(map(int, authority["freeze"]["evaluation"]["ordered_seq_ix"]))
        self.allowed = frozenset(self.ids)
        self.path = load_data_paths().train
        authorization = authority["authorization"]
        if (authorization.get("source_binding") != source_binding()
                or str(self.path) != authorization.get("train_path")):
            raise PermissionError("T04 U512 source is not explicitly authorized")
        self.binding = authorization["source_binding"]
        self.stat = self.path.stat()
        if (self.stat.st_size != self.binding["bytes"]
                or footer_sha256(self.path) != self.binding["footer_sha256"]):
            raise ValueError("T04 U512 source fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        try:
            validate_schema(self.parquet.schema_arrow, "train")
            census = _json(SOURCE_INDEX)["census"]
            if canonical_hash(census) != self.binding["census_sha256"]:
                raise ValueError("T04 U512 source census changed")
            self.index = dict(census)
            if not self.allowed <= self.index.keys():
                raise ValueError("T04 U512 sequence missing from source")
        except BaseException:
            self.parquet.close()
            raise
        self.target_names = TARGET_NAMES

    def __call__(self, seq: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if type(seq) is not int or seq not in self.allowed:
            raise PermissionError("sequence outside exact T04 U512 membership")
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns):
            raise ValueError("T04 U512 source changed during scoring")
        table = self.parquet.read_row_group(self.index[seq], use_threads=False)
        keys, steps, mask = (
            table[name].to_numpy() for name in ("seq_ix", "step_in_seq", "need_prediction")
        )
        if (len(table) != SEQUENCE_LENGTH or np.any(keys != seq)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH))
                or mask.dtype != np.bool_ or not np.array_equal(mask, steps >= WARMUP_STEPS)):
            raise ValueError("invalid exact T04 U512 sequence")
        raw = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in FEATURE_NAMES]), dtype=np.float32
        )
        targets = np.ascontiguousarray(
            np.column_stack([table[name].to_numpy() for name in self.target_names]), dtype=np.float32
        )
        if not np.isfinite(raw).all() or not np.isfinite(targets[mask]).all():
            raise ValueError("nonfinite T04 U512 source values")
        return raw, targets, mask

    def close(self) -> None:
        self.parquet.close()


def _sequence_moments(targets: np.ndarray, predictions: np.ndarray, mask: np.ndarray):
    from .research import MOMENT_NAMES

    metric = GlobalWeightedPearson()
    metric.update(targets, predictions, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def run_u512(freeze_path: Path | str, authorization_path: Path | str) -> dict:
    """Run the one frozen exact-U512 T04 transaction; never select after scoring."""
    from .research import MOMENT_NAMES, paired_comparison
    from .research_q_gate_v2 import prefix_features_v2

    authority = validate_u512_authority(freeze_path, authorization_path)
    output = authority["output"]
    _require_gpu(authority["freeze"]["resources"]["stages"]["u512"])
    import catboost as cb
    fit = _json(authority["fit_root"] / "fit_result.json")
    if fit.get("catboost_version") != cb.__version__:
        raise RuntimeError("CatBoost version changed before T04 U512")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", authority["freeze"], exclusive=True)
    write_json(output / "authorization.json", authority["authorization"], exclusive=True)
    models = _load_models({
        "output": authority["fit_root"],
        "authorization": {"resources": authority["authorization"]["resources"]},
    }, fit)
    gate = _GPUQGateV2(T03_MODEL)
    labels = {int(key): int(value) for key, value in _json(SCALE_LABELS)["labels"].items()}
    reader = _T04U512Reader(authority)
    writers = {}
    metrics = {name: GlobalWeightedPearson() for name in VARIANTS}
    moments = {name: [] for name in VARIANTS}
    rows = []
    try:
        with _stage(authority, "u512"):
            for name in VARIANTS:
                directory = output / name
                directory.mkdir()
                writers[name] = np.lib.format.open_memmap(
                    directory / "predictions.npy", mode="w+", dtype=np.float32,
                    shape=(512, SEQUENCE_LENGTH, 2),
                )
            for number, seq in enumerate(reader.ids):
                raw, targets, mask = reader(seq)
                raw_control = np.clip(
                    _predict_pair(models, "raw_y", raw), -2.0, 2.0
                ).astype(np.float32)
                normalized = _predict_pair(models, "q_normalized", raw)
                posterior = gate.probabilities_from_features(prefix_features_v2(raw))
                predicted_hard = reconstruct_predictions(normalized, int(np.argmax(posterior)))
                predicted_soft = reconstruct_soft_predictions(normalized, posterior)
                if seq not in labels:
                    raise ValueError("T04 U512 oracle q label is missing")
                oracle = reconstruct_predictions(normalized, labels[seq])
                for value in (raw_control, predicted_hard, predicted_soft, oracle):
                    value[:WARMUP_STEPS] = 0.0
                values = dict(zip(
                    VARIANTS, (raw_control, predicted_hard, predicted_soft, oracle)
                ))
                current_rows = None
                for name, value in values.items():
                    writers[name][number] = value
                    metrics[name].update(targets, value, mask)
                    packed, sequence_rows = _sequence_moments(targets, value, mask)
                    moments[name].append(packed)
                    current_rows = sequence_rows if current_rows is None else current_rows
                    if sequence_rows != current_rows:
                        raise ValueError("T04 U512 variant row mismatch")
                rows.append(current_rows)
                if (number + 1) % 16 == 0:
                    print(json.dumps({
                        "stage": "T04-U512", "sequences": number + 1, "total": 512
                    }), flush=True)
            variant_metrics = {}
            for name in VARIANTS:
                writers[name].flush()
                if getattr(writers[name], "_mmap", None) is not None:
                    writers[name]._mmap.close()
                directory = output / name
                np.savez(
                    directory / "moments.npz",
                    seq_ix=np.asarray(reader.ids, np.int64),
                    moments=np.stack(moments[name]),
                    rows=np.asarray(rows, np.int64),
                    names=np.asarray(MOMENT_NAMES),
                )
                score = metrics[name].result()
                if score["undefined_targets"] or score["rows"] != 10_189_312:
                    raise ValueError(f"incomplete T04 exact U512 metric: {name}")
                score.update({
                    "processed_rows": 10_240_000,
                    "sequence_count": 512,
                    "membership_sha256": authority["freeze"]["evaluation"][
                        "ordered_membership_sha256"
                    ],
                    "predictions_sha256": file_hash(directory / "predictions.npy"),
                    "moments_sha256": file_hash(directory / "moments.npz"),
                })
                write_json(directory / "metrics.json", score, exclusive=True)
                variant_metrics[name] = score
            control = authority["freeze"]["control"]["metric"]
            result = {
                "schema": "research_v2_t04_gpu_u512_result_v2",
                "status": "complete",
                "table_primary": PRIMARY_VARIANT,
                "metrics": variant_metrics,
                "primary_minus_A16": {
                    key: variant_metrics[PRIMARY_VARIANT][key] - control[key]
                    for key in ("wp_t0", "wp_t1", "wp")
                },
                "primary_minus_raw_control": {
                    key: variant_metrics[PRIMARY_VARIANT][key]
                    - variant_metrics["raw_control"][key]
                    for key in ("wp_t0", "wp_t1", "wp")
                },
                "paired_primary_vs_A16": paired_comparison(
                    output / PRIMARY_VARIANT, A16_U512_CONTROL
                ),
                "paired_primary_vs_raw_control": paired_comparison(
                    output / PRIMARY_VARIANT, output / "raw_control"
                ),
                "working_result_uses_predicted_q": True,
                "soft_q_is_diagnostic_only": True,
                "oracle_q_is_diagnostic_only": True,
                "selection_after_u512": False,
                "development_reused": True,
                "independent_holdout_claim": False,
                "research_inference": {
                    "catboost": "GPU:0",
                    "q_gate": gate.metadata,
                    "cpu_model_inference": False,
                },
                "screen_read": False,
                "submission_created": False,
            }
            write_json(output / "result.json", result, exclusive=True)
    except BaseException as error:
        for writer in writers.values():
            try:
                writer.flush()
                if getattr(writer, "_mmap", None) is not None:
                    writer._mmap.close()
            except BaseException:
                pass
        if not (output / "failure.json").exists():
            write_json(output / "failure.json", {
                "status": "failed_technical", "error_type": type(error).__name__,
                "message": str(error), "created_utc": utc_now(),
            }, exclusive=True)
        raise
    finally:
        reader.close()
    manifest = _inventory(output)
    write_json(output / "artifact_manifest.json", manifest, exclusive=True)
    write_json(output / "completion.json", {
        "schema": "research_v2_t04_gpu_u512_completion_v2",
        "status": "complete",
        "freeze_sha256": authority["freeze_sha256"],
        "authorization_sha256": authority["authorization_sha256"],
        "result_sha256": file_hash(output / "result.json"),
        "artifact_manifest_sha256": file_hash(output / "artifact_manifest.json"),
        "scratch_created": False,
        "created_utc": utc_now(),
    }, exclusive=True)
    return _json(output / "result.json")


def verify_u512_evidence(path: Path | str) -> dict:
    output = Path(path)
    manifest = _json(output / "artifact_manifest.json")
    completion = _json(output / "completion.json")
    result = _json(output / "result.json")
    if (manifest.get("status") != "completed" or completion.get("status") != "complete"
            or completion.get("result_sha256") != file_hash(output / "result.json")
            or completion.get("artifact_manifest_sha256")
            != file_hash(output / "artifact_manifest.json")
            or result.get("status") != "complete"
            or result.get("table_primary") != PRIMARY_VARIANT):
        raise ValueError("invalid T04 U512 completion binding")
    expected = set(manifest["files"]) | {"artifact_manifest.json", "completion.json"}
    actual = {path.relative_to(output).as_posix() for path in output.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError("T04 U512 evidence inventory differs")
    for relative, record in manifest["files"].items():
        path = output / relative
        if file_hash(path) != record["sha256"] or path.stat().st_size != record["bytes"]:
            raise ValueError(f"T04 U512 evidence changed: {relative}")
    return {"status": "complete", "files": len(actual), "result": result}

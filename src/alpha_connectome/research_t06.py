"""T06 causal prefix retrieval and fold-train-only prototype features.

The pure helpers in this module never open the external dataset.  A retrieval
query is fixed from raw rows 0..98.  For Fit rows, every index, normalizer,
q-centroid and target template is built only from the other whole-sequence
folds.  Tune/Compare queries use the full Fit index and never use targets from
their own role.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tomllib
from typing import Mapping, Sequence

import numpy as np

from .features import FEATURE_NAMES
from .research_t05 import canonical_hash, file_hash
from .research_t05 import feature_names as t05_feature_names
from .research_t05 import transform_sequence as transform_t05_sequence


ROOT = Path(__file__).resolve().parents[2]
TASK_ID = "T06"
SEED = 17
SEQUENCE_LENGTH = 20_000
WARMUP_STEPS = 99
PREFIX_ROWS = WARMUP_STEPS
EMBEDDING_DIMENSIONS = 2 * len(FEATURE_NAMES)
Q_CLASSES = 4
K_NEIGHBORS = 8
NORMALIZATION_FLOOR = 1e-6
NORMALIZATION_CLIP = 8.0
DISTANCE_EPSILON = 1e-6

CONTROL_LAYOUT = "X1"
CANDIDATE_LAYOUT = "X1+RETRIEVAL"
RETRIEVAL_FEATURE_NAMES = (
    "retrieval:nearest_distance",
    "retrieval:mean_distance_k8",
    "retrieval:kth_distance_k8",
    *(f"retrieval:q_posterior_q{index}" for index in range(1, Q_CLASSES + 1)),
    *(f"retrieval:q_centroid_distance_q{index}" for index in range(1, Q_CLASSES + 1)),
    "retrieval:target_mean_t0",
    "retrieval:target_mean_t1",
    "retrieval:target_std_t0",
    "retrieval:target_std_t1",
)
RETRIEVAL_DIMENSIONS = len(RETRIEVAL_FEATURE_NAMES)
LAYOUTS = (CONTROL_LAYOUT, CANDIDATE_LAYOUT)

DEFAULT_CONFIG = ROOT / "configs/research_v2_t06_prefix_retrieval_v1.toml"
DEFAULT_SPLIT = ROOT / "configs/research_v2_t06_prefix_retrieval_v1.split.json"
SOURCE_SPLIT = ROOT / "configs/research_wave2_split.json"
U512_BINDING = ROOT / "configs/universal_compare_u512.json"
SCALE_LABELS = (
    ROOT / "artifacts/runs/global_scale_specialists_residual_20261101/scale_labels.json"
)
A16_METRICS = (
    ROOT
    / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16/u512/metrics.json"
)
A18_METRICS = ROOT / "artifacts/runs/post_a16_joint_20261106/u512/A18-ENS/metrics.json"


def _read_json(path: str | Path) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _ids(values: Sequence[int], *, name: str) -> list[int]:
    result = list(values)
    if not result or any(type(value) is not int for value in result):
        raise ValueError(f"{name} must contain integer sequence IDs")
    if len(result) != len(set(result)):
        raise ValueError(f"{name} contains duplicate sequence IDs")
    return result


def _sha_rank(namespace: str, seed: int, seq_ix: int) -> tuple[str, int]:
    payload = f"{namespace}\n{seed}\n{seq_ix}\n".encode("ascii")
    return hashlib.sha256(payload).hexdigest(), seq_ix


def stratified_whole_sequence_folds(
    seq_ix: Sequence[int], labels: Mapping[str, int], *, folds: int = 4, seed: int = SEED,
) -> list[list[int]]:
    """Reproduce the frozen T03 q-stratified whole-sequence fold algorithm."""
    ids = list(seq_ix)
    if folds < 2 or not ids or len(set(ids)) != len(ids) or any(
        type(seq) is not int for seq in ids
    ):
        raise ValueError("fold input must be unique integer sequence IDs")
    result = [[] for _ in range(folds)]
    for label in range(Q_CLASSES):
        pool = [seq for seq in ids if labels.get(str(seq)) == label]
        if len(pool) < folds:
            raise ValueError("each q class must populate every fold")
        pool.sort(
            key=lambda seq: _sha_rank(
                f"research_v2/T03/base-fold/q{label + 1}", seed, seq
            )
        )
        quotient, remainder = divmod(len(pool), folds)
        counts = [quotient] * folds
        for fold in sorted(
            range(folds), key=lambda number: (len(result[number]), number)
        )[:remainder]:
            counts[fold] += 1
        offset = 0
        for fold, count in enumerate(counts):
            result[fold].extend(pool[offset : offset + count])
            offset += count
    for number, values in enumerate(result):
        values.sort(
            key=lambda seq: _sha_rank(
                f"research_v2/T03/base-fold/{number}/order", seed, seq
            )
        )
    flattened = [seq for values in result for seq in values]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(ids):
        raise ValueError("T06 folds do not partition Fit exactly")
    return result


def prefix_embedding(raw: np.ndarray) -> np.ndarray:
    """Return the frozen 224-d embedding from causal prefix rows 0..98."""
    values = np.asarray(raw)
    if (
        values.dtype != np.float32
        or values.ndim != 2
        or values.shape[0] < PREFIX_ROWS
        or values.shape[1] != len(FEATURE_NAMES)
        or not np.isfinite(values[:PREFIX_ROWS]).all()
    ):
        raise ValueError("prefix input must be finite float32 raw112 with 99 rows")
    prefix = values[:PREFIX_ROWS].astype(np.float64, copy=False)
    result = np.asarray(
        np.concatenate((prefix.mean(axis=0), np.log1p(prefix.std(axis=0, ddof=0)))),
        dtype=np.float32,
    )
    if result.shape != (EMBEDDING_DIMENSIONS,) or not np.isfinite(result).all():
        raise ValueError("invalid T06 prefix embedding")
    return result


def layout_feature_names(layout: str) -> tuple[str, ...]:
    if layout == CONTROL_LAYOUT:
        return t05_feature_names("X1")
    if layout == CANDIDATE_LAYOUT:
        return t05_feature_names("X1") + RETRIEVAL_FEATURE_NAMES
    raise ValueError(f"unknown T06 layout: {layout}")


def layout_feature_count(layout: str) -> int:
    return len(layout_feature_names(layout))


@dataclass(frozen=True)
class PrefixRetrievalIndex:
    """A bounded Fit-only prefix index with target templates by current step."""

    seq_ix: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    normalized_embeddings: np.ndarray
    q_labels: np.ndarray
    q_centroids: np.ndarray
    target_templates: np.ndarray
    target_rows: np.ndarray
    k: int

    @classmethod
    def fit(
        cls,
        seq_ix: Sequence[int],
        embeddings: np.ndarray,
        q_labels: Sequence[int] | np.ndarray,
        target_templates: np.ndarray,
        *,
        target_rows: Sequence[int] | np.ndarray | None = None,
        k: int = K_NEIGHBORS,
    ) -> "PrefixRetrievalIndex":
        identifiers = _ids(seq_ix, name="retrieval index")
        values = np.asarray(embeddings)
        labels = np.asarray(q_labels)
        templates = np.asarray(target_templates)
        if values.dtype != np.float32 or values.shape != (len(identifiers), EMBEDDING_DIMENSIONS):
            raise ValueError("embeddings must be float32 [sequences,224]")
        if not np.isfinite(values).all():
            raise ValueError("embeddings must be finite")
        if labels.shape != (len(identifiers),) or not np.issubdtype(labels.dtype, np.integer):
            raise ValueError("q labels must be an integer vector")
        labels = labels.astype(np.int64, copy=False)
        if np.any((labels < 0) | (labels >= Q_CLASSES)):
            raise ValueError("q labels must be in 0..3")
        if templates.dtype != np.float32 or templates.ndim != 3 or templates.shape[2] != 2:
            raise ValueError("target templates must be float32 [sequences,rows,2]")
        if templates.shape[1] < PREFIX_ROWS + 1:
            raise ValueError("target templates must include a scored row after the prefix")
        rows = (
            np.arange(len(identifiers), dtype=np.int64)
            if target_rows is None
            else np.asarray(target_rows, dtype=np.int64)
        )
        if rows.shape != (len(identifiers),) or np.any(rows < 0) or np.any(rows >= len(templates)):
            raise ValueError("target template rows do not bind the retrieval IDs")
        for row in rows:
            if not np.isfinite(templates[int(row), PREFIX_ROWS:]).all():
                raise ValueError("scored target-template rows must be finite")
        if type(k) is not int or not 1 <= k <= len(identifiers):
            raise ValueError("k must fit the retrieval index")

        values64 = values.astype(np.float64)
        mean = values64.mean(axis=0)
        scale = values64.std(axis=0, ddof=0)
        scale = np.where(scale < NORMALIZATION_FLOOR, 1.0, scale)
        normalized = np.clip((values64 - mean) / scale, -NORMALIZATION_CLIP, NORMALIZATION_CLIP)
        centroids = np.empty((Q_CLASSES, EMBEDDING_DIMENSIONS), dtype=np.float64)
        for label in range(Q_CLASSES):
            selected = labels == label
            if not selected.any():
                raise ValueError("every q class must be present in each fold-train index")
            centroids[label] = normalized[selected].mean(axis=0)
        return cls(
            seq_ix=np.asarray(identifiers, dtype=np.int64),
            mean=mean,
            scale=scale,
            normalized_embeddings=normalized,
            q_labels=labels,
            q_centroids=centroids,
            target_templates=templates,
            target_rows=rows,
            k=k,
        )

    def _neighbors(self, embedding: np.ndarray, query_seq_ix: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if type(query_seq_ix) is not int:
            raise ValueError("query seq_ix must be an integer key")
        if np.any(self.seq_ix == query_seq_ix):
            raise ValueError("query sequence is present in its retrieval index")
        query = np.asarray(embedding)
        if query.dtype != np.float32 or query.shape != (EMBEDDING_DIMENSIONS,):
            raise ValueError("query embedding must be float32 [224]")
        if not np.isfinite(query).all():
            raise ValueError("query embedding must be finite")
        normalized = np.clip(
            (query.astype(np.float64) - self.mean) / self.scale,
            -NORMALIZATION_CLIP,
            NORMALIZATION_CLIP,
        )
        distances = np.sqrt(np.mean((self.normalized_embeddings - normalized) ** 2, axis=1))
        # Stable source-membership order resolves exact distance ties.  The
        # numeric seq_ix value is never used to rank, scale or featurize a query.
        order = np.argsort(distances, kind="stable")
        neighbors = order[: self.k]
        selected_distances = distances[neighbors]
        inverse = 1.0 / (selected_distances + DISTANCE_EPSILON)
        weights = inverse / inverse.sum()
        if not (np.isfinite(selected_distances).all() and np.isfinite(weights).all()):
            raise ValueError("nonfinite retrieval distance or weight")
        return neighbors, selected_distances, weights

    def transform_sequence(self, raw: np.ndarray, *, query_seq_ix: int) -> np.ndarray:
        """Emit retrieval features; rows 0..98 remain zero by contract."""
        values = np.asarray(raw)
        if values.dtype != np.float32 or values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError("raw sequence must be float32 [rows,112]")
        if len(values) != self.target_templates.shape[1] or not np.isfinite(values).all():
            raise ValueError("query and target-template sequence lengths must match and be finite")
        embedding = prefix_embedding(values)
        neighbors, distances, weights = self._neighbors(embedding, query_seq_ix)
        normalized = np.clip(
            (embedding.astype(np.float64) - self.mean) / self.scale,
            -NORMALIZATION_CLIP,
            NORMALIZATION_CLIP,
        )
        posterior = np.bincount(
            self.q_labels[neighbors], weights=weights, minlength=Q_CLASSES
        ).astype(np.float64)
        centroid_distances = np.sqrt(np.mean((self.q_centroids - normalized) ** 2, axis=1))
        template_rows = self.target_rows[neighbors]
        templates = self.target_templates[template_rows, PREFIX_ROWS:].astype(np.float64, copy=False)
        target_mean = np.tensordot(weights, templates, axes=(0, 0))
        target_variance = np.tensordot(
            weights, (templates - target_mean[None, :, :]) ** 2, axes=(0, 0)
        )
        target_std = np.sqrt(np.maximum(target_variance, 0.0))

        output = np.zeros((len(values), RETRIEVAL_DIMENSIONS), dtype=np.float32)
        static = np.concatenate(
            (
                np.asarray([distances[0], distances.mean(), distances[-1]]),
                posterior,
                centroid_distances,
            )
        ).astype(np.float32)
        output[PREFIX_ROWS:, : len(static)] = static
        output[PREFIX_ROWS:, -4:-2] = target_mean.astype(np.float32)
        output[PREFIX_ROWS:, -2:] = target_std.astype(np.float32)
        if not np.isfinite(output).all():
            raise ValueError("nonfinite retrieval feature")
        return output

    def payload_bytes(self) -> int:
        arrays = (
            self.seq_ix,
            self.mean,
            self.scale,
            self.normalized_embeddings,
            self.q_labels,
            self.q_centroids,
            self.target_rows,
        )
        return int(sum(array.nbytes for array in arrays))


def transform_with_retrieval(
    raw: np.ndarray,
    index: PrefixRetrievalIndex,
    *,
    query_seq_ix: int,
) -> np.ndarray:
    """Concatenate the exact X1 control and the single retrieval block."""
    x1 = transform_t05_sequence(raw, "X1")
    retrieval = index.transform_sequence(raw, query_seq_ix=query_seq_ix)
    result = np.ascontiguousarray(np.column_stack((x1, retrieval)), dtype=np.float32)
    if result.shape != (len(raw), layout_feature_count(CANDIDATE_LAYOUT)):
        raise ValueError("invalid T06 candidate feature matrix")
    return result


def cross_fitted_retrieval_features(
    seq_ix: Sequence[int],
    raw_sequences: np.ndarray,
    target_templates: np.ndarray,
    q_labels: Sequence[int] | np.ndarray,
    folds: Sequence[Sequence[int]],
    *,
    k: int = K_NEIGHBORS,
) -> np.ndarray:
    """Synthetic/reference cross-fit path used to prove fold exclusion."""
    identifiers = _ids(seq_ix, name="cross-fit")
    raw = np.asarray(raw_sequences)
    targets = np.asarray(target_templates)
    labels = np.asarray(q_labels)
    if raw.dtype != np.float32 or raw.shape[:1] != (len(identifiers),) or raw.ndim != 3:
        raise ValueError("cross-fit raw input must be float32 [sequences,rows,features]")
    if raw.shape[2] != len(FEATURE_NAMES) or not np.isfinite(raw).all():
        raise ValueError("cross-fit raw features must be finite raw112")
    if targets.dtype != np.float32 or targets.shape != (len(identifiers), raw.shape[1], 2):
        raise ValueError("cross-fit targets must match raw sequences")
    if labels.shape != (len(identifiers),):
        raise ValueError("cross-fit q labels must match sequences")
    fold_lists = [_ids(values, name=f"fold {number}") for number, values in enumerate(folds)]
    flattened = [value for fold in fold_lists for value in fold]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(identifiers):
        raise ValueError("folds must partition the exact sequence membership")
    positions = {value: index for index, value in enumerate(identifiers)}
    embeddings = np.stack([prefix_embedding(values) for values in raw])
    output = np.empty((len(identifiers), raw.shape[1], RETRIEVAL_DIMENSIONS), dtype=np.float32)
    all_positions = np.arange(len(identifiers), dtype=np.int64)
    for held in fold_lists:
        held_positions = np.asarray([positions[value] for value in held], dtype=np.int64)
        held_set = set(map(int, held_positions))
        train_positions = np.asarray(
            [position for position in all_positions if int(position) not in held_set], dtype=np.int64
        )
        index = PrefixRetrievalIndex.fit(
            [identifiers[position] for position in train_positions],
            embeddings[train_positions],
            labels[train_positions],
            targets,
            target_rows=train_positions,
            k=k,
        )
        for position in held_positions:
            output[position] = index.transform_sequence(
                raw[position], query_seq_ix=identifiers[int(position)]
            )
    return output


def resource_projection(
    layout: str,
    *,
    fit_sequences: int = 512,
    tune_sequences: int = 128,
    scored_rows_per_sequence: int = SEQUENCE_LENGTH - WARMUP_STEPS,
) -> dict:
    if layout not in LAYOUTS:
        raise ValueError(f"unknown T06 layout: {layout}")
    if any(type(value) is not int or value <= 0 for value in (
        fit_sequences, tune_sequences, scored_rows_per_sequence
    )):
        raise ValueError("resource counts must be positive integers")
    width = layout_feature_count(layout)
    rows = (fit_sequences + tune_sequences) * scored_rows_per_sequence
    spool = rows * width * np.dtype(np.float32).itemsize
    binned = int(np.ceil(rows * width * 1.35))
    target_cache = (
        fit_sequences * SEQUENCE_LENGTH * 2 * np.dtype(np.float32).itemsize
        if layout == CANDIDATE_LAYOUT
        else 0
    )
    peak = binned + target_cache + 512 * 1024**2
    return {
        "layout": layout,
        "features": width,
        "fit_sequences": fit_sequences,
        "tune_sequences": tune_sequences,
        "scored_rows_per_sequence": scored_rows_per_sequence,
        "scratch_spool_bytes": spool,
        "estimated_binned_ram_upper_bytes": binned,
        "target_template_cache_bytes": target_cache,
        "estimated_peak_ram_upper_bytes": peak,
        "gpu_or_vram": 0,
        "assumptions": {
            "spool": "Fit512+Tune128 float32 scored rows; one layout at a time",
            "bins": "max_bin<=63, one-byte bins plus 35% metadata",
            "ram_margin": "512 MiB above bins and target-template cache",
        },
    }


def build_split_document(root: str | Path = ROOT) -> dict:
    """Freeze exact wave2 Fit/Tune/Compare plus four Fit-only folds."""
    root = Path(root).resolve()
    source_path = root / SOURCE_SPLIT.relative_to(ROOT)
    labels_path = root / SCALE_LABELS.relative_to(ROOT)
    u512_path = root / U512_BINDING.relative_to(ROOT)
    source, label_document, u512 = map(_read_json, (source_path, labels_path, u512_path))
    if canonical_hash(label_document["labels"]) != label_document["labels_sha256"]:
        raise ValueError("T06 scale-label payload SHA differs")
    source_payload = {key: value for key, value in source.items() if key != "payload_sha256"}
    if canonical_hash(source_payload) != source.get("payload_sha256"):
        raise ValueError("T06 source split payload SHA differs")
    roles = ("fit", "tune", "compare")
    memberships = {role: _ids(source["memberships"][role], name=role) for role in roles}
    flattened = [value for role in roles for value in memberships[role]]
    if len(flattened) != len(set(flattened)):
        raise ValueError("T06 Fit/Tune/Compare memberships overlap")
    labels: Mapping[str, int] = label_document["labels"]
    if any(str(value) not in labels for value in flattened):
        raise ValueError("T06 membership lacks a q label")
    folds = stratified_whole_sequence_folds(memberships["fit"], labels, folds=4, seed=SEED)
    ordered_u512 = _ids(u512["ordered_seq_ix"], name="U512")
    if canonical_hash(ordered_u512) != u512.get("membership_sha256"):
        raise ValueError("T06 exact U512 membership SHA differs")
    overlap = {
        role: len(set(values) & set(ordered_u512)) for role, values in memberships.items()
    }
    if any(overlap.values()):
        raise ValueError("T06 membership overlaps exact U512")
    q_distribution = {
        role: [sum(labels[str(value)] == label for value in values) for label in range(Q_CLASSES)]
        for role, values in memberships.items()
    }
    fold_q_distribution = [
        [sum(labels[str(value)] == label for value in values) for label in range(Q_CLASSES)]
        for values in folds
    ]
    payload = {
        "schema": "alpha_connectome_t06_split_v1",
        "status": "frozen",
        "run_permission": False,
        "adoption": (
            "Exact ordered fit/tune/compare roles from frozen research_wave2_split; "
            "confirm excluded; no membership reselection."
        ),
        "source_manifest": source_path.relative_to(root).as_posix(),
        "source_manifest_sha256": file_hash(source_path),
        "source_roles": list(roles),
        "ordered_membership_sha256": canonical_hash(memberships),
        "membership_counts": {role: len(values) for role, values in memberships.items()},
        "whole_sequences_only": True,
        "roles_disjoint": True,
        "seed": SEED,
        "fit_folds": {str(number): values for number, values in enumerate(folds)},
        "fit_folds_sha256": canonical_hash(folds),
        "fold_algorithm": (
            "research_q_gate_v2.stratified_whole_sequence_folds; seed17; exact q labels; "
            "whole-sequence partition"
        ),
        "fold_counts": [len(values) for values in folds],
        "q_distribution": q_distribution,
        "fold_q_distribution": fold_q_distribution,
        "q_labels": {
            "path": labels_path.relative_to(root).as_posix(),
            "file_sha256": file_hash(labels_path),
            "labels_sha256": label_document["labels_sha256"],
            "source_footer_sha256": label_document["source_footer_sha256"],
            "coverage": len(labels),
        },
        "comparison": {
            "path": u512_path.relative_to(root).as_posix(),
            "file_sha256": file_hash(u512_path),
            "membership_sha256": u512["membership_sha256"],
            "ordered_membership_recount_sha256": canonical_hash(ordered_u512),
            "overlap": overlap,
            "role": "closed; T06 does not score U512",
        },
        "excluded_source_roles": ["confirm"],
        "external_data_read": False,
        "artifact_read_scope": [labels_path.relative_to(root).as_posix()],
    }
    payload["payload_sha256"] = canonical_hash(payload)
    return payload


def validate_split_document(document: Mapping, root: str | Path = ROOT) -> dict:
    root = Path(root).resolve()
    expected = build_split_document(root)
    if document != expected:
        raise ValueError("T06 split differs from the exact deterministic freeze")
    return {
        "counts": document["membership_counts"],
        "fold_counts": document["fold_counts"],
        "q_distribution": document["q_distribution"],
        "fold_q_distribution": document["fold_q_distribution"],
        "u512_overlap": document["comparison"]["overlap"],
        "fit_folds_sha256": document["fit_folds_sha256"],
    }


def validate_candidate(root: str | Path = ROOT) -> dict:
    """Static candidate validation; never opens the external Parquet dataset."""
    root = Path(root).resolve()
    config_path = root / DEFAULT_CONFIG.relative_to(ROOT)
    split_path = root / DEFAULT_SPLIT.relative_to(ROOT)
    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    split = _read_json(split_path)
    split_summary = validate_split_document(split, root)
    control_path = root / config["comparison"]["control_artifact"]
    a18_path = root / config["comparison"]["a18_observed_artifact"]
    control, a18 = _read_json(control_path), _read_json(a18_path)
    comparison = config["comparison"]
    bound_paths = {
        "membership_config": "membership_config_sha256",
        "control_result": "control_result_sha256",
        "control_leader": "control_leader_sha256",
        "control_recipe_freeze": "control_recipe_freeze_sha256",
    }
    for path_key, hash_key in bound_paths.items():
        path = root / comparison[path_key]
        if file_hash(path) != comparison[hash_key]:
            raise ValueError(f"T06 comparison binding changed: {path_key}")
    scorer_path = root / comparison["scorer"].split(":", 1)[0]
    if file_hash(scorer_path) != comparison["scorer_sha256"]:
        raise ValueError("T06 scorer binding changed")
    if file_hash(control_path) != comparison["control_artifact_sha256"]:
        raise ValueError("T06 A16 control artifact changed")
    if file_hash(a18_path) != comparison["a18_observed_artifact_sha256"]:
        raise ValueError("T06 A18 observed artifact changed")
    if control.get("membership_sha256") != comparison["membership_sha256"]:
        raise ValueError("T06 control membership differs")
    if abs(float(control["wp"]) - comparison["control_wp_mean_exact"]) > 1e-15:
        raise ValueError("T06 control metric differs")
    if (
        int(control["rows"]) != comparison["scored_rows"]
        or int(control["sequence_count"]) != 512
    ):
        raise ValueError("T06 control row/sequence count differs")
    control_result = _read_json(root / comparison["control_result"])
    leader = _read_json(root / comparison["control_leader"])
    if (
        control_result.get("metrics", {}).get("membership_sha256")
        != comparison["membership_sha256"]
        or abs(float(control_result["metrics"]["wp"]) - comparison["control_wp_mean_exact"])
        > 1e-15
        or control_result.get("leader_sha256") != comparison["control_leader_sha256"]
        or leader.get("weights") != [0.5400000214576721, 0.47999998927116394]
        or leader.get("frozen_before_u512") is not True
    ):
        raise ValueError("T06 control inference/leader binding differs")
    projections = {layout: resource_projection(layout) for layout in LAYOUTS}
    return {
        "status": "candidate_valid_hold_t00_and_run_permission",
        "experiment_id": config["experiment"]["id"],
        "split": split_summary,
        "layouts": {layout: layout_feature_count(layout) for layout in LAYOUTS},
        "retrieval_features": list(RETRIEVAL_FEATURE_NAMES),
        "control": {
            "id": comparison["control_id"],
            "artifact_sha256": file_hash(control_path),
            "wp_mean_exact": float(control["wp"]),
            "membership_sha256": control["membership_sha256"],
            "scorer_sha256": comparison["scorer_sha256"],
            "leader_sha256": comparison["control_leader_sha256"],
            "result_sha256": comparison["control_result_sha256"],
            "inference": comparison["control_inference"],
            "mask": comparison["mask"],
            "metric_dtype": comparison["metric_dtype"],
            "clipping": comparison["clipping"],
        },
        "a18_observed": {
            "artifact_sha256": file_hash(a18_path),
            "wp_mean_exact": float(a18["wp"]),
            "is_current_control": False,
        },
        "comparison_lineage": comparison["lineage_status"],
        "resource_projections": projections,
        "external_data_read": False,
        "fit_started": False,
        "meta_prediction_started": False,
        "u512_opened": False,
        "conditional_u512": {
            "recipe_enabled": config["conditional_u512"]["enabled_by_recipe"],
            "gate_required": True,
            "single_transaction": True,
            "post_u512_tuning": False,
            "common_table_claim_allowed": comparison["common_table_claim_allowed"],
        },
        "blockers": [
            "T00 must resolve the A18/A16 atomic control rebase before T06 can claim a comparable U512 result",
            "authorized execution requires the current revision freeze, PASS leakage review and authorization bound to that exact freeze",
            "U512 remains closed until a positive frozen Compare256 gate and a second source-bound transaction freeze",
        ],
    }

"""Frozen A16 pair blend of saved A14-ENS and A11L-LIN predictions."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import tomllib

import numpy as np

from .data import SEQUENCE_LENGTH
from .metric import GlobalWeightedPearson
from .research import (MOMENT_NAMES, canonical_hash, file_hash, paired_comparison,
                       utc_now, write_json)
from .research_residual_ensemble import (GridStats, _merge, _metric_from_sequence_moments,
                                         _moments, _score_selected, _select_grid, _take,
                                         convex_prediction)


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiment_a16_pair_blend_v1.toml"
FREEZE = ROOT / "configs/experiment_a16_pair_blend_v1.r2.freeze.json"
PREFLIGHT = ROOT / "configs/experiment_a16_pair_blend_v1.r2.preflight.json"
AUTHORIZATION = ROOT / "configs/experiment_a16_pair_blend_v1.r2.authorization.json"
RESOURCE_POLICY = ROOT / "configs/experiment_residual_ensemble_resources_v1.json"
OUTPUT = ROOT / "artifacts/runs/residual_ensemble_a14r12_20261104/pair_a11l_a16"
DOC = ROOT / "docs/model_results.md"

SCALE_RUN = ROOT / "artifacts/runs/global_scale_specialists_residual_20261101"
A10C = ROOT / "artifacts/runs/residual_catboost_a10c_20261102/oof/A10C.npy"
A10L = ROOT / "artifacts/runs/residual_lgb_a10l_20261102_r2/oof/A10L.npy"
LIN = SCALE_RUN / "base_meta/oof/LIN.npy"
A11_META = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/oof/full/LIN.npy"
A11_META_MANIFEST = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/meta_predictions/full/manifest.json"
A11_META_RESULT = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/oof/full/result.json"
A14_LEADERS = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/meta_selection/leaders.json"
A14_U512 = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/predictions.npy"
A14_U512_METRICS = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104/u512/BLEND-RAW/metrics.json"
A11_U512 = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-LIN/predictions.npy"
A11_U512_METRICS = ROOT / "artifacts/runs/lgb_specialists_a11l_a12l_20261103/A11L/benchmark/variants/A11L-LIN/metrics.json"
U512_CONFIG = ROOT / "configs/universal_compare_u512.json"
READER_AUTHORIZATION = ROOT / "configs/experiment_lgb_specialists_v1.r16.authorization.json"
WEIGHTS = np.asarray([i / 100 for i in range(101)], dtype=np.float32)
EXPECTED_A14_META_SHA = "36be03195eb0a2cc5b766fe1b1c614c705b7c3fea2184b05a344e15db49b7d55"
EXPECTED_CONTROL = {"wp_t0": 0.4162536735675669, "wp_t1": 0.42771287112470613,
                    "wp": 0.42198327234613653}


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _config() -> dict:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8-sig"))


def _digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def pair_prediction(a14: np.ndarray, a11: np.ndarray, weights) -> np.ndarray:
    """Exact frozen target-wise float32 convex blend."""
    left, right = np.asarray(a14), np.asarray(a11)
    weight = np.asarray(weights, dtype=np.float32)
    if (left.dtype != np.float32 or right.dtype != np.float32 or left.shape != right.shape
            or left.ndim != 2 or left.shape[1] != 2 or weight.shape != (2,)
            or np.any((weight < 0) | (weight > 1))
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("invalid A16 pair inputs")
    left = np.clip(left, -2, 2).astype(np.float32, copy=False)
    right = np.clip(right, -2, 2).astype(np.float32, copy=False)
    result = (np.float32(1.0) - weight) * left + weight * right
    return np.clip(result.astype(np.float32, copy=False), -2, 2).astype(np.float32, copy=False)


def _grid(left: np.ndarray, right: np.ndarray, target: int) -> np.ndarray:
    a = np.clip(np.asarray(left[:, target], np.float32), -2, 2)
    b = np.clip(np.asarray(right[:, target], np.float32), -2, 2)
    values = ((np.float32(1.0) - WEIGHTS[None, :]) * a[:, None]
              + WEIGHTS[None, :] * b[:, None])
    return np.clip(values.astype(np.float32, copy=False), -2, 2)


def _source_paths() -> dict[str, Path]:
    return {
        "config": CONFIG,
        "implementation": Path(__file__),
        "cli": ROOT / "scripts/prepare_a16_pair_blend.py",
        "tests": ROOT / "tests/test_research_a16_pair_blend.py",
        "resource_policy": RESOURCE_POLICY,
        "resource_runtime": ROOT / "src/alpha_connectome/research_residual_ensemble_resources.py",
        "resource_bridge_runtime": ROOT / "src/alpha_connectome/research_catboost_resources.py",
        "parallel_runtime": ROOT / "src/alpha_connectome/research_parallel.py",
        "data_contract": ROOT / "docs/data_contract.md",
        "metric": ROOT / "src/alpha_connectome/metric.py",
        "split": SCALE_RUN / "split.json",
        "folds": SCALE_RUN / "folds.json",
        "a14_leaders": A14_LEADERS,
        "a14_meta_a10c": A10C,
        "a14_meta_a10l": A10L,
        "a14_meta_lin": LIN,
        "a11_meta": A11_META,
        "a11_meta_manifest": A11_META_MANIFEST,
        "a11_meta_result": A11_META_RESULT,
        "u512_config": U512_CONFIG,
        "a14_u512_metrics": A14_U512_METRICS,
        "a11_u512_metrics": A11_U512_METRICS,
        "reader_authorization": READER_AUTHORIZATION,
        "reader_runtime": ROOT / "src/alpha_connectome/research_scale_compare.py",
        "a14_runtime": ROOT / "src/alpha_connectome/research_residual_ensemble.py",
    }


def _bindings() -> dict:
    result = {name: {"path": path.relative_to(ROOT).as_posix(), "sha256": file_hash(path),
                     "bytes": path.stat().st_size} for name, path in _source_paths().items()}
    for name, path, metrics_path in (
            ("a14_u512_predictions", A14_U512, A14_U512_METRICS),
            ("a11_u512_predictions", A11_U512, A11_U512_METRICS)):
        metrics = _json(metrics_path)
        result[name] = {"path": path.relative_to(ROOT).as_posix(),
                        "expected_sha256": metrics["predictions_sha256"],
                        "expected_bytes": 512 * SEQUENCE_LENGTH * 2 * 4 + 128,
                        "verification": "deferred_until_after_meta_leader_freeze"}
    return result


def recipe_contract() -> dict:
    return {
        "schema": "a16_pair_blend_recipe_v1",
        "sources": ["A14-ENS: BLEND-RAW", "A11L-LIN"],
        "formula": "clip(float32((1-w_k)*clip(A14_k)+w_k*clip(A11L-LIN_k)),-2,2)",
        "weight_grid": [float(x) for x in WEIGHTS],
        "tie_break": "ascending grid; exact tie chooses smaller A11L weight",
        "selection": {"membership": "exact ordered Meta2048", "outer_folds": 4,
                      "per_fold": "select other three folds, score held fold",
                      "final": "select full ordered Meta2048"},
        "replay": "exact float32 final weights on Meta before U512 leader freeze",
        "u512": "one frozen leader, exact ordered U512, no post-U512 refinement",
        "metric": "canonical pooled Global WP; need_prediction; float32 clip[-2,2]; abs(clipped target)",
        "limitation": "exploratory: upstream A14 weights were selected on full Meta2048",
    }


def inspect_sources() -> dict:
    split, folds, u512 = _json(SCALE_RUN / "split.json"), _json(SCALE_RUN / "folds.json"), _json(U512_CONFIG)
    meta = split["memberships"]["meta"]
    fold_values = folds["folds"] if isinstance(folds["folds"], list) else [folds["folds"][str(i)] for i in range(4)]
    manifest, a11_result, leaders = _json(A11_META_MANIFEST), _json(A11_META_RESULT), _json(A14_LEADERS)
    reader_authorization = _json(READER_AUTHORIZATION)
    leader = next((x for x in leaders["leaders"] if x["family"] == "BLEND-RAW"), None)
    expected_weights = np.asarray([[0, .7, .3], [.1, .6, .3]], np.float32)
    if (len(meta) != 2048 or manifest.get("seq_ix") != meta or a11_result.get("seq_ix") != meta
            or len(fold_values) != 4 or any(len(x) != 512 for x in fold_values)
            or set(sum(fold_values, [])) != set(meta)
            or canonical_hash(fold_values) != "30def6815be923654a24c4ce70a13eec61a8c68c29e7b39f31ba93793aaff82c"):
        raise ValueError("Meta membership/folds changed")
    if (leader is None or leader.get("meta_predictions_sha256") != EXPECTED_A14_META_SHA
            or not np.array_equal(np.asarray(leader["coefficients"]["weights"], np.float32), expected_weights)
            or abs(leader["meta_full"]["wp"] - 0.4317696654701161) > 1e-15):
        raise ValueError("A14 leader binding changed")
    expected_meta = (2048, SEQUENCE_LENGTH, 2)
    for path in (A10C, A10L, LIN, A11_META):
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if value.shape != expected_meta or value.dtype != np.float32:
                raise ValueError(f"invalid Meta source: {path}")
        finally:
            value._mmap.close()
    if (u512.get("membership_sha256") != "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
            or len(u512["ordered_seq_ix"]) != 512 or set(meta) & set(u512["ordered_seq_ix"])
            or u512.get("scored_rows") != 10_189_312):
        raise ValueError("U512 comparison binding changed")
    if (not reader_authorization.get("data_access_permission")
            or reader_authorization.get("base_meta_membership_sha256")
            != "22fd7975dd1c1d35f8b24b3055b2726872d9d3052138bba90ffbbe0e1e0d6d3a"
            or reader_authorization.get("comparison_membership_sha256") != u512["membership_sha256"]
            or not isinstance(reader_authorization.get("source_binding"), dict)):
        raise ValueError("ExactReader authorization binding changed")
    a14_metrics, a11_metrics = _json(A14_U512_METRICS), _json(A11_U512_METRICS)
    if (any(abs(a14_metrics[k] - EXPECTED_CONTROL[k]) > 1e-15 for k in EXPECTED_CONTROL)
            or a14_metrics.get("membership_sha256") != u512["membership_sha256"]
            or a11_metrics.get("membership_sha256") != u512["membership_sha256"]):
        raise ValueError("U512 source/control metrics changed")
    return {"meta": meta, "folds": fold_values, "u512": u512["ordered_seq_ix"],
            "meta_membership_sha256": canonical_hash(meta),
            "folds_sha256": canonical_hash(fold_values),
            "u512_membership_sha256": canonical_hash(u512["ordered_seq_ix"]),
            "bindings": _bindings(), "recipe": recipe_contract()}


def freeze() -> dict:
    inspected = inspect_sources()
    value = {"schema": "a16_pair_blend_freeze_v2", "status": "frozen",
             "task_spec": _config()["task_spec"], "recipe": inspected["recipe"],
             "recipe_sha256": _digest(inspected["recipe"]),
             "source_bindings": inspected["bindings"],
             "meta_membership_sha256": inspected["meta_membership_sha256"],
             "folds_sha256": inspected["folds_sha256"],
             "comparison_binding": {"membership_sha256": inspected["u512_membership_sha256"],
                                    "control": "A14-ENS: BLEND-RAW", **EXPECTED_CONTROL,
                                    "mask": "need_prediction", "scorer": "src/alpha_connectome/metric.py",
                                    "development_reused": True},
             "permissions": _config()["permissions"], "created_utc": utc_now()}
    if FREEZE.is_file():
        existing = _json(FREEZE)
        stable = {k: v for k, v in existing.items() if k != "created_utc"}
        current = {k: v for k, v in value.items() if k != "created_utc"}
        if stable != current:
            raise ValueError("existing A16 freeze differs")
        return {"status": "frozen", "freeze_sha256": file_hash(FREEZE)}
    write_json(FREEZE, value, exclusive=True)
    return {"status": "frozen", "freeze_sha256": file_hash(FREEZE)}


def _a02_absence_allowed(directory: Path) -> bool:
    from .research_parallel import WorkerBusy
    state = directory.joinpath("state.json").is_file()
    journal = directory.joinpath("accounting.jsonl").is_file()
    if state != journal:
        raise WorkerBusy("partial finetune_a02 authoritative state")
    return not state


def _pool():
    from .research_catboost_resources import CatboostCpuPool
    from .research_parallel import WorkerBusy
    from .research_residual_ensemble_resources import ResidualEnsembleCpuPool

    class A16ResidualEnsembleCpuPool(ResidualEnsembleCpuPool):
        """Narrow parity adapter for the canonical inactive-A02 registry state."""
        def _foreign(self):
            a02_directory = self.inputs["a02_registry"]
            if not _a02_absence_allowed(a02_directory):
                return super()._foreign()
            for name, directory in self.inputs.items():
                if name != "a02_registry" and (not directory.joinpath("accounting.jsonl").is_file()
                                                or not directory.joinpath("state.json").is_file()):
                    raise WorkerBusy(f"authoritative coordination state unavailable: {directory.name}")
            bridge = CatboostCpuPool(self.root / "configs/experiment_catboost_resources_v1.json",
                                     snapshot=self.snapshot)
            v1, v2, a02 = bridge._external()
            if a02 != {"active": None, "lane": None}:
                raise ValueError("canonical absent A02 registry was not inactive")
            catboost = bridge._state()
            reservations = []
            for state in (v1, v2):
                reservations.extend((int(value.get("cpu_threads", 0)), int(value.get("ram_limit", 0)))
                                    for value in state.get("leases", {}).values() if not value.get("closed"))
            value = catboost.get("lease")
            if value and not value.get("closed"):
                reservations.append((int(value.get("cpu_threads", 8)), 38 * 1024**3))
            return reservations

    return A16ResidualEnsembleCpuPool(RESOURCE_POLICY)


def preflight() -> dict:
    freeze()
    result = {"schema": "a16_pair_blend_preflight_v2", "freeze_sha256": file_hash(FREEZE),
              **_pool().preflight(), "created_utc": utc_now()}
    if PREFLIGHT.is_file():
        existing = _json(PREFLIGHT)
        if existing.get("status") != "admissible" or existing.get("freeze_sha256") != file_hash(FREEZE):
            raise ValueError("invalid existing A16 preflight")
        return existing
    write_json(PREFLIGHT, result, exclusive=True)
    return result


def authorize() -> dict:
    preflight()
    value = {"schema": "a16_pair_blend_authorization_v2", "status": "authorized",
             "user_command": _config()["experiment"]["user_command"],
             "freeze_sha256": file_hash(FREEZE), "preflight_sha256": file_hash(PREFLIGHT),
             "scope": _config()["permissions"], "created_utc": utc_now()}
    if AUTHORIZATION.is_file():
        existing = _json(AUTHORIZATION)
        if any(existing.get(k) != value[k] for k in ("schema", "status", "user_command", "freeze_sha256", "preflight_sha256", "scope")):
            raise ValueError("existing A16 authorization differs")
        return existing
    write_json(AUTHORIZATION, value, exclusive=True)
    return value


def _verify_ready() -> dict:
    inspected = inspect_sources()
    freeze_value, preflight_value, auth = _json(FREEZE), _json(PREFLIGHT), _json(AUTHORIZATION)
    if (freeze_value.get("status") != "frozen" or freeze_value.get("source_bindings") != inspected["bindings"]
            or preflight_value.get("status") != "admissible" or preflight_value.get("freeze_sha256") != file_hash(FREEZE)
            or auth.get("status") != "authorized" or auth.get("freeze_sha256") != file_hash(FREEZE)
            or auth.get("preflight_sha256") != file_hash(PREFLIGHT)):
        raise PermissionError("exact A16 freeze/preflight/authorization required")
    return inspected


def _start_evidence(inspected: dict) -> None:
    if not OUTPUT.exists():
        OUTPUT.mkdir(parents=True, exist_ok=False)
        write_json(OUTPUT / "protocol.json", {
            "schema": "a16_pair_blend_evidence_v1", "status": "running",
            "freeze_sha256": file_hash(FREEZE), "authorization_sha256": file_hash(AUTHORIZATION),
            "recipe_sha256": _digest(recipe_contract()),
            "meta_membership_sha256": inspected["meta_membership_sha256"],
            "folds_sha256": inspected["folds_sha256"],
            "comparison_binding": _json(FREEZE)["comparison_binding"], "created_utc": utc_now()}, exclusive=True)
        (OUTPUT / "ledger.jsonl").write_text("", encoding="utf-8")


def _ledger(event: str, **details) -> None:
    record = {"event": event, "created_utc": utc_now(), **details}
    with (OUTPUT / "ledger.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


def _reader_protocol(inspected: dict, *, include_u512: bool) -> dict:
    authorization = _json(READER_AUTHORIZATION)
    expected = inspected["u512"] if include_u512 else []
    if (authorization.get("comparison_membership_sha256")
            != inspected["u512_membership_sha256"]
            or not authorization.get("data_access_permission")):
        raise ValueError("ExactReader authorization changed")
    return {"source_binding": authorization["source_binding"],
            "evaluation": {"seq_ix": expected}}


def _reader(inspected: dict, *, include_u512: bool):
    from .research_scale_compare import ExactReader
    protocol = _reader_protocol(inspected, include_u512=include_u512)
    expected = inspected["u512"] if include_u512 else []
    if protocol.get("evaluation", {}).get("seq_ix") != expected:
        raise ValueError("ExactReader evaluation membership differs")
    return ExactReader(protocol, inspected["meta"])


def _verify_deferred_u512() -> None:
    bindings = _json(FREEZE)["source_bindings"]
    for name in ("a14_u512_predictions", "a11_u512_predictions"):
        binding = bindings[name]; path = ROOT / binding["path"]
        if (not path.is_file() or path.stat().st_size != binding["expected_bytes"]
                or file_hash(path) != binding["expected_sha256"]):
            raise ValueError(f"deferred U512 source changed: {name}")
        value = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            if value.shape != (512, SEQUENCE_LENGTH, 2) or value.dtype != np.float32:
                raise ValueError(f"invalid deferred U512 array: {name}")
        finally:
            value._mmap.close()


def _a14_row(arrays: tuple[np.ndarray, np.ndarray, np.ndarray], row: int, weights: np.ndarray) -> np.ndarray:
    return convex_prediction([np.asarray(x[row]) for x in arrays], weights)


def run_meta() -> dict:
    with _pool().acquire("residual_ensemble", "meta_selection") as lease:
        inspected = _verify_ready(); _start_evidence(inspected)
        complete = OUTPUT / "meta/complete.json"
        if complete.is_file(): return _json(complete)
        output = OUTPUT / "meta"; output.mkdir(exist_ok=True)
        leaders = _json(A14_LEADERS)
        a14_leader = next(x for x in leaders["leaders"] if x["family"] == "BLEND-RAW")
        a14_weights = np.asarray(a14_leader["coefficients"]["weights"], np.float32)
        a14_sources = tuple(np.load(path, mmap_mode="r", allow_pickle=False) for path in (A10C, A10L, LIN))
        a11 = np.load(A11_META, mmap_mode="r", allow_pickle=False)
        index = {seq: row for row, seq in enumerate(inspected["meta"])}
        fold_stats = [[None] * 4 for _ in range(2)]
        started = time.monotonic(); reader = _reader(inspected, include_u512=False)
        try:
            _ledger("stage_started", stage="meta_selection", host=lease.health_snapshot())
            for fold, held in enumerate(inspected["folds"]):
                stats = [GridStats(len(WEIGHTS)), GridStats(len(WEIGHTS))]
                for seq in held:
                    row = index[seq]
                    with lease.unit():
                        _, target, mask = reader(seq)
                        a14 = _a14_row(a14_sources, row, a14_weights)
                        for k in (0, 1): stats[k].update(target[:, k], _grid(a14, a11[row], k), mask)
                for k in (0, 1): fold_stats[k][fold] = stats[k]
                _ledger("meta_fold_complete", fold=fold, health=lease.health_snapshot())

            fold_weights, fold_indices = [], [[], []]
            for held in range(4):
                one = []
                for k in (0, 1):
                    train = _merge([fold_stats[k][f] for f in range(4) if f != held])
                    idx, _ = _select_grid(train, WEIGHTS); fold_indices[k].append(idx); one.append(float(WEIGHTS[idx]))
                fold_weights.append({"held_fold": held, "weights": one})
            final_weights, full_scores = [], []
            for k in (0, 1):
                full = _merge(fold_stats[k]); idx, score = _select_grid(full, WEIGHTS)
                final_weights.append(float(WEIGHTS[idx])); full_scores.append(score)
            cross = [_score_selected(fold_stats[k], fold_indices[k]) for k in (0, 1)]
            selection = {"schema": "a16_pair_blend_selection_v1", "status": "selected",
                         "fold_weights": fold_weights, "final_weights": final_weights,
                         "crossfit": {"wp_t0": cross[0], "wp_t1": cross[1], "wp": float(np.mean(cross))},
                         "meta_grid_full": {"wp_t0": full_scores[0], "wp_t1": full_scores[1], "wp": float(np.mean(full_scores))},
                         "exploratory": True, "created_utc": utc_now()}
            prediction_path = output / "predictions.npy"
            predictions = np.lib.format.open_memmap(prediction_path, mode="w+", dtype=np.float32,
                                                     shape=(2048, SEQUENCE_LENGTH, 2))
            moments = np.empty((2048, len(MOMENT_NAMES), 2), np.float64); rows = np.empty(2048, np.int64)
            total = GlobalWeightedPearson(); digest = hashlib.sha256()
            for row, seq in enumerate(inspected["meta"]):
                with lease.unit():
                    _, target, mask = reader(seq)
                    a14 = _a14_row(a14_sources, row, a14_weights)
                    digest.update(memoryview(np.ascontiguousarray(a14)).cast("B"))
                    pred = pair_prediction(a14, a11[row], final_weights); predictions[row] = pred
                    one = GlobalWeightedPearson(); one.update(target, pred, mask); total.update(target, pred, mask)
                    moments[row] = _moments(one); rows[row] = one.rows
            predictions.flush(); del predictions
            if digest.hexdigest() != EXPECTED_A14_META_SHA:
                raise ValueError("A14 Meta replay digest differs")
            selection["a14_meta_predictions_sha256"] = digest.hexdigest()
            np.savez(output / "moments.npz", seq_ix=np.asarray(inspected["meta"], np.int64), moments=moments,
                     rows=rows, names=np.asarray(MOMENT_NAMES))
            replay = {**total.result(), "sequence_count": 2048,
                      "membership_sha256": inspected["meta_membership_sha256"],
                      "predictions_sha256": file_hash(prediction_path),
                      "moments_sha256": file_hash(output / "moments.npz")}
            if any(abs(replay[k] - selection["meta_grid_full"][k]) > 5e-12 for k in ("wp_t0", "wp_t1", "wp")):
                raise ValueError("exact Meta replay differs from selected grid")
            write_json(output / "selection.json", selection, exclusive=True)
            write_json(output / "metrics.json", replay, exclusive=True)
            leader = {"schema": "a16_pair_blend_leader_v1", "status": "frozen",
                      "weights": final_weights, "selection_sha256": file_hash(output / "selection.json"),
                      "meta_metrics_sha256": file_hash(output / "metrics.json"),
                      "meta_predictions_sha256": replay["predictions_sha256"],
                      "frozen_before_u512": True, "created_utc": utc_now()}
            write_json(output / "leader.json", leader, exclusive=True)
            result = {"status": "complete", "selection": selection, "replay": replay,
                      "leader_sha256": file_hash(output / "leader.json"),
                      "resources": lease.check(force=True), "wall_seconds": time.monotonic() - started}
            write_json(complete, result, exclusive=True); _ledger("stage_completed", stage="meta_selection", result_sha256=file_hash(complete))
            return result
        finally:
            reader.close()
            for value in (*a14_sources, a11): value._mmap.close()


def run_u512() -> dict:
    with _pool().acquire("residual_ensemble", "u512") as lease:
        inspected = _verify_ready(); _start_evidence(inspected)
        meta_complete, leader_path = OUTPUT / "meta/complete.json", OUTPUT / "meta/leader.json"
        if not meta_complete.is_file() or not leader_path.is_file(): raise PermissionError("frozen Meta leader required")
        leader = _json(leader_path)
        if not leader.get("frozen_before_u512") or leader.get("selection_sha256") != file_hash(OUTPUT / "meta/selection.json"):
            raise PermissionError("leader freeze changed")
        _verify_deferred_u512()
        complete = OUTPUT / "u512/complete.json"
        if complete.is_file(): return _json(complete)
        output = OUTPUT / "u512"; output.mkdir(exist_ok=True)
        a14, a11 = (np.load(path, mmap_mode="r", allow_pickle=False) for path in (A14_U512, A11_U512))
        reader = _reader(inspected, include_u512=True); started = time.monotonic()
        try:
            _ledger("stage_started", stage="u512", leader_sha256=file_hash(leader_path), host=lease.health_snapshot())
            pred_path = output / "predictions.npy"
            preds = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=(512, SEQUENCE_LENGTH, 2))
            moments = np.empty((512, len(MOMENT_NAMES), 2), np.float64); rows = np.empty(512, np.int64)
            total = GlobalWeightedPearson()
            for row, seq in enumerate(inspected["u512"]):
                with lease.unit():
                    _, target, mask = reader(seq)
                    pred = pair_prediction(a14[row], a11[row], leader["weights"]); preds[row] = pred
                    one = GlobalWeightedPearson(); one.update(target, pred, mask); total.update(target, pred, mask)
                    moments[row] = _moments(one); rows[row] = one.rows
            preds.flush(); del preds
            np.savez(output / "moments.npz", seq_ix=np.asarray(inspected["u512"], np.int64), moments=moments,
                     rows=rows, names=np.asarray(MOMENT_NAMES))
            metrics = {**total.result(), "sequence_count": 512, "membership_sha256": inspected["u512_membership_sha256"],
                       "predictions_sha256": file_hash(pred_path), "moments_sha256": file_hash(output / "moments.npz")}
            write_json(output / "metrics.json", metrics, exclusive=True)
            control_dir = A14_U512_METRICS.parent
            paired = paired_comparison(output, control_dir)
            delta = {k: metrics[k] - EXPECTED_CONTROL[k] for k in ("wp_t0", "wp_t1", "wp")}
            result = {"schema": "a16_pair_blend_u512_v1", "status": "complete", "development_reused": True,
                      "independent_holdout_claim": False, "weights": leader["weights"], "metrics": metrics,
                      "control": {"name": "A14-ENS: BLEND-RAW", **EXPECTED_CONTROL},
                      "delta_to_control": delta, "paired": paired, "leader_sha256": file_hash(leader_path),
                      "resources": lease.check(force=True), "wall_seconds": time.monotonic() - started}
            write_json(output / "result.json", result, exclusive=True)
            write_json(complete, {"status": "complete", "result_sha256": file_hash(output / "result.json"),
                                  "created_utc": utc_now()}, exclusive=True)
            _ledger("stage_completed", stage="u512", result_sha256=file_hash(output / "result.json"))
            return result
        finally:
            reader.close(); a14._mmap.close(); a11._mmap.close()


def _fmt(value: float) -> str:
    return f"{value:.6f}".replace(".", ",").replace("-", "−")


def publish() -> dict:
    inspected = _verify_ready(); _start_evidence(inspected)
    result_path = OUTPUT / "u512/result.json"; complete_path = OUTPUT / "u512/complete.json"
    result, complete = _json(result_path), _json(complete_path)
    if (result.get("status") != "complete" or complete.get("result_sha256") != file_hash(result_path)
            or result["metrics"]["membership_sha256"] != inspected["u512_membership_sha256"]):
        raise PermissionError("complete exact U512 result required")
    metric, delta, weights = result["metrics"], result["delta_to_control"], result["weights"]
    display_delta = round(metric["wp"], 6) - 0.421983
    row = ("| [A16-ENS: A14 + A11L-LIN](../artifacts/runs/residual_ensemble_a14r12_20261104/"
           "pair_a11l_a16/u512/metrics.json) | U512 | "
           f"{_fmt(metric['wp_t0'])} | {_fmt(metric['wp_t1'])} | **{_fmt(metric['wp'])}** | "
           f"**{_fmt(display_delta)}** |  | Сопоставимый development/reused pair-blend; "
           f"Meta-frozen weights `{{\"A11L-LIN\":[{weights[0]},{weights[1]}]}}` |")
    with _pool().document_lock():
        text = DOC.read_text(encoding="utf-8-sig")
        if "A16-ENS: A14 + A11L-LIN" in text:
            existing = next(x for x in text.splitlines() if "A16-ENS: A14 + A11L-LIN" in x)
            if existing != row: raise ValueError("existing A16 docs row differs")
        else:
            lines = text.splitlines(); header = next(i for i, x in enumerate(lines) if x.startswith("| Модель / рецепт"))
            insert = header + 2
            while insert < len(lines) and lines[insert].startswith("|"):
                cell = lines[insert].split("|")[5].strip().replace("**", "").replace(",", ".").replace("−", "-")
                try: current = float(cell)
                except ValueError: break
                if float(metric["wp"]) > current: break
                insert += 1
            lines.insert(insert, row); temporary = DOC.with_suffix(".tmp")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            os.replace(temporary, DOC)
    publication = {"schema": "a16_pair_blend_publication_v1", "status": "complete", "row": row,
                   "docs_sha256": file_hash(DOC), "u512_result_sha256": file_hash(result_path),
                   "created_utc": utc_now()}
    write_json(OUTPUT / "publication.json", publication, exclusive=not (OUTPUT / "publication.json").exists())
    _ledger("publication_complete", docs_sha256=publication["docs_sha256"])
    return publication


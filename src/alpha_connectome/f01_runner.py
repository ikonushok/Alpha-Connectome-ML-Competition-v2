"""Authorized GPU-only fit and Meta runner for F01-A16-TRANSFER.

Importing this module is read-only.  Execution requires a separate authorization
bound to the final recipe file SHA, its payload SHA and the current preflight.
U512 and submission are structurally outside this runner.
"""

from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import time
import tomllib
from typing import Mapping, Sequence

import numpy as np
import torch  # Windows: load Torch DLLs before .data imports PyArrow DLLs.

from .data import SEQUENCE_LENGTH
from .f01_transfer import (
    RECIPE, ROOT, FoldTransferRouter, a14_simplex, a16_grid, inspect_recipe,
)
from .metric import GlobalWeightedPearson
from .research import canonical_hash, file_hash, utc_now, write_json


PREFLIGHT = ROOT / "configs/experiment_f01_a16_transfer_v1.preflight.json"
SPLIT_FREEZE = ROOT / "configs/experiment_f01_a16_alldata_v1.split.freeze.json"
READER_FREEZE = ROOT / "configs/experiment_f01_a16_alldata_v1.reader.freeze.json"
EVIDENCE = ROOT / "artifacts/runs/f01_a16_transfer_20261109"
MODELS = ("G", "E1", "E2", "E3", "E4")


def _json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _local(relative: str | Path) -> Path:
    path = (ROOT / relative).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("binding leaves the repository")
    return path


def _payload_valid(document: Mapping) -> bool:
    return document.get("payload_sha256") == canonical_hash(
        {key: value for key, value in document.items() if key != "payload_sha256"}
    )


def inspect_execution_candidate(*, verify_files: bool = True) -> dict:
    """Inspect all execution inputs without data access or CUDA allocation."""
    summary = inspect_recipe(verify_files=verify_files)
    recipe, split, reader = _json(RECIPE), _json(SPLIT_FREEZE), _json(READER_FREEZE)
    preflight = _json(PREFLIGHT)
    if (not _payload_valid(preflight)
            or preflight.get("recipe", {}).get("sha256") != file_hash(RECIPE)
            or preflight.get("recipe", {}).get("payload_sha256") != recipe["payload_sha256"]):
        raise PermissionError("preflight does not bind the final recipe")
    folds_document = _json(_local(recipe["split"]["meta_folds"]["path"]))
    folds = [list(map(int, folds_document["folds"][str(index)])) for index in range(4)]
    meta = list(map(int, split["memberships"]["meta"]))
    if (any(len(fold) != 512 for fold in folds)
            or len({seq for fold in folds for seq in fold}) != 2048
            or {seq for fold in folds for seq in fold} != set(meta)):
        raise ValueError("frozen Meta folds do not partition Meta2048")

    train_labels_doc = _json(_local(split["scale_labels"]["train_path"]))
    valid_labels_doc = _json(_local(split["scale_labels"]["valid_path"]))
    labels = {
        **{int(key): int(value) for key, value in train_labels_doc["labels"].items()},
        **{int(key): int(value) for key, value in valid_labels_doc["valid_labels"].items()},
    }
    base = list(map(int, split["memberships"]["base"]))
    if any(labels.get(seq) not in range(4) for seq in base):
        raise ValueError("every Base sequence requires a frozen q1..q4 label")

    gate_binding = recipe["frozen_gate"]["model"]
    with np.load(_local(gate_binding["path"]), allow_pickle=False) as saved:
        gate_values = {name: saved[name].copy() for name in ("mean", "scale", "coefficients", "intercept")}
    from .research_scale import ScaleGate
    gate = ScaleGate(*(gate_values[name] for name in ("mean", "scale", "coefficients", "intercept")))

    old_sources = recipe["comparison_and_gate"].get("old_a14_oof_sources")
    if set(old_sources or {}) != {"A10C", "A10L", "LIN"}:
        raise ValueError("old A16 replay requires three bound OOF sources")
    provenance = recipe["comparison_and_gate"].get("old_a14_oof_provenance")
    if set(provenance or {}) != {"A10C", "A10L", "LIN"}:
        raise ValueError("old A16 replay provenance is incomplete")
    cat_result = _json(_local(provenance["A10C"]["path"]))
    lgb_result = _json(_local(provenance["A10L"]["path"]))
    lin_result = _json(_local(provenance["LIN"]["path"]))
    meta_sha = recipe["meta_protocol"]["membership_sha256"]
    if (cat_result.get("membership_sha256") != meta_sha
            or cat_result.get("predictions_sha256", {}).get("A10C") != old_sources["A10C"]["sha256"]
            or lgb_result.get("membership_sha256") != meta_sha
            or lgb_result.get("predictions_sha256", {}).get("A10L") != old_sources["A10L"]["sha256"]
            or lin_result.get("seq_ix") != meta
            or lin_result.get("prediction_sha256", {}).get("LIN") != old_sources["LIN"]["sha256"]):
        raise ValueError("old A16 OOF source order/provenance changed")
    return {
        "summary": summary,
        "recipe": recipe,
        "split": split,
        "reader": reader,
        "preflight": preflight,
        "memberships": {"base": base, "meta": meta},
        "folds": folds,
        "labels": labels,
        "gate": gate,
        "old_sources": old_sources,
        "run_permission": False,
        "u512_permission": False,
    }


def _required_authorization(candidate: Mapping) -> dict:
    reader = candidate["reader"]
    return {
        "schema": "alpha-connectome.f01-transfer-authorization.v1",
        "status": "authorized",
        "run_permission": True,
        "data_access_permission": True,
        "meta_generation_permission": True,
        "meta_selection_permission": True,
        "scoring_permission": False,
        "u512_permission": False,
        "submission_permission": False,
        "recipe_file_sha256": file_hash(RECIPE),
        "recipe_payload_sha256": candidate["recipe"]["payload_sha256"],
        "preflight_file_sha256": file_hash(PREFLIGHT),
        "memberships_sha256": reader["memberships_sha256"],
        "source_map_sha256": reader["source_map_sha256"],
        "train_path": reader["resolved_paths"]["train"],
        "valid_path": reader["resolved_paths"]["valid"],
    }


def require_authorization(authorization: Mapping, candidate=None):
    """Return an internal capability only for an exact separate authorization."""
    candidate = inspect_execution_candidate() if candidate is None else candidate
    if (candidate["preflight"].get("status") != "PASS"
            or candidate["preflight"].get("fit_admissible") is not True):
        raise PermissionError("current preflight does not admit fit")
    required = _required_authorization(candidate)
    if any(authorization.get(key) != value for key, value in required.items()):
        raise PermissionError("authorization does not bind the final closed-U512 F01 freeze")
    if not isinstance(authorization.get("user_command"), str) or not authorization["user_command"].strip():
        raise PermissionError("authorization must record the separate user run command")
    if not isinstance(authorization.get("authorized_utc"), str) or not authorization["authorized_utc"].strip():
        raise PermissionError("authorization must record its creation time")
    if set(authorization) != set(required) | {"user_command", "authorized_utc"}:
        raise PermissionError("authorization contains unknown or missing authority fields")
    from .research_scale_resources import _admitted_capability
    return _admitted_capability(file_hash(RECIPE), dict(authorization))


class CudaSequencePredictor:
    """GPU model evaluation with CPU transfer only after each CUDA chunk."""

    def __init__(self, model, *, device="cuda", chunk_steps=4096):
        import torch
        selected = torch.device(device)
        if selected.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("F01 neural inference requires CUDA")
        self.model = model.eval()
        self.device = selected
        self.chunk_steps = int(chunk_steps)
        if self.chunk_steps <= 0:
            raise ValueError("positive CUDA inference chunk required")

    def forward_chunk(self, values, state=None):
        import torch
        x = torch.as_tensor(np.asarray(values), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            prediction, next_state = self.model.forward_chunk(x, state)
        result = prediction[0].detach().to("cpu").numpy().astype(np.float32, copy=False)
        return result, next_state.detach()

    def __call__(self, values):
        values = np.asarray(values)
        state, pieces = None, []
        for start in range(0, len(values), self.chunk_steps):
            prediction, state = self.forward_chunk(values[start:start + self.chunk_steps], state)
            pieces.append(prediction)
        return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)


def _cuda_device(device="cuda"):
    import torch
    selected = torch.device(device)
    if selected.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("F01 learned selection requires CUDA; CPU fallback is forbidden")
    return selected


def _select_grid_gpu(targets, masks, source_arrays: Sequence[np.ndarray], positions,
                     grid: np.ndarray, target: int, *, device="cuda") -> tuple[np.ndarray, float]:
    """Select the first maximum weighted-Pearson grid row entirely on CUDA."""
    import torch
    selected = _cuda_device(device)
    grid_tensor = torch.as_tensor(grid.T, dtype=torch.float32, device=selected)
    candidates = grid_tensor.shape[1]
    sw = torch.zeros((), dtype=torch.float64, device=selected)
    sy = torch.zeros((), dtype=torch.float64, device=selected)
    syy = torch.zeros((), dtype=torch.float64, device=selected)
    sp = torch.zeros(candidates, dtype=torch.float64, device=selected)
    spp = torch.zeros_like(sp)
    syp = torch.zeros_like(sp)
    rows = 0
    for position in positions:
        mask = np.asarray(masks[position], dtype=np.bool_)
        y = torch.as_tensor(np.asarray(targets[position, :, target])[mask],
                            dtype=torch.float32, device=selected).clamp(-2, 2)
        columns = np.column_stack([
            np.asarray(source[position, :, target], dtype=np.float32)[mask]
            for source in source_arrays
        ])
        x = torch.as_tensor(columns, dtype=torch.float32, device=selected).clamp(-2, 2)
        prediction = (x @ grid_tensor).clamp(-2, 2).to(torch.float64)
        y64 = y.to(torch.float64)
        weight = y64.abs()
        sw += weight.sum(); sy += (weight * y64).sum(); syy += (weight * y64.square()).sum()
        sp += (weight[:, None] * prediction).sum(dim=0)
        spp += (weight[:, None] * prediction.square()).sum(dim=0)
        syp += (weight[:, None] * y64[:, None] * prediction).sum(dim=0)
        rows += len(y)
    covariance = syp - sy * sp / sw
    variance_y = syy - sy.square() / sw
    variance_p = spp - sp.square() / sw
    scores = torch.zeros_like(covariance)
    defined = (sw >= 1e-8) & (variance_y > 0) & (variance_p > 0)
    scores[defined] = covariance[defined] / torch.sqrt(variance_y * variance_p[defined])
    scores = scores.clamp(-1, 1)
    if rows <= 0 or not torch.isfinite(scores).all():
        raise ValueError("undefined GPU grid score")
    index = int(torch.argmax(scores).item())
    return np.asarray(grid[index], dtype=np.float32), float(scores[index].item())


def _a14_array(source_arrays, weights: np.ndarray, position: int, target: int) -> np.ndarray:
    values = np.column_stack([
        np.asarray(source[position, :, target], dtype=np.float32) for source in source_arrays
    ])
    return np.clip(values @ weights, -2, 2).astype(np.float32, copy=False)


def _select_nested_gpu(targets, masks, source_arrays, a11l, positions, *, device="cuda") -> dict:
    simplex = np.asarray(a14_simplex(), dtype=np.float32)
    pair_grid = np.column_stack((np.float32(1) - a16_grid(), a16_grid())).astype(np.float32)
    a14_weights, a14_scores, a16_weights, a16_scores = [], [], [], []
    for target in (0, 1):
        weights, score = _select_grid_gpu(
            targets, masks, source_arrays, positions, simplex, target, device=device,
        )
        a14_weights.append(weights); a14_scores.append(score)
        a14_proxy = _A14Proxy(source_arrays, weights, target)
        pair, pair_score = _select_grid_gpu(
            targets, masks, (a14_proxy, a11l), positions, pair_grid, target, device=device,
        )
        a16_weights.append(np.float32(pair[1])); a16_scores.append(pair_score)
    return {
        "a14": np.asarray(a14_weights, dtype=np.float32),
        "a16": np.asarray(a16_weights, dtype=np.float32),
        "a14_scores": a14_scores,
        "a16_scores": a16_scores,
    }


class _A14Proxy:
    """Array-like lazy A14 target projection used by the pair selector."""

    def __init__(self, sources, weights, target):
        self.sources, self.weights, self.target = sources, weights, target

    def __getitem__(self, key):
        position, rows, requested_target = key
        if requested_target != self.target:
            raise IndexError("A14 proxy is target-specific")
        values = np.column_stack([
            np.asarray(source[position, rows, self.target], dtype=np.float32)
            for source in self.sources
        ])
        return np.clip(values @ self.weights, -2, 2).astype(np.float32, copy=False)


def _apply_nested_gpu(source_arrays, a11l, position: int, weights: Mapping, *, device="cuda") -> np.ndarray:
    import torch
    selected = _cuda_device(device)
    output = torch.empty((SEQUENCE_LENGTH, 2), dtype=torch.float32, device=selected)
    for target in (0, 1):
        columns = np.column_stack([
            np.asarray(source[position, :, target], dtype=np.float32) for source in source_arrays
        ])
        sources = torch.as_tensor(columns, dtype=torch.float32, device=selected).clamp(-2, 2)
        a14_weight = torch.as_tensor(weights["a14"][target], dtype=torch.float32, device=selected)
        left = (sources @ a14_weight).clamp(-2, 2)
        right = torch.as_tensor(np.asarray(a11l[position, :, target]),
                                dtype=torch.float32, device=selected).clamp(-2, 2)
        share = torch.as_tensor(weights["a16"][target], dtype=torch.float32, device=selected)
        one = torch.ones((), dtype=torch.float32, device=selected)
        output[:, target] = (one - share) * left + share * right
    return output.clamp(-2, 2).to("cpu").numpy().astype(np.float32, copy=False)


def _nested_crossfit(name, source_arrays, a11l, targets, masks, folds, row_by_seq,
                     destination: Path, *, device="cuda") -> dict:
    predictions = np.lib.format.open_memmap(
        destination, mode="w+", dtype=np.float32, shape=(2048, SEQUENCE_LENGTH, 2)
    )
    fold_records = []
    all_positions = list(range(2048))
    for held, held_ids in enumerate(folds):
        held_positions = [row_by_seq[seq] for seq in held_ids]
        held_set = set(held_positions)
        train_positions = [position for position in all_positions if position not in held_set]
        weights = _select_nested_gpu(
            targets, masks, source_arrays, a11l, train_positions, device=device,
        )
        for position in held_positions:
            predictions[position] = _apply_nested_gpu(
                source_arrays, a11l, position, weights, device=device,
            )
        fold_records.append({
            "held_fold": held,
            "a14_weights": weights["a14"].tolist(),
            "a16_a11l_weights": weights["a16"].tolist(),
            "train_a14_scores": weights["a14_scores"],
            "train_a16_scores": weights["a16_scores"],
        })
    predictions.flush()
    final = _select_nested_gpu(targets, masks, source_arrays, a11l, all_positions, device=device)
    return {
        "name": name,
        "folds": fold_records,
        "final": {
            "a14_weights": final["a14"].tolist(),
            "a16_a11l_weights": final["a16"].tolist(),
            "a14_scores": final["a14_scores"],
            "a16_scores": final["a16_scores"],
        },
        "predictions_sha256": file_hash(destination),
    }


def _pooled_metrics(targets, masks, predictions) -> dict:
    metric = GlobalWeightedPearson()
    for position in range(len(targets)):
        metric.update(targets[position], predictions[position], masks[position])
    return metric.result()


def _execute(candidate, authorization, guard) -> dict:
    """Execute only inside an admitted atomic evidence transaction."""
    import lightgbm  # Preserve the proven Windows DLL import order.
    import torch
    del lightgbm
    from .f01_data import TwoSourceBaseMetaReader
    from .research_gru import ResearchGRU
    from .research_neural import configure_runtime, epoch_order, make_optimizer, state_sha256, train_epoch
    from .research_scale_experiment import (
        SequenceView, _check_optimizer_steps, base_training_ids, fit_base_scaler, generate_meta,
    )
    from .research_t01_gpu import CudaScaleGate
    from .research_residual import residual_features
    from .research_scale_resources import ScaleRunGuard

    admitted = require_authorization(authorization, candidate)
    if (type(guard) is not ScaleRunGuard or not guard.authorized
            or guard.capability.freeze_sha256 != admitted.freeze_sha256
            or guard.capability.authorization_sha256 != admitted.authorization_sha256):
        raise PermissionError("F01 execution requires its admitted transaction guard")
    output = Path(guard.directory).resolve()
    if output.parent != EVIDENCE.parent.resolve() or not output.name.startswith(".inflight_scale_"):
        raise PermissionError("F01 may write only its owned transaction staging directory")
    check = guard.check
    recipe, reader_freeze = candidate["recipe"], candidate["reader"]
    started, cpu_started = time.monotonic(), time.process_time()
    reader = None
    try:
        with guard.stage("runtime"):
            runtime = configure_runtime("cuda")
            write_json(output / "runtime.json", runtime, exclusive=True)
            guard.seal(output / "runtime.json")
        with guard.stage("reader"):
            source_by_seq = {int(key): value for key, value in reader_freeze["source_by_seq"].items()}
            indices = {
                role: {int(key): int(value) for key, value in reader_freeze["indices"][role].items()}
                for role in ("train", "valid")
            }
            reader = TwoSourceBaseMetaReader(
                candidate["memberships"], source_by_seq, indices,
                reader_freeze["resolved_paths"], reader_freeze["data_bindings"],
                authorization, guard,
            )
        raw_base = SequenceView(reader, candidate["memberships"]["base"], check=check)
        with guard.stage("base_scaler"):
            scaler, weight_mean = fit_base_scaler(raw_base)
            with (output / "scaler.npz").open("xb") as stream:
                np.savez(stream, mean=scaler[0], scale=scaler[1], weight_mean=weight_mean)
            guard.seal(output / "scaler.npz")

        ancestor = tomllib.loads(_local(recipe["new_base_ge_recipe"]["ancestor_config"]["path"]).read_text(encoding="utf-8"))
        base = SequenceView(
            reader, candidate["memberships"]["base"], scaler=scaler,
            weight_mean=weight_mean, check=check,
        )
        labels = {str(key): value for key, value in candidate["labels"].items()}
        models, predictors, model_records = {}, {}, {}
        for name in MODELS:
            with guard.stage(f"fit.{name}"):
                ids = base_training_ids(base.ids, labels, name)
                model = ResearchGRU(17).to("cuda")
                initial = state_sha256(model)
                optimizer = make_optimizer(model, ancestor["neural_training"])
                _check_optimizer_steps(optimizer, check)
                history = []
                for epoch in range(1, 4):
                    order = epoch_order(ids, epoch, 17)
                    history.append({
                        "epoch": epoch,
                        "order_sha256": canonical_hash(order),
                        **train_epoch(base, model, optimizer, order, device="cuda"),
                    })
                checkpoint = output / f"{name}.pt"
                with checkpoint.open("xb") as stream:
                    torch.save({
                        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                        "optimizer": optimizer.state_dict(), "epoch": 3,
                    }, stream)
                record = {
                    "train_ids": ids,
                    "train_membership_sha256": canonical_hash(ids),
                    "initial_state_sha256": initial,
                    "final_state_sha256": state_sha256(model),
                    "checkpoint_sha256": file_hash(checkpoint),
                    "history": history,
                }
                write_json(output / f"{name}.json", record, exclusive=True)
                guard.seal(checkpoint, output / f"{name}.json")
                models[name] = model.eval(); predictors[name] = CudaSequencePredictor(model)
                model_records[name] = record
                del optimizer
        write_json(output / "base_locked.json", model_records, exclusive=True)
        guard.seal(output / "base_locked.json")

        with guard.stage("meta_predictions"):
            cuda_gate = CudaScaleGate(candidate["gate"], device=torch.device("cuda"))
            generate_meta(
                SequenceView(reader, candidate["memberships"]["meta"], check=check),
                scaler, cuda_gate, predictors, output / "meta_predictions",
            )
            guard.seal(*sorted((output / "meta_predictions").iterdir()))

        meta, folds = candidate["memberships"]["meta"], candidate["folds"]
        row_by_seq = {seq: row for row, seq in enumerate(meta)}
        shape = (len(meta), SEQUENCE_LENGTH)
        targets = np.lib.format.open_memmap(output / "meta_targets.npy", mode="w+", dtype=np.float32,
                                            shape=shape + (2,))
        masks = np.lib.format.open_memmap(output / "meta_masks.npy", mode="w+", dtype=np.bool_, shape=shape)
        new_sources = np.lib.format.open_memmap(
            output / "new_a14_sources.npy", mode="w+", dtype=np.float32,
            shape=shape + (3, 2),
        )
        with np.load(_local(recipe["dual_scaler_contract"]["frozen_residual_raw112_scaler"]["path"]),
                     allow_pickle=False) as saved:
            residual_scaler = (saved["mean"].copy(), saved["scale"].copy())
        router = FoldTransferRouter(recipe)
        for fold, held_ids in enumerate(folds):
            with guard.stage(f"residual_replay.fold{fold}"):
                pair_c = router.cuda_tree_pair("A10C", fold)
                pair_l = router.cuda_tree_pair("A10L", fold)
                linear = router.cuda_linear(fold)
                for seq in held_ids:
                    check(); position = row_by_seq[seq]
                    raw, target, mask = reader(seq)
                    with np.load(output / "meta_predictions" / f"{position}.npz", allow_pickle=False) as saved:
                        route = int(saved["route"])
                        global_prediction = saved["global_prediction"].copy()
                        specialist = saved["specialist"].copy()
                    scaled = np.ascontiguousarray(
                        (raw - residual_scaler[0]) / residual_scaler[1], dtype=np.float32,
                    )
                    features = residual_features(scaled, route, global_prediction, specialist)
                    baseline = torch.as_tensor(global_prediction, dtype=torch.float32, device="cuda").clamp(-2, 2)
                    correction_c = pair_c.predict_tensor(features)
                    correction_l = pair_l.predict_tensor(features)
                    new_sources[position, :, 0] = (baseline + correction_c).clamp(-2, 2).to("cpu").numpy()
                    new_sources[position, :, 1] = (baseline + correction_l).clamp(-2, 2).to("cpu").numpy()
                    new_sources[position, :, 2] = linear.predict_tensor(features).to("cpu").numpy()
                    targets[position] = target; masks[position] = mask
                del pair_c, pair_l, linear
                torch.cuda.empty_cache()
        for array in (targets, masks, new_sources):
            array.flush()
        guard.seal(output / "meta_targets.npy", output / "meta_masks.npy", output / "new_a14_sources.npy")

        with guard.stage("meta_selection"):
            a11_binding = recipe["frozen_transfer_models"]["A11L_LIN_unchanged_branch"]["oof_predictions"]
            a11l = np.load(_local(a11_binding["path"]), mmap_mode="r", allow_pickle=False)
            old = tuple(
                np.load(_local(candidate["old_sources"][name]["path"]), mmap_mode="r", allow_pickle=False)
                for name in ("A10C", "A10L", "LIN")
            )
            if (a11l.shape != shape + (2,) or any(value.shape != shape + (2,) for value in old)
                    or a11l.dtype != np.float32 or any(value.dtype != np.float32 for value in old)):
                raise ValueError("bound old A16 OOF sources changed shape/dtype")
            candidate_record = _nested_crossfit(
                "F01", tuple(new_sources[:, :, index] for index in range(3)), a11l,
                targets, masks, folds, row_by_seq, output / "candidate_predictions.npy",
            )
            control_record = _nested_crossfit(
                "A16_CONTROL_REPLAY", old, a11l, targets, masks, folds, row_by_seq,
                output / "control_predictions.npy",
            )
            candidate_predictions = np.load(output / "candidate_predictions.npy", mmap_mode="r")
            control_predictions = np.load(output / "control_predictions.npy", mmap_mode="r")
            candidate_metrics = _pooled_metrics(targets, masks, candidate_predictions)
            control_metrics = _pooled_metrics(targets, masks, control_predictions)
            delta = {
                key: candidate_metrics[key] - control_metrics[key]
                for key in ("wp", "wp_t0", "wp_t1")
            }
            passed = delta["wp"] > 0 and delta["wp_t0"] >= -0.001 and delta["wp_t1"] >= -0.001
            selection = {
                "schema": "alpha-connectome.f01-transfer-meta-selection.v1",
                "status": "PASS" if passed else "FAIL",
                "membership_sha256": recipe["meta_protocol"]["membership_sha256"],
                "candidate": candidate_record,
                "control": control_record,
                "metrics": {"candidate": candidate_metrics, "control": control_metrics},
                "delta": delta,
                "gate": {
                    "mean_strictly_better": delta["wp"] > 0,
                    "each_target_delta_ge_minus_001": delta["wp_t0"] >= -0.001 and delta["wp_t1"] >= -0.001,
                    "u512_permission": False,
                },
                "created_utc": utc_now(),
            }
            write_json(output / "selection.json", selection, exclusive=True)
            guard.seal(
                output / "candidate_predictions.npy", output / "control_predictions.npy",
                output / "selection.json",
            )

        with guard.stage("completion"):
            require_authorization(authorization, inspect_execution_candidate())
            write_json(output / "completion.json", {
                "status": "complete",
                "meta_gate": selection["status"],
                "u512_read": False,
                "u512_permission": False,
                "submission_permission": False,
                "wall_seconds": time.monotonic() - started,
                "cpu_seconds": time.process_time() - cpu_started,
            }, exclusive=True)
            guard.seal(output / "completion.json")
        return selection
    finally:
        if reader is not None:
            reader.close()


def launch(authorization_path: Path | str):
    """Launch the exact frozen transaction; no default authorization exists."""
    authorization_path = _local(authorization_path)
    authorization = _json(authorization_path)
    candidate = inspect_execution_candidate()
    capability = require_authorization(authorization, candidate)
    from .research_scale_resources import execute_evidence_transaction, windows_health_snapshot

    def probe():
        return windows_health_snapshot(EVIDENCE.parent)

    def execute(staging, registry, guard):
        require_authorization(authorization, inspect_execution_candidate())
        write_json(staging / "authorization.json", authorization, exclusive=True)
        write_json(staging / "protocol.json", {
            "recipe_file_sha256": file_hash(RECIPE),
            "recipe_payload_sha256": candidate["recipe"]["payload_sha256"],
            "authorization_sha256": file_hash(authorization_path),
            "preflight_sha256": file_hash(PREFLIGHT),
            "u512_permission": False,
            "submission_permission": False,
        }, exclusive=True)
        guard.seal(staging / "authorization.json", staging / "protocol.json")
        _execute(candidate, authorization, guard)

    return execute_evidence_transaction(EVIDENCE, execute, probe, capability=capability)

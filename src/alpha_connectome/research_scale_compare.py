"""One locked, paired Confirm comparison for the 5+2 LIN candidate.

The module deliberately supports exactly one candidate, one historical control
and one ordered evaluation membership.  Freeze is metadata-only; ``run`` is the
only operation that opens train.parquet and it cannot tune on Confirm.
"""
from __future__ import annotations

from contextlib import ExitStack
import ctypes
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .data import SEQUENCE_LENGTH, WARMUP_STEPS, footer_sha256, validate_schema
from .features import FEATURE_NAMES, TARGET_NAMES
from .metric import GlobalWeightedPearson
from .research import (
    EVIDENCE, MOMENT_NAMES, ROOT, canonical_hash, file_hash, paired_comparison,
    utc_now, write_json,
)
from .research_scale import routed_specialist_predictions
from .research_scale_experiment import MODELS, MetaView, SequenceView, inspect_candidate
from .research_scale_io import SOURCE_INDEX, source_binding, verify_artifacts


SCALE_RUN = EVIDENCE.parent / "global_scale_specialists_residual_20261101/base_meta"
P3 = EVIDENCE / "P3"
SPLIT = ROOT / "configs/research_wave2_split.json"
OUTPUT = EVIDENCE.parent / "global_scale_specialists_residual_20261101/comparable_confirm_v4"
PROTOCOL = OUTPUT / "protocol.json"
AUTHORIZATION = OUTPUT / "authorization.json"
LIN_RESIDUAL_RUN = EVIDENCE.parent / "lin_residual_gru_20261102"
LIN_RESIDUAL_META = LIN_RESIDUAL_RUN / "meta"
LIN_RESIDUAL_OUTPUT = LIN_RESIDUAL_RUN / "comparable_confirm"
LIN_RESIDUAL_FREEZE = ROOT / "configs/experiment_lin_residual_gru_v1.confirm.freeze.json"
LIN_RESIDUAL_AUTHORIZATION = ROOT / "configs/experiment_lin_residual_gru_v1.confirm.authorization.json"

BUDGET = {
    "expected_cpu_seconds": 10800,
    "reserve_cpu_seconds": 21600,
    "max_cpu_seconds": 43200,
    "protected_completion_cpu_seconds": 3600,
    "expected_wall_seconds": 3600,
    "max_wall_seconds": 14400,
    "max_ram_gib": 32,
    "max_disk_gib": 32,
    "minimum_free_disk_gib": 16,
    "gpu_seconds": 0,
    "concurrency": "one process; native CPU inference",
}

USER_COMMAND = (
    "фиксируй и получи сопоставимый результат; после этого занеси его в "
    "model_resalts.md; сейчас удали из этого документа несопоставимую таблицу"
)


def _read(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _relative_hashes(paths) -> dict:
    return {Path(path).resolve().relative_to(ROOT.resolve()).as_posix(): file_hash(path)
            for path in paths}


def _candidate_binding() -> tuple[dict, dict]:
    manifest = verify_artifacts(SCALE_RUN)
    if manifest["status"] != "completed":
        raise ValueError("5+2 evidence is not complete")
    result = _read(SCALE_RUN / "oof/result.json")
    scores = result["scores"]
    if max(scores, key=lambda name: scores[name]["wp"]) != "LIN":
        raise ValueError("LIN is no longer the pre-Confirm Meta winner")
    candidate = inspect_candidate()
    protocol = _read(SCALE_RUN / "protocol.json")
    if protocol["membership_sha256"] != canonical_hash(candidate["memberships"]):
        raise ValueError("5+2 membership differs from completed evidence")
    paths = [
        SCALE_RUN / "artifact_manifest.json", SCALE_RUN / "artifact_manifest.sha256",
        SCALE_RUN / "protocol.json", SCALE_RUN / "completion.json", SCALE_RUN / "scaler.npz",
        SCALE_RUN / "base_locked.json", SCALE_RUN / "oof/result.json",
        SCALE_RUN / "meta_predictions/manifest.json",
        *[SCALE_RUN / f"{name}.pt" for name in MODELS],
    ]
    binding = {
        "name": "5+2 LIN",
        "selection_role": "Meta2048 winner before Confirm",
        "meta_scores": scores,
        "meta_result_sha256": file_hash(SCALE_RUN / "oof/result.json"),
        "ridge_lambda": candidate["config"]["linear_control"]["ridge_lambda"],
        "artifacts": _relative_hashes(paths),
        "base_meta_manifest_sha256": file_hash(SCALE_RUN / "artifact_manifest.json"),
    }
    return candidate, binding


def _control_binding() -> dict:
    lgb_selection = _read(P3 / "selections/P3-LGB.json")
    gru_selection = _read(P3 / "selections/P3-GRU-S17.json")
    if (lgb_selection["selection_role"] != "tune" or gru_selection["selection_role"] != "tune"
            or gru_selection["choice"]["epoch"] != 3):
        raise ValueError("unexpected P3 control selection")
    paths = [
        P3 / "protocol.json", P3 / "ready.json", P3 / "scaler_X0.npz", P3 / "scaler_X1.npz",
        P3 / "selections/P3-LGB.json", P3 / "selections/P3-GRU-S17.json",
        EVIDENCE / lgb_selection["checkpoint"]["path"].removeprefix("artifacts/runs/research_20261101/"),
        ROOT / gru_selection["checkpoint"]["path"],
        P3 / "compositions/source_snapshot/src/alpha_connectome/research_lgb.py",
        ROOT / "artifacts/runs/research_20261101/W1-GRU/native/research_gru.dll",
        ROOT / "artifacts/runs/research_20261101/W1-GRU/native/research_gru.build.json",
    ]
    for name, digest in {**lgb_selection["artifacts"], **gru_selection["artifacts"]}.items():
        if file_hash(EVIDENCE / name) != digest:
            raise ValueError(f"selected P3 control artifact changed: {name}")
    return {
        "name": "P3 LightGBM X1 + GRU17, 50/50",
        "variant": "LGB-S17",
        "selection_role": "P3 Tune256; fixed before original P3 Confirm",
        "lgb_selection": lgb_selection, "gru_selection": gru_selection,
        "artifacts": _relative_hashes(paths),
    }


def freeze() -> dict:
    """Write the immutable comparison protocol without opening train.parquet."""
    if OUTPUT.exists():
        raise FileExistsError("comparable Confirm evidence already exists")
    candidate, candidate_binding = _candidate_binding()
    split = _read(SPLIT)
    confirm = split["memberships"]["confirm"]
    if (split.get("status") != "frozen" or split.get("confirm_open") is not False
            or len(confirm) != 768 or len(confirm) != len(set(confirm))):
        raise ValueError("expected the still-closed ordered wave2 Confirm768")
    train_5p2 = set(candidate["memberships"]["base"] + candidate["memberships"]["meta"])
    p3_protocol = _read(P3 / "protocol.json")
    train_control = set(p3_protocol["memberships"]["fit"] + p3_protocol["memberships"]["tune"])
    if set(confirm) & train_5p2 or set(confirm) & train_control:
        raise ValueError("Confirm overlaps candidate or control development data")
    old_confirm = set(p3_protocol["memberships"]["confirm"])
    if not old_confirm & set(candidate["memberships"]["base"]):
        raise ValueError("expected proof that old P3 Confirm is invalid for 5+2")
    control_binding = _control_binding()
    code = _relative_hashes([
        Path(__file__), ROOT / "scripts/compare_scale_confirm.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_runtime.py",
        ROOT / "src/alpha_connectome/metric.py",
    ])
    protocol = {
        "schema": "scale_comparable_confirm_v1", "status": "frozen",
        "run_permission": True, "user_command": USER_COMMAND,
        "created_utc": utc_now(), "candidate": candidate_binding, "control": control_binding,
        "evaluation": {
            "name": "research_wave2 Confirm768", "seq_ix": confirm,
            "membership_sha256": canonical_hash(confirm), "split_sha256": file_hash(SPLIT),
            "same_order_same_rows_same_mask": True, "read_once_for_fixed_pair": True,
            "tuning_on_confirm": False,
        },
        "metric": {
            "name": "Global Weighted Pearson", "dtype": "float32 inputs; float64 moments",
            "clip": [-2, 2], "weight": "abs(clipped target), separately for t0/t1",
            "aggregation": "pooled globally; never mean of sequence WP",
        },
        "budget": BUDGET, "source_binding": source_binding(), "code_sha256": code,
        "old_p3_confirm_forbidden": "overlaps 5+2 Base; training leakage",
        "scope": "fit final LIN on all frozen Meta; evaluate one candidate/control pair on Confirm768",
    }
    OUTPUT.mkdir(parents=True)
    write_json(PROTOCOL, protocol, exclusive=True)
    authorization = {
        "schema": "scale_comparable_confirm_authorization_v1", "run_permission": True,
        "data_access_permission": True, "confirm_permission": True,
        "screen_permission": False, "protocol_sha256": file_hash(PROTOCOL),
        "membership_sha256": protocol["evaluation"]["membership_sha256"],
        "source_binding": protocol["source_binding"], "budget": BUDGET,
        "user_command": USER_COMMAND, "created_utc": utc_now(),
    }
    write_json(AUTHORIZATION, authorization, exclusive=True)
    return {"protocol_sha256": file_hash(PROTOCOL), "authorization_sha256": file_hash(AUTHORIZATION),
            "confirm_sequences": len(confirm), "raw_read": False}


def _verify_frozen() -> tuple[dict, dict]:
    protocol, authorization = _read(PROTOCOL), _read(AUTHORIZATION)
    if (protocol.get("schema") != "scale_comparable_confirm_v1"
            or protocol.get("status") != "frozen" or protocol.get("run_permission") is not True
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("confirm_permission") is not True
            or authorization.get("protocol_sha256") != file_hash(PROTOCOL)
            or authorization.get("membership_sha256") != protocol["evaluation"]["membership_sha256"]
            or authorization.get("source_binding") != protocol["source_binding"]
            or authorization.get("budget") != protocol["budget"]):
        raise PermissionError("comparison authorization differs from frozen protocol")
    if file_hash(SPLIT) != protocol["evaluation"]["split_sha256"]:
        raise ValueError("evaluation split changed after freeze")
    for name, digest in protocol["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"comparison implementation changed: {name}")
    for name, digest in protocol["candidate"]["artifacts"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"candidate artifact changed: {name}")
    for name, digest in protocol["control"]["artifacts"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"control artifact changed: {name}")
    return protocol, authorization


class ExactReader:
    """Only frozen Meta2048 and Confirm768, with exact source checks."""
    def __init__(self, protocol: dict, meta: list[int]):
        from .paths import load_data_paths
        import pyarrow.parquet as pq

        self.roles = {int(seq): "meta" for seq in meta}
        self.roles.update({int(seq): "confirm" for seq in protocol["evaluation"]["seq_ix"]})
        if len(self.roles) != len(meta) + len(protocol["evaluation"]["seq_ix"]):
            raise ValueError("Meta and Confirm must be disjoint")
        self.path = load_data_paths().train
        binding = protocol["source_binding"]
        self.stat = self.path.stat()
        if self.stat.st_size != binding["bytes"] or footer_sha256(self.path) != binding["footer_sha256"]:
            raise ValueError("train.parquet fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        if (self.parquet.num_row_groups != binding["row_groups"]
                or self.parquet.metadata.num_rows != binding["rows"]):
            raise ValueError("train.parquet dimensions changed")
        census = _read(SOURCE_INDEX)["census"]
        if canonical_hash(census) != binding["census_sha256"]:
            raise ValueError("source census changed")
        self.index = dict(census)
        if not set(self.roles) <= self.index.keys():
            raise ValueError("frozen sequence missing from source")

    def __call__(self, seq: int):
        if type(seq) is not int or seq not in self.roles:
            raise PermissionError("sequence outside frozen Meta/Confirm scope")
        current = self.path.stat()
        if (current.st_size, current.st_mtime_ns) != (self.stat.st_size, self.stat.st_mtime_ns):
            raise ValueError("source changed during comparison")
        table = self.parquet.read_row_group(self.index[seq], use_threads=False)
        keys, steps, mask = (table[name].to_numpy() for name in
                             ("seq_ix", "step_in_seq", "need_prediction"))
        if (len(table) != SEQUENCE_LENGTH or np.any(keys != seq)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH))
                or mask.dtype != np.bool_ or not np.array_equal(mask, steps >= WARMUP_STEPS)):
            raise ValueError("source sequence key/order/mask changed")
        x = np.ascontiguousarray(np.column_stack([table[k].to_numpy() for k in FEATURE_NAMES]),
                                 dtype=np.float32)
        y = np.ascontiguousarray(np.column_stack([table[k].to_numpy() for k in TARGET_NAMES]),
                                 dtype=np.float32)
        if not np.isfinite(x).all() or not np.isfinite(y[mask]).all():
            raise ValueError("nonfinite source values")
        return x, y, mask

    def close(self):
        self.parquet.close()


def _resource_check(started: float, cpu_started: float, output_bytes: int = 0) -> dict:
    class Memory(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    *[(name, ctypes.c_ulonglong) for name in
                      ("total", "available", "total_page", "available_page",
                       "total_virtual", "available_virtual", "extended")]]
    class Process(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                    *[(name, ctypes.c_size_t) for name in
                      ("peak_rss", "rss", "peak_pool_paged", "pool_paged",
                       "peak_pool_nonpaged", "pool_nonpaged", "pagefile", "peak_pagefile", "private")]]
    memory, process = Memory(), Process()
    memory.length, process.cb = ctypes.sizeof(memory), ctypes.sizeof(process)
    if (not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
            or not ctypes.windll.psapi.GetProcessMemoryInfo(
                ctypes.c_void_p(-1), ctypes.byref(process), process.cb)):
        raise OSError("Windows resource measurement failed")
    budget = BUDGET
    sample = {
        "wall_seconds": time.monotonic() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "rss_bytes": process.rss,
        "available_ram_bytes": memory.available,
        "free_disk_bytes": shutil.disk_usage(ROOT).free,
        "output_bytes": output_bytes,
    }
    if (sample["wall_seconds"] > budget["max_wall_seconds"]
            or sample["cpu_seconds"] > budget["max_cpu_seconds"]
            or sample["rss_bytes"] > budget["max_ram_gib"] * 1024**3
            or sample["free_disk_bytes"] < budget["minimum_free_disk_gib"] * 1024**3
            or sample["output_bytes"] > budget["max_disk_gib"] * 1024**3):
        raise RuntimeError("frozen resource limit reached; no fallback or recipe change")
    return sample


def _load_scale_predictors(stack: ExitStack):
    import torch
    from .research_gru import NativeGRUPredictor, ResearchGRU

    predictors = {}
    for name in MODELS:
        checkpoint = torch.load(SCALE_RUN / f"{name}.pt", map_location="cpu", weights_only=True)
        model = ResearchGRU(17)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        predictor = NativeGRUPredictor(model)
        stack.callback(predictor.close)
        predictors[name] = predictor
    return predictors


def _load_control(protocol: dict):
    """Load P3 control with its saved LGB source, not the evolved trainer module."""
    import torch
    from .research_gru import NativeGRUPredictor, _parameters, build_model
    from .research_runtime import FastLGB, Pipeline

    snapshot = P3 / "compositions/source_snapshot/src/alpha_connectome/research_lgb.py"
    module_name = "alpha_connectome._p3_research_lgb_snapshot"
    spec = importlib.util.spec_from_file_location(module_name, snapshot)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load frozen P3 LightGBM source snapshot")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    selected = protocol["control"]
    lgb_selection, gru_selection = selected["lgb_selection"], selected["gru_selection"]
    lgb_dir = EVIDENCE / lgb_selection["model_dir"]
    adapter = FastLGB(module.load_lgb(lgb_dir))
    try:
        checkpoint = torch.load(ROOT / gru_selection["checkpoint"]["path"],
                                map_location="cpu", weights_only=True)
        model = build_model(seed=17)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        expected = gru_selection["choice"]["predictor_provenance"]["parameter_sha256"]
        if hashlib.sha256(_parameters(model).tobytes()).hexdigest() != expected:
            raise ValueError("P3 GRU parameters differ from selected native snapshot")
        scalers = {}
        for name in ("X0", "X1"):
            with np.load(P3 / f"scaler_{name}.npz", allow_pickle=False) as data:
                scalers[name] = (data["mean"].copy(), data["scale"].copy())
        return Pipeline(scalers, adapter, NativeGRUPredictor(model))
    except BaseException:
        adapter.close()
        raise


def _moments(metric: GlobalWeightedPearson) -> np.ndarray:
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def run() -> dict:
    """Fit the locked final LIN, then evaluate the fixed pair exactly once."""
    from .research_residual import (
        fit_linear_residual,
        predict_linear_residual,
        residual_features,
    )

    if (OUTPUT / "result.json").exists() or (OUTPUT / "failure.json").exists():
        raise FileExistsError("comparison already attempted; evidence is append-only")
    protocol, _ = _verify_frozen()
    candidate = inspect_candidate()
    meta, confirm = candidate["memberships"]["meta"], protocol["evaluation"]["seq_ix"]
    if canonical_hash(confirm) != protocol["evaluation"]["membership_sha256"]:
        raise ValueError("Confirm order changed")
    started, cpu_started = time.monotonic(), time.process_time()
    reader, confirm_started = None, False
    try:
        _resource_check(started, cpu_started)
        reader = ExactReader(protocol, meta)
        with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
            scaler = (saved["mean"].copy(), saved["scale"].copy())
        scaled_meta = SequenceView(reader, meta, scaler=scaler)
        final_view = MetaView(scaled_meta, SCALE_RUN / "meta_predictions", meta, meta)
        linear = fit_linear_residual(final_view, meta,
                                     ridge_lambda=protocol["candidate"]["ridge_lambda"])
        with (OUTPUT / "LIN.npz").open("xb") as stream:
            np.savez(stream, **linear)
        fit_record = {"training_role": "Meta2048", "training_membership_sha256": canonical_hash(meta),
                      "parameters_sha256": file_hash(OUTPUT / "LIN.npz"), "created_utc": utc_now()}
        write_json(OUTPUT / "fit.json", fit_record, exclusive=True)
        _resource_check(started, cpu_started, sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file()))

        control = _load_control(protocol)
        with ExitStack() as stack:
            stack.callback(control.close)
            predictors = _load_scale_predictors(stack)
            candidate_dir, control_dir = OUTPUT / "candidate", OUTPUT / "control"
            candidate_dir.mkdir(); control_dir.mkdir()
            shape = (len(confirm), SEQUENCE_LENGTH, 2)
            candidate_predictions = np.lib.format.open_memmap(
                candidate_dir / "predictions.npy", mode="w+", dtype=np.float32, shape=shape)
            control_predictions = np.lib.format.open_memmap(
                control_dir / "predictions.npy", mode="w+", dtype=np.float32, shape=shape)
            totals = {"candidate": GlobalWeightedPearson(), "control": GlobalWeightedPearson()}
            sequence_moments = {"candidate": [], "control": []}
            rows = []
            confirm_started = True
            for index, seq in enumerate(confirm):
                raw, y, mask = reader(seq)
                scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                global_prediction = predictors["G"](scaled)
                route, specialist = routed_specialist_predictions(
                    raw, scaled, candidate["gate"], [predictors[name] for name in MODELS[1:]])
                values = residual_features(scaled, route, global_prediction, specialist)
                candidate_prediction = predict_linear_residual(linear, values)
                control.reset()
                control_prediction = np.asarray(control.forward_chunk(raw), dtype=np.float32)
                if (candidate_prediction.shape != (SEQUENCE_LENGTH, 2)
                        or control_prediction.shape != candidate_prediction.shape
                        or not np.isfinite(candidate_prediction).all()
                        or not np.isfinite(control_prediction).all()):
                    raise ValueError("invalid candidate/control prediction")
                candidate_predictions[index] = candidate_prediction
                control_predictions[index] = control_prediction
                for name, prediction in (("candidate", candidate_prediction), ("control", control_prediction)):
                    totals[name].update(y, prediction, mask)
                    one = GlobalWeightedPearson(); one.update(y, prediction, mask)
                    sequence_moments[name].append(_moments(one))
                rows.append(int(mask.sum()))
                if (index + 1) % 32 == 0:
                    candidate_predictions.flush(); control_predictions.flush()
                    print(json.dumps({"confirm_sequences": index + 1, "total": len(confirm)}), flush=True)
                    _resource_check(started, cpu_started,
                                    sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file()))
            candidate_predictions.flush(); control_predictions.flush()
            del candidate_predictions, control_predictions
            metrics = {}
            for name, directory in (("candidate", candidate_dir), ("control", control_dir)):
                np.savez(directory / "moments.npz", seq_ix=np.asarray(confirm, np.int64),
                         moments=np.stack(sequence_moments[name]), rows=np.asarray(rows, np.int64),
                         names=np.asarray(MOMENT_NAMES))
                metrics[name] = {**totals[name].result(), "sequence_count": len(confirm),
                                 "predictions_sha256": file_hash(directory / "predictions.npy"),
                                 "moments_sha256": file_hash(directory / "moments.npz")}
                write_json(directory / "metrics.json", metrics[name], exclusive=True)
        if metrics["candidate"]["rows"] != metrics["control"]["rows"] or metrics["candidate"]["undefined_targets"]:
            raise ValueError("candidate/control did not use the identical defined scoring base")
        comparison = paired_comparison(OUTPUT / "candidate", OUTPUT / "control")
        delta = {key: metrics["candidate"][key] - metrics["control"][key]
                 for key in ("wp_t0", "wp_t1", "wp")}
        result = {"status": "complete", "candidate": metrics["candidate"], "control": metrics["control"],
                  "delta_candidate_minus_control": delta, "paired_bootstrap": comparison,
                  "protocol_sha256": file_hash(PROTOCOL), "authorization_sha256": file_hash(AUTHORIZATION),
                  "fit_sha256": file_hash(OUTPUT / "fit.json"), "confirm_read": True,
                  "tuning_on_confirm": False, "created_utc": utc_now(),
                  "resources": _resource_check(started, cpu_started,
                      sum(p.stat().st_size for p in OUTPUT.rglob("*") if p.is_file()))}
        write_json(OUTPUT / "result.json", result, exclusive=True)
        inventory = {p.relative_to(OUTPUT).as_posix(): {"sha256": file_hash(p), "bytes": p.stat().st_size}
                     for p in sorted(OUTPUT.rglob("*")) if p.is_file()}
        write_json(OUTPUT / "manifest.json", {"status": "complete", "files": inventory,
                   "files_sha256": canonical_hash(inventory)}, exclusive=True)
        return result
    except BaseException as error:
        write_json(OUTPUT / "failure.json", {"type": type(error).__name__, "message": str(error),
                   "utc": utc_now(), "confirm_may_have_been_read": confirm_started}, exclusive=True)
        raise
    finally:
        if reader is not None:
            reader.close()


def freeze_linear_residual_confirm() -> dict:
    """Freeze L08 versus the exact saved 5+2 LIN on reused Confirm768."""
    if LIN_RESIDUAL_OUTPUT.exists() or LIN_RESIDUAL_FREEZE.exists() or LIN_RESIDUAL_AUTHORIZATION.exists():
        raise FileExistsError("L08 comparable Confirm freeze/output already exists")
    candidate, lin_binding = _candidate_binding()
    meta_manifest = verify_artifacts(LIN_RESIDUAL_META)
    completion = _read(LIN_RESIDUAL_META / "completion.json")
    if (meta_manifest["status"] != "completed" or completion.get("status") != "complete"
            or completion.get("meta_gate", {}).get("status") != "pass"):
        raise ValueError("completed gate-passing L08 final Meta evidence required")
    split = _read(SPLIT)
    confirm = split["memberships"]["confirm"]
    if (split.get("status") != "frozen" or len(confirm) != 768
            or len(confirm) != len(set(confirm))):
        raise ValueError("expected frozen ordered wave2 Confirm768")
    if set(confirm) & set(candidate["memberships"]["base"] + candidate["memberships"]["meta"]):
        raise ValueError("Confirm overlaps L08 development data")
    prior_protocol = _read(PROTOCOL)
    prior_result = _read(OUTPUT / "result.json")
    if (prior_result.get("status") != "complete"
            or prior_protocol["evaluation"]["seq_ix"] != confirm
            or prior_result["candidate"]["rows"] != 15_283_968):
        raise ValueError("exact prior LIN comparison is unavailable")
    final_dir = LIN_RESIDUAL_META / "final_meta"
    candidate_paths = [
        LIN_RESIDUAL_META / "artifact_manifest.json",
        LIN_RESIDUAL_META / "artifact_manifest.sha256",
        LIN_RESIDUAL_META / "protocol.json",
        LIN_RESIDUAL_META / "completion.json",
        LIN_RESIDUAL_META / "resume_provenance.json",
        final_dir / "LIN_binding.json",
        final_dir / "LINR0.pt", final_dir / "LINR0.json",
        final_dir / "LINR1.pt", final_dir / "LINR1.json",
    ]
    control_paths = [
        PROTOCOL, AUTHORIZATION, OUTPUT / "result.json", OUTPUT / "manifest.json",
        OUTPUT / "LIN.npz", OUTPUT / "fit.json",
        OUTPUT / "candidate/predictions.npy", OUTPUT / "candidate/moments.npz",
        OUTPUT / "candidate/metrics.json",
    ]
    code = _relative_hashes([
        Path(__file__), ROOT / "scripts/compare_scale_confirm.py",
        ROOT / "src/alpha_connectome/research_scale_experiment.py",
        ROOT / "src/alpha_connectome/research_scale.py",
        ROOT / "src/alpha_connectome/research_residual.py",
        ROOT / "src/alpha_connectome/research_scale_io.py",
        ROOT / "src/alpha_connectome/metric.py",
    ])
    protocol = {
        "schema": "lin_residual_comparable_confirm_v1",
        "status": "frozen",
        "run_permission": True,
        "user_command": "го; explicit reused Confirm768 scoring permission on 2026-11-02",
        "created_utc": utc_now(),
        "candidate": {
            "name": "L08: LIN + residual-GRU8",
            "selection_role": "final Meta fit after ledger-proven Meta gate pass",
            "artifacts": _relative_hashes(candidate_paths),
            "meta_manifest_sha256": file_hash(LIN_RESIDUAL_META / "artifact_manifest.json"),
            "final_directory": final_dir.relative_to(ROOT).as_posix(),
            "seed": 17,
            "parameter_count_per_head": 441,
        },
        "control": {
            "name": "exact final 5+2 LIN",
            "selection_role": "same saved LIN parameters and exact prior Confirm predictions",
            "artifacts": _relative_hashes(control_paths),
            "linear_parameters": (OUTPUT / "LIN.npz").relative_to(ROOT).as_posix(),
            "predictions_sha256": prior_result["candidate"]["predictions_sha256"],
            "metrics": prior_result["candidate"],
            "historical_common_control": prior_result["control"],
            "binding": lin_binding,
        },
        "evaluation": {
            "name": "C768-D; reused research_wave2 Confirm768",
            "seq_ix": confirm,
            "membership_sha256": canonical_hash(confirm),
            "split_sha256": file_hash(SPLIT),
            "same_order_same_rows_same_mask": True,
            "read_once_for_fixed_pair": True,
            "tuning_on_confirm": False,
            "independent_holdout_claim": False,
        },
        "metric": {
            "name": "Global Weighted Pearson",
            "dtype": "float32 inputs; float64 pooled moments",
            "clip": [-2, 2],
            "weight": "abs(clipped target), separately for t0/t1",
            "aggregation": "pooled globally; never mean of sequence WP",
        },
        "source_binding": source_binding(),
        "code_sha256": code,
        "resource_policy": "preflight and telemetry only; no execution ceilings; foreign workers allowed",
        "scope": "score fixed L08 and exact LIN on the same reused Confirm768",
    }
    protocol["payload_sha256"] = canonical_hash(protocol)
    write_json(LIN_RESIDUAL_FREEZE, protocol, exclusive=True)
    authorization = {
        "schema": "lin_residual_comparable_confirm_authorization_v1",
        "run_permission": True,
        "data_access_permission": True,
        "confirm_permission": True,
        "screen_permission": False,
        "freeze_sha256": file_hash(LIN_RESIDUAL_FREEZE),
        "membership_sha256": protocol["evaluation"]["membership_sha256"],
        "source_binding": protocol["source_binding"],
        "user_command": protocol["user_command"],
        "created_utc": utc_now(),
    }
    write_json(LIN_RESIDUAL_AUTHORIZATION, authorization, exclusive=True)
    return {
        "freeze_sha256": file_hash(LIN_RESIDUAL_FREEZE),
        "authorization_sha256": file_hash(LIN_RESIDUAL_AUTHORIZATION),
        "confirm_sequences": len(confirm),
        "comparison_control": protocol["control"]["name"],
        "raw_read": False,
    }


def _verify_linear_residual_confirm_frozen() -> tuple[dict, dict]:
    protocol = _read(LIN_RESIDUAL_FREEZE)
    authorization = _read(LIN_RESIDUAL_AUTHORIZATION)
    payload = {key: value for key, value in protocol.items() if key != "payload_sha256"}
    if (protocol.get("schema") != "lin_residual_comparable_confirm_v1"
            or protocol.get("status") != "frozen"
            or canonical_hash(payload) != protocol.get("payload_sha256")
            or authorization.get("schema") != "lin_residual_comparable_confirm_authorization_v1"
            or authorization.get("run_permission") is not True
            or authorization.get("data_access_permission") is not True
            or authorization.get("confirm_permission") is not True
            or authorization.get("screen_permission") is not False
            or authorization.get("freeze_sha256") != file_hash(LIN_RESIDUAL_FREEZE)
            or authorization.get("membership_sha256") != protocol["evaluation"]["membership_sha256"]
            or authorization.get("source_binding") != protocol["source_binding"]):
        raise PermissionError("L08 comparison authorization differs from frozen protocol")
    if file_hash(SPLIT) != protocol["evaluation"]["split_sha256"]:
        raise ValueError("L08 evaluation split changed after freeze")
    for section in ("candidate", "control"):
        for name, digest in protocol[section]["artifacts"].items():
            if file_hash(ROOT / name) != digest:
                raise ValueError(f"L08 {section} artifact changed: {name}")
    for name, digest in protocol["code_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"L08 comparison implementation changed: {name}")
    return protocol, authorization


def _load_linear_residual_models(protocol: dict):
    import torch
    from .research_residual import LinearResidualGRU

    models = []
    directory = ROOT / protocol["candidate"]["final_directory"]
    for head in (0, 1):
        checkpoint = torch.load(directory / f"LINR{head}.pt", map_location="cpu", weights_only=True)
        if checkpoint.get("epoch") != 3:
            raise ValueError("L08 checkpoint is not fixed epoch3")
        model = LinearResidualGRU(head, protocol["candidate"]["seed"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        models.append(model)
    return models


def run_linear_residual_confirm() -> dict:
    """Atomically score fixed L08 and exact LIN on the same reused Confirm768."""
    from .research_residual import (
        corrected_prediction,
        predict_linear_residual,
        predict_linear_residual_correction,
        residual_features,
    )

    if LIN_RESIDUAL_OUTPUT.exists():
        raise FileExistsError("L08 comparable Confirm evidence already exists")
    protocol, authorization = _verify_linear_residual_confirm_frozen()
    candidate = inspect_candidate()
    meta = candidate["memberships"]["meta"]
    confirm = protocol["evaluation"]["seq_ix"]
    if canonical_hash(confirm) != protocol["evaluation"]["membership_sha256"]:
        raise ValueError("L08 Confirm order changed")
    from .research_scale_resources import execute_evidence_transaction, windows_health_snapshot

    def probe():
        return windows_health_snapshot(LIN_RESIDUAL_RUN)

    def execute(staging, registry):
        frozen, admitted = _verify_linear_residual_confirm_frozen()
        write_json(staging / "protocol.json", frozen, exclusive=True)
        write_json(staging / "authorization.json", admitted, exclusive=True)
        registry.seal("protocol.json")
        registry.seal("authorization.json")
        reader = ExactReader(frozen, meta)
        started, cpu_started = time.monotonic(), time.process_time()
        try:
            with np.load(SCALE_RUN / "scaler.npz", allow_pickle=False) as saved:
                scaler = (saved["mean"].copy(), saved["scale"].copy())
            with np.load(ROOT / frozen["control"]["linear_parameters"], allow_pickle=False) as saved:
                linear = {name: saved[name].copy() for name in ("mean", "scale", "coefficients", "intercept")}
            residual_models = _load_linear_residual_models(frozen)
            with ExitStack() as stack:
                predictors = _load_scale_predictors(stack)
                shape = (len(confirm), SEQUENCE_LENGTH, 2)
                candidate_dir, control_dir = staging / "candidate", staging / "control"
                candidate_dir.mkdir(); control_dir.mkdir()
                candidate_predictions = np.lib.format.open_memmap(
                    candidate_dir / "predictions.npy", mode="w+", dtype=np.float32, shape=shape)
                control_predictions = np.lib.format.open_memmap(
                    control_dir / "predictions.npy", mode="w+", dtype=np.float32, shape=shape)
                totals = {"candidate": GlobalWeightedPearson(), "control": GlobalWeightedPearson()}
                sequence_moments = {"candidate": [], "control": []}
                rows = []
                for index, seq in enumerate(confirm):
                    raw, y, mask = reader(seq)
                    scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
                    global_prediction = predictors["G"](scaled)
                    route, specialist = routed_specialist_predictions(
                        raw, scaled, candidate["gate"], [predictors[name] for name in MODELS[1:]])
                    values = residual_features(scaled, route, global_prediction, specialist)
                    control_prediction = predict_linear_residual(linear, values)
                    candidate_prediction = control_prediction
                    for head, model in enumerate(residual_models):
                        correction = predict_linear_residual_correction(model, linear, values)
                        candidate_prediction = corrected_prediction(candidate_prediction, correction, head)
                    if (candidate_prediction.shape != (SEQUENCE_LENGTH, 2)
                            or control_prediction.shape != candidate_prediction.shape
                            or not np.isfinite(candidate_prediction).all()
                            or not np.isfinite(control_prediction).all()):
                        raise ValueError("invalid L08/LIN prediction")
                    candidate_predictions[index] = candidate_prediction
                    control_predictions[index] = control_prediction
                    for name, prediction in (("candidate", candidate_prediction), ("control", control_prediction)):
                        totals[name].update(y, prediction, mask)
                        one = GlobalWeightedPearson(); one.update(y, prediction, mask)
                        sequence_moments[name].append(_moments(one))
                    rows.append(int(mask.sum()))
                    if (index + 1) % 32 == 0:
                        candidate_predictions.flush(); control_predictions.flush()
                        print(json.dumps({"confirm_sequences": index + 1, "total": len(confirm)}), flush=True)
                candidate_predictions.flush(); control_predictions.flush()
                del candidate_predictions, control_predictions
                metrics = {}
                for name, directory in (("candidate", candidate_dir), ("control", control_dir)):
                    np.savez(directory / "moments.npz", seq_ix=np.asarray(confirm, np.int64),
                             moments=np.stack(sequence_moments[name]), rows=np.asarray(rows, np.int64),
                             names=np.asarray(MOMENT_NAMES))
                    metrics[name] = {**totals[name].result(), "sequence_count": len(confirm),
                                     "predictions_sha256": file_hash(directory / "predictions.npy"),
                                     "moments_sha256": file_hash(directory / "moments.npz")}
                    write_json(directory / "metrics.json", metrics[name], exclusive=True)
            expected = frozen["control"]["metrics"]
            if (metrics["control"]["predictions_sha256"] != frozen["control"]["predictions_sha256"]
                    or any(metrics["control"][key] != expected[key]
                           for key in ("wp_t0", "wp_t1", "wp", "rows", "undefined_targets"))):
                raise ValueError("recomputed LIN differs from exact prior Confirm control")
            if (metrics["candidate"]["rows"] != metrics["control"]["rows"]
                    or metrics["candidate"]["undefined_targets"]):
                raise ValueError("L08 and LIN did not use the identical defined scoring base")
            paired = paired_comparison(candidate_dir, control_dir)
            delta_lin = {key: metrics["candidate"][key] - metrics["control"][key]
                         for key in ("wp_t0", "wp_t1", "wp")}
            historical = frozen["control"]["historical_common_control"]
            delta_historical = {key: metrics["candidate"][key] - historical[key]
                                for key in ("wp_t0", "wp_t1", "wp")}
            result = {
                "status": "complete",
                "candidate": metrics["candidate"],
                "control_lin": metrics["control"],
                "historical_common_control": historical,
                "delta_candidate_minus_lin": delta_lin,
                "delta_candidate_minus_historical_control": delta_historical,
                "paired_bootstrap_vs_lin": paired,
                "freeze_sha256": file_hash(LIN_RESIDUAL_FREEZE),
                "authorization_sha256": file_hash(LIN_RESIDUAL_AUTHORIZATION),
                "confirm_read": True,
                "tuning_on_confirm": False,
                "independent_holdout_claim": False,
                "created_utc": utc_now(),
                "wall_seconds": time.monotonic() - started,
                "cpu_seconds": time.process_time() - cpu_started,
            }
            write_json(staging / "result.json", result, exclusive=True)
            write_json(staging / "completion.json", {
                "status": "complete",
                "comparison_binding": "same ordered Confirm768, rows, mask, scorer and exact LIN prediction SHA",
                "confirm_read": True,
                "tuning_on_confirm": False,
            }, exclusive=True)
        finally:
            reader.close()

    published = execute_evidence_transaction(LIN_RESIDUAL_OUTPUT, execute, probe)
    result = _read(LIN_RESIDUAL_OUTPUT / "result.json")
    return {**result, "publication": published}


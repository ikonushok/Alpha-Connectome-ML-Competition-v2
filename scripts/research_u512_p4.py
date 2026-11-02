"""Freeze and score the saved P2 controls and P4 ablations on exact U512."""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

# Preserve the verified Windows DLL load order.
import lightgbm  # noqa: F401
import numpy as np
import torch

import research_ablation as p4
import research_followup as followup
import research_u512 as common
from alpha_connectome.data import SEQUENCE_LENGTH
from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome.research import MOMENT_NAMES, canonical_hash, file_hash


CONFIG = ROOT / "configs/universal_compare_u512.json"
FREEZE = ROOT / "configs/universal_compare_u512.p4.freeze.json"
OUTPUT = ROOT / "artifacts/runs/universal_compare_u512_20261102/p4"
EVIDENCE = ROOT / "artifacts/runs/research_20261101"
P2_KEYS = ("P2-LGB", "P2-GRU-S17")
P4_KEYS = tuple(p4.RECIPES)
BLENDS = {
    "P2-LGB+GRU17-50-50": ("P2-LGB", "P2-GRU-S17"),
    **{f"{key}+P2-LGB-50-50": (key, "P2-LGB") for key in P4_KEYS},
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def selection_path(stage: str, key: str) -> Path:
    return EVIDENCE / stage / "selections" / f"{key}.json"


def checkpoint_path(stage: str, key: str, selection: dict) -> Path:
    if stage == "P2":
        return ROOT / selection["checkpoint"]["path"]
    return ROOT / selection["checkpoint"]


def compare_path(stage: str, key: str, selection: dict) -> Path:
    if stage == "P2":
        return EVIDENCE / selection["attempt_dir"] / "compare/predictions.npy"
    return EVIDENCE / stage / "compare" / key / "predictions.npy"


def frozen_files() -> dict[str, str]:
    paths = [CONFIG, Path(__file__), ROOT / "scripts/research_u512.py",
             ROOT / "scripts/research_ablation.py",
             EVIDENCE / "P2/protocol.json", EVIDENCE / "P4/protocol.json",
             EVIDENCE / "P2/scaler_X0.npz", EVIDENCE / "P2/scaler_X1.npz"]
    for stage, keys in (("P2", P2_KEYS), ("P4", P4_KEYS)):
        for key in keys:
            selection = read(selection_path(stage, key))
            paths.extend((selection_path(stage, key), checkpoint_path(stage, key, selection),
                          compare_path(stage, key, selection)))
    modules = [followup.module_for("lgb"), followup.module_for("gru")]
    modules.extend(p4.module_and_model(key)[0] for key in P4_KEYS)
    paths.extend(Path(inspect.getfile(module)) for module in modules)
    return {path.relative_to(ROOT).as_posix(): file_hash(path)
            for path in sorted(set(paths))}


def freeze() -> dict:
    if FREEZE.exists():
        raise FileExistsError(f"refuse overwrite: {FREEZE}")
    config = read(CONFIG)
    payload = dict(config)
    expected = payload.pop("payload_sha256")
    if canonical_hash(payload) != expected:
        raise ValueError("U512 config payload changed")
    u512 = set(map(int, config["ordered_seq_ix"]))
    overlaps = {}
    for stage in ("P2", "P4"):
        protocol = read(EVIDENCE / stage / "protocol.json")
        overlaps[stage] = {role: len(u512 & set(map(int, ids)))
                           for role, ids in protocol["memberships"].items()}
    forbidden_roles = {"fit", "tune", "compare", "meta_fit", "meta_tune"}
    if any(count for stage in overlaps.values() for role, count in stage.items()
           if role in forbidden_roles):
        raise ValueError(f"training/evaluation membership overlaps U512: {overlaps}")
    result = {
        "schema": "universal_comparison_u512_p4_freeze_v1",
        "status": "frozen",
        "run_permission": True,
        "training_permission": False,
        "user_command": "freeze U512; recalculate inference into docs/model_results.md",
        "scope": "saved P2 controls and four saved P4 ablations with fixed 50/50 blends",
        "membership_sha256": config["membership_sha256"],
        "u512_config_sha256": file_hash(CONFIG),
        "membership_overlap_counts": overlaps,
        "reserved_confirm_note": (
            "P4 confirm contains U512 but remained closed and was not used for fit, "
            "Tune/Compare selection, or historical scoring"
        ),
        "base_models": [*P2_KEYS, *P4_KEYS],
        "blends": BLENDS,
        "files_sha256": frozen_files(),
        "validation_gate": {
            "require_exact_saved_compare_parity_on_first_sequence": True,
            "undefined_metric": "fail",
            "incomplete_rows": "fail",
        },
        "resource_policy": {
            "foreign_processes": "telemetry only; not a blocker",
            "numeric_limits_installed": False,
        },
    }
    result["payload_sha256"] = canonical_hash(result)
    write(FREEZE, result)
    return result


def validate_freeze() -> tuple[dict, dict]:
    config, frozen = read(CONFIG), read(FREEZE)
    payload = dict(frozen)
    expected = payload.pop("payload_sha256")
    if canonical_hash(payload) != expected:
        raise ValueError("P4 U512 freeze payload changed")
    if (frozen.get("status") != "frozen" or frozen.get("run_permission") is not True
            or frozen.get("membership_sha256") != config["membership_sha256"]
            or frozen.get("u512_config_sha256") != file_hash(CONFIG)):
        raise ValueError("P4 U512 freeze binding differs")
    for name, digest in frozen["files_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"frozen P4 input changed: {name}")
    return config, frozen


def p2_predictor(key: str):
    selected = read(selection_path("P2", key))
    entry = selected["entry"]
    for name, digest in selected["artifacts"].items():
        if file_hash(EVIDENCE / name) != digest:
            raise ValueError(f"selected P2 artifact changed: {key}: {name}")
    model_dir = EVIDENCE / selected["model_dir"]
    if entry["family"] == "lgb":
        return followup.module_for("lgb").load_lgb(model_dir).predict_sequence
    followup.configure_runtime("cuda:0")
    module = followup.module_for(entry["family"])
    model = module.build_model(seed=entry["seed"])
    checkpoint = torch.load(checkpoint_path("P2", key, selected), map_location="cpu",
                            weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to("cuda:0").eval()
    return module.make_predictor(model, device="cuda:0")


def p4_predictor(key: str):
    selected = read(selection_path("P4", key))
    module, model = p4.module_and_model(key)
    checkpoint = torch.load(checkpoint_path("P4", key, selected), map_location="cpu",
                            weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.to("cuda:0").eval()
    return module.make_predictor(model, device="cuda:0")


def p2_scalers() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    result = {}
    for representation in ("X0", "X1"):
        with np.load(EVIDENCE / f"P2/scaler_{representation}.npz") as arrays:
            result[representation] = (arrays["mean"].copy(), arrays["scale"].copy())
    return result


def features(store: common.U512Store, raw: np.ndarray, representation: str,
             scalers: dict) -> np.ndarray:
    mean, scale = scalers[representation]
    values = (common.expanded_features(raw, representation) - mean) / scale
    if not np.isfinite(values).all():
        raise ValueError("nonfinite standardized P2/P4 features")
    return values


def prediction(predictor, values: np.ndarray, key: str) -> np.ndarray:
    result = np.asarray(predictor(values), np.float32)
    if result.shape != (SEQUENCE_LENGTH, 2) or not np.isfinite(result).all():
        raise ValueError(f"invalid prediction: {key}")
    return result


def exact_compare_parity(store: common.U512Store, predictors: dict, scalers: dict) -> dict:
    seq_ix = int(read(EVIDENCE / "P4/protocol.json")["memberships"]["compare"][0])
    raw, _, _ = store.sequence(seq_ix)
    x0, x1 = features(store, raw, "X0", scalers), features(store, raw, "X1", scalers)
    result = {}
    for key, predictor in predictors.items():
        representation = "X1" if key == "P2-LGB" else "X0"
        current = prediction(predictor, x1 if representation == "X1" else x0, key)
        stage = "P2" if key in P2_KEYS else "P4"
        selected = read(selection_path(stage, key))
        saved = np.load(compare_path(stage, key, selected), mmap_mode="r")
        expected = saved[0] if saved.ndim == 3 else saved[:SEQUENCE_LENGTH]
        equal = bool(np.array_equal(current, expected))
        result[key] = {"seq_ix": seq_ix, "byte_equal_values": equal,
                       "max_abs": float(np.max(np.abs(current.astype(np.float64)
                                                       - expected.astype(np.float64))))}
        if not equal:
            raise ValueError(f"saved Compare parity failed: {key}: {result[key]}")
    return result


def run() -> dict:
    config, frozen = validate_freeze()
    if OUTPUT.exists():
        raise FileExistsError(f"refuse overwrite: {OUTPUT}")
    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    store = None
    predictors = {}
    writers = {}
    started = time.monotonic()
    base_keys = [*P2_KEYS, *P4_KEYS]
    names = [*base_keys, *BLENDS]
    metrics = {name: GlobalWeightedPearson() for name in names}
    moments = {name: [] for name in names}
    rows = []
    try:
        predictors = {key: p2_predictor(key) for key in P2_KEYS}
        predictors.update({key: p4_predictor(key) for key in P4_KEYS})
        store = common.U512Store(config)
        scalers = p2_scalers()
        parity = exact_compare_parity(store, predictors, scalers)
        for name in names:
            directory = temporary / name
            directory.mkdir()
            writers[name] = np.lib.format.open_memmap(
                directory / "predictions.npy", mode="w+", dtype=np.float32,
                shape=(config["processed_rows"], 2),
            )
        for index, seq_ix in enumerate(config["ordered_seq_ix"]):
            raw, targets, mask = store.sequence(seq_ix)
            x0, x1 = features(store, raw, "X0", scalers), features(store, raw, "X1", scalers)
            values = {
                "P2-LGB": prediction(predictors["P2-LGB"], x1, "P2-LGB"),
                "P2-GRU-S17": prediction(predictors["P2-GRU-S17"], x0, "P2-GRU-S17"),
            }
            for key in P4_KEYS:
                values[key] = prediction(predictors[key], x0, key)
            for name, pair in BLENDS.items():
                values[name] = common.blend(values[pair[0]], values[pair[1]])
            current_rows = None
            start = index * SEQUENCE_LENGTH
            for name in names:
                writers[name][start:start + SEQUENCE_LENGTH] = values[name]
                metrics[name].update(targets, values[name], mask)
                packed, count = common.sequence_moments(targets, values[name], mask)
                moments[name].append(packed)
                current_rows = count if current_rows is None else current_rows
                if count != current_rows:
                    raise ValueError("P4 U512 row count differs between models")
            rows.append(current_rows)
            if (index + 1) % 16 == 0:
                print(json.dumps({"stage": "P4-U512", "sequences": index + 1,
                                  "total": 512}), flush=True)
        control = read(ROOT / "artifacts/runs/universal_compare_u512_20261102/"
                       "control_lgb_gru17/metrics.json")["wp"]
        summary = {
            "schema": "universal_comparison_u512_p4_v1",
            "status": "complete",
            "membership_sha256": config["membership_sha256"],
            "sequence_count": 512,
            "processed_rows": config["processed_rows"],
            "scored_rows": config["scored_rows"],
            "freeze_sha256": file_hash(FREEZE),
            "saved_compare_parity": parity,
            "wall_seconds": time.monotonic() - started,
            "models": {},
        }
        for name in names:
            writers[name].flush()
            del writers[name]
            directory = temporary / name
            result = {**metrics[name].result(), "processed_rows": config["processed_rows"],
                      "sequence_count": 512, "membership_sha256": config["membership_sha256"]}
            if result["undefined_targets"] or result["rows"] != config["scored_rows"]:
                raise ValueError(f"undefined or incomplete P4 U512 metric: {name}")
            np.savez(directory / "moments.npz",
                     seq_ix=np.asarray(config["ordered_seq_ix"], np.int64),
                     moments=np.stack(moments[name]), rows=np.asarray(rows, np.int64),
                     names=np.asarray(MOMENT_NAMES))
            result["predictions_sha256"] = file_hash(directory / "predictions.npy")
            result["moments_sha256"] = file_hash(directory / "moments.npz")
            result["delta_mean_to_control"] = result["wp"] - control
            write(directory / "metrics.json", result)
            summary["models"][name] = result
        write(temporary / "result.json", summary)
        os.replace(temporary, OUTPUT)
        return summary
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    finally:
        for writer in writers.values():
            try:
                writer.flush()
            except BaseException:
                pass
        if store is not None:
            store.close()
        for predictor in predictors.values():
            close = getattr(predictor, "close", None)
            if callable(close):
                close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "validate"))
    command = parser.parse_args().command
    if command == "freeze":
        result = freeze()
    elif command == "run":
        result = run()
    else:
        config, frozen = validate_freeze()
        result = {"status": "PASS", "membership_sha256": config["membership_sha256"],
                  "freeze_payload_sha256": frozen["payload_sha256"]}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

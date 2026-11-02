"""Freeze and score the six saved R4 recipes and their fixed blends on U512."""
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

import lightgbm  # noqa: F401
import numpy as np
import torch

import research_r4 as r4
import research_u512_p4 as base
from alpha_connectome.data import SEQUENCE_LENGTH
from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome.research import MOMENT_NAMES, canonical_hash, file_hash


CONFIG = ROOT / "configs/universal_compare_u512.json"
FREEZE = ROOT / "configs/universal_compare_u512.r4.freeze.json"
OUTPUT = ROOT / "artifacts/runs/universal_compare_u512_20261102/r4"
EVIDENCE = ROOT / "artifacts/runs/research_20261101"
R4_KEYS = tuple(r4.RECIPES)
BLENDS = {
    "P2-LGB+GRU17-50-50": ("P2-LGB", "P2-GRU-S17"),
    **{f"{key}+P2-LGB-50-50": (key, "P2-LGB")
       for key in R4_KEYS if key != r4.LGB},
    "R4-LGB-X0+P2-GRU17-50-50": ("R4-LGB-X0", "P2-GRU-S17"),
}


def selected(key: str) -> dict:
    return base.read(EVIDENCE / "R4/selections" / f"{key}.json")


def checkpoint(key: str, selection: dict) -> Path:
    return ROOT / selection["attempt_dir"] / "fit" / selection["choice"]["checkpoint"]


def compare(key: str) -> Path:
    return EVIDENCE / "R4/compare" / key / "predictions.npy"


def frozen_files() -> dict[str, str]:
    paths = [CONFIG, Path(__file__), ROOT / "scripts/research_u512.py",
             ROOT / "scripts/research_u512_p4.py", ROOT / "scripts/research_r4.py",
             EVIDENCE / "P2/protocol.json", EVIDENCE / "R4/protocol.json",
             EVIDENCE / "P2/scaler_X0.npz", EVIDENCE / "P2/scaler_X1.npz"]
    for key in base.P2_KEYS:
        selection = base.read(base.selection_path("P2", key))
        paths.extend((base.selection_path("P2", key),
                      base.checkpoint_path("P2", key, selection),
                      base.compare_path("P2", key, selection)))
    for key in R4_KEYS:
        selection = selected(key)
        paths.extend((EVIDENCE / "R4/selections" / f"{key}.json", compare(key)))
        if key == r4.LGB:
            fit = ROOT / selection["attempt_dir"] / "fit"
            paths.extend((fit / "lgb_model.json", fit / "lgb_t0.txt", fit / "lgb_t1.txt"))
        else:
            paths.append(checkpoint(key, selection))
    modules = [base.followup.module_for("lgb"), base.followup.module_for("gru")]
    modules.extend(r4.module_for(key) for key in R4_KEYS)
    paths.extend(Path(inspect.getfile(module)) for module in modules)
    return {path.relative_to(ROOT).as_posix(): file_hash(path)
            for path in sorted(set(paths))}


def freeze() -> dict:
    if FREEZE.exists():
        raise FileExistsError(f"refuse overwrite: {FREEZE}")
    config = base.read(CONFIG)
    payload = dict(config)
    expected = payload.pop("payload_sha256")
    if canonical_hash(payload) != expected:
        raise ValueError("U512 config payload changed")
    u512 = set(map(int, config["ordered_seq_ix"]))
    overlaps = {}
    for stage in ("P2", "R4"):
        protocol = base.read(EVIDENCE / stage / "protocol.json")
        overlaps[stage] = {role: len(u512 & set(map(int, ids)))
                           for role, ids in protocol["memberships"].items()}
    forbidden = {"fit", "tune", "compare", "meta_fit", "meta_tune"}
    if any(count for roles in overlaps.values() for role, count in roles.items()
           if role in forbidden):
        raise ValueError(f"R4 membership overlaps U512: {overlaps}")
    result = {
        "schema": "universal_comparison_u512_r4_freeze_v1",
        "status": "frozen",
        "run_permission": True,
        "training_permission": False,
        "user_command": "freeze U512; recalculate inference into docs/model_results.md",
        "scope": "saved P2 controls and six saved R4 recipes with fixed 50/50 blends",
        "membership_sha256": config["membership_sha256"],
        "u512_config_sha256": file_hash(CONFIG),
        "membership_overlap_counts": overlaps,
        "reserved_confirm_note": (
            "R4 confirm contains U512 but remained closed and was not used for fit, "
            "Tune/Compare selection, or historical scoring"
        ),
        "base_models": [*base.P2_KEYS, *R4_KEYS],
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
    base.write(FREEZE, result)
    return result


def validate_freeze() -> tuple[dict, dict]:
    config, frozen = base.read(CONFIG), base.read(FREEZE)
    payload = dict(frozen)
    expected = payload.pop("payload_sha256")
    if canonical_hash(payload) != expected:
        raise ValueError("R4 U512 freeze payload changed")
    if (frozen.get("status") != "frozen" or frozen.get("run_permission") is not True
            or frozen.get("membership_sha256") != config["membership_sha256"]
            or frozen.get("u512_config_sha256") != file_hash(CONFIG)):
        raise ValueError("R4 U512 freeze binding differs")
    for name, digest in frozen["files_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"frozen R4 input changed: {name}")
    return config, frozen


def predictor(key: str):
    selection = selected(key)
    module = r4.module_for(key)
    if key == r4.LGB:
        return module.load_lgb(ROOT / selection["attempt_dir"] / "fit").predict_sequence
    _, model = r4.module_and_model(key)
    saved = torch.load(checkpoint(key, selection), map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state"])
    model.to("cuda:0").eval()
    return module.make_predictor(model, device="cuda:0")


def exact_compare_parity(store, predictors: dict, scalers: dict) -> dict:
    seq_ix = int(base.read(EVIDENCE / "R4/protocol.json")["memberships"]["compare"][0])
    raw, _, _ = store.sequence(seq_ix)
    x0 = base.features(store, raw, "X0", scalers)
    x1 = base.features(store, raw, "X1", scalers)
    result = {}
    for key, current_predictor in predictors.items():
        representation = (r4.RECIPES[key]["representation"] if key in R4_KEYS
                          else ("X1" if key == "P2-LGB" else "X0"))
        current = base.prediction(current_predictor, x1 if representation == "X1" else x0, key)
        if key in base.P2_KEYS:
            selection = base.read(base.selection_path("P2", key))
            path = base.compare_path("P2", key, selection)
        else:
            path = compare(key)
        saved = np.load(path, mmap_mode="r")
        expected = saved[0] if saved.ndim == 3 else saved[:SEQUENCE_LENGTH]
        equal = bool(np.array_equal(current, expected))
        result[key] = {"seq_ix": seq_ix, "byte_equal_values": equal,
                       "max_abs": float(np.max(np.abs(current.astype(np.float64)
                                                       - expected.astype(np.float64))))}
        if not equal:
            raise ValueError(f"saved R4 Compare parity failed: {key}: {result[key]}")
    return result


def run() -> dict:
    config, _ = validate_freeze()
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
    bases = [*base.P2_KEYS, *R4_KEYS]
    names = [*bases, *BLENDS]
    metrics = {name: GlobalWeightedPearson() for name in names}
    moments = {name: [] for name in names}
    rows = []
    try:
        predictors = {key: base.p2_predictor(key) for key in base.P2_KEYS}
        predictors.update({key: predictor(key) for key in R4_KEYS})
        store = base.common.U512Store(config)
        scalers = base.p2_scalers()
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
            x0 = base.features(store, raw, "X0", scalers)
            x1 = base.features(store, raw, "X1", scalers)
            values = {
                "P2-LGB": base.prediction(predictors["P2-LGB"], x1, "P2-LGB"),
                "P2-GRU-S17": base.prediction(predictors["P2-GRU-S17"], x0, "P2-GRU-S17"),
            }
            for key in R4_KEYS:
                representation = r4.RECIPES[key]["representation"]
                values[key] = base.prediction(predictors[key], x1 if representation == "X1" else x0, key)
            for name, pair in BLENDS.items():
                values[name] = base.common.blend(values[pair[0]], values[pair[1]])
            count0 = None
            start = index * SEQUENCE_LENGTH
            for name in names:
                writers[name][start:start + SEQUENCE_LENGTH] = values[name]
                metrics[name].update(targets, values[name], mask)
                packed, count = base.common.sequence_moments(targets, values[name], mask)
                moments[name].append(packed)
                count0 = count if count0 is None else count0
                if count != count0:
                    raise ValueError("R4 U512 row count differs between models")
            rows.append(count0)
            if (index + 1) % 16 == 0:
                print(json.dumps({"stage": "R4-U512", "sequences": index + 1,
                                  "total": 512}), flush=True)
        control = base.read(ROOT / "artifacts/runs/universal_compare_u512_20261102/"
                            "control_lgb_gru17/metrics.json")["wp"]
        summary = {
            "schema": "universal_comparison_u512_r4_v1",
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
                raise ValueError(f"undefined or incomplete R4 U512 metric: {name}")
            np.savez(directory / "moments.npz",
                     seq_ix=np.asarray(config["ordered_seq_ix"], np.int64),
                     moments=np.stack(moments[name]), rows=np.asarray(rows, np.int64),
                     names=np.asarray(MOMENT_NAMES))
            result["predictions_sha256"] = file_hash(directory / "predictions.npy")
            result["moments_sha256"] = file_hash(directory / "moments.npz")
            result["delta_mean_to_control"] = result["wp"] - control
            base.write(directory / "metrics.json", result)
            summary["models"][name] = result
        base.write(temporary / "result.json", summary)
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
        for current_predictor in predictors.values():
            close = getattr(current_predictor, "close", None)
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

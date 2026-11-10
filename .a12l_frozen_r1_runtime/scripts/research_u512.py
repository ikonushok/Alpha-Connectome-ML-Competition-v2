"""Run frozen historical P3 pipelines on the one exact U512 comparison set."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_followup as followup  # LightGBM must bind before Torch/PyArrow.
import numpy as np
import pyarrow.parquet as pq

from alpha_connectome.data import SEQUENCE_LENGTH, WARMUP_STEPS, footer_sha256, validate_schema
from alpha_connectome.features import FEATURE_NAMES, TARGET_NAMES
from alpha_connectome.metric import GlobalWeightedPearson
from alpha_connectome.paths import load_data_paths
from alpha_connectome.research import (
    MOMENT_NAMES,
    canonical_hash,
    expanded_features,
    file_hash,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/universal_compare_u512.json"
FREEZE = ROOT / "configs/universal_compare_u512.p3.freeze.json"
OUTPUT = ROOT / "artifacts/runs/universal_compare_u512_20261102/p3"
SOURCE_INDEX = ROOT / "artifacts/runs/research_20261101/source_index.json"
BASES = {
    "P3-R1": "X1",
    "P3-LGB": "X1",
    "P3-GRU-S17": "X0",
    "P3-GRU-S19": "X0",
}
BLENDS = {
    "C0-LGB-S17": ("P3-LGB", "P3-GRU-S17"),
    "C0-LGB-S19": ("P3-LGB", "P3-GRU-S19"),
    "C0-R1-S17": ("P3-R1", "P3-GRU-S17"),
    "C0-R1-S19": ("P3-R1", "P3-GRU-S19"),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def load_frozen_predictor(recipe: str):
    selection_path = (ROOT / "artifacts/runs/research_20261101/P3/selections"
                      / f"{recipe}.json")
    selection = read_json(selection_path)
    entry = selection["entry"]
    for name, digest in selection["artifacts"].items():
        if file_hash(ROOT / "artifacts/runs/research_20261101" / name) != digest:
            raise ValueError(f"selected P3 artifact changed: {recipe}: {name}")
    model_dir = (ROOT / "artifacts/runs/research_20261101"
                 / selection["model_dir"])
    if entry["family"] in followup.NEURAL:
        followup.configure_runtime("cuda:0")
        module = followup.module_for(entry["family"])
        model = module.build_model(seed=entry["seed"])
        checkpoint = followup.torch.load(
            model_dir / selection["choice"]["checkpoint"],
            map_location="cpu", weights_only=True,
        )
        model.load_state_dict(checkpoint["model_state"])
        model.to("cuda:0").eval()
        return module.make_predictor(model, device="cuda:0")
    if entry["family"] == "lgb":
        return followup.module_for("lgb").load_lgb(model_dir).predict_sequence
    with np.load(model_dir / "weights.npz", allow_pickle=False) as arrays:
        model = followup.RidgeModel(
            entry["representation"], arrays["coefficients"], arrays["intercept"]
        )
    return model.predict_sequence


def validate_binding() -> tuple[dict, dict]:
    config, freeze = read_json(CONFIG), read_json(FREEZE)
    payload = dict(config)
    expected = payload.pop("payload_sha256")
    if canonical_hash(payload) != expected:
        raise ValueError("U512 payload changed")
    frozen_payload = dict(freeze)
    frozen_expected = frozen_payload.pop("payload_sha256")
    if canonical_hash(frozen_payload) != frozen_expected:
        raise ValueError("P3 U512 freeze payload changed")
    if (freeze.get("status") != "frozen"
            or freeze.get("run_permission") is not True
            or freeze.get("u512_config_sha256") != file_hash(CONFIG)
            or freeze.get("membership_sha256") != config["membership_sha256"]):
        raise ValueError("P3 U512 freeze differs")
    for name, digest in freeze["sources_sha256"].items():
        if file_hash(ROOT / name) != digest:
            raise ValueError(f"frozen P3 source changed: {name}")
    for recipe, digest in freeze["selections_sha256"].items():
        path = ROOT / f"artifacts/runs/research_20261101/P3/selections/{recipe}.json"
        if file_hash(path) != digest:
            raise ValueError(f"P3 selection changed: {recipe}")
    protocol = read_json(ROOT / "artifacts/runs/research_20261101/P3/protocol.json")
    training = set(sum(protocol["memberships"].values(), []))
    if training & set(config["ordered_seq_ix"]):
        raise ValueError("P3 membership overlaps U512")
    return config, freeze


class U512Store:
    def __init__(self, config: dict):
        self.ids = list(map(int, config["ordered_seq_ix"]))
        self.root = ROOT / "artifacts/runs/research_20261101/P3"
        protocol = read_json(self.root / "protocol.json")
        source = protocol["source"]["observed"]
        self.path = load_data_paths().train
        if (self.path.stat().st_size != source["bytes"]
                or footer_sha256(self.path) != source["footer_sha256"]):
            raise ValueError("train source fingerprint changed")
        self.parquet = pq.ParquetFile(self.path)
        validate_schema(self.parquet.schema_arrow, "train")
        census = read_json(SOURCE_INDEX)["census"]
        if canonical_hash(census) != source["census_sha256"]:
            raise ValueError("source census changed")
        self.index = dict(census)
        self.scalers = {}
        for representation in ("X0", "X1"):
            with np.load(self.root / f"scaler_{representation}.npz") as arrays:
                self.scalers[representation] = (
                    arrays["mean"].copy(), arrays["scale"].copy()
                )

    def close(self) -> None:
        self.parquet.close()

    def sequence(self, seq_ix: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        table = self.parquet.read_row_group(self.index[seq_ix], use_threads=False)
        keys = table["seq_ix"].to_numpy()
        steps = table["step_in_seq"].to_numpy()
        mask = table["need_prediction"].to_numpy()
        if (len(keys) != SEQUENCE_LENGTH or np.any(keys != seq_ix)
                or not np.array_equal(steps, np.arange(SEQUENCE_LENGTH))
                or mask.dtype != np.bool_
                or not np.array_equal(mask, steps >= WARMUP_STEPS)):
            raise ValueError(f"invalid U512 source sequence: {seq_ix}")
        raw = np.column_stack(
            [table[name].to_numpy() for name in FEATURE_NAMES]
        ).astype(np.float32)
        targets = np.column_stack(
            [table[name].to_numpy() for name in TARGET_NAMES]
        ).astype(np.float32)
        if not np.isfinite(raw).all() or not np.isfinite(targets[mask]).all():
            raise ValueError(f"nonfinite U512 source sequence: {seq_ix}")
        return raw, targets, mask

    def features(self, raw: np.ndarray, representation: str) -> np.ndarray:
        mean, scale = self.scalers[representation]
        values = (expanded_features(raw, representation) - mean) / scale
        if not np.isfinite(values).all():
            raise ValueError("nonfinite standardized U512 features")
        return values


def sequence_moments(targets: np.ndarray, predictions: np.ndarray,
                     mask: np.ndarray) -> tuple[np.ndarray, int]:
    metric = GlobalWeightedPearson()
    metric.update(targets, predictions, mask)
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES]), metric.rows


def blend(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.clip(left, -2, 2).astype(np.float32, copy=False)
    right = np.clip(right, -2, 2).astype(np.float32, copy=False)
    return np.clip(np.float32(.5) * left + np.float32(.5) * right,
                   -2, 2).astype(np.float32, copy=False)


def run_p3() -> dict:
    config, freeze = validate_binding()
    if OUTPUT.exists():
        raise FileExistsError(f"refuse overwrite: {OUTPUT}")
    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    predictors = {}
    store = None
    writers = {}
    started = time.monotonic()
    names = [*BASES, *BLENDS]
    metrics = {name: GlobalWeightedPearson() for name in names}
    moments = {name: [] for name in names}
    rows = []
    try:
        predictors = {recipe: load_frozen_predictor(recipe) for recipe in BASES}
        store = U512Store(config)
        for name in names:
            directory = temporary / name
            directory.mkdir()
            writers[name] = np.lib.format.open_memmap(
                directory / "predictions.npy", mode="w+", dtype=np.float32,
                shape=(config["processed_rows"], 2),
            )
        for index, seq_ix in enumerate(config["ordered_seq_ix"]):
            raw, targets, mask = store.sequence(seq_ix)
            x0, x1 = store.features(raw, "X0"), store.features(raw, "X1")
            predictions = {}
            for recipe, representation in BASES.items():
                values = x0 if representation == "X0" else x1
                prediction = np.asarray(predictors[recipe](values), np.float32)
                if prediction.shape != (20_000, 2) or not np.isfinite(prediction).all():
                    raise ValueError(f"invalid U512 prediction: {recipe}")
                predictions[recipe] = prediction
            for name, pair in BLENDS.items():
                predictions[name] = blend(predictions[pair[0]], predictions[pair[1]])
            sequence_rows = None
            for name in names:
                start = index * SEQUENCE_LENGTH
                writers[name][start:start + SEQUENCE_LENGTH] = predictions[name]
                metrics[name].update(targets, predictions[name], mask)
                packed, current_rows = sequence_moments(targets, predictions[name], mask)
                moments[name].append(packed)
                sequence_rows = current_rows if sequence_rows is None else sequence_rows
                if current_rows != sequence_rows:
                    raise ValueError("U512 sequence row count differs between models")
            rows.append(sequence_rows)
            if (index + 1) % 16 == 0:
                print(json.dumps({"stage": "P3-U512", "sequences": index + 1,
                                  "total": 512}), flush=True)
        summary = {
            "schema": "universal_comparison_u512_p3_v1",
            "status": "complete",
            "membership_sha256": config["membership_sha256"],
            "sequence_count": 512,
            "processed_rows": config["processed_rows"],
            "scored_rows": config["scored_rows"],
            "freeze_sha256": file_hash(FREEZE),
            "wall_seconds": time.monotonic() - started,
            "models": {},
        }
        for name in names:
            writers[name].flush()
            del writers[name]
            directory = temporary / name
            result = {
                **metrics[name].result(),
                "processed_rows": config["processed_rows"],
                "sequence_count": 512,
                "membership_sha256": config["membership_sha256"],
            }
            if result["undefined_targets"] or result["rows"] != config["scored_rows"]:
                raise ValueError(f"undefined or incomplete U512 metric: {name}")
            np.savez(directory / "moments.npz",
                     seq_ix=np.asarray(config["ordered_seq_ix"], np.int64),
                     moments=np.stack(moments[name]), rows=np.asarray(rows, np.int64),
                     names=np.asarray(MOMENT_NAMES))
            result["predictions_sha256"] = file_hash(directory / "predictions.npy")
            result["moments_sha256"] = file_hash(directory / "moments.npz")
            write_json(directory / "metrics.json", result)
            summary["models"][name] = result
        expected_control = (ROOT / "artifacts/runs/universal_compare_u512_20261102/"
                            "control_lgb_gru17/predictions.npy")
        if file_hash(temporary / "C0-LGB-S17/predictions.npy") != file_hash(expected_control):
            raise ValueError("P3 control inference is not byte-identical to saved U512 control")
        control = summary["models"]["C0-LGB-S17"]["wp"]
        for result in summary["models"].values():
            result["delta_mean_to_control"] = result["wp"] - control
        write_json(temporary / "result.json", summary)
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
    parser.add_argument("command", choices=("p3",))
    command = parser.parse_args().command
    result = run_p3() if command == "p3" else None
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

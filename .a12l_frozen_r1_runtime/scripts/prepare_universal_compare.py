"""Materialize and validate exact U512 views of already saved wave2 predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.research import (  # noqa: E402
    MOMENT_NAMES,
    bootstrap_scores,
    canonical_hash,
    file_hash,
)

CONFIG = ROOT / "configs/universal_compare_u512.json"
OUTPUT = ROOT / "artifacts/runs/universal_compare_u512_20261102"
SOURCES = {
    "control_lgb_gru17": ROOT / (
        "artifacts/runs/global_scale_specialists_residual_20261101/"
        "comparable_confirm_v4/control"
    ),
    "five_plus_two_lin": ROOT / (
        "artifacts/runs/global_scale_specialists_residual_20261101/"
        "comparable_confirm_v4/candidate"
    ),
    "l08_lin_residual_gru8": ROOT / (
        "artifacts/runs/lin_residual_gru_20261102/comparable_confirm/candidate"
    ),
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def binding() -> tuple[dict, list[int], list[int]]:
    config = read_json(CONFIG)
    payload = dict(config)
    expected = payload.pop("payload_sha256")
    if canonical_hash(payload) != expected:
        raise ValueError("U512 payload SHA differs")
    selected = list(map(int, config["ordered_seq_ix"]))
    source_path = ROOT / config["selection"]["source_path"]
    source = read_json(source_path)["memberships"]["confirm"]
    if (len(selected) != 512 or len(selected) != len(set(selected))
            or canonical_hash(selected) != config["membership_sha256"]
            or canonical_hash(source)
                != config["selection"]["source_ordered_membership_sha256"]
            or not set(selected) <= set(source)):
        raise ValueError("U512 ordered membership differs")
    positions = {seq: index for index, seq in enumerate(source)}
    return config, source, [positions[seq] for seq in selected]


def derive() -> dict:
    config, source_ids, selected_positions = binding()
    if OUTPUT.exists():
        raise FileExistsError(f"refuse overwrite: {OUTPUT}")
    temporary = OUTPUT.with_name(OUTPUT.name + ".tmp")
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    summary = {
        "schema": "universal_comparison_u512_result_v1",
        "status": "complete",
        "membership_sha256": config["membership_sha256"],
        "sequence_count": config["sequence_count"],
        "processed_rows": config["processed_rows"],
        "scored_rows": config["scored_rows"],
        "config_sha256": file_hash(CONFIG),
        "models": {},
    }
    try:
        for name, source in SOURCES.items():
            metrics_path = source / "metrics.json"
            moments_path = source / "moments.npz"
            predictions_path = source / "predictions.npy"
            old_metrics = read_json(metrics_path)
            if (old_metrics.get("sequence_count") != 768
                    or old_metrics.get("rows") != 15_283_968
                    or old_metrics.get("moments_sha256") != file_hash(moments_path)
                    or old_metrics.get("predictions_sha256") != file_hash(predictions_path)):
                raise ValueError(f"saved wave2 source differs: {name}")
            with np.load(moments_path, allow_pickle=False) as arrays:
                if (not np.array_equal(arrays["seq_ix"], source_ids)
                        or not np.array_equal(arrays["names"], MOMENT_NAMES)
                        or np.any(arrays["rows"] != 19_901)):
                    raise ValueError(f"source moments binding differs: {name}")
                moments = arrays["moments"][selected_positions].copy()
                rows = arrays["rows"][selected_positions].copy()
            score = bootstrap_scores(moments, np.arange(512)[None, :])[0]
            directory = temporary / name
            directory.mkdir()
            np.savez(directory / "moments.npz",
                     seq_ix=np.asarray(config["ordered_seq_ix"], np.int64),
                     moments=moments, rows=rows,
                     names=np.asarray(MOMENT_NAMES))
            source_predictions = np.load(predictions_path, mmap_mode="r")
            if source_predictions.shape not in ((768, 20_000, 2),
                                                 (768 * 20_000, 2)):
                raise ValueError(f"source prediction shape differs: {name}")
            source_predictions = source_predictions.reshape(768, 20_000, 2)
            target = np.lib.format.open_memmap(
                directory / "predictions.npy", mode="w+", dtype=np.float32,
                shape=(512 * 20_000, 2),
            ).reshape(512, 20_000, 2)
            for output_index, source_index in enumerate(selected_positions):
                target[output_index] = source_predictions[source_index]
            target.flush()
            del target, source_predictions
            metrics = {
                "wp_t0": float(score[0]),
                "wp_t1": float(score[1]),
                "wp": float(score.mean()),
                "rows": config["scored_rows"],
                "processed_rows": config["processed_rows"],
                "undefined_targets": [],
                "sequence_count": 512,
                "membership_sha256": config["membership_sha256"],
                "predictions_sha256": file_hash(directory / "predictions.npy"),
                "moments_sha256": file_hash(directory / "moments.npz"),
            }
            write_json(directory / "metrics.json", metrics)
            provenance = {
                "source": source.relative_to(ROOT).as_posix(),
                "source_metrics_sha256": file_hash(metrics_path),
                "source_moments_sha256": file_hash(moments_path),
                "source_predictions_sha256": file_hash(predictions_path),
                "selection_positions_sha256": canonical_hash(selected_positions),
                "config_sha256": file_hash(CONFIG),
            }
            write_json(directory / "provenance.json", provenance)
            summary["models"][name] = {
                "metrics": metrics,
                "metrics_sha256": file_hash(directory / "metrics.json"),
                "provenance_sha256": file_hash(directory / "provenance.json"),
            }
        control = summary["models"]["control_lgb_gru17"]["metrics"]["wp"]
        for value in summary["models"].values():
            value["delta_mean_to_control"] = value["metrics"]["wp"] - control
        write_json(temporary / "result.json", summary)
        os.replace(temporary, OUTPUT)
    except BaseException:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return summary


def validate() -> dict:
    config, _, _ = binding()
    result = read_json(OUTPUT / "result.json")
    if (result.get("status") != "complete"
            or result.get("membership_sha256") != config["membership_sha256"]
            or result.get("sequence_count") != 512
            or set(result.get("models", {})) != set(SOURCES)):
        raise ValueError("U512 result binding differs")
    for name, value in result["models"].items():
        directory = OUTPUT / name
        metrics = read_json(directory / "metrics.json")
        if (value["metrics"] != metrics
                or value["metrics_sha256"] != file_hash(directory / "metrics.json")
                or value["provenance_sha256"] != file_hash(directory / "provenance.json")
                or metrics["moments_sha256"] != file_hash(directory / "moments.npz")
                or metrics["predictions_sha256"] != file_hash(directory / "predictions.npy")):
            raise ValueError(f"U512 artifact differs: {name}")
        with np.load(directory / "moments.npz", allow_pickle=False) as arrays:
            if (canonical_hash(arrays["seq_ix"].tolist()) != config["membership_sha256"]
                    or int(arrays["rows"].sum()) != config["scored_rows"]):
                raise ValueError(f"U512 moments differ: {name}")
            score = bootstrap_scores(
                arrays["moments"], np.arange(512)[None, :]
            )[0]
        if not np.allclose(score, [metrics["wp_t0"], metrics["wp_t1"]],
                           rtol=0, atol=1e-15):
            raise ValueError(f"U512 score differs: {name}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("derive", "validate"))
    command = parser.parse_args().command
    result = derive() if command == "derive" else validate()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

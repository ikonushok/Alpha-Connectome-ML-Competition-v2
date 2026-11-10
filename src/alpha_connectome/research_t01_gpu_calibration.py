"""Fail-closed A16-GPU-R1 calibration on exact ordered U512."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

import lightgbm  # Windows DLL order: LightGBM must load before Torch/CatBoost.
import numpy as np

from .metric import GlobalWeightedPearson
from .research import MOMENT_NAMES


ROOT = Path(__file__).resolve().parents[2]
FREEZE = ROOT / "configs/research_v2_t01_gpu_control_calibration_v1.freeze.json"
AUTHORIZATION = ROOT / "configs/research_v2_t01_gpu_control_calibration_v1.authorization.json"
U512 = ROOT / "configs/universal_compare_u512.json"
OUTPUT = ROOT / "artifacts/runs/research_v2/T01/a16_gpu_u512_calibration_20261106"
PREDICTIONS = OUTPUT / "predictions.npy"
PROGRESS = OUTPUT / "progress.json"
COMPLETE = OUTPUT / "complete.json"
METRICS = OUTPUT / "metrics.json"
MOMENTS = OUTPUT / "moments.npz"
PREFLIGHT = OUTPUT / "preflight.json"
LEDGER = OUTPUT / "ledger.jsonl"
SEQUENCE_LENGTH = 20_000


def _now(): return datetime.now(timezone.utc).isoformat()
def _read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                 ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _ledger(event, **details):
    previous, index = "0" * 64, 0
    if LEDGER.exists():
        for expected, line in enumerate(LEDGER.read_text(encoding="utf-8").splitlines()):
            record = json.loads(line); digest = record.pop("sha256")
            if record["index"] != expected or record["previous_sha256"] != previous or _canonical(record) != digest:
                raise ValueError("calibration ledger changed")
            previous, index = digest, expected + 1
    record = {"index": index, "previous_sha256": previous, "created_utc": _now(),
              "event": event, **details}
    record["sha256"] = _canonical(record)
    with LEDGER.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    return record


def _verify_authority():
    import importlib.metadata
    import torch
    freeze, authorization = _read(FREEZE), _read(AUTHORIZATION)
    payload = {key: value for key, value in freeze.items() if key != "payload_sha256"}
    if freeze.get("status") != "FROZEN_AWAITING_RUN_PERMISSION" or freeze.get("payload_sha256") != _canonical(payload):
        raise PermissionError("calibration freeze is not exact")
    required = {"data_read": True, "gpu_inference": True, "target_read": True, "scoring": True,
                "fit": False, "selection": False, "submission": False, "git_publish": False}
    if (authorization.get("status") != "authorized" or authorization.get("freeze_sha256") != _sha(FREEZE)
            or any(authorization.get(key) != value for key, value in required.items())):
        raise PermissionError("calibration authorization differs from freeze")
    membership = _read(U512)
    if (freeze["membership"]["file_sha256"] != _sha(U512)
            or freeze["membership"]["membership_sha256"] != membership["membership_sha256"]
            or len(membership["ordered_seq_ix"]) != 512):
        raise ValueError("U512 binding changed")
    for name, digest in freeze["model"]["artifact_sha256"].items():
        if _sha(ROOT / name) != digest:
            raise ValueError(f"A16 artifact changed: {name}")
    inference = freeze["inference"]
    if (_sha(ROOT / inference["backend"]) != inference["backend_sha256"]
            or _sha(ROOT / inference["tree_backend"]) != inference["tree_backend_sha256"]
            or _sha(ROOT / inference["calibration_runner"]) != inference["calibration_runner_sha256"]
            or _sha(ROOT / inference["authorized_reader"]) != inference["authorized_reader_sha256"]
            or _sha(ROOT / freeze["metric"]["scorer"]) != freeze["metric"]["scorer_sha256"]):
        raise ValueError("calibration code binding changed")
    actual = {"device_name": torch.cuda.get_device_name(0),
              "compute_capability": list(torch.cuda.get_device_capability(0)),
              "torch": torch.__version__, "cuda": str(torch.version.cuda),
              "cudnn": torch.backends.cudnn.version(),
              "lightgbm": importlib.metadata.version("lightgbm"),
              "catboost": importlib.metadata.version("catboost")}
    if any(inference[key] != value for key, value in actual.items()):
        raise RuntimeError("CUDA calibration environment differs from freeze")
    return freeze, authorization, membership


def _preflight(freeze):
    import torch
    free_vram, total_vram = torch.cuda.mem_get_info(0)
    disk = shutil.disk_usage(ROOT)
    record = {"created_utc": _now(), "gpu_name": torch.cuda.get_device_name(0),
              "vram_free_bytes": free_vram, "vram_total_bytes": total_vram,
              "disk_free_bytes": disk.free, "prediction_bytes": 81_920_000}
    if free_vram < freeze["resources"]["minimum_free_vram_bytes"]:
        raise RuntimeError("calibration needs at least frozen free VRAM")
    if disk.free - record["prediction_bytes"] < freeze["resources"]["minimum_free_disk_gib"] * 2**30:
        raise RuntimeError("calibration would violate frozen disk guard")
    _write(PREFLIGHT, record)
    return record


def _sequence_sha(value):
    return hashlib.sha256(memoryview(np.ascontiguousarray(value))).hexdigest()


def _moments(metric):
    return np.stack([getattr(metric, name) for name in MOMENT_NAMES])


def run():
    if COMPLETE.exists():
        return _read(COMPLETE)
    freeze, authorization, membership = _verify_authority()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not (OUTPUT / "authorization.snapshot.json").exists():
        _write(OUTPUT / "authorization.snapshot.json", authorization)
        _write(OUTPUT / "freeze.snapshot.json", freeze)
    resources = _preflight(freeze)
    _ledger("calibration_started", resources=resources)

    from .research_t01_refit_runner import AuthorizedReader
    from .research_t01_gpu import A16CudaPredictor
    ids = [int(value) for value in membership["ordered_seq_ix"]]
    if PROGRESS.exists():
        progress = _read(PROGRESS); next_position = int(progress["next_position"])
        sequence_hashes = list(progress["sequence_sha256"])
        predictions = np.load(PREDICTIONS, mmap_mode="r+", allow_pickle=False)
        if next_position != len(sequence_hashes) or predictions.shape != (512, SEQUENCE_LENGTH, 2):
            raise ValueError("invalid calibration resume state")
        for position, digest in enumerate(sequence_hashes):
            if _sequence_sha(predictions[position]) != digest:
                raise ValueError("calibration completed prefix changed")
    else:
        if PREDICTIONS.exists(): raise FileExistsError("unbound calibration predictions")
        predictions = np.lib.format.open_memmap(PREDICTIONS, "w+", np.float32,
                                                (512, SEQUENCE_LENGTH, 2))
        next_position, sequence_hashes = 0, []
        _write(PROGRESS, {"membership_sha256": membership["membership_sha256"],
                          "next_position": 0, "sequence_sha256": []})
    reader = AuthorizedReader({**freeze["data"], **authorization})
    try:
        with A16CudaPredictor() as model:
            for position in range(next_position, 512):
                raw, _targets, _mask = reader.read(ids[position])
                predictions[position] = model.predict(raw)
                predictions.flush()
                sequence_hashes.append(_sequence_sha(predictions[position]))
                _write(PROGRESS, {"membership_sha256": membership["membership_sha256"],
                                  "next_position": position + 1,
                                  "sequence_sha256": sequence_hashes})
                if (position + 1) % 16 == 0 or position == 511:
                    _ledger("inference_progress", next_position=position + 1)
        prediction_sha = _sha(PREDICTIONS)
        _ledger("predictions_sealed", predictions_sha256=prediction_sha)

        total = GlobalWeightedPearson()
        sequence_moments = np.empty((512, len(MOMENT_NAMES), 2), np.float64)
        rows = np.empty(512, np.int64)
        for position, seq_ix in enumerate(ids):
            _raw, targets, mask = reader.read(seq_ix)
            total.update(targets, predictions[position], mask)
            one = GlobalWeightedPearson(); one.update(targets, predictions[position], mask)
            sequence_moments[position] = _moments(one); rows[position] = int(mask.sum())
            if (position + 1) % 32 == 0 or position == 511:
                _ledger("scoring_progress", next_position=position + 1)
    finally:
        reader.close()
        predictions.flush(); predictions._mmap.close()
    np.savez(MOMENTS, seq_ix=np.asarray(ids, np.int64), moments=sequence_moments,
             rows=rows, names=np.asarray(MOMENT_NAMES))
    metrics = {**total.result(), "sequence_count": 512,
               "membership_sha256": membership["membership_sha256"],
               "predictions_sha256": prediction_sha, "moments_sha256": _sha(MOMENTS),
               "development_reused": True, "independent_holdout_claim": False}
    if metrics["rows"] != 10_189_312:
        raise ValueError("U512 scored-row count changed")
    _write(METRICS, metrics)
    last = _ledger("calibration_completed", metrics=metrics)
    complete = {"schema": "research_v2_t01_gpu_control_calibration_result_v1",
                "status": "complete", "created_utc": _now(), **metrics,
                "freeze_sha256": _sha(FREEZE), "authorization_sha256": _sha(AUTHORIZATION),
                "preflight_sha256": _sha(PREFLIGHT), "metrics_sha256": _sha(METRICS),
                "ledger_last_event_sha256": last["sha256"], "fit": False,
                "selection": False, "submission": False}
    _write(COMPLETE, complete)
    return complete

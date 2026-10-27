"""Run the exact row callback contract and measure validation cost."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alpha_connectome.data import read_valid_sequence, validate_schema  # noqa: E402
from alpha_connectome.metric import GlobalWeightedPearson  # noqa: E402
from alpha_connectome.paths import load_data_paths  # noqa: E402
from alpha_connectome.submission import (  # noqa: E402
    DataPoint,
    loaded_prediction_model,
    sha256_file,
    validate_prediction,
)


def peak_rss_bytes() -> int | None:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = Counters()
            counters.cb = ctypes.sizeof(counters)
            process = ctypes.windll.kernel32.GetCurrentProcess()
            ok = ctypes.windll.psapi.GetProcessMemoryInfo(
                process, ctypes.byref(counters), counters.cb
            )
            return int(counters.PeakWorkingSetSize) if ok else None
        except (AttributeError, OSError):
            return None
    try:
        import resource

        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (ImportError, OSError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument(
        "--paths",
        type=Path,
        default=ROOT / "configs" / "paths.local.toml",
    )
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=1,
        help="Number of row groups; 0 means all valid sequences",
    )
    parser.add_argument("--start-row-group", type=int, default=0)
    parser.add_argument(
        "--score",
        action="store_true",
        help="Also read targets/is_scored and calculate Global WP",
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    if args.max_sequences < 0 or args.start_row_group < 0:
        parser.error("sequence counts and start row group must be nonnegative")

    paths = load_data_paths(args.paths)
    submission = args.submission.resolve()
    total_started = time.perf_counter()
    cpu_started = time.process_time()
    read_seconds = 0.0
    callback_seconds = 0.0
    rows = 0
    requested_predictions = 0
    prediction_digest = hashlib.sha256()
    metric = GlobalWeightedPearson() if args.score else None

    with pq.ParquetFile(paths.valid) as parquet:
        validate_schema(parquet.schema_arrow, "valid")
        total_sequences = parquet.num_row_groups
        if args.start_row_group >= total_sequences:
            raise ValueError("start row group is outside valid.parquet")
        available = total_sequences - args.start_row_group
        sequence_count = available if args.max_sequences == 0 else min(available, args.max_sequences)
        if sequence_count <= 0:
            raise ValueError("no sequences selected")

        init_started = time.perf_counter()
        with loaded_prediction_model(submission) as model:
            init_seconds = time.perf_counter() - init_started
            for row_group in range(
                args.start_row_group, args.start_row_group + sequence_count
            ):
                read_started = time.perf_counter()
                sequence = read_valid_sequence(
                    parquet, row_group, include_targets=args.score
                )
                read_seconds += time.perf_counter() - read_started
                predictions = (
                    np.zeros((len(sequence.steps), 2), dtype=np.float32)
                    if args.score
                    else None
                )

                callback_started = time.perf_counter()
                predicted_here = 0
                for index in range(len(sequence.steps)):
                    need = bool(sequence.need_prediction[index])
                    value = model.predict(
                        DataPoint(
                            seq_ix=sequence.seq_ix,
                            step_in_seq=int(sequence.steps[index]),
                            need_prediction=need,
                            state=sequence.states[index],
                        )
                    )
                    checked = validate_prediction(value, need)
                    if checked is not None:
                        predicted_here += 1
                        prediction_digest.update(b"\x01")
                        prediction_digest.update(
                            np.asarray(checked, dtype="<f4").tobytes()
                        )
                        if predictions is not None:
                            predictions[index] = checked
                    else:
                        prediction_digest.update(b"\x00")
                callback_seconds += time.perf_counter() - callback_started

                expected_predictions = int(sequence.need_prediction.sum())
                if predicted_here != expected_predictions:
                    raise ValueError(
                        f"row group {row_group}: got {predicted_here} predictions, "
                        f"expected {expected_predictions}"
                    )
                if metric is not None:
                    assert predictions is not None and sequence.targets is not None
                    metric.update(
                        sequence.targets,
                        predictions,
                        sequence.need_prediction,
                        sequence.is_scored,
                    )
                rows += len(sequence.steps)
                requested_predictions += predicted_here

    total_seconds = time.perf_counter() - total_started
    cpu_seconds = time.process_time() - cpu_started
    variable_seconds = max(0.0, total_seconds - init_seconds)
    estimated_full_seconds = init_seconds + variable_seconds * total_sequences / sequence_count
    result = {
        "status": "ok",
        "submission": str(submission),
        "submission_bytes": submission.stat().st_size if submission.is_file() else None,
        "submission_sha256": sha256_file(submission) if submission.is_file() else None,
        "data": str(paths.valid),
        "start_row_group": args.start_row_group,
        "sequences": sequence_count,
        "total_valid_sequences": total_sequences,
        "rows": rows,
        "prediction_rows": requested_predictions,
        "prediction_sha256": prediction_digest.hexdigest(),
        "model_init_seconds": init_seconds,
        "parquet_read_seconds": read_seconds,
        "callback_and_contract_seconds": callback_seconds,
        "total_wall_seconds": total_seconds,
        "process_cpu_seconds": cpu_seconds,
        "estimated_full_valid_seconds": estimated_full_seconds,
        "full_valid_measured": sequence_count == total_sequences and args.start_row_group == 0,
        "peak_rss_bytes": peak_rss_bytes(),
        "score_requested": args.score,
        "score": metric.result() if metric is not None else None,
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
        },
        "warning": (
            "Extrapolation is indicative only; final acceptance requires a full Linux run "
            "with 1 vCPU, 16 GB RAM and no network."
        ),
    }
    payload = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output_json is not None:
        output = args.output_json.resolve()
        if output.exists():
            raise FileExistsError(f"refusing to overwrite: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()


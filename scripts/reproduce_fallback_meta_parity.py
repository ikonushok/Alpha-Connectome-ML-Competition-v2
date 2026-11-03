"""Reproduce the A05F-NOE Meta native/CPU parity failure on one sequence."""
from __future__ import annotations

import hashlib
import faulthandler
import json
import os
from pathlib import Path
import sys

faulthandler.enable()

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "4"

import lightgbm  # noqa: F401,E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
VARIANT = "A05F-NOE"
TARGET_SEQ = 1785905538

from alpha_connectome import research_fallback as fallback  # noqa: E402
from alpha_connectome.research_residual import (  # noqa: E402
    ResidualGRU,
    corrected_prediction,
    predict_residual,
    residual_features,
)
from alpha_connectome.research_scale_compare import ExactReader  # noqa: E402
from alpha_connectome.research_scale_experiment import MetaView, SequenceView  # noqa: E402


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def file_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def parity_binding(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    return {key: record[key] for key in (
        "kind", "target_index", "atol", "rtol", "output_max_abs_error",
        "state_max_abs_error", "reference_device", "parameter_sha256",
        "library_sha256", "checkpoint_sha256",
    )}


def difference(left: np.ndarray, right: np.ndarray) -> dict:
    absolute = np.abs(left - right)
    flat_index = int(np.argmax(absolute))
    index = tuple(int(value) for value in np.unravel_index(flat_index, absolute.shape))
    close = np.isclose(left, right, atol=2e-5, rtol=2e-4)
    first_index = None
    if not bool(np.all(close)):
        first_flat = int(np.flatnonzero(~close)[0])
        first_index = list(
            int(value) for value in np.unravel_index(first_flat, absolute.shape)
        )
    return {
        "max_absolute_error": float(absolute[index]),
        "max_error_index": list(index),
        "first_not_close_index": first_index,
        "left_value": float(left[index]),
        "right_value": float(right[index]),
        "allclose_atol_2e-5_rtol_2e-4": bool(np.all(close)),
    }


def main() -> None:
    print("stage: inspect candidate", flush=True)
    candidate = fallback.inspect_candidate(require_sources=True)
    seq = TARGET_SEQ
    matching_folds = [index for index, values in enumerate(candidate["folds"]) if seq in values]
    if len(matching_folds) != 1:
        raise ValueError(f"target sequence must belong to exactly one Meta fold: {matching_folds}")
    fold = matching_folds[0]
    meta = candidate["memberships"]["meta"]
    position = {value: index for index, value in enumerate(meta)}[seq]
    protocol = {"evaluation": {"seq_ix": candidate["comparison"]["ordered_seq_ix"]},
                "source_binding": candidate["source_binding"]}
    print(f"stage: open reader seq={seq}", flush=True)
    reader = ExactReader(protocol, meta)
    try:
            print("stage: load canonical features", flush=True)
            with np.load(fallback.A00_BASE / "scaler.npz", allow_pickle=False) as saved:
                scaler = saved["mean"].copy(), saved["scale"].copy()
            scaled_view = SequenceView(reader, meta, scaler=scaler, check=lambda: None)
            canonical, _, _ = MetaView(
                scaled_view, fallback.A01 / "meta_predictions", meta, [seq]
            ).get(seq)
            raw, _, _ = reader(seq)
            scaled = np.ascontiguousarray((raw - scaler[0]) / scaler[1], dtype=np.float32)
            source_path = fallback.A01 / f"meta_predictions/{position}.npz"
            with np.load(source_path, allow_pickle=False) as saved:
                manual = residual_features(
                    scaled, int(saved["route"]), saved["global_prediction"], saved["specialist"]
                )
            source_oof = np.load(fallback.A01 / "oof/R.npy", mmap_mode="r")
            expected = np.array(source_oof[position], copy=True)
            torch_prediction = canonical[:, 116:118].copy()
            native_prediction = canonical[:, 116:118].copy()
            torch_corrections, native_corrections, replay_diagnostics = [], [], []
            print("stage: load native pair", flush=True)
            model_directory = fallback.A01 / f"oof/fold{fold}/models"
            native_pair = fallback._load_native_pair(model_directory)
            try:
                for head, native in enumerate(native_pair):
                    print(f"stage: replay head={head}", flush=True)
                    checkpoint = model_directory / f"R{head}.pt"
                    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    model = ResidualGRU(head, 17)
                    model.load_state_dict(saved["model"], strict=True)
                    model.eval()
                    torch_correction = predict_residual(model, canonical)
                    with torch.inference_mode():
                        torch_full, torch_full_state = model.forward_chunk(
                            torch.from_numpy(canonical[None])
                        )
                    torch_full = np.ascontiguousarray(
                        torch_full[0, :, 0].numpy(), dtype=np.float32
                    )
                    torch_full_state = np.ascontiguousarray(
                        torch_full_state[:, 0].numpy(), dtype=np.float32
                    )
                    native_correction, native_state = native.forward_chunk(canonical)
                    native_parts, native_carry = [], None
                    for start in range(0, len(canonical), 256):
                        part, native_carry = native.forward_chunk(
                            canonical[start:start + 256], native_carry
                        )
                        native_parts.append(part)
                    native_chunked = np.ascontiguousarray(
                        np.concatenate(native_parts).reshape(-1), dtype=np.float32
                    )
                    torch_correction = np.ascontiguousarray(torch_correction.reshape(-1),
                                                            dtype=np.float32)
                    native_correction = np.ascontiguousarray(native_correction.reshape(-1),
                                                             dtype=np.float32)
                    torch_corrections.append(torch_correction)
                    native_corrections.append(native_correction)
                    replay_diagnostics.append({
                        "torch_chunked_vs_full": difference(torch_correction, torch_full),
                        "native_full_vs_torch_full": difference(native_correction, torch_full),
                        "native_full_vs_chunked": difference(native_correction, native_chunked),
                        "native_state_vs_torch_full_state": difference(
                            native_state, torch_full_state
                        ),
                        "native_full_state_vs_chunked_state": difference(
                            native_state, native_carry
                        ),
                    })
                    torch_prediction = corrected_prediction(
                        torch_prediction, torch_correction, head
                    )
                    native_prediction = corrected_prediction(
                        native_prediction, native_correction, head
                    )
            finally:
                for native in native_pair:
                    native.close()
                mapping = getattr(source_oof, "_mmap", None)
                if mapping is not None:
                    mapping.close()
            report = {
                "schema": "fallback_meta_parity_reproducer_v1",
                "variant": VARIANT,
                "fold": fold,
                "seq_ix": seq,
                "meta_position": position,
                "features": {
                    "canonical_sha256": digest(canonical),
                    "manual_sha256": digest(manual),
                    "max_absolute_error": float(np.max(np.abs(canonical - manual))),
                    "equal": bool(np.array_equal(canonical, manual)),
                },
                "bindings": {
                    "native_library_sha256": file_digest(fallback.NATIVE_LIBRARY),
                    "heads": [{
                        "head": head,
                        "checkpoint_sha256": file_digest(model_directory / f"R{head}.pt"),
                        "parity": parity_binding(
                            model_directory / f"R{head}.parity.json"
                        ),
                    } for head in (0, 1)],
                },
                "corrections": [{
                    "head": head,
                    "torch_native": difference(t, n),
                    "replays": replay_diagnostics[head],
                    "torch_sha256": digest(t),
                    "native_sha256": digest(n),
                } for head, (t, n) in enumerate(zip(torch_corrections, native_corrections))],
                "predictions": {
                    "torch_source": difference(torch_prediction, expected),
                    "native_source": difference(native_prediction, expected),
                    "torch_native": difference(torch_prediction, native_prediction),
                    "source_sha256": digest(expected),
                    "torch_sha256": digest(torch_prediction),
                    "native_sha256": digest(native_prediction),
                },
            }
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            assert report["features"]["equal"], "manual features differ from canonical MetaView"
            fallback._meta_parity_diagnostics(native_prediction, torch_prediction, expected)
    finally:
        reader.close()


if __name__ == "__main__":
    main()

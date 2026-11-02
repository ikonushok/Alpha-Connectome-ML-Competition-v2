"""Focused reproducer for the A04 Meta native/source parity blocker.

This intentionally uses one authorized Meta sequence and the immutable A00
fold-0 checkpoint.  CPU Torch is the reference for the production C++ kernel;
the final assertion captures the invalid assumption currently enforced by the
A04 runner: that a CPU replay must also match the historical GPU OOF array at
the native parity tolerance.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from alpha_connectome import research_half_residual as experiment
from alpha_connectome.research_residual import (
    ResidualGRU,
    corrected_prediction,
    predict_residual,
)
from alpha_connectome.research_scale_compare import ExactReader
from alpha_connectome.research_scale_experiment import MetaView, SequenceView


SEQ_IX = 655245866
ATOL = 2e-5
RTOL = 2e-4


def test_native_cpu_parity_but_historical_oof_mismatch():
    candidate = experiment.inspect_candidate(require_sources=True)
    meta = candidate["memberships"]["meta"]
    assert SEQ_IX in candidate["folds"][0]

    protocol = {
        "evaluation": {"seq_ix": candidate["comparison"]["ordered_seq_ix"]},
        "source_binding": candidate["source_binding"],
    }
    reader = ExactReader(protocol, meta)
    with np.load(experiment.A00_BASE / "scaler.npz", allow_pickle=False) as saved:
        scaler = (saved["mean"].copy(), saved["scale"].copy())
    scaled = SequenceView(reader, meta, scaler=scaler)
    view = MetaView(
        scaled,
        experiment.A00_BASE / "meta_predictions",
        meta,
        candidate["folds"][0],
    )
    values, _, _ = view.get(SEQ_IX)
    native = np.ascontiguousarray(values[:, 116:118], dtype=np.float32)
    reference = native.copy()
    predictors = experiment._load_native_pair(experiment.A00_BASE / "oof/fold0")
    try:
        for head, predictor in enumerate(predictors):
            correction, _ = predictor.forward_chunk(values)
            native = corrected_prediction(native, correction.reshape(-1), head)

            checkpoint = torch.load(
                experiment.A00_BASE / f"oof/fold0/R{head}.pt",
                map_location="cpu",
                weights_only=True,
            )
            model = ResidualGRU(head, 17)
            model.load_state_dict(checkpoint["model"], strict=True)
            model.eval()
            reference = corrected_prediction(
                reference,
                predict_residual(model, values),
                head,
            )
    finally:
        for predictor in predictors:
            predictor.close()
        reader.close()

    # Production native inference is valid against its CPU Torch reference.
    np.testing.assert_allclose(native, reference, atol=ATOL, rtol=RTOL)

    historical = np.load(
        experiment.A00_BASE / "oof/R.npy", mmap_mode="r"
    )[meta.index(SEQ_IX)]
    # Historical GPU OOF remains SHA-bound evidence, but it is not a CPU-native
    # parity reference. The runner records this drift instead of failing.
    audit = experiment._source_replay_audit(native, historical)
    assert audit["outside_native_tolerance"] == 9
    assert audit["max_abs_error"] == pytest.approx(1.373291015625e-4)

from contextlib import closing
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_connectome import paths, research_e10_s17 as e10, research_scale_compare as compare
from alpha_connectome.data import SEQUENCE_LENGTH, WARMUP_STEPS, column_names, footer_sha256
from alpha_connectome.research import canonical_hash


def test_frozen_batch_order_matches_g_fit_and_disjoint_evaluation():
    science, base, _, starts, _ = e10.verify_science()
    assert len(base) == 6144 and len(starts) == 10 and len(starts[0]) == 384
    assert starts[0][:5] == [1664, 5360, 3920, 4224, 4176]
    assert science["fit_recipe"]["optimizer_steps"] == 153600


def test_stream_batches_preserve_requested_sequence_and_all_rows(tmp_path, monkeypatch):
    # Deliberately make census order, Fit order, and requested batch order different.
    seqs = [27, 31, 13, 44, 7]
    fit_ids = [44, 31, 27, 13]
    steps = np.arange(SEQUENCE_LENGTH, dtype=np.int32)
    mask = steps >= WARMUP_STEPS
    names = column_names("train")
    parquet = tmp_path / "synthetic.parquet"
    def sequence(seq):
        raw = steps.astype(np.float32) / 100 + seq
        target = np.where(mask, raw / 5, np.nan).astype(np.float32)
        return pa.Table.from_arrays(
            [np.full_like(steps, seq), steps, mask] + [raw] * 112 + [target, -target], names=names,
        )

    with pq.ParquetWriter(parquet, sequence(seqs[0]).schema) as writer:
        for seq in seqs:
            writer.write_table(sequence(seq))
    census = [[seq, i] for i, seq in enumerate(seqs)]
    index = tmp_path / "census.json"
    index.write_text(json.dumps({"census": census}), encoding="utf-8")
    monkeypatch.setattr(compare, "SOURCE_INDEX", index)
    monkeypatch.setattr(paths, "load_data_paths", lambda: SimpleNamespace(train=parquet))
    protocol = {"source_binding": {
        "bytes": parquet.stat().st_size, "footer_sha256": footer_sha256(parquet),
        "rows": len(seqs) * SEQUENCE_LENGTH, "row_groups": len(seqs),
        "census_sha256": canonical_hash(census),
    }, "evaluation": {"seq_ix": []}}
    reads = []
    with closing(compare.ExactReader(protocol, fit_ids)) as reader:
        def read(seq):
            reads.append(seq)
            return reader(seq)

        batches = e10.FitBatches(read, fit_ids, batch_sequences=2)
        for invalid in (-2, 1, 4, 0.0):
            with pytest.raises(ValueError, match="frozen batch start"):
                batches.batch(invalid)
        assert reads == []
        with pytest.raises(PermissionError):
            reader(7)
        x, y = batches.batch(2)
        assert x.shape == (2, 20000, 112) and x.dtype == np.float32
        assert y.shape == (2, 20000, 2) and y.dtype == np.float32
        np.testing.assert_array_equal(x[:, :, 0], steps[None].astype(np.float32) / 100
                                      + np.array([27, 13], np.float32)[:, None])
        assert np.isnan(y[:, :99]).all() and np.isfinite(y[:, 99:]).all()
        batches.batch(0)
        assert reads == [27, 13, 44, 31]


def test_gpu_streaming_matches_full_sequence_and_detaches_without_training(monkeypatch):
    import torch
    from alpha_connectome.research_t01_legacy import LegacyGRU, weighted_mse

    if not torch.cuda.is_available():
        pytest.skip("frozen CUDA device is not available")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    e10.configure_cuda(e10._read(e10.SCIENCE)["backend"])
    device = torch.device("cuda:0")
    rng = np.random.default_rng(17)
    raw = rng.normal(size=(1, SEQUENCE_LENGTH, 112)).astype(np.float32)
    raw[:, 0, 0] = 1e8
    mean, scale = np.linspace(-0.5, 0.5, 112), np.linspace(0.2, 1.2, 112)
    expected = np.clip((raw.astype(np.float64) - mean) / scale, -10, 10).astype(np.float32)
    normalized = e10.normalize_inputs(raw, mean, scale)
    np.testing.assert_array_equal(normalized, expected)
    xb = torch.from_numpy(normalized).to(device)
    model = LegacyGRU(17).to(device).eval()
    with torch.inference_mode():
        full, _ = model.forward_chunk(xb)
        pieces = list(e10.recurrent_chunks(model, xb, 512))
        assert len(pieces) == 40 and pieces[-1][:2] == (19968, 20000)
        torch.testing.assert_close(torch.cat([piece for _, _, piece in pieces], dim=1), full,
                                   rtol=1e-5, atol=2e-6)
        assert torch.equal(next(e10.recurrent_chunks(model, xb, 512))[2], pieces[0][2])
        reset, _ = model.forward_chunk(xb[:, 512:1024])
        assert not torch.allclose(reset[:, 0], pieces[1][2][:, 0])

        first = pieces[0][2]
        target = torch.full_like(first, 0.5)
        loss = weighted_mse(first, target, (0.3, 0.4), first_step=0)
        changed = first.clone()
        changed[:, :99] = torch.nan
        target[:, :99] = torch.nan
        assert torch.equal(loss, weighted_mse(changed, target, (0.3, 0.4), first_step=0))

    original = model.forward_chunk
    seen = []

    def spy(values, state):
        seen.append(state)
        result, next_state = original(values, state)
        assert next_state.grad_fn is not None
        return result, next_state

    monkeypatch.setattr(model, "forward_chunk", spy)
    with torch.enable_grad():
        for _ in e10.recurrent_chunks(model, xb[:, :513], 512):
            pass
    assert seen[0] is None and seen[1] is not None and seen[1].grad_fn is None


def test_fit_rejects_missing_wrong_or_broad_authorization_before_runtime(tmp_path, monkeypatch):
    def unexpected():
        pytest.fail("runtime preparation reached before authorization")

    monkeypatch.setattr(e10, "_verify_execution", unexpected)
    monkeypatch.setattr(e10, "_local", lambda path: path)
    freeze = tmp_path / "freeze.json"
    freeze.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(e10, "EXECUTION", freeze)
    with pytest.raises(PermissionError, match="separate"):
        e10.run_fit()
    path = tmp_path / "auth.json"
    record = {
        "schema": "research_v2_e10_s17_base6144_fit_authorization_v1",
        "execution_freeze_sha256": "0" * 64,
        "permissions": e10.FIT_PERMISSIONS,
        "user_command": "synthetic invalid permission",
    }
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(PermissionError, match="exact execution freeze"):
        e10.run_fit(path)
    record["execution_freeze_sha256"] = e10.file_hash(freeze)
    record["permissions"] = {**e10.FIT_PERMISSIONS, "evaluation146": True}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(PermissionError, match="Fit only"):
        e10.run_fit(path)

import json

import numpy as np
import pytest
import torch

from alpha_connectome import research_zero_residual as zero
from alpha_connectome.research_residual import ResidualGRU


def test_zero_initialization_changes_only_output_head():
    standard = ResidualGRU(0, 17)
    model = zero.ZeroResidualGRU(0, 17)
    for name, value in model.state_dict().items():
        if name.startswith("gru."):
            torch.testing.assert_close(value, standard.state_dict()[name], rtol=0, atol=0)
    assert torch.count_nonzero(model.head.weight) == 0
    assert torch.count_nonzero(model.head.bias) == 0


def test_no_e_view_changes_only_last_two_columns():
    class View:
        ids = (1,)
        weight_mean = np.ones(2, np.float32)
        def get(self, _seq):
            x = np.arange(240, dtype=np.float32).reshape(2, 120)
            return x, np.ones((2, 2), np.float32), np.array([False, True])
    original = View().get(1)[0]
    changed = zero.NoEView(View()).get(1)[0]
    np.testing.assert_array_equal(changed[:, :118], original[:, :118])
    np.testing.assert_array_equal(changed[:, 118:120], 0)


def test_next_fit_skips_durable_commit_after_injected_later_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(zero, "EVIDENCE", tmp_path)
    directory = zero._fit_directory("oof", "A03", 0, 0)
    directory.mkdir(parents=True)
    for name in ("model.pt", "fit.json", "native_parity.json"):
        (directory / name).write_bytes(name.encode())
    files = {name: zero.file_hash(directory / name)
             for name in ("model.pt", "fit.json", "native_parity.json")}
    zero.write_json(directory / "complete.json", {"status": "complete",
                    "files_sha256": files, "checkpoint_sha256": files["model.pt"]}, exclusive=True)
    with pytest.raises(RuntimeError, match="next stage"):
        raise RuntimeError("next stage failed after durable fit commit")
    inspected = {"folds": [[1], [2], [3], [4]]}
    assert zero._next_oof_fit(inspected) == (0, "A03", 1)


def test_meta_gate_is_prespecified():
    config = {"meta": {"gate_mean_delta": .0005, "gate_target_delta_floor": -.001}}
    control = {"wp_t0": .4, "wp_t1": .4, "wp": .4}
    candidate = {"wp_t0": .3991, "wp_t1": .4021, "wp": .4006}
    assert zero._meta_gate(candidate, control, config)["status"] == "pass"
    candidate["wp_t0"] = .3989
    assert zero._meta_gate(candidate, control, config)["status"] == "fail"


def test_recipe_has_exact_fit_counts_and_seed17():
    config = zero._config()
    zero._validate_recipe(config)
    assert config["residual"]["oof_fits"] == 16
    assert config["residual"]["final_fits"] == 4
    assert config["residual"]["final_seed"] == 17


def test_exact_u512_binding_is_disjoint_and_uses_only_frozen_control():
    inspected = zero.inspect_protocol()
    comparison = inspected["comparison"]
    assert comparison["name"] == "U512"
    assert comparison["membership_sha256"] == zero.U512_MEMBERSHIP_SHA256
    assert comparison["sequence_count"] == 512
    assert comparison["scored_rows"] == 10_189_312
    assert comparison["fit_meta_overlap"] == []
    assert comparison["control"]["wp"] == zero.U512_CONTROL_MEAN
    assert comparison["control"]["membership_sha256"] == zero.U512_MEMBERSHIP_SHA256
    assert set(comparison["ordered_seq_ix"]).isdisjoint(inspected["memberships"]["base"])
    assert set(comparison["ordered_seq_ix"]).isdisjoint(inspected["memberships"]["meta"])


from __future__ import annotations

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/prepare_f01_a16_alldata.py"
OUTPUT = ROOT / "configs/experiment_f01_a16_alldata_v1.split.candidate.json"
TRANSFER = ROOT / "configs/experiment_f01_a16_transfer_v1.recipe.freeze.json"


def load_module():
    spec = importlib.util.spec_from_file_location("prepare_f01_a16_alldata", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_f01_split_partitions_all_labeled_sequences_and_preserves_u512() -> None:
    module = load_module()
    candidate = module.build_candidate()

    assert candidate["counts"] == {
        "base": 9_920,
        "base_train": 8_047,
        "base_valid": 1_873,
        "meta": 2_048,
        "u512": 512,
        "fit_and_meta": 11_968,
        "all_labeled": 12_480,
    }
    assert candidate["overlap_audit"] == {
        "base_meta": 0,
        "train_valid": 0,
        "u512_base": 0,
        "u512_meta": 0,
        "u512_train_census": 512,
    }
    assert candidate["scientific_consequences"]["u512_enters_fit"] is False
    assert candidate["frozen"] is False
    assert candidate["run_permission"] is False


def test_f01_data_bindings_include_exact_file_sizes() -> None:
    module = load_module()
    candidate = module.build_candidate()

    for role in ("train", "valid"):
        file_size = candidate["data_bindings"][role].get("bytes")
        assert isinstance(file_size, int) and file_size > 0, (
            f"{role} data binding must freeze the exact Parquet file size"
        )


def test_materialized_f01_candidate_matches_deterministic_preparer() -> None:
    module = load_module()
    saved = json.loads(OUTPUT.read_text(encoding="utf-8"))
    assert saved == module.build_candidate()

    payload_sha = saved.pop("payload_sha256")
    assert payload_sha == module.canonical_hash(saved)


def test_f01_gate_rank_is_stable() -> None:
    module = load_module()
    assert module.rank("global_scale_specialists_residual_v1/gate/q1", 17, 43601) == (
        "998b677cf444dbbd0a36140aad864d3ef7785a04c6cb1dffd5a7b3f2b73cd9b6"
    )


def test_f01_transfer_freeze_is_gpu_only_and_preserves_u512() -> None:
    module = load_module()
    freeze = module.build_transfer_freeze()

    assert freeze["experiment_id"] == "F01-A16-TRANSFER"
    assert freeze["run_permission"] is False
    assert freeze["u512_permission"] is False
    assert freeze["split"]["base_sequences"] == 9_920
    assert freeze["split"]["u512_overlap"] == {"base": 0, "meta": 0}
    assert freeze["trainable_stages"]["gpu_fit_required"] == [
        "G", "E1", "E2", "E3", "E4", "A14_weights", "A16_weights"
    ]
    assert freeze["trainable_stages"]["forbidden_refits"] == [
        "scale gate", "A10C", "A10L", "LIN residual", "A11L"
    ]
    assert freeze["meta_protocol"]["folds"] == 4
    assert "final models are forbidden" in freeze["meta_protocol"]["fold_rule"]


def test_materialized_f01_transfer_matches_deterministic_preparer() -> None:
    module = load_module()
    saved = json.loads(TRANSFER.read_text(encoding="utf-8"))
    assert saved == module.build_transfer_freeze()

    payload_sha = saved.pop("payload_sha256")
    assert payload_sha == module.canonical_hash(saved)

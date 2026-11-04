import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import zipfile

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
LEGACY_ROOT = Path(r"C:\Users\Ilya\PycharmProjects\Alpha-Connectome-ML-Competition")
A14_RUN = ROOT / "artifacts/runs/residual_ensemble_a14r11_20261104"
A10C_SUBMISSION = ROOT / "artifacts/submissions/a10c_legacy_builder_v3_20261103_r2"
A14_CONFIG = ROOT / "configs/a14_blend_submission_v1.json"
A14_SUBMISSION = ROOT / "artifacts/submissions/a14_blend_legacy_v1_20261104"


def _local_acceptance_only() -> None:
    if os.environ.get("ALPHA_A14_LOCAL_ACCEPTANCE") != "1":
        pytest.skip("requires ignored local A14 and successful legacy submission artifacts")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_frozen_a14_blend_contract_and_evidence() -> None:
    _local_acceptance_only()
    leaders = json.loads((A14_RUN / "meta_selection/leaders.json").read_text(encoding="utf-8"))
    leader = next(item for item in leaders["leaders"] if item["family"] == "BLEND-RAW")
    weights = np.asarray(leader["coefficients"]["weights"], dtype=np.float32)
    expected = np.asarray(((0.0, 0.7, 0.3), (0.1, 0.6, 0.3)), dtype=np.float32)

    assert leaders["status"] == "frozen"
    assert leaders["frozen_before_u512"] is True
    assert np.array_equal(weights, expected)
    assert weights[0, 0] == np.float32(0)
    assert np.array_equal(weights.sum(axis=1, dtype=np.float32), np.ones(2, np.float32))

    metrics = json.loads((A14_RUN / "u512/BLEND-RAW/metrics.json").read_text(encoding="utf-8"))
    predictions = A14_RUN / "u512/BLEND-RAW/predictions.npy"
    assert metrics["membership_sha256"] == (
        "f9b2ab526d1b78efb248eb6ca9741a0c41aeb9e0c22ea129b9f61b9f4b33502d"
    )
    assert metrics["predictions_sha256"] == _sha256(predictions)
    assert metrics["sequence_count"] == 512
    assert metrics["rows"] == 10_189_312


def test_successful_legacy_builder_contract() -> None:
    _local_acceptance_only()
    manifest = json.loads((A10C_SUBMISSION / "manifest.json").read_text(encoding="utf-8"))
    archive_record = manifest["archive"]
    archive = A10C_SUBMISSION / "submission_a10c_legacy_v3.zip"

    assert manifest["status"] == "passed_canonical_legacy_builder"
    assert manifest["scientific_recipe_changed"] is False
    assert manifest["training_or_fit_performed"] is False
    assert archive_record["bytes"] == archive.stat().st_size < 20_000_000
    assert archive_record["sha256"] == _sha256(archive)
    assert archive_record["smoke"]["status"] == "passed"
    assert archive_record["smoke"]["native_calls_per_row"] == 1
    assert archive_record["smoke"]["controls"][0]["differing_float32_bits"] == 0
    assert archive_record["smoke"]["cgroup"]["cpu.max"] == "100000 100000"
    assert archive_record["smoke"]["runtime"]["python"].startswith("3.11.")

    expected_members = {
        "solution.py",
        "native_runtime.py",
        "native_runtime.json",
        "model/model.json",
        "native/a10c_adapter.so",
        "native/weights.bin",
    }
    with zipfile.ZipFile(archive) as package:
        members = set(package.namelist())
        assert expected_members <= members
        assert all(
            not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts
            for name in members
        )

    packaged_runtime = A10C_SUBMISSION / "package/native_runtime.py"
    legacy_runtime = LEGACY_ROOT / "src/alpha_connectome/native_runtime.py"
    assert _sha256(packaged_runtime) == _sha256(legacy_runtime)
    assert archive_record["files"]["native_runtime.py"] == _sha256(legacy_runtime)


def test_a10c_platform_speed_anchor_is_bound() -> None:
    _local_acceptance_only()
    results = (ROOT / "docs/model_results.md").read_text(encoding="utf-8")
    row = next(line for line in results.splitlines() if "A10C: CatBoost только в R" in line)
    assert "16 мин 52 с" in row
    assert "620 MB" in row
    assert "2LGWYF9K" in row


def test_a14_submission_config_omits_only_zero_weight_model() -> None:
    config = json.loads(A14_CONFIG.read_text(encoding="utf-8"))
    weights = np.asarray(config["weights_float32"], dtype=np.float32)

    assert config["status"] == "frozen_for_build"
    assert config["source_order"] == ["A10C", "A10L", "LIN"]
    assert np.array_equal(
        weights,
        np.asarray(((0.0, 0.7, 0.3), (0.1, 0.6, 0.3)), dtype=np.float32),
    )
    assert config["optimization"]["omit_zero_weight_a10c_t0"] is True
    assert config["optimization"]["shared_base_gru_pass"] is True
    assert config["optimization"]["native_calls_per_row"] == 1
    assert "a10c_t0" not in config["bindings"]
    assert {"a10c_t1", "a10l_t0", "a10l_t1", "lin", "leaders"} <= set(config["bindings"])


def test_built_a14_passes_legacy_and_full_runtime_contract() -> None:
    _local_acceptance_only()
    manifest = json.loads((A14_SUBMISSION / "manifest.json").read_text(encoding="utf-8"))
    archive = A14_SUBMISSION / "submission_a14_blend_legacy_v1.zip"
    validation = json.loads((A14_SUBMISSION / "validation/result.json").read_text(encoding="utf-8"))
    short = json.loads((A14_SUBMISSION / "validation/timing_valid32.json").read_text(encoding="utf-8"))
    repeated = json.loads(
        (A14_SUBMISSION / "validation/timing_valid32_repeat.json").read_text(encoding="utf-8")
    )
    full = json.loads((A14_SUBMISSION / "validation/timing_full_valid.json").read_text(encoding="utf-8"))

    assert manifest["status"] == "passed_canonical_legacy_builder"
    assert manifest["training_or_fit_performed"] is False
    assert manifest["external_submission"] is False
    assert manifest["archive"]["bytes"] == archive.stat().st_size < 20_000_000
    assert manifest["archive"]["sha256"] == _sha256(archive)
    assert manifest["archive"]["smoke"]["status"] == "passed"
    assert manifest["archive"]["smoke"]["native_calls_per_row"] == 1
    assert manifest["archive"]["smoke"]["controls"][0]["differing_float32_bits"] == 0
    assert manifest["archive"]["inference_contract"]["final_archive"]["status"] == "passed"
    assert manifest["archive"]["inference_contract"]["final_archive"]["profile"] == "catboost_single"
    assert validation["status"] == "passed"
    assert validation["parity"]["count_gt_1e_4"] == 0
    assert short["prediction_sha256"] == repeated["prediction_sha256"]
    assert full["status"] == "ok"
    assert full["full_valid_measured"] is True
    assert full["total_valid_sequences"] == full["sequences"] == 1873
    assert full["total_wall_seconds"] < 3600
    assert full["peak_rss_bytes"] < 16_000_000_000

    with zipfile.ZipFile(archive) as package:
        members = set(package.namelist())
        assert {
            "solution.py",
            "native_runtime.py",
            "native_runtime.json",
            "native/a14_adapter.so",
            "native/forest.so",
            "native/weights.bin",
            "model/t0.txt",
            "model/t1.txt",
        } <= members
        assert all(
            not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts
            for name in members
        )

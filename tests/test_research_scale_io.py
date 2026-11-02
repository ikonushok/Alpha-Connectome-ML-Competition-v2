"""Synthetic local Parquet, recovery and evidence lifecycle; never real data/GPU."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_connectome.data import footer_sha256
from alpha_connectome.features import FEATURE_NAMES, TARGET_NAMES
from alpha_connectome.research import canonical_hash, file_hash, write_json
from alpha_connectome import research_scale_io as sio
from alpha_connectome import research_scale_resources as health


class Clock:
    def __init__(self):
        self.value = 0.

    def now(self):
        return self.value

    def sleep(self, amount):
        self.value += amount


def ready():
    return {"gpu_available": True, "gpu_free_bytes": 1024, "ram_available_bytes": 1024,
            "disk_free_bytes": 1024, "foreign_processes": []}


@pytest.fixture
def synthetic_reader(tmp_path, monkeypatch):
    from alpha_connectome import paths
    data_path = tmp_path / "train.parquet"
    with pq.ParquetWriter(data_path, pa.schema([
        pa.field("seq_ix", pa.int64()), pa.field("step_in_seq", pa.int32()), pa.field("need_prediction", pa.bool_()),
        *[pa.field(k, pa.float32()) for k in (*FEATURE_NAMES, *TARGET_NAMES)],
    ])) as writer:
        for seq in (11, 12):
            arrays = {"seq_ix": np.full(20000, seq, np.int64), "step_in_seq": np.arange(20000, dtype=np.int32),
                      "need_prediction": np.arange(20000) >= 99}
            arrays.update({k: np.full(20000, i + seq / 100, np.float32) for i, k in enumerate((*FEATURE_NAMES, *TARGET_NAMES))})
            writer.write_table(pa.table(arrays), row_group_size=20000)
    census = [[11, 0], [12, 1]]
    manifest, index = tmp_path / "source.json", tmp_path / "index.json"
    write_json(manifest, {"source": {"observed": {"census_sha256": canonical_hash(census),
               "bytes": data_path.stat().st_size, "footer_sha256": footer_sha256(data_path), "rows": 40000, "row_groups": 2}}})
    write_json(index, {"census": census})
    path_config = tmp_path / "paths.toml"
    path_config.write_text("[data]\nroot='synthetic'\n")
    monkeypatch.setattr(sio, "SOURCE_MANIFEST", manifest)
    monkeypatch.setattr(sio, "SOURCE_INDEX", index)
    monkeypatch.setattr(paths, "DEFAULT_CONFIG", path_config)
    monkeypatch.setattr(paths, "load_data_paths", lambda: SimpleNamespace(train=data_path))
    authorization = {"data_access_permission": True, "run_permission": True,
                     "screen_permission": False, "confirm_permission": False,
                     "source_binding": sio.source_binding(), "path_config_sha256": file_hash(path_config),
                     "train_path": str(data_path),
                     "base_meta_membership_sha256": canonical_hash({"base": [11], "meta": [12]})}
    admission = SimpleNamespace(authorized=True, check=lambda: None)
    return {"base": [11], "meta": [12]}, authorization, admission


def test_reader_denies_before_resolving_source_path(monkeypatch):
    from alpha_connectome import paths
    monkeypatch.setattr(paths, "load_data_paths", lambda: pytest.fail("external path touched"))
    monkeypatch.setattr(sio, "source_binding", lambda: pytest.fail("census requested before permission"))
    with pytest.raises(PermissionError):
        sio.BaseMetaReader({"base": [11], "meta": [12]}, {}, None)


def test_canonical_reader_full_rows_order_mask_and_denied_ids(synthetic_reader):
    reader = sio.BaseMetaReader(*synthetic_reader)
    try:
        x, y, mask = reader(11)
        assert x.shape == (20000, 112) and y.shape == (20000, 2)
        assert x.dtype == y.dtype == np.float32 and mask.dtype == np.bool_
        np.testing.assert_allclose(x[0], np.arange(112) + .11, rtol=1e-6)
        assert not mask[:99].any() and mask[99:].all()
        for seq in (13, "11", True):
            with pytest.raises(PermissionError):
                reader(seq)
        reader.index[11] = 1
        with pytest.raises(ValueError, match="key/order"):
            reader(11)
    finally:
        reader.close()


def test_reader_source_sha_and_path_binding_fail_closed(synthetic_reader, monkeypatch):
    members, auth, admission = synthetic_reader
    from alpha_connectome import paths
    monkeypatch.setattr(paths, "load_data_paths", lambda: pytest.fail("path accessed after bad SHA"))
    with pytest.raises(ValueError, match="config changed"):
        sio.BaseMetaReader(members, {**auth, "path_config_sha256": "0" * 64}, admission)
    with pytest.raises(ValueError, match="source binding"):
        sio.BaseMetaReader(members, {**auth, "source_binding": {}}, admission)
    with pytest.raises(PermissionError, match="only Base and Meta"):
        sio.BaseMetaReader({**members, "screen": [99]}, auth, admission)
    with pytest.raises(PermissionError, match="membership differs"):
        sio.BaseMetaReader({"base": [12], "meta": [11]}, auth, admission)


def test_missing_telemetry_recovers_and_foreign_process_is_telemetry_only():
    clock = Clock()
    states = [OSError("sample lost"), {**ready(), "foreign_processes": [{"pid": 123}]}, ready()]
    calls = []

    def probe():
        state = states[len(calls)]
        calls.append(1)
        if isinstance(state, Exception):
            raise state
        return state

    result = health.recover_health(probe, wait_seconds=10, clock=clock.now, sleep=clock.sleep)
    assert result["attempts"] == 2 and result["recovery_wall_seconds"] == 1
    assert result["status"] == "technical_health_ready"
    assert result["resource_preflight"] is False and result["fit_permission"] is False


@pytest.mark.parametrize("bad", [{}, {**ready(), "gpu_free_bytes": 0}, {**ready(), "ram_available_bytes": float("nan")}])
def test_unavailable_health_exhausts_bounded_recovery(bad):
    clock = Clock()
    with pytest.raises(health.HealthUnavailable) as error:
        health.recover_health(lambda: bad, wait_seconds=3, clock=clock.now, sleep=clock.sleep)
    assert error.value.attempts == 4 and clock.value == 3


@pytest.mark.parametrize("visible_workers", [False, True])
@pytest.mark.parametrize("free_mib", [14913, 0])
def test_windows_health_uses_native_processes_and_preserves_wddm_visibility(tmp_path, monkeypatch,
                                                                         visible_workers, free_mib):
    import subprocess

    def memory_snapshot(pointer):
        pointer._obj.total = 64 * 1024**3
        pointer._obj.available = 32 * 1024**3
        return 1

    monkeypatch.setattr(health.ctypes.windll.kernel32, "GlobalMemoryStatusEx", memory_snapshot)
    native = [{"pid": 101, "name": "explorer.exe"}, {"pid": 102, "name": "dwm.exe"}]
    if visible_workers:
        native.append({"pid": 103, "name": "python.exe"})
    native_calls = []

    def enumerate_native():
        native_calls.append(True)
        return native

    monkeypatch.setattr(health, "_windows_processes", enumerate_native, raising=False)

    def csv_rows(command):
        if command[0] == "tasklist":
            raise subprocess.CalledProcessError(1, command, stderr="ERROR: The user name or password is incorrect")
        assert command[0] == "nvidia-smi"
        if command[1].startswith("--query-gpu="):
            return [["0", "GPU-test", "16303", str(free_mib), "WDDM"]]
        rows = [["101", "GPU-test", "[Insufficient Permissions]"],
                ["102", "GPU-test", "[Insufficient Permissions]"]]
        if visible_workers:
            rows += [["103", "GPU-test", "[Insufficient Permissions]"],
                     ["104", "GPU-test", r"C:\apps\trainer.exe"]]
        return rows

    monkeypatch.setattr(health, "_csv", csv_rows)
    snapshot = health.windows_health_snapshot(tmp_path)
    assert native_calls == [True]
    assert snapshot["gpu_free_bytes"] == free_mib * 1024**2
    assert {p["pid"] for p in snapshot["telemetry_warnings"]} == ({101, 102, 103, 104} if visible_workers else {101, 102})
    assert {p["pid"] for p in snapshot["foreign_processes"]} == ({103} if visible_workers else set())
    expected = "resource_busy" if not free_mib else None
    assert health.health_reason(snapshot) == expected


def test_windows_health_excludes_only_confirmed_probe_ancestors(tmp_path, monkeypatch):
    current = health.os.getpid()

    def memory_snapshot(pointer):
        pointer._obj.total = 64 * 1024**3
        pointer._obj.available = 32 * 1024**3
        return 1

    monkeypatch.setattr(health.ctypes.windll.kernel32, "GlobalMemoryStatusEx", memory_snapshot)
    processes = [
        {"pid": current, "parent_pid": 101, "name": "python.exe"},
        {"pid": 101, "parent_pid": 102, "name": "python.exe"},
        {"pid": 102, "parent_pid": 0, "name": "pythonw.exe"},
        {"pid": 103, "parent_pid": 101, "name": "python.exe"},
        {"pid": 104, "parent_pid": 102, "name": "pythonw.exe"},
    ]
    monkeypatch.setattr(health, "_windows_processes", lambda: processes)

    def csv_rows(command):
        assert command[0] == "nvidia-smi"
        if command[1].startswith("--query-gpu="):
            return [["0", "GPU-test", "16303", "14913", "WDDM"]]
        return [[str(pid), "GPU-test", "python.exe"] for pid in (current, 101, 102, 103, 104)]

    monkeypatch.setattr(health, "_csv", csv_rows)
    snapshot = health.windows_health_snapshot(tmp_path)
    assert {p["pid"] for p in snapshot["foreign_processes"]} == {103, 104}
    assert snapshot["probe_ancestor_pids"] == [101, 102]
    assert health.health_reason(snapshot) is None


def test_recovery_then_atomic_success_and_complete_sha_inventory(tmp_path):
    clock, calls = Clock(), []
    destination = tmp_path / "canonical"

    def probe():
        calls.append(1)
        return {**ready(), "gpu_free_bytes": 0} if len(calls) < 3 else ready()

    def execute(staging, registry):
        assert not destination.exists()
        for name in ("scaler.npz", "LIN.npz", "weights.pt", "predictions.npy", "metrics.json"):
            (staging / name).write_bytes(b"synthetic-only")
            registry.seal(name)
        clock.sleep(.5)
        write_json(staging / "completion.json", {"status": "complete", "synthetic": True})

    result = health.execute_evidence_transaction(destination, execute, probe, wait_seconds=5,
                                                clock=clock.now, sleep=clock.sleep)
    assert result["technical_health"]["attempts"] == 3
    assert destination.is_dir() and not list(tmp_path.glob(".inflight_scale_*"))
    manifest = sio.verify_artifacts(destination)
    assert {"scaler.npz", "LIN.npz", "weights.pt", "predictions.npy", "metrics.json", "completion.json"} <= manifest["files"].keys()
    assert not (tmp_path / ".scale_transaction.lock").exists()
    sio.verify_ledger(tmp_path / "execution_accounting.jsonl")
    (destination / "weights.pt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA"):
        sio.verify_artifacts(destination)


def test_failed_partials_removed_accounting_survives_next_success(tmp_path):
    clock = Clock()
    destination = tmp_path / "canonical"

    def failed(staging, registry):
        (staging / "weights.pt").write_bytes(b"partial weights")
        (staging / "predictions.npy").write_bytes(b"partial predictions")
        write_json(staging / "failure.json", {"synthetic": True})
        clock.sleep(2)
        raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError, match="synthetic failure"):
        health.execute_evidence_transaction(destination, failed, ready, clock=clock.now, sleep=clock.sleep)
    assert not destination.exists() and not list(tmp_path.glob(".inflight_scale_*"))
    assert {p.name for p in tmp_path.iterdir()} == {"execution_accounting.jsonl"}
    before = (tmp_path / "execution_accounting.jsonl").read_bytes()

    def completed(staging, registry):
        clock.sleep(1)
        write_json(staging / "completion.json", {"status": "complete", "synthetic": True})

    health.execute_evidence_transaction(destination, completed, ready, clock=clock.now, sleep=clock.sleep)
    after = (tmp_path / "execution_accounting.jsonl").read_bytes()
    assert after.startswith(before)
    records = [json.loads(line) for line in after.decode().splitlines()]
    assert sum(r["delta"]["wall_seconds"] for r in records if r["event"] == "expenses") == 3
    assert [r["status"] for r in records if r["event"] == "attempt_finished"] == ["failed", "published"]
    assert all(r["gpu_seconds"] is None for r in records if r["event"] == "attempt_finished")


def test_cleanup_cannot_touch_unowned_or_canonical_files(tmp_path):
    unrelated = tmp_path / "canonical"
    unrelated.mkdir()
    (unrelated / "valuable.txt").write_text("keep")
    with pytest.raises(ValueError, match="exact owned"):
        sio.cleanup_owned(unrelated, tmp_path, "abc")
    staging = tmp_path / ".inflight_scale_abc"
    staging.mkdir()
    write_json(staging / "owner.json", {"run_id": "wrong", "parent": str(tmp_path.resolve())})
    with pytest.raises(ValueError, match="ownership"):
        sio.cleanup_owned(staging, tmp_path, "abc")
    assert (unrelated / "valuable.txt").read_text() == "keep"


def test_failed_health_does_not_start_callback_or_create_partial_evidence(tmp_path):
    clock = Clock()
    with pytest.raises(health.HealthUnavailable):
        health.execute_evidence_transaction(tmp_path / "canonical", lambda *_: pytest.fail("operation started"),
                                            lambda: {}, wait_seconds=2, clock=clock.now, sleep=clock.sleep)
    assert {p.name for p in tmp_path.iterdir()} == {"execution_accounting.jsonl"}
    records = [json.loads(line) for line in (tmp_path / "execution_accounting.jsonl").read_text().splitlines()]
    assert records[-1]["status"] == "failed"
    assert records[-1]["measured"]["wall_seconds"] == 2


def test_ledger_tamper_and_sealed_artifact_drift_are_rejected(tmp_path):
    ledger = sio.Ledger(tmp_path)
    registry = sio.ArtifactRegistry(tmp_path, ledger)
    (tmp_path / "scaler.npz").write_bytes(b"initial")
    registry.seal("scaler.npz")
    (tmp_path / "scaler.npz").write_bytes(b"mutated")
    assert registry.finish("completed")["status"] == "integrity_failure"
    with pytest.raises(ValueError, match="drift"):
        sio.verify_artifacts(tmp_path)
    path = tmp_path / "ledger.jsonl"
    path.write_text(path.read_text().replace('artifact_sealed', 'artifact_edited'))
    with pytest.raises(ValueError, match="hash-chain"):
        sio.verify_ledger(path)


@pytest.mark.parametrize("phase", ["finish", "verify"])
@pytest.mark.parametrize("mutation", ["missing", "same_size_content", "recorded_size"])
def test_sealed_inventory_is_required_at_finish_and_verify(tmp_path, phase, mutation):
    registry = sio.ArtifactRegistry(tmp_path, sio.Ledger(tmp_path))
    artifact = tmp_path / "weights.pt"
    artifact.write_bytes(b"before")
    registry.seal(artifact.name)
    manifest = registry.finish("completed") if phase == "verify" else None
    sealed = manifest["sealed_files"] if manifest is not None else registry.files
    if mutation == "missing":
        artifact.unlink()
    elif mutation == "same_size_content":
        artifact.write_bytes(b"after!")
    else:
        sealed[artifact.name]["bytes"] += 1

    if phase == "finish":
        result = registry.finish("completed")
        assert result["status"] == "integrity_failure"
        assert result["integrity_errors"]
    else:
        # A fresh current-file snapshot must not erase the historical seal.
        # This also models manifests produced by the old missing-file finish bug.
        manifest["files"] = ({artifact.name: {"sha256": file_hash(artifact), "bytes": artifact.stat().st_size}}
                             if artifact.exists() else {})
        path = tmp_path / "artifact_manifest.json"
        write_json(path, manifest)
        (tmp_path / "artifact_manifest.sha256").write_text(file_hash(path) + "\n")
        with pytest.raises(ValueError, match="sealed"):
            sio.verify_artifacts(tmp_path)



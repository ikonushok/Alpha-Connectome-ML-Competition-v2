"""Regressions for decisions changing after evaluation data have been opened."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from alpha_connectome.research import ROOT, file_hash
from alpha_connectome.research_stages import StageStore, validate_gate


def test_downstream_read_rejects_selection_changed_after_meta_gate(tmp_path):
    (tmp_path / "selections").mkdir()
    selected = tmp_path / "selections/M.json"
    selected.write_text(json.dumps({"family": "gru", "seed": 17, "weights": "old"}))
    digest = file_hash(selected)
    meta = tmp_path / "meta_protocol.json"
    meta.write_text(json.dumps({"base_selection_sha256": {"gru": digest}}))
    (tmp_path / "meta_open.json").write_text(json.dumps({
        "selection_sha256": {"M": digest}, "base_selection_sha256": {"gru": digest},
        "meta_protocol_sha256": file_hash(meta)}))
    store = object.__new__(StageStore)
    store.root = tmp_path
    store._roles = {10: "meta_fit"}
    selected.write_text(json.dumps({"family": "gru", "seed": 17, "weights": "replacement"}))
    with pytest.raises(ValueError, match="selection.*changed"):
        store._check_access(10)


def test_p3_cannot_prepare_a_family_outside_the_recorded_decision(tmp_path, monkeypatch):
    scripts = ROOT / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location("followup_regression", scripts / "research_followup.py")
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    evidence = tmp_path / "evidence"
    (evidence / "P2").mkdir(parents=True)
    (evidence / "P2/decision.json").write_text(json.dumps({
        "status": "frozen", "p3_plan": {"families": ["gru"], "linear_controls": ["R1"],
                                         "epochs": 3, "seeds": [17, 19], "secondary_comparisons": []}}))
    monkeypatch.setattr(driver, "EVIDENCE", evidence)
    def forbidden_preparation(*args):
        raise AssertionError("mismatched decision reached learned preprocessing")
    monkeypatch.setattr(driver, "prepare_stage", forbidden_preparation)
    with pytest.raises(ValueError, match="decision"):
        driver.prepare("P3", ["mlp"], 3, [17, 19])


def test_meta_open_rejects_an_unlocked_base_before_creating_gate(tmp_path):
    (tmp_path / "selections").mkdir()
    selected = tmp_path / "selections/G.json"
    selected.write_text(json.dumps({"family": "gru"}))
    wrong_base = {"gru": "0" * 64}
    meta = tmp_path / "meta_protocol.json"
    meta.write_text(json.dumps({"base_selection_sha256": wrong_base}))
    gate = {"selection_sha256": {"G": file_hash(selected)},
            "base_selection_sha256": wrong_base, "meta_protocol_sha256": file_hash(meta)}
    with pytest.raises(ValueError, match="Meta base selection changed"):
        validate_gate(tmp_path, "meta", gate)
    assert not (tmp_path / "meta_open.json").exists()


def test_compare_rejects_changed_meta_choice(tmp_path):
    root = tmp_path / "P2"
    (root / "selections").mkdir(parents=True)
    base = root / "selections/G.json"
    base.write_text(json.dumps({"family": "gru"}))
    candidate = root / "meta_selection.json"
    candidate.write_text('{"weights":"old"}')
    plan = root / "evaluation_plan.json"
    plan.write_text(json.dumps({"additional_locks": {"P2/meta_selection.json": file_hash(candidate)}}))
    gate = {"selection_sha256": {"G": file_hash(base), "evaluation_plan": file_hash(plan)}}
    validate_gate(root, "compare", gate)
    candidate.write_text('{"weights":"replacement"}')
    with pytest.raises(ValueError, match="additional pipeline selection changed"):
        validate_gate(root, "compare", gate)


@pytest.mark.parametrize("field", ["ram_available_bytes", "commit_headroom_bytes", "disk_free_bytes"])
def test_p3_admission_rejects_each_insufficient_resource(field, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from research_followup import require_headroom
    thresholds = {"minimum_available_ram_gib": 44, "minimum_commit_headroom_gib": 44,
                  "minimum_free_disk_gib": 100}
    snapshot = {"ram_available_bytes": 44 * 1024**3,
                "commit_headroom_bytes": 44 * 1024**3,
                "disk_free_bytes": 100 * 1024**3}
    require_headroom(snapshot, thresholds)
    snapshot[field] -= 1
    with pytest.raises(RuntimeError, match="recipe remains unchanged"):
        require_headroom(snapshot, thresholds)


def test_p3_insufficient_disk_stops_before_any_stage_write(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import research_followup as driver
    evidence = tmp_path / "evidence"
    (evidence / "P2").mkdir(parents=True)
    (evidence / "P2/decision.json").write_text(json.dumps({"status": "frozen", "p3_plan": {
        "families": ["gru"], "linear_controls": ["R1"], "epochs": 3, "seeds": [17, 19],
        "secondary_comparisons": [], "execution": {"watchdog": driver.WATCHDOG_POLICY, "prepare": {
            "minimum_available_ram_gib": 6, "minimum_commit_headroom_gib": 6,
            "minimum_free_disk_gib": 140}}}}))
    monkeypatch.setattr(driver, "EVIDENCE", evidence)
    monkeypatch.setattr(driver, "execution_snapshot", lambda: {
        "ram_available_bytes": 50 * 1024**3, "commit_headroom_bytes": 50 * 1024**3,
        "disk_free_bytes": 139 * 1024**3})
    with pytest.raises(RuntimeError, match="minimum_free_disk_gib"):
        driver.prepare("P3", ["gru"], 3, [17, 19])
    assert not (evidence / "P3").exists()


@pytest.mark.parametrize("field", ["ram_available_bytes", "commit_headroom_bytes"])
def test_watchdog_requires_sustained_host_pressure_and_ignores_mapped_rss(field, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from research_followup import WATCHDOG_POLICY, resource_stop_reason
    sample = {"ram_available_bytes": 5 * 1024**3, "commit_headroom_bytes": 5 * 1024**3,
              "disk_free_bytes": 30 * 1024**3, "rss_bytes": 100 * 1024**3}
    assert resource_stop_reason(sample, 2, WATCHDOG_POLICY) == (None, 0)
    sample[field] = 3 * 1024**3
    reason, consecutive = resource_stop_reason(sample, 0, WATCHDOG_POLICY)
    assert reason is None and consecutive == 1
    reason, consecutive = resource_stop_reason(sample, consecutive, WATCHDOG_POLICY)
    assert reason is None and consecutive == 2
    reason, consecutive = resource_stop_reason(sample, consecutive, WATCHDOG_POLICY)
    assert reason and consecutive == 3
    sample[field] = 5 * 1024**3
    sample["disk_free_bytes"] = 7 * 1024**3
    assert resource_stop_reason(sample, 0, WATCHDOG_POLICY)[0] == "disk safety reserve exhausted"


def test_watchdog_final_sample_does_not_accelerate_memory_stop(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import research_followup as driver
    sample = {"utc": "synthetic", "pid": 123, "process_cpu_seconds": 1.0,
              "ram_available_bytes": 5 * 1024**3, "commit_headroom_bytes": 5 * 1024**3,
              "disk_free_bytes": 30 * 1024**3, "private_bytes": 1,
              "rss_bytes": 100 * 1024**3, "lifetime_peak_rss_bytes": 100 * 1024**3}
    monkeypatch.setattr(driver, "worker_snapshot", lambda: sample.copy())
    def unexpected_exit(code):
        raise AssertionError(f"final telemetry accelerated the memory stop: exit {code}")
    monkeypatch.setattr(driver.os, "_exit", unexpected_exit)
    watch = driver.OwnWorkerWatch(tmp_path, driver.WATCHDOG_POLICY)
    sample["ram_available_bytes"] = 3 * 1024**3
    try:
        watch.sample()
        watch.sample()
        assert watch.consecutive == 2
        watch.close()
        assert watch.consecutive == 2
        assert not (tmp_path / "resource_stop.json").exists()
    finally:
        watch.done.set()
        watch.thread.join()
        watch.stream.close()


def test_watchdog_finalization_failure_cannot_publish_fit_success(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import research_followup as driver
    evidence = tmp_path / "evidence"
    stage = evidence / "P3"
    stage.mkdir(parents=True)
    (evidence / "P2").mkdir()
    for name in ("protocol.json", "recipes.json"):
        (stage / name).write_text("{}")
    (evidence / "P2/decision.json").write_text(json.dumps({"p3_plan": {"execution": {"watchdog": driver.WATCHDOG_POLICY}}}))
    entry = {"family": "lgb", "seed": 17, "representation": "X1", "code_sha256": {},
             "execution": {"minimum_available_ram_gib": 44, "minimum_commit_headroom_gib": 44,
                           "minimum_free_disk_gib": 100}}
    monkeypatch.setattr(driver, "EVIDENCE", evidence)
    monkeypatch.setattr(driver, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "get_recipe", lambda *_: entry)
    monkeypatch.setattr(driver, "execution_snapshot", lambda: {"ram_available_bytes": 50 * 1024**3,
                       "commit_headroom_bytes": 50 * 1024**3, "disk_free_bytes": 150 * 1024**3})
    store = SimpleNamespace(ids=lambda role: [1] if role == "fit" else [2], base=object())
    monkeypatch.setattr(driver, "TrainingStore", lambda *_: store)
    def fake_fit(store, directory, **kwargs):
        directory.mkdir(parents=True)
        for name in ("lgb_model.json", "lgb_t0.txt", "lgb_t1.txt"):
            (directory / name).write_text("synthetic backend artifact")
        return SimpleNamespace(best_iterations=[1, 1], predict_sequence=lambda _: None)
    monkeypatch.setattr(driver, "module_for", lambda _: SimpleNamespace(fit_lgb=fake_fit))
    monkeypatch.setattr(driver, "evaluate", lambda *_: {"wp": .1})
    class FailingFinalization:
        def __init__(self, *args):
            pass
        def close(self):
            raise OSError("synthetic final measurement failure")
    monkeypatch.setattr(driver, "OwnWorkerWatch", FailingFinalization)
    with pytest.raises(OSError, match="final measurement"):
        driver.fit("P3", "P3-LGB", 1)
    attempt = stage / "seed17/P3-LGB/attempt_01"
    assert not (stage / "selections/P3-LGB.json").exists()
    assert not (attempt / "completion.json").exists()
    assert "final measurement" in json.loads((attempt / "failure.json").read_text())["error"]


@pytest.mark.parametrize("changed", ["scripts/research_confirm.py", "src/alpha_connectome/research_blend.py"])
def test_confirm_open_rejects_changed_source_before_gate_or_data(tmp_path, monkeypatch, changed):
    import alpha_connectome.research_stages as stages
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import research_followup as driver
    evidence = tmp_path / "evidence"
    root = evidence / "P3"
    (root / "selections").mkdir(parents=True)
    (root / "recipes.json").write_text(json.dumps({"recipes": {"G": {}}}))
    (root / "selections/G.json").write_text(json.dumps({"family": "gru"}))
    source_names = ["scripts/research_confirm.py", "src/alpha_connectome/research_blend.py"]
    for name in source_names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frozen synthetic source")
    plan = {"additional_locks": {}, "code_sha256": {name: file_hash(tmp_path / name) for name in source_names}}
    (root / "evaluation_plan.json").write_text(json.dumps(plan))
    (tmp_path / changed).write_text("changed after freeze")
    monkeypatch.setattr(stages, "ROOT", tmp_path)
    monkeypatch.setattr(driver, "EVIDENCE", evidence)
    monkeypatch.setattr(driver, "selected", lambda *_: {})
    reads = []
    store = SimpleNamespace(ids=lambda _: [17], get=lambda *args: reads.append(args))
    monkeypatch.setattr(driver, "StageStore", lambda _: store)
    with pytest.raises(ValueError, match="source"):
        driver.open_role("P3", "confirm")
    assert not (root / "confirm_open.json").exists()
    assert reads == []

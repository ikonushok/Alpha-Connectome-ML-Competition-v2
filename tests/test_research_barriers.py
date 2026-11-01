"""Regressions for decisions changing after evaluation data have been opened."""
import json

import pytest

from alpha_connectome.research import ROOT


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

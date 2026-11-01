"""Synthetic P2 integration with the frozen followup selection/gate functions."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import research_composition as runner
from alpha_connectome import research, research_blend as blend, research_meta as meta


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    research.write_json(path, value)


@pytest.fixture
def p2(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    root = evidence / "P2"
    root.mkdir(parents=True)
    monkeypatch.setattr(runner, "EVIDENCE", evidence)
    monkeypatch.setattr(runner.followup, "EVIDENCE", evidence)
    counts = {"fit": 2, "tune": 2, "compare": 2, "meta_fit": 3, "meta_tune": 2}
    monkeypatch.setattr(runner, "TUNE_COUNT", 2)
    monkeypatch.setattr(meta, "EXPECTED_COUNTS", counts)
    for module in (research, blend, meta):
        monkeypatch.setattr(module, "SEQUENCE_LENGTH", 127)
    pool = {"fit": [701, 4], "tune": [39, 41], "compare": [88, 12], "meta": [805, 7, 21, 23, 198]}
    source = tmp_path / "source_manifest.json"
    manifest = {"pool_seq_ix": pool}
    manifest["payload_sha256"] = research.canonical_hash(manifest)
    write(source, manifest)
    monkeypatch.setattr(meta, "SOURCE_MANIFEST", source)
    monkeypatch.setattr(runner, "SOURCE_MANIFEST", source)
    members = {role: pool[role] for role in ("fit", "tune", "compare")}
    members.update(meta_fit=pool["meta"][:3], meta_tune=pool["meta"][3:])
    recipes = {
        "P2-R0": "R0", "P2-R1": "R1", "P2-LGB": "lgb", "P2-GRU-S17": "gru",
        "P2-MLP-S17": "mlp", "P2-TCN-S17": "tcn", "P2-SSM-S17": "ssm",
        "P2-ATTENTION-S17": "attention", "P2-GROUPS-S17": "groups",
    }
    entries = {name: {"family": family, "seed": 17, "representation": "X1" if family in ("R1", "lgb") else "X0",
                      "code_sha256": {}} for name, family in recipes.items()}
    write(root / "recipes.json", {"recipes": entries, "protocol": {"recipe_order": list(entries)}})
    protocol = {"status": "frozen", "run_permission": True, "memberships": members,
                "source_recipe_sha256": research.file_hash(root / "recipes.json")}
    write(root / "protocol.json", protocol)
    for rep, dimension in (("X0", 112), ("X1", 448)):
        np.savez(root / f"scaler_{rep}.npz", mean=np.zeros(dimension, np.float32), scale=np.ones(dimension, np.float32))
    write(root / "ready.json", {"protocol_sha256": research.file_hash(root / "protocol.json"),
          "scaler_sha256": {rep: research.file_hash(root / f"scaler_{rep}.npz") for rep in ("X0", "X1")}})
    rng = np.random.default_rng(357)
    arrays, predicted = {}, {key: {} for key in entries}
    for ids in members.values():
        for seq in ids:
            x = rng.normal(size=(127, 112)).astype(np.float32)
            r, g, l = [rng.normal(size=(127, 2)).astype(np.float32) for _ in range(3)]
            r[::7] *= 4
            y = (0.5 * np.clip(r, -2, 2) + 0.3 * np.clip(g, -2, 2) + 0.2 * np.clip(l, -2, 2)).astype(np.float32)
            mask = np.arange(127) >= 99
            y[~mask] = np.nan
            arrays[seq] = x, y, mask
            for recipe_id in entries:
                predicted[recipe_id][seq] = r if recipe_id == "P2-R1" else l if recipe_id == "P2-LGB" else g
    observed = {"store_constructions": 0, "get": [], "evaluations": [], "require_blend_binding": False}

    class SyntheticStage:
        stage = "P2"

        def __init__(self):
            self.root, self.protocol = root, protocol

        def ids(self, role):
            return members[role].copy()

        def get(self, seq, representation="X0"):
            role = next(role for role, ids in members.items() if seq in ids)
            if role not in ("fit", "tune"):
                gate = "meta" if role.startswith("meta_") else role
                assert (root / f"{gate}_open.json").exists(), "synthetic downstream gate is closed"
            observed["get"].append((role, seq, representation))
            return arrays[seq]

        def iter_sequences(self, role, representation="X0"):
            for seq in self.ids(role):
                yield seq, *self.get(seq, representation)

    store = SyntheticStage()

    def constructor(stage):
        assert stage == "P2"
        if observed["require_blend_binding"]:
            assert (root / "compositions/blends/binding.json").exists()
        observed["store_constructions"] += 1
        return store

    monkeypatch.setattr(runner.followup, "StageStore", constructor)
    for recipe_id, entry in entries.items():
        directory = root / "seed17" / recipe_id / "attempt_01"
        model = directory / "fit"
        model.mkdir(parents=True)
        np.savez(model / "weights.npz", synthetic=np.asarray([1, 2], np.float32))
        family = "ridge_x1" if entry["family"] == "R1" else entry["family"]
        binding = {"stage": "P2", "family": family, "seed": 17, "fit_seq_ix": members["fit"],
                   "tune_seq_ix": members["tune"], "protocol_sha256": research.file_hash(root / "protocol.json"),
                   "started_utc": "2026-01-01T00:00:00+00:00"}
        write(directory / "binding.json", binding)
        cursor = iter(members["tune"])
        metrics = research.evaluate(store, "tune", lambda x: predicted[recipe_id][next(cursor)], directory / "tune")
        checkpoint = {"path": (model / "weights.npz").relative_to(runner.ROOT).as_posix(),
                      "sha256": research.file_hash(model / "weights.npz")}
        selection = {"recipe_id": recipe_id, "entry": entry, "choice": {"tune": metrics},
                     "stage": "P2", "family": family, "seed": 17, "selection_role": "tune",
                     "fit_binding_sha256": research.file_hash(directory / "binding.json"), "checkpoint": checkpoint,
                     "attempt_dir": directory.relative_to(evidence).as_posix(), "model_dir": model.relative_to(evidence).as_posix(),
                     "tune_dir": (directory / "tune").relative_to(evidence).as_posix(), "locked_utc": research.utc_now(),
                     "artifacts": {(model / "weights.npz").relative_to(evidence).as_posix(): checkpoint["sha256"]}}
        write(root / "selections" / f"{recipe_id}.json", selection)

    def evaluate_role(stage, recipe_id, role):
        assert stage == "P2"
        observed["evaluations"].append((recipe_id, role))
        selection = runner.followup.selected(stage, recipe_id)
        cursor = iter(members[role])
        return research.evaluate(store, role, lambda x: predicted[recipe_id][next(cursor)],
                                 evidence / selection["attempt_dir"] / role, selection["entry"]["representation"])

    monkeypatch.setattr(runner.followup, "evaluate_role", evaluate_role)
    write(root / "compositions/implementation.json", {
        "status": "frozen", "spec": runner.SPEC, "spec_sha256": research.canonical_hash(runner.SPEC),
        "composition_code_sha256": runner.source_hashes(),
    })
    observed["get"].clear()
    return store, observed


def open_meta():
    # Exercise the real, frozen followup gate schema. The runner never calls it.
    return runner.followup.open_role("P2", "meta")


def prepare_meta():
    runner.meta_freeze()
    open_meta()
    runner.base_predict("meta_fit")
    runner.base_predict("meta_tune")


def test_complete_p2_pipeline_uses_actual_bindings_and_real_ids(p2):
    store, observed = p2
    observed["require_blend_binding"] = True
    result = runner.blends_fit()
    assert set(result["selection_sha256"]) == set(runner.BLENDS)
    assert all(role == "tune" for role, _, _ in observed["get"])
    for recipe_id, spec in runner.BLENDS.items():
        path = runner.composition_root() / "blends" / recipe_id / "tune/provenance.json"
        provenance = read(path)
        assert provenance["base_order"] == spec["bases"]
        assert all("W1" not in name for name in provenance["base_order"])
    assert len(read(runner.composition_root() / "blends/grids/LGB.json")) == 21
    before = (observed["store_constructions"], len(observed["get"]))
    runner.meta_freeze()
    assert before == (observed["store_constructions"], len(observed["get"]))
    assert not (store.root / "meta_open.json").exists()
    for family, recipe_id in runner.META_BASES.items():
        choice = runner.followup.selected("P2", recipe_id)
        attempt = runner.EVIDENCE / choice["attempt_dir"]
        lineage = read(attempt / "lineage.json")
        assert (runner.ROOT / lineage["fit_binding"]["path"]).resolve() == (attempt / "binding.json").resolve()
        assert lineage["checkpoint"] == choice["checkpoint"]
    with pytest.raises(PermissionError, match="Meta gate is closed"):
        runner.base_predict("meta_fit")
    open_meta()
    runner.base_predict("meta_fit")
    runner.base_predict("meta_tune")
    assert len(observed["evaluations"]) == 4
    runner.base_predict("meta_fit")  # Existing arrays are verified and reused.
    assert len(observed["evaluations"]) == 4
    for kind in meta.SPEC["recipes"]:
        selected = runner.meta_fit(kind)
        assert selected["recipe_id"] == kind
        assert selected["meta_tune"]["role"] == "meta_tune"
        assert runner.meta_fit(kind) == selected  # Resume, no second fit.
    additional = {}
    meta_hashes = {}
    for recipe_id in runner.BLENDS:
        path = runner.composition_root() / "blends/selections" / f"{recipe_id}.json"
        additional[path.relative_to(runner.EVIDENCE).as_posix()] = research.file_hash(path)
    for kind in meta.SPEC["recipes"]:
        path = runner.composition_root() / "meta" / kind / "fit/selection.json"
        digest = research.file_hash(path)
        additional[path.relative_to(runner.EVIDENCE).as_posix()] = digest
        meta_hashes[kind] = digest
    write(store.root / "evaluation_plan.json", {"additional_locks": additional, "meta_selection_sha256": meta_hashes})
    runner.followup.open_role("P2", "compare")
    runner.base_predict("compare")
    assert len(observed["evaluations"]) == 7
    for recipe_id in (*runner.BLENDS, *meta.SPEC["recipes"]):
        metrics = runner.compare(recipe_id)
        assert metrics["role"] == "compare" and metrics["sequence_count"] == 2
        assert metrics["rows"] == 56
    with pytest.raises(PermissionError, match="precede Compare"):
        runner.blends_fit()
    with pytest.raises(PermissionError, match="precede Compare"):
        runner.meta_fit("C2-STACK")


def test_meta_freeze_requires_all_nine_selections_without_data_access(p2):
    store, observed = p2
    missing = store.root / "selections/P2-GROUPS-S17.json"
    missing.rename(missing.with_suffix(".held"))
    with pytest.raises(FileNotFoundError):
        runner.meta_freeze()
    assert observed["store_constructions"] == 0 and observed["get"] == []
    assert not list(store.root.rglob("lineage.json"))
    assert not (store.root / "meta_protocol.json").exists()


def test_changed_checkpoint_blocks_blend_fit_before_data(p2):
    _, observed = p2
    choice = runner.followup.selected("P2", "P2-LGB")
    with (runner.ROOT / choice["checkpoint"]["path"]).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        runner.blends_fit()
    assert observed["store_constructions"] == 0 and observed["get"] == []
    assert not (runner.composition_root() / "blends").exists()


def test_gate_never_opened_by_prediction_or_fit_commands(p2):
    store, observed = p2
    runner.meta_freeze()
    for operation in (lambda: runner.base_predict("meta_fit"), lambda: runner.meta_fit("C2-STACK")):
        with pytest.raises(PermissionError, match="Meta gate is closed"):
            operation()
    assert observed["store_constructions"] == 0 and observed["get"] == []
    assert not (store.root / "meta_open.json").exists()


def test_existing_predictions_must_match_gate_and_hashes(p2):
    _, observed = p2
    runner.meta_freeze()
    open_meta()
    runner.base_predict("meta_fit")
    choice = runner.followup.selected("P2", "P2-R1")
    path = runner.EVIDENCE / choice["attempt_dir"] / "meta_fit/predictions.npy"
    with path.open("ab") as stream:
        stream.write(b"changed")
    previous = len(observed["evaluations"])
    with pytest.raises(ValueError, match="SHA mismatch"):
        runner.base_predict("meta_fit")
    assert len(observed["evaluations"]) == previous


def test_frozen_runner_hash_blocks_meta_fit(p2):
    store, observed = p2
    runner.meta_freeze()
    protocol = read(store.root / "meta_protocol.json")
    protocol["composition_code_sha256"] = {}
    write(store.root / "meta_protocol.json", protocol)
    open_meta()
    observed["get"].clear()
    with pytest.raises(ValueError, match="source changed"):
        runner.meta_fit("C2-STACK")
    assert observed["get"] == []


def test_cli_rejects_missing_dependent_arguments_without_store(p2):
    _, observed = p2
    for args in (["base-predict"], ["meta-fit"], ["meta-fit", "--recipe", "C0-R1"]):
        with pytest.raises(SystemExit) as exc:
            runner.main(args)
        assert exc.value.code == 2
    assert observed["store_constructions"] == 0 and observed["get"] == []


def test_implementation_freeze_checked_before_any_work(p2):
    _, observed = p2
    path = runner.composition_root() / "implementation.json"
    value = read(path)
    value["composition_code_sha256"] = {}
    write(path, value)
    with pytest.raises(ValueError, match="source changed"):
        runner.blends_fit()
    assert observed["store_constructions"] == 0 and observed["get"] == []

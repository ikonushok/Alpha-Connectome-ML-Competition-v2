"""Synthetic P3 contracts; real selection/gate/evaluator, no external data or fit."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import research_confirm as runner
from alpha_connectome import research, research_blend as blend, research_stages as stages


def write(path, value):
    research.write_json(path, value)


@pytest.fixture
def p3(tmp_path, monkeypatch):
    hashes = runner.source_hashes()
    original_root = runner.ROOT
    for name in hashes:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((original_root / name).read_bytes())
    evidence, root = tmp_path / "evidence", tmp_path / "evidence/P3"
    root.mkdir(parents=True)
    write(tmp_path / "configs/pilot_wave1_split.json", {"synthetic": True})
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner.followup, "ROOT", tmp_path)
    monkeypatch.setattr(stages, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "EVIDENCE", evidence)
    monkeypatch.setattr(runner.followup, "EVIDENCE", evidence)
    monkeypatch.setattr(runner, "source_hashes", lambda: {name: research.file_hash(tmp_path / name) for name in hashes})
    for module in (research, blend):
        monkeypatch.setattr(module, "SEQUENCE_LENGTH", 127)
    members = {"fit": [910, 7], "tune": [38, 10], "confirm": [894, 14, 208, 3, 77, 609]}
    monkeypatch.setattr(runner, "COUNTS", {key: len(ids) for key, ids in members.items()})
    monkeypatch.setattr(runner, "memberships_for", lambda stage: deepcopy(members))
    plan = {"families": ["gru", "lgb"], "linear_controls": ["R1"], "epochs": 3, "seeds": [17, 19],
            "secondary_comparisons": ["C0-R1_vs_G", "C0-LGB_vs_C0-R1"],
            "primary": {"candidate": "C0-LGB", "control": "G", "each_seed": [17, 19], "coefficients": [.5, .5],
                        "formula": runner.SPEC["formula"].replace("base", "LGB")},
            "primary_gate": {"all_seeds_required": [17, 19], "mean_delta_gt": 0, "each_target_delta_ge": 0,
                             "paired_ci95_mean_lower_gt": 0, "undefined_wp": "fail; do not rank or skip replicates"},
            "bootstrap": runner.SPEC["bootstrap"].copy(), "memberships": deepcopy(members),
            "membership_sha256": research.canonical_hash(members), "execution": {"lgb": {"num_threads": 8}},
            "parent_manifest_sha256": research.file_hash(tmp_path / "configs/pilot_wave1_split.json")}
    write(evidence / "P2/decision.json", {"status": "frozen", "p3_plan": plan})
    entries = {key: {"family": family, "seed": seed, "representation": rep, "code_sha256": {}}
               for key, (family, seed, rep) in runner.BASES.items()}
    entries["P3-LGB"]["execution"] = {"num_threads": 8}
    decision_sha = research.file_hash(evidence / "P2/decision.json")
    write(root / "recipes.json", {"recipes": entries, "protocol": {"p3_plan": plan, "p2_decision_sha256": decision_sha},
                                  "neural_common": {"epochs": 3, "checkpoint_epochs": [1, 3]}})
    protocol = {"status": "frozen", "run_permission": True, "memberships": members,
                "source_recipe_sha256": research.file_hash(root / "recipes.json"), "p2_decision_sha256": decision_sha}
    write(root / "protocol.json", protocol)
    for rep in ("X0", "X1"):
        np.savez(root / f"scaler_{rep}.npz", mean=np.zeros(112, np.float32), scale=np.ones(112, np.float32))
    np.save(root / "weight_mean.npy", np.ones(2, np.float64))
    write(root / "ready.json", {"protocol_sha256": research.file_hash(root / "protocol.json"),
          "scaler_sha256": {rep: research.file_hash(root / f"scaler_{rep}.npz") for rep in ("X0", "X1")},
          "weight_mean_sha256": research.file_hash(root / "weight_mean.npy")})
    rng = np.random.default_rng(12769)
    arrays, predictions = {}, {key: {} for key in entries}
    for seq in [seq for ids in members.values() for seq in ids]:
        x = rng.normal(size=(127, 112)).astype(np.float32)
        y = rng.normal(scale=.5, size=(127, 2)).astype(np.float32)
        for key in entries:
            noise = .08 if key == "P3-LGB" else .25 if key == "P3-R1" else .9
            predictions[key][seq] = (y + rng.normal(scale=noise, size=y.shape)).astype(np.float32)
            predictions[key][seq][0] = [7, -8]  # Warmup must participate in exact saved blend checks.
        mask = np.arange(127) >= 99
        mask[-1] = seq % 2 == 0
        y[~mask] = np.nan
        arrays[seq] = x, y, mask
    observed = {"stores": 0, "get": [], "evaluations": []}

    class Store:
        stage = "P3"

        def __init__(self):
            self.root, self.protocol = root, protocol

        def ids(self, role):
            return members[role].copy()

        def get(self, seq, representation="X0"):
            role = next(role for role, ids in members.items() if seq in ids)
            if role == "confirm":
                runner.followup.validate_gate(root, "confirm")
            observed["get"].append((role, seq, representation))
            return arrays[seq]

        def iter_sequences(self, role, representation="X0"):
            for seq in self.ids(role):
                yield seq, *self.get(seq, representation)

    store = Store()

    def construct(stage):
        assert stage == "P3"
        observed["stores"] += 1
        return store

    monkeypatch.setattr(runner.followup, "StageStore", construct)
    for key, entry in entries.items():
        attempt = root / f"seed{entry['seed']}" / key / "attempt_01"
        model = attempt / "fit"
        model.mkdir(parents=True)
        filename = "lgb_model.json" if key == "P3-LGB" else "weights.npz" if key == "P3-R1" else "epoch_03.pt"
        (model / filename).write_bytes(b"synthetic selected weights")
        files = [model / filename]
        if key == "P3-LGB":
            for target in (0, 1):
                path = model / f"lgb_t{target}.txt"
                path.write_bytes(b"synthetic selected tree")
                files.append(path)
        family = "ridge_x1" if key == "P3-R1" else entry["family"]
        write(attempt / "binding.json", {"stage": "P3", "family": family, "seed": entry["seed"],
              "protocol_sha256": research.file_hash(root / "protocol.json"),
              "fit_seq_ix": members["fit"], "tune_seq_ix": members["tune"]})
        checkpoint = {"path": (model / filename).relative_to(tmp_path).as_posix(),
                      "sha256": research.file_hash(model / filename)}
        write(root / "selections" / f"{key}.json", {"recipe_id": key, "entry": entry,
              "stage": "P3", "family": family, "seed": entry["seed"], "selection_role": "tune",
              "choice": {"checkpoint": filename, "epoch": 3, "checkpoint_sha256": checkpoint["sha256"]}, "checkpoint": checkpoint,
              "fit_binding_sha256": research.file_hash(attempt / "binding.json"),
              "attempt_dir": attempt.relative_to(evidence).as_posix(),
              "model_dir": model.relative_to(evidence).as_posix(),
              "artifacts": {path.relative_to(evidence).as_posix(): research.file_hash(path) for path in files}})

    def predict(stage, key, role):
        assert (stage, role) == ("P3", "confirm")
        selection = runner.followup.selected(stage, key)
        observed["evaluations"].append(key)
        cursor = iter(members[role])
        return research.evaluate(store, role, lambda x: predictions[key][next(cursor)],
                                 evidence / selection["attempt_dir"] / role, selection["entry"]["representation"])

    monkeypatch.setattr(runner.followup, "evaluate_role", predict)
    review = evidence / "review.json"
    write(review, {"status": "PASS", "independent": True, "reviewer": "synthetic test fixture",
                   "code_sha256": hashes, "spec_sha256": research.canonical_hash(runner.SPEC)})
    return {"store": store, "observed": observed, "review": review, "predictions": predictions,
            "protocol": protocol, "plan": plan, "root": root}


def prepare(p3):
    runner.freeze(p3["review"])
    # Only tests call the real coordinator API, on the synthetic StageStore.
    runner.followup.open_role("P3", "confirm")


def complete(p3):
    prepare(p3)
    runner.base_predict()
    runner.evaluate_blends()


def test_full_fixed_pipeline_once_and_summary_without_raw(p3, monkeypatch):
    before = deepcopy(p3["observed"])
    plan = runner.freeze(p3["review"])
    assert p3["observed"] == before
    assert not (p3["root"] / "confirm_open.json").exists()
    assert len(plan["evaluations"]) == 8
    with pytest.raises(PermissionError, match="gate is closed"):
        runner.base_predict()
    assert p3["observed"] == before
    runner.followup.open_role("P3", "confirm")
    runner.base_predict()
    runner.evaluate_blends()
    before = deepcopy(p3["observed"])
    runner.base_predict()
    runner.evaluate_blends()
    assert p3["observed"] == before
    assert p3["observed"]["evaluations"] == list(runner.BASES)
    monkeypatch.setattr(runner.followup, "StageStore", lambda *a: pytest.fail("summary cannot open raw data"))
    result = runner.summary()
    assert result == runner.summary()
    assert set(result["primary"]) == {"17", "19"}
    assert len(result["secondary"]) == 4
    assert result["confirmed"] is True
    assert all(value["passed"] for value in result["primary"].values())
    assert all(value["diagnostic_only"] for value in result["secondary"].values())
    for value in result["primary"].values():
        candidate, control = value["pair"]
        assert value["delta_mean"] == pytest.approx(result["evaluations"][candidate]["wp"] - result["evaluations"][control]["wp"], abs=2e-15)
        assert value["repetitions"] == 1000 and value["seed"] == 17
    for key, pair in runner.BLENDS.items():
        saved = np.load(runner.EVIDENCE / plan["evaluations"][key] / "predictions.npy")
        for index, seq in enumerate(p3["protocol"]["memberships"]["confirm"]):
            expected = blend.blend_predictions(*(p3["predictions"][base][seq] for base in pair), [.5, .5])
            np.testing.assert_array_equal(saved[index], expected)


def test_changed_composition_source_blocks_confirm_before_gate_or_cache(p3):
    name = 'src/alpha_connectome/research_blend.py'
    plan = runner.freeze(p3["review"])
    assert plan["code_sha256"] == runner.source_hashes()
    source = runner.ROOT / name
    source.write_bytes(source.read_bytes() + b"\n# synthetic changed source\n")
    assert p3["observed"]["get"] == []
    with pytest.raises(ValueError, match="code|source|SHA"):
        runner.followup.open_role("P3", "confirm")
    assert not (p3["root"] / "confirm_open.json").exists()
    assert p3["observed"]["get"] == []


def reseal(key):
    """Rebind outer bytes to exercise deeper content checks, not only SHA checks."""
    protocol, plan = runner._context()
    directory = runner.EVIDENCE / plan["evaluations"][key]
    metrics = runner.read(directory / "metrics.json")
    metrics["moments_sha256"] = research.file_hash(directory / "moments.npz")
    metrics["predictions_sha256"] = research.file_hash(directory / "predictions.npy")
    write(directory / "metrics.json", metrics)
    receipt = runner.read(directory / "receipt.json")
    receipt["sha256"] = {name: research.file_hash(directory / name) for name in receipt["sha256"]}
    write(directory / "receipt.json", receipt)
    seal_path = runner.output_root() / "evaluations.json"
    seal = runner.read(seal_path)
    seal[key] = research.file_hash(directory / "receipt.json")
    write(seal_path, seal)
    return directory


def test_summary_rejects_changed_targets_even_when_rehashed(p3):
    complete(p3)
    plan = runner.read(p3["root"] / "evaluation_plan.json")
    key = "C0-LGB-S19"
    directory = runner.EVIDENCE / plan["evaluations"][key]
    with np.load(directory / "moments.npz") as data:
        values = {name: data[name].copy() for name in data.files}
    # Translating target means preserves WP but violates target identity.
    values["moments"][:, 1] += .1
    np.savez(directory / "moments.npz", **values)
    reseal(key)
    with pytest.raises((ValueError, FloatingPointError)):
        runner.summary()
    assert not (runner.output_root() / "summary.json").exists()


def test_both_seeds_required_without_secondary_substitution(p3, monkeypatch):
    complete(p3)
    original = runner.compare
    calls = []

    def fail_second(candidate, control):
        result = original(candidate, control)
        calls.append(result)
        if len(calls) == 2:
            result["ci95_delta_mean"][0] = -.001
        return result

    monkeypatch.setattr(runner, "compare", fail_second)
    result = runner.summary()
    assert result["primary"]["17"]["passed"] is True
    assert result["primary"]["19"]["passed"] is False
    assert result["confirmed"] is False
    assert len(calls) == 6 and len(result["secondary"]) == 4
    assert all(result["secondary"][name]["diagnostic_only"] for name in runner.SECONDARY)

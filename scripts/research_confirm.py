"""Fixed P3 confirmation: metadata freeze, four base evaluations, four blends.

No fit, search, gate opening or raw access during freeze/summary. The coordinator
supplies an independent review, freezes this plan after all four Tune selections,
then separately opens Confirm with research_followup. Partial evaluations are
never retried here. Summary uses saved whole-sequence moments only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_followup as followup  # Required LightGBM -> Torch -> PyArrow order.
import numpy as np

from alpha_connectome import research_blend as blend
from alpha_connectome.research import (
    MOMENT_NAMES, bootstrap_scores, canonical_hash, evaluate, file_hash, utc_now, write_json,
)
from alpha_connectome.research_stages import memberships_for

ROOT, EVIDENCE = followup.ROOT, followup.EVIDENCE
COUNTS = {"fit": 2048, "tune": 256, "confirm": 768}
BASES = {"P3-R1": ("R1", 17, "X1"), "P3-LGB": ("lgb", 17, "X1"),
         "P3-GRU-S17": ("gru", 17, "X0"), "P3-GRU-S19": ("gru", 19, "X0")}
BLENDS = {f"C0-{label}-S{seed}": [f"P3-{label}", f"P3-GRU-S{seed}"]
          for seed in (17, 19) for label in ("LGB", "R1")}
PRIMARY = {str(seed): [f"C0-LGB-S{seed}", f"P3-GRU-S{seed}"] for seed in (17, 19)}
SECONDARY = {f"{name}-S{seed}": pair for seed in (17, 19) for name, pair in (
    ("C0-R1_vs_G", [f"C0-R1-S{seed}", f"P3-GRU-S{seed}"]),
    ("C0-LGB_vs_C0-R1", [f"C0-LGB-S{seed}", f"C0-R1-S{seed}"]))}
SPEC = {
    "schema": "research_confirm_p3_v1", "stage": "P3", "role": "confirm",
    "bases": {key: list(value) for key, value in BASES.items()}, "blends": BLENDS,
    "alpha": [0.5, 0.5],
    "formula": "clip(float32(0.5 * clip(base,-2,2) + 0.5 * clip(GRU_s,-2,2)),-2,2)",
    "primary": PRIMARY, "secondary": SECONDARY,
    "primary_gate": "both seeds: delta mean > 0, each target >= 0, CI95 mean lower > 0",
    "bootstrap": {"repetitions": 1000, "seed": 17, "interval": 0.95,
                  "unit": "whole seq_ix", "method": "paired percentile, reaggregate centered weighted moments into global WP"},
    "policy": "secondary diagnostic only; no seed selection or primary substitution; undefined fails",
    "evaluation": "offline saved causal predictions; no production runtime claim",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stage_root():
    return EVIDENCE / "P3"


def output_root():
    return stage_root() / "compositions"


def source_hashes():
    paths = {path for family in ("R1", "gru", "lgb") for path in followup.source_paths(family)}
    paths.update((Path(__file__).resolve(), ROOT / "src/alpha_connectome/research_blend.py",
                  ROOT / "tests/test_research_confirm.py"))
    return {path.relative_to(ROOT).as_posix(): file_hash(path) for path in sorted(paths)}


def within(base, name):
    path = (Path(base) / name).resolve()
    if not path.is_relative_to(Path(base).resolve()):
        raise ValueError("artifact path leaves its evidence boundary")
    return path


def relative(path):
    return Path(path).resolve().relative_to(EVIDENCE.resolve()).as_posix()


def check_decision(decision, protocol):
    """Validate the coordinator's concrete P3 decision, never infer a new plan."""
    plan = decision["p3_plan"]
    if decision["status"] != "frozen":
        raise PermissionError("P2 decision is not frozen")
    fixed = {"families": ["gru", "lgb"], "linear_controls": ["R1"], "epochs": 3,
             "seeds": [17, 19], "secondary_comparisons": ["C0-R1_vs_G", "C0-LGB_vs_C0-R1"]}
    if any(plan.get(key) != value for key, value in fixed.items()):
        raise ValueError("P3 composition differs from the fixed decision")
    primary = plan["primary"]
    if any(primary.get(key) != value for key, value in {
        "candidate": "C0-LGB", "control": "G", "each_seed": [17, 19], "coefficients": [.5, .5],
        "formula": SPEC["formula"].replace("base", "LGB"),
    }.items()):
        raise ValueError("P3 primary changed")
    gate = plan["primary_gate"]
    if any(gate.get(key) != value for key, value in {
        "all_seeds_required": [17, 19], "mean_delta_gt": 0, "each_target_delta_ge": 0,
        "paired_ci95_mean_lower_gt": 0, "undefined_wp": "fail; do not rank or skip replicates",
    }.items()):
        raise ValueError("P3 primary gate changed")
    bootstrap = plan["bootstrap"]
    if any(bootstrap.get(key) != SPEC["bootstrap"][key] for key in ("unit", "repetitions", "seed", "interval", "method")):
        raise ValueError("P3 bootstrap changed")
    members = plan["memberships"]
    if set(members) != set(COUNTS) or canonical_hash(members) != plan["membership_sha256"]:
        raise ValueError("decision membership SHA differs")
    if any(protocol["memberships"][role] != ids or len(ids) != COUNTS[role] for role, ids in members.items()):
        raise ValueError("P3 ordered memberships differ")
    if protocol["memberships"] != memberships_for("P3"):
        raise ValueError("P3 differs from the reserved split")
    if plan["parent_manifest_sha256"] != file_hash(ROOT / "configs/pilot_wave1_split.json"):
        raise ValueError("parent split manifest changed")
    flat = [seq for ids in protocol["memberships"].values() for seq in ids]
    if any(type(seq) is not int for seq in flat) or len(flat) != len(set(flat)):
        raise ValueError("P3 membership overlaps or contains noninteger IDs")
    if plan["execution"]["lgb"]["num_threads"] != 8:
        raise ValueError("P3 requires the agreed eight-thread LGB")


def _prepared():
    root = stage_root()
    protocol, ready, recipes = [read(root / f"{name}.json") for name in ("protocol", "ready", "recipes")]
    decision_path = EVIDENCE / "P2/decision.json"
    decision = read(decision_path)
    if protocol["status"] != "frozen" or protocol["run_permission"] is not True:
        raise PermissionError("P3 is not frozen/authorized")
    if (ready["protocol_sha256"] != file_hash(root / "protocol.json")
            or protocol["source_recipe_sha256"] != file_hash(root / "recipes.json")
            or protocol["p2_decision_sha256"] != file_hash(decision_path)):
        raise ValueError("P3 preparation/decision binding changed")
    check_decision(decision, protocol)
    if (recipes["protocol"]["p3_plan"] != decision["p3_plan"]
            or recipes["protocol"]["p2_decision_sha256"] != file_hash(decision_path)
            or recipes["neural_common"]["epochs"] != 3
            or recipes["neural_common"]["checkpoint_epochs"] != [1, 3]
            or set(recipes["recipes"]) != set(BASES)):
        raise ValueError("P3 recipes differ from decision")
    if set(ready["scaler_sha256"]) != {"X0", "X1"}:
        raise ValueError("both P3 scalers required")
    for rep, digest in ready["scaler_sha256"].items():
        if file_hash(root / f"scaler_{rep}.npz") != digest:
            raise ValueError("P3 scaler changed")
    if file_hash(root / "weight_mean.npy") != ready["weight_mean_sha256"]:
        raise ValueError("P3 target weight normalization changed")
    return protocol


def _selections(protocol):
    result = {}
    for recipe_id, (family, seed, rep) in BASES.items():
        selected = followup.selected("P3", recipe_id)
        entry = followup.get_recipe("P3", recipe_id)
        if (entry["family"], entry["seed"], entry["representation"]) != (family, seed, rep):
            raise ValueError("base family, seed or representation changed")
        if family == "lgb" and entry["execution"]["num_threads"] != 8:
            raise ValueError("LGB entry differs from fixed execution")
        attempt = within(EVIDENCE, selected["attempt_dir"])
        if not attempt.is_relative_to(stage_root().resolve()):
            raise ValueError("base attempt is outside P3")
        binding_path = attempt / "binding.json"
        binding = read(binding_path)
        expected_family = "ridge_x1" if family == "R1" else family
        if (selected["recipe_id"] != recipe_id or selected["stage"] != "P3"
                or selected["seed"] != seed or selected["family"] != expected_family
                or selected["selection_role"] != "tune"
                or selected["fit_binding_sha256"] != file_hash(binding_path)
                or any(binding[key] != selected[key] for key in ("stage", "seed", "family"))
                or binding["protocol_sha256"] != file_hash(stage_root() / "protocol.json")
                or binding["fit_seq_ix"] != protocol["memberships"]["fit"]
                or binding["tune_seq_ix"] != protocol["memberships"]["tune"]):
            raise ValueError("base selection Fit/Tune provenance changed")
        checkpoint = within(ROOT, selected["checkpoint"]["path"])
        if file_hash(checkpoint) != selected["checkpoint"]["sha256"]:
            raise ValueError("base checkpoint changed")
        # Paths later consumed by followup must remain in this selected attempt.
        model = within(EVIDENCE, selected["model_dir"])
        if not model.is_relative_to(attempt):
            raise ValueError("base model leaves its attempt")
        if family == "gru":
            choice = selected["choice"]
            if choice["epoch"] not in (1, 3) or choice["checkpoint_sha256"] != selected["checkpoint"]["sha256"]:
                raise ValueError("GRU choice is outside the frozen checkpoints")
            loaded = within(model, choice["checkpoint"])
            required = [loaded]
        else:
            loaded = model / ("weights.npz" if family == "R1" else "lgb_model.json")
            required = [loaded] if family == "R1" else [loaded, model / "lgb_t0.txt", model / "lgb_t1.txt"]
        if loaded != checkpoint or any(selected["artifacts"].get(relative(path)) != file_hash(path) for path in required):
            raise ValueError("selected checkpoint/artifacts differ from the actual model loader")
        result[recipe_id] = selected
    return result


def _layout(selections):
    return {**{key: relative(within(EVIDENCE, value["attempt_dir"]) / "confirm")
               for key, value in selections.items()},
            **{key: relative(output_root() / "confirm" / key) for key in BLENDS}}


def freeze(review_path):
    """Metadata only; review must be supplied by an independent reviewer."""
    root, output = stage_root(), output_root()
    if any((root / f"{role}_open.json").exists() for role in ("meta", "compare", "confirm")):
        raise PermissionError("freeze must precede downstream opening")
    protocol = _prepared()
    selections = _selections(protocol)
    review_path = within(EVIDENCE, Path(review_path).resolve())
    review = read(review_path)
    hashes = source_hashes()
    if (review.get("status") != "PASS" or review.get("independent") is not True
            or not review.get("reviewer") or review.get("code_sha256") != hashes
            or review.get("spec_sha256") != canonical_hash(SPEC)):
        raise PermissionError("independent PASS review of this exact implementation required")
    paths = [EVIDENCE / "P2/decision.json", review_path,
             *[root / name for name in ("protocol.json", "recipes.json", "ready.json",
                                       "scaler_X0.npz", "scaler_X1.npz", "weight_mean.npy")]]
    for key, value in selections.items():
        paths += [root / "selections" / f"{key}.json", within(EVIDENCE, value["attempt_dir"]) / "binding.json",
                  within(ROOT, value["checkpoint"]["path"])]
        paths += [within(EVIDENCE, name) for name in value["artifacts"]]
    locks = {relative(path): file_hash(path) for path in paths}
    layout = _layout(selections)
    if len(set(layout.values())) != 8 or any(within(EVIDENCE, name).exists() for name in layout.values()):
        raise FileExistsError("Confirm outputs must be eight distinct, unused directories")
    if (output / "implementation.json").exists() or (root / "evaluation_plan.json").exists():
        raise FileExistsError("P3 composition freeze already exists")
    snapshot_root = output / "source_snapshot"
    snapshot_root.mkdir(parents=True, exist_ok=False)
    for name, digest in hashes.items():
        source = within(ROOT, name)
        snapshot = within(snapshot_root, name)
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        with snapshot.open("xb") as stream:
            stream.write(source.read_bytes())
        if file_hash(snapshot) != digest:
            raise ValueError("source changed while preserving the reviewed implementation")
        locks[relative(snapshot)] = digest
    if source_hashes() != hashes:
        raise ValueError("source changed during composition freeze")
    implementation = {"status": "frozen", "spec": SPEC, "spec_sha256": canonical_hash(SPEC),
                      "code_sha256": hashes, "review": relative(review_path), "created_utc": utc_now()}
    write_json(output / "implementation.json", implementation, exclusive=True)
    locks[relative(output / "implementation.json")] = file_hash(output / "implementation.json")
    plan = {"stage": "P3", "role": "confirm", "spec_sha256": canonical_hash(SPEC),
            "evaluations": layout, "primary": PRIMARY, "secondary": SECONDARY,
            "code_sha256": hashes, "additional_locks": locks, "created_utc": utc_now()}
    write_json(root / "evaluation_plan.json", plan, exclusive=True)
    return plan


def _context():
    """Read-only authentication; a valid gate is required even for summary."""
    followup.validate_gate(stage_root(), "confirm")
    protocol = _prepared()
    implementation = read(output_root() / "implementation.json")
    if (implementation["status"] != "frozen" or implementation["spec"] != SPEC
            or implementation["spec_sha256"] != canonical_hash(SPEC)
            or implementation["code_sha256"] != source_hashes()):
        raise ValueError("frozen P3 implementation changed")
    selections = _selections(protocol)
    plan = read(stage_root() / "evaluation_plan.json")
    gate = read(stage_root() / "confirm_open.json")
    if plan["code_sha256"] != implementation["code_sha256"]:
        raise ValueError("Confirm source manifest differs from the frozen implementation")
    if (plan["spec_sha256"] != canonical_hash(SPEC) or plan["primary"] != PRIMARY
            or plan["secondary"] != SECONDARY or plan["evaluations"] != _layout(selections)
            or set(gate["selection_sha256"]) != {*BASES, "evaluation_plan"}):
        raise ValueError("Confirm plan/comparisons/selections differ")
    required = [output_root() / "implementation.json", within(EVIDENCE, implementation["review"]),
                EVIDENCE / "P2/decision.json", stage_root() / "protocol.json", stage_root() / "ready.json",
                stage_root() / "recipes.json", stage_root() / "scaler_X0.npz", stage_root() / "scaler_X1.npz",
                stage_root() / "weight_mean.npy"]
    for name, digest in implementation["code_sha256"].items():
        snapshot = within(output_root() / "source_snapshot", name)
        if file_hash(snapshot) != digest:
            raise ValueError("preserved source differs from the frozen implementation")
        required.append(snapshot)
    for key, value in selections.items():
        required += [stage_root() / "selections" / f"{key}.json",
                     within(EVIDENCE, value["attempt_dir"]) / "binding.json",
                     within(ROOT, value["checkpoint"]["path"])]
        required += [within(EVIDENCE, name) for name in value["artifacts"]]
    if any(plan["additional_locks"].get(relative(path)) != file_hash(path) for path in required):
        raise ValueError("Confirm plan omits a required additional lock")
    return protocol, plan


def _binding(key, protocol, plan):
    value = {"recipe_id": key, "stage": "P3", "role": "confirm", "directory": plan["evaluations"][key],
             "membership_sha256": canonical_hash(protocol["memberships"]["confirm"]),
             "plan_sha256": file_hash(stage_root() / "evaluation_plan.json"),
             "gate_sha256": file_hash(stage_root() / "confirm_open.json"),
             "implementation_sha256": file_hash(output_root() / "implementation.json")}
    if key in BLENDS:
        value.update(bases=BLENDS[key], alpha=SPEC["alpha"], base_receipts={base: file_hash(
            within(EVIDENCE, plan["evaluations"][base]) / "receipt.json") for base in BLENDS[key]})
    return value


def _audit(directory, ids):
    """Authenticate bytes and recompute global WP without opening a StageStore."""
    metrics = read(directory / "metrics.json")
    if (metrics["role"] != "confirm" or metrics["sequence_count"] != len(ids)
            or metrics["undefined_targets"]):
        raise ValueError("invalid Confirm metrics role/count/definedness")
    hashes = {name: file_hash(directory / name) for name in ("predictions.npy", "moments.npz", "metrics.json")}
    if hashes["predictions.npy"] != metrics["predictions_sha256"] or hashes["moments.npz"] != metrics["moments_sha256"]:
        raise ValueError("evaluation SHA differs from metrics")
    with np.load(directory / "moments.npz", allow_pickle=False) as data:
        if not np.array_equal(data["seq_ix"], ids) or not np.array_equal(data["names"], MOMENT_NAMES):
            raise ValueError("evaluation membership/order/moment names differ")
        moments, rows = data["moments"].copy(), data["rows"].copy()
    if (moments.shape != (len(ids), 6, 2) or not np.isfinite(moments).all()
            or rows.shape != (len(ids),) or rows.dtype.kind not in "iu"
            or np.any(rows <= 0) or np.any(rows > blend.SEQUENCE_LENGTH - 99)
            or int(rows.sum()) != metrics["rows"] or np.any(moments[:, [0, 3, 4]] < 0)):
        raise ValueError("invalid evaluation moments/rows")
    predictions = np.load(directory / "predictions.npy", allow_pickle=False, mmap_mode="r")
    if predictions.dtype != np.float32 or predictions.shape != (len(ids), blend.SEQUENCE_LENGTH, 2):
        raise ValueError("predictions must be float32 whole sequences")
    if any(not np.isfinite(predictions[index]).all() for index in range(len(ids))):
        raise ValueError("nonfinite prediction")
    scores = _scores(moments, np.arange(len(ids))[None])[0]
    reported = np.asarray([metrics["wp_t0"], metrics["wp_t1"], metrics["wp"]], np.float64)
    if not np.isfinite(reported).all() or not np.allclose(reported, [*scores, scores.mean()], atol=2e-13, rtol=0):
        raise ValueError("global WP differs from moments")
    return {"hashes": hashes, "metrics": metrics, "moments": moments, "rows": rows, "scores": scores}


def _scores(moments, indices):
    if not np.isfinite(moments).all():
        raise ValueError("nonfinite moments")
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = bootstrap_scores(moments, indices)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite/undefined bootstrap score")
    return result


def _receipt(key, protocol, plan):
    directory = within(EVIDENCE, plan["evaluations"][key])
    binding = _binding(key, protocol, plan)
    receipt = read(directory / "receipt.json")
    if read(directory / "started.json") != binding or receipt["binding"] != binding:
        raise ValueError("evaluation receipt/binding changed")
    audit = _audit(directory, protocol["memberships"]["confirm"])
    if receipt["sha256"] != audit["hashes"]:
        raise ValueError("evaluation changed after receipt")
    return audit


def _start(key, protocol, plan):
    directory = within(EVIDENCE, plan["evaluations"][key])
    if directory.exists():
        if not (directory / "receipt.json").exists():
            raise FileExistsError("partial/unclaimed evaluation exists; automatic retry forbidden")
        _receipt(key, protocol, plan)
        return False
    directory.mkdir(parents=True, exist_ok=False)
    write_json(directory / "started.json", _binding(key, protocol, plan), exclusive=True)
    return True


def _finish(key, protocol, plan):
    directory = within(EVIDENCE, plan["evaluations"][key])
    audit = _audit(directory, protocol["memberships"]["confirm"])
    write_json(directory / "receipt.json", {"binding": _binding(key, protocol, plan),
               "sha256": audit["hashes"], "completed_utc": utc_now()}, exclusive=True)


def base_predict():
    protocol, plan = _context()
    for key in BASES:
        if _start(key, protocol, plan):
            followup.evaluate_role("P3", key, "confirm")
            _finish(key, protocol, plan)
    return {"completed_bases": list(BASES)}


def evaluate_blends():
    protocol, plan = _context()
    for key in BASES:
        _receipt(key, protocol, plan)
    store = None
    for key, pair in BLENDS.items():
        if not _start(key, protocol, plan):
            continue
        if store is None:
            store = followup.StageStore("P3")
        ids = protocol["memberships"]["confirm"]
        if store.ids("confirm") != ids:
            raise ValueError("StageStore Confirm order differs")
        bases = blend._Bases([within(EVIDENCE, plan["evaluations"][base]) for base in pair], ids, "confirm")
        adapter = blend._OrderedBlendStore(store, "confirm", bases, SPEC["alpha"])
        evaluate(adapter, "confirm", adapter.predict_sequence, within(EVIDENCE, plan["evaluations"][key]), "X0")
        _finish(key, protocol, plan)
    receipts = {key: file_hash(within(EVIDENCE, directory) / "receipt.json")
                for key, directory in plan["evaluations"].items()}
    seal = output_root() / "evaluations.json"
    if seal.exists():
        if read(seal) != receipts:
            raise ValueError("sealed evaluation receipts changed")
    else:
        write_json(seal, receipts, exclusive=True)
    return {"completed_blends": list(BLENDS), "evaluation_receipts_sha256": file_hash(seal)}


def compare(candidate, control):
    indices = np.random.default_rng(17).integers(0, len(candidate["rows"]), size=(1000, len(candidate["rows"])))
    difference = _scores(candidate["moments"], indices) - _scores(control["moments"], indices)
    delta = candidate["scores"] - control["scores"]
    ci = np.quantile(difference, [.025, .975], axis=0)
    mean_ci = np.quantile(difference.mean(axis=1), [.025, .975])
    return {"delta_t0": float(delta[0]), "delta_t1": float(delta[1]), "delta_mean": float(delta.mean()),
            "ci95_delta_t0": ci[:, 0].tolist(), "ci95_delta_t1": ci[:, 1].tolist(),
            "ci95_delta_mean": mean_ci.tolist(), "repetitions": 1000, "seed": 17,
            "paired_sequences": len(candidate["rows"])}


def passes_primary(result):
    values = [result["delta_t0"], result["delta_t1"], result["delta_mean"], *result["ci95_delta_mean"]]
    if not np.isfinite(values).all():
        raise ValueError("undefined primary comparison")
    return bool(result["delta_mean"] > 0 and result["delta_t0"] >= 0 and result["delta_t1"] >= 0
                and result["ci95_delta_mean"][0] > 0)


def summary():
    protocol, plan = _context()
    seal = read(output_root() / "evaluations.json")
    if set(seal) != set(plan["evaluations"]):
        raise ValueError("all eight evaluations must be sealed")
    results = {}
    for key, directory in plan["evaluations"].items():
        if file_hash(within(EVIDENCE, directory) / "receipt.json") != seal[key]:
            raise ValueError("sealed receipt changed")
        results[key] = _receipt(key, protocol, plan)
    reference = results["P3-GRU-S17"]
    for result in results.values():
        if (not np.array_equal(result["rows"], reference["rows"])
                or not np.array_equal(result["moments"][:, [0, 1, 3]], reference["moments"][:, [0, 1, 3]])):
            raise ValueError("evaluation target moments or scoring rows differ")
    # Also authenticate exact float32 fixed mixtures, including warmup rows.
    ids = protocol["memberships"]["confirm"]
    for key, pair in BLENDS.items():
        bases = blend._Bases([within(EVIDENCE, plan["evaluations"][base]) for base in pair], ids, "confirm")
        saved = np.load(within(EVIDENCE, plan["evaluations"][key]) / "predictions.npy", mmap_mode="r", allow_pickle=False)
        for index in range(len(ids)):
            expected = blend.blend_predictions(bases.predictions[0][index], bases.predictions[1][index], SPEC["alpha"])
            if not np.array_equal(saved[index], expected):
                raise ValueError("saved blend differs from frozen float32 formula")
    primary = {seed: {"pair": pair, **compare(*(results[key] for key in pair))} for seed, pair in PRIMARY.items()}
    for result in primary.values():
        result["passed"] = passes_primary(result)
    secondary = {name: {"pair": pair, "diagnostic_only": True, **compare(*(results[key] for key in pair))}
                 for name, pair in SECONDARY.items()}
    result = {"stage": "P3", "role": "confirm", "spec_sha256": canonical_hash(SPEC),
              "evaluation_receipts_sha256": file_hash(output_root() / "evaluations.json"),
              "evaluations": {key: value["metrics"] for key, value in results.items()},
              "primary": primary, "secondary": secondary,
              "confirmed": all(value["passed"] for value in primary.values()),
              "policy": SPEC["policy"], "bootstrap": SPEC["bootstrap"]}
    path = output_root() / "summary.json"
    if path.exists():
        if read(path) != result:
            raise ValueError("immutable summary differs")
    else:
        write_json(path, result, exclusive=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("spec", "freeze", "base-predict", "blends", "summary"))
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    if args.action == "freeze" and args.review is None:
        parser.error("freeze requires --review PATH (independent PASS, reviewer, independent=true, code_sha256, spec_sha256)")
    if args.review is not None and args.action != "freeze":
        parser.error("--review is valid only for freeze")
    actions = {"spec": lambda: {"spec": SPEC, "code_sha256": source_hashes(), "spec_sha256": canonical_hash(SPEC)},
               "freeze": lambda: freeze(args.review), "base-predict": base_predict,
               "blends": evaluate_blends, "summary": summary}
    print(json.dumps(actions[args.action](), ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()

"""Explicit P2 blends and linear Meta compositions; never opens a data gate.

Run after coordinator authorization. All arrays stay in their original selected
attempt directories; this runner writes only P2/compositions, the required base
lineage/provenance records and P2/meta_protocol.json. Import order is inherited
from the frozen followup driver (LightGBM, then Torch, then PyArrow).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research_followup as followup

from alpha_connectome import research_blend as blend, research_meta as meta
from alpha_connectome.research import canonical_hash, evaluate, file_hash, utc_now, versions, write_json

ROOT, EVIDENCE = followup.ROOT, followup.EVIDENCE
SOURCE_MANIFEST = ROOT / "configs/pilot_wave1_split.json"
BASE_IDS = ("P2-R1", "P2-GRU-S17", "P2-LGB")
META_BASES = {"ridge_x1": "P2-R1", "gru": "P2-GRU-S17"}
BASE_SELECTION_COUNT = 9
TUNE_COUNT = 128
BLENDS = {
    "C0-R1": {"bases": ["P2-R1", "P2-GRU-S17"], "alpha": [0.5, 0.5]},
    "C1-R1": {"bases": ["P2-R1", "P2-GRU-S17"], "grid": list(blend.SPEC["recipes"]["C1"]["grid"])},
    "C0-LGB": {"bases": ["P2-LGB", "P2-GRU-S17"], "alpha": [0.5, 0.5]},
    "C1-LGB": {"bases": ["P2-LGB", "P2-GRU-S17"], "grid": list(blend.SPEC["recipes"]["C1"]["grid"])},
}
SPEC = {
    "schema": "research_composition_p2_v1", "stage": "P2", "blends": BLENDS,
    "blend_formula": blend.SPEC["formula"], "blend_dtype": blend.SPEC["dtype"],
    "grid_selection": "separate target global WP maxima on Tune128; exact ties smaller alpha",
    "meta_kinds": list(meta.SPEC["recipes"]), "meta_spec_sha256": canonical_hash(meta.SPEC),
    "meta_bases": META_BASES, "meta_freeze_barrier": "all nine P2 base selections locked",
    "gate_owner": "coordinator via research_followup.open_role; no gate-opening operation here",
    "runtime_scope": "offline ensembles of saved causal base predictions; no production-runtime claim",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stage_root():
    return EVIDENCE / "P2"


def composition_root():
    return stage_root() / "compositions"


def source_hashes():
    result = meta.source_hashes()
    for path in (Path(__file__).resolve(), Path(followup.__file__).resolve(),
                 ROOT / "src/alpha_connectome/research_stages.py", ROOT / "scripts/research_wave.py"):
        result[str(path)] = file_hash(path)
    return result


def _ref(path):
    return {"path": Path(path).resolve().relative_to(ROOT.resolve()).as_posix(), "sha256": file_hash(path)}


def _write_once(path, value):
    """Resume a metadata-only partial action iff its immutable content matches."""
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"immutable record differs: {path}")
    else:
        write_json(path, value, exclusive=True)


def _prepared():
    root = stage_root()
    implementation = read(composition_root() / "implementation.json")
    if (implementation["status"] != "frozen" or implementation["spec"] != SPEC
            or implementation["spec_sha256"] != canonical_hash(SPEC)):
        raise ValueError("composition implementation/spec is not frozen")
    _check_code(implementation)
    protocol, ready = read(root / "protocol.json"), read(root / "ready.json")
    if protocol["status"] != "frozen" or protocol["run_permission"] is not True:
        raise PermissionError("P2 is not frozen/authorized")
    if ready["protocol_sha256"] != file_hash(root / "protocol.json"):
        raise ValueError("P2 preparation binding changed")
    if file_hash(root / "recipes.json") != protocol["source_recipe_sha256"]:
        raise ValueError("P2 recipes changed")
    for representation, digest in ready["scaler_sha256"].items():
        if file_hash(root / f"scaler_{representation}.npz") != digest:
            raise ValueError("P2 scaler changed")
    if len(protocol["memberships"]["tune"]) != TUNE_COUNT:
        raise ValueError("blends require the frozen P2 Tune128")
    return protocol


def _before_compare():
    if (stage_root() / "compare_open.json").exists():
        raise PermissionError("composition fitting/freezing must precede Compare")


def _selected(recipe_id):
    value = followup.selected("P2", recipe_id)
    binding_path = EVIDENCE / value["attempt_dir"] / "binding.json"
    binding = read(binding_path)
    if (value["stage"] != "P2" or value["seed"] != 17 or value["selection_role"] != "tune"
            or value["fit_binding_sha256"] != file_hash(binding_path)
            or any(value[key] != binding[key] for key in ("stage", "family", "seed"))
            or binding["protocol_sha256"] != file_hash(stage_root() / "protocol.json")):
        raise ValueError("selected base training provenance mismatch")
    protocol = read(stage_root() / "protocol.json")
    if binding["fit_seq_ix"] != protocol["memberships"]["fit"] or binding["tune_seq_ix"] != protocol["memberships"]["tune"]:
        raise ValueError("base Fit/Tune memberships differ from P2")
    checkpoint = (ROOT / value["checkpoint"]["path"]).resolve()
    if not checkpoint.is_relative_to(ROOT.resolve()) or file_hash(checkpoint) != value["checkpoint"]["sha256"]:
        raise ValueError("base checkpoint changed")
    return value


def _selection_ref(recipe_id):
    value = _selected(recipe_id)
    return {"recipe_id": recipe_id, "selection": _ref(stage_root() / "selections" / f"{recipe_id}.json"),
            "fit_binding": _ref(EVIDENCE / value["attempt_dir"] / "binding.json"),
            "checkpoint": value["checkpoint"], "attempt_dir": value["attempt_dir"], "tune_dir": value["tune_dir"]}


def _all_selected():
    recipes = read(stage_root() / "recipes.json")["recipes"]
    if len(recipes) != BASE_SELECTION_COUNT or not set(BASE_IDS).issubset(recipes):
        raise ValueError("expected all nine declared P2 base recipes")
    return {recipe_id: _selection_ref(recipe_id) for recipe_id in recipes}


def _check_code(binding):
    if binding["composition_code_sha256"] != source_hashes():
        raise ValueError("composition source changed after binding")


def _evaluate_blend(store, role, directories, weights, output_dir, base_ids, selection_refs):
    bases = blend._Bases(directories, store.ids(role), role)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "provenance.json", {
        "role": role, "base_order": list(base_ids), "base_selections": selection_refs,
        "alpha": list(weights), "seq_ix": bases.ids, "membership_sha256": canonical_hash(bases.ids),
        "base_evaluations": bases.provenance, "evaluation": SPEC["runtime_scope"],
        "composition_code_sha256": source_hashes(), "created_utc": utc_now(),
    }, exclusive=True)
    adapter = blend._OrderedBlendStore(store, role, bases, weights)
    return evaluate(adapter, role, adapter.predict_sequence, output_dir, "X0")


def blends_fit():
    _before_compare()
    protocol = _prepared()
    choices = {recipe_id: _selection_ref(recipe_id) for recipe_id in BASE_IDS}
    directories = {key: EVIDENCE / value["tune_dir"] for key, value in choices.items()}
    ids = protocol["memberships"]["tune"]
    base_evidence = {}
    for recipe_id, directory in directories.items():
        if read(directory / "metrics.json") != _selected(recipe_id)["choice"]["tune"]:
            raise ValueError("Tune predictions do not match selected checkpoint")
        base_evidence[recipe_id] = blend._Bases([directory, directory], ids, "tune").provenance[0]
    output = composition_root() / "blends"
    output.mkdir(parents=True, exist_ok=False)
    binding = {"spec": SPEC, "spec_sha256": canonical_hash(SPEC), "composition_code_sha256": source_hashes(),
               "stage_protocol_sha256": file_hash(stage_root() / "protocol.json"),
               "base_selections": choices, "base_evaluations": base_evidence,
               "memberships": ids, "membership_sha256": canonical_hash(ids),
               "versions": versions(), "created_utc": utc_now()}
    write_json(output / "binding.json", binding, exclusive=True)
    wall, cpu = time.monotonic(), time.process_time()
    try:
        # Instantiation (and any dataset access) follows the complete binding.
        store = followup.StageStore("P2")
        weights_by_pair, grids = {}, {}
        for label, base_id in (("R1", "P2-R1"), ("LGB", "P2-LGB")):
            weights_by_pair[label], grids[label] = blend.fit_grid(store, [directories[base_id], directories["P2-GRU-S17"]])
            write_json(output / "grids" / f"{label}.json", grids[label], exclusive=True)
        selections = {}
        for recipe_id, spec in BLENDS.items():
            label = recipe_id.split("-", 1)[1]
            weights = spec.get("alpha", weights_by_pair[label])
            base_ids = spec["bases"]
            scores = _evaluate_blend(store, "tune", [directories[key] for key in base_ids], weights,
                                     output / recipe_id / "tune", base_ids, [choices[key] for key in base_ids])
            selections[recipe_id] = {"recipe_id": recipe_id, "stage": "P2", "alpha": weights,
                "base_ids": base_ids, "tune": scores, "binding_sha256": file_hash(output / "binding.json"),
                "grid_sha256": file_hash(output / "grids" / f"{label}.json"),
                "selection_role": "tune", "evaluation": SPEC["runtime_scope"]}
        _before_compare()
        _check_code(binding)
        if choices != {recipe_id: _selection_ref(recipe_id) for recipe_id in BASE_IDS}:
            raise ValueError("base selection changed during blend fit")
        for recipe_id, selection in selections.items():
            write_json(output / "selections" / f"{recipe_id}.json", {**selection, "locked_utc": utc_now()}, exclusive=True)
        result = {"status": "selected", "wall_seconds": time.monotonic() - wall,
                  "process_cpu_seconds": time.process_time() - cpu,
                  "selection_sha256": {key: file_hash(output / "selections" / f"{key}.json") for key in selections},
                  "created_utc": utc_now()}
        write_json(output / "completion.json", result, exclusive=True)
        return {**result, "tune": {key: {"alpha": value["alpha"], "wp": value["tune"]["wp"]} for key, value in selections.items()}}
    except BaseException as exc:
        write_json(output / "failure.json", {"error": str(exc), "type": type(exc).__name__, "utc": utc_now()}, exclusive=True)
        raise


def meta_freeze():
    """Metadata only: use the actual pre-fit bindings, never fabricated records."""
    _before_compare()
    if (stage_root() / "meta_open.json").exists() or (stage_root() / "meta_protocol.json").exists():
        raise FileExistsError("Meta is already frozen/open; do not replace its protocol")
    protocol = _prepared()
    all_choices = _all_selected()
    lineage_hashes, selection_hashes = {}, {}
    for family, recipe_id in META_BASES.items():
        selection = _selected(recipe_id)
        if selection["family"] != family:
            raise ValueError("Meta base family mismatch")
        directory = EVIDENCE / selection["attempt_dir"]
        lineage = {"schema": "research_meta_base_v1", "family": family, "stage": "P2", "seed": 17,
                   "fit_seq_ix": protocol["memberships"]["fit"], "tune_seq_ix": protocol["memberships"]["tune"],
                   "stage_protocol_sha256": file_hash(stage_root() / "protocol.json"),
                   "fit_binding": _ref(directory / "binding.json"),
                   "selection": _ref(stage_root() / "selections" / f"{recipe_id}.json"),
                   "checkpoint": selection["checkpoint"]}
        _write_once(directory / "lineage.json", lineage)
        lineage_hashes[family] = file_hash(directory / "lineage.json")
        selection_hashes[family] = lineage["selection"]["sha256"]
    frozen = {"schema": "research_meta_protocol_v1", "status": "frozen", "run_permission": True,
              "stage": "P2", "source_manifest_sha256": file_hash(SOURCE_MANIFEST),
              "stage_protocol_sha256": file_hash(stage_root() / "protocol.json"),
              "stage_ready_sha256": file_hash(stage_root() / "ready.json"),
              "spec_sha256": canonical_hash(meta.SPEC), "code_sha256": meta.source_hashes(),
              "composition_code_sha256": source_hashes(), "memberships": protocol["memberships"],
              "base_lineage_sha256": lineage_hashes, "base_selection_sha256": selection_hashes,
              "all_base_selection_sha256": {key: value["selection"]["sha256"] for key, value in all_choices.items()},
              "created_utc": utc_now()}
    write_json(stage_root() / "meta_protocol.json", frozen, exclusive=True)
    write_json(composition_root() / "meta_freeze.json", {
        "meta_protocol": _ref(stage_root() / "meta_protocol.json"), "spec": meta.SPEC,
        "api_contract": meta.API_CONTRACT, "gate_opened": False, "actual_values_read": False,
    }, exclusive=True)
    return {"meta_protocol_sha256": file_hash(stage_root() / "meta_protocol.json"), "gate_opened": False}


def _meta_binding():
    protocol = read(stage_root() / "meta_protocol.json")
    _check_code(protocol)
    if protocol["code_sha256"] != meta.source_hashes() or protocol["spec_sha256"] != canonical_hash(meta.SPEC):
        raise ValueError("Meta implementation changed")
    if not (stage_root() / "meta_open.json").exists():
        raise PermissionError("Meta gate is closed; coordinator must open it")
    gate = read(stage_root() / "meta_open.json")
    if gate["meta_protocol_sha256"] != file_hash(stage_root() / "meta_protocol.json"):
        raise ValueError("Meta gate/protocol mismatch")
    for family, recipe_id in META_BASES.items():
        selection = _selection_ref(recipe_id)
        if (selection["selection"]["sha256"] != gate["base_selection_sha256"][family]
                or file_hash(EVIDENCE / selection["attempt_dir"] / "lineage.json") != protocol["base_lineage_sha256"][family]):
            raise ValueError("Meta base selection/lineage changed")
    return protocol


def _compare_binding(required_lock=None):
    path = stage_root() / "compare_open.json"
    if not path.exists():
        raise PermissionError("Compare gate is closed; coordinator must open it")
    gate = read(path)
    plan = read(stage_root() / "evaluation_plan.json")
    if gate["selection_sha256"]["evaluation_plan"] != file_hash(stage_root() / "evaluation_plan.json"):
        raise ValueError("Compare evaluation plan changed")
    for recipe_id in BASE_IDS:
        if gate["selection_sha256"][recipe_id] != _selection_ref(recipe_id)["selection"]["sha256"]:
            raise ValueError("Compare base selection changed")
    for name, digest in plan["additional_locks"].items():
        if file_hash(EVIDENCE / name) != digest:
            raise ValueError("Compare composition lock changed")
    if required_lock is not None:
        relative = Path(required_lock).relative_to(EVIDENCE).as_posix()
        if plan["additional_locks"].get(relative) != file_hash(required_lock):
            raise ValueError("composition selection missing from Compare plan")
    return gate


def base_predict(role):
    if role not in ("meta_fit", "meta_tune", "compare"):
        raise ValueError("only MetaFit, MetaTune or authorized Compare predictions")
    _prepared()
    _meta_binding()
    if role == "compare":
        _compare_binding()
    recipe_ids = BASE_IDS if role == "compare" else tuple(META_BASES.values())
    completed = {}
    for recipe_id in recipe_ids:
        selection = _selected(recipe_id)
        directory = EVIDENCE / selection["attempt_dir"] / role
        if not (directory / "metrics.json").exists():
            followup.evaluate_role("P2", recipe_id, role)
        metrics = read(directory / "metrics.json")
        members = read(stage_root() / "protocol.json")["memberships"][role]
        # Verify any reused evaluation before attaching producer provenance.
        blend._Bases([directory, directory], members, role)
        gate_name = "compare" if role == "compare" else "meta"
        gate = read(stage_root() / f"{gate_name}_open.json")
        if meta._time(metrics["created_utc"]) < meta._time(gate["opened_utc"]):
            raise ValueError("base predictions precede their evaluation gate")
        selection_ref = _selection_ref(recipe_id)
        provenance = {"recipe_id": recipe_id, "role": role, "seq_ix": members,
                      "selection_sha256": selection_ref["selection"]["sha256"],
                      "checkpoint_sha256": selection["checkpoint"]["sha256"],
                      "fit_binding_sha256": selection["fit_binding_sha256"],
                      "predictions_sha256": metrics["predictions_sha256"], "moments_sha256": metrics["moments_sha256"]}
        if recipe_id in META_BASES.values():
            provenance["lineage_sha256"] = file_hash(directory.parent / "lineage.json")
        if (directory / "provenance.json").exists():
            previous = read(directory / "provenance.json")
            if {key: value for key, value in previous.items() if key != "created_utc"} != provenance:
                raise ValueError("existing prediction provenance differs")
        else:
            write_json(directory / "provenance.json", {**provenance, "created_utc": utc_now()}, exclusive=True)
        completed[recipe_id] = {"directory": str(directory.relative_to(EVIDENCE)),
                                "provenance_sha256": file_hash(directory / "provenance.json")}
    _write_once(composition_root() / "base_predictions" / f"{role}.json", completed)
    return completed


def meta_fit(kind):
    if kind not in meta.SPEC["recipes"]:
        raise ValueError("select C2-STACK or C3-RESIDUAL")
    _before_compare()
    _prepared()
    _meta_binding()
    roots = [EVIDENCE / _selected(recipe_id)["attempt_dir"] for recipe_id in META_BASES.values()]
    output = composition_root() / "meta" / kind
    # Resume only a completed, hash-verified immutable solution, never refit it.
    if (output / "fit/selection.json").exists():
        model = meta.load_meta(output / "fit")
    else:
        model = meta.fit_meta(followup.StageStore("P2"), roots, output / "fit", kind)
    if not (output / "meta_tune/metrics.json").exists():
        meta.evaluate_meta(followup.StageStore("P2"), "meta_tune", roots, model, output / "meta_tune")
    metrics = read(output / "meta_tune/metrics.json")
    for name, suffix in (("predictions", ".npy"), ("moments", ".npz")):
        if file_hash(output / "meta_tune" / (name + suffix)) != metrics[name + "_sha256"]:
            raise ValueError("MetaTune evaluation changed")
    result = {"recipe_id": kind, "model_selection": _ref(output / "fit/selection.json"),
              "manifest": _ref(output / "fit/manifest.json"), "meta_tune": metrics,
              "evaluation": SPEC["runtime_scope"]}
    _write_once(output / "completion.json", result)
    return result


def compare(recipe_id):
    if recipe_id not in (*BLENDS, *meta.SPEC["recipes"]):
        raise ValueError("unknown P2 composition")
    _prepared()
    output = composition_root() / "compare" / recipe_id
    if recipe_id in BLENDS:
        root = composition_root() / "blends"
        path = root / "selections" / f"{recipe_id}.json"
        _compare_binding(path)
        selection, binding = read(path), read(root / "binding.json")
        _check_code(binding)
        if (selection["binding_sha256"] != file_hash(root / "binding.json")
                or binding["spec"] != SPEC or binding["stage_protocol_sha256"] != file_hash(stage_root() / "protocol.json")
                or selection["base_ids"] != BLENDS[recipe_id]["bases"]):
            raise ValueError("frozen blend binding changed")
        choices = [_selection_ref(key) for key in selection["base_ids"]]
        if choices != [binding["base_selections"][key] for key in selection["base_ids"]]:
            raise ValueError("blend bases changed after Tune selection")
        directories = [EVIDENCE / value["attempt_dir"] / "compare" for value in choices]
        return _evaluate_blend(followup.StageStore("P2"), "compare", directories, selection["alpha"], output,
                               selection["base_ids"], choices)
    _meta_binding()
    path = composition_root() / "meta" / recipe_id / "fit/selection.json"
    _compare_binding(path)
    roots = [EVIDENCE / _selected(base)["attempt_dir"] for base in META_BASES.values()]
    return meta.evaluate_meta(followup.StageStore("P2"), "compare", roots, path.parent, output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("spec", "blends-fit", "meta-freeze", "base-predict", "meta-fit", "compare"))
    parser.add_argument("--role", choices=("meta_fit", "meta_tune", "compare"))
    parser.add_argument("--recipe", choices=(*BLENDS, *meta.SPEC["recipes"]))
    args = parser.parse_args(argv)
    if args.action == "spec":
        result = {"spec": SPEC, "spec_sha256": canonical_hash(SPEC), "composition_code_sha256": source_hashes()}
    elif args.action == "blends-fit":
        result = blends_fit()
    elif args.action == "meta-freeze":
        result = meta_freeze()
    elif args.action == "base-predict":
        if args.role is None:
            parser.error("base-predict requires --role")
        result = base_predict(args.role)
    elif args.action == "meta-fit":
        if args.recipe not in meta.SPEC["recipes"]:
            parser.error("meta-fit requires --recipe C2-STACK|C3-RESIDUAL")
        result = meta_fit(args.recipe)
    else:
        recipes = [args.recipe] if args.recipe else [*BLENDS, *meta.SPEC["recipes"]]
        result = {recipe_id: compare(recipe_id) for recipe_id in recipes}
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
